//! One work item per broadcast row. CubeCL specialises the operation at
//! compile time so the device only evaluates the requested transformation.
use super::Operation;
use crate::constraints::gpu::cube;
use cubecl::prelude::*;
use rayon::prelude::*;

// One count and up to 4096 tile-local indices, read with the results. If
// the list fills, switch to the parallel f64 path for that tile.
const INDEX_CAPACITY: usize = 4096;

#[cube]
fn near_wrap(angle: f32) -> bool {
    angle < 0.001 || angle >= 359.999
}

#[cube]
fn azimuth(y: f32, x: f32) -> f32 {
    let a = f32::atan2(y, x) * (180.0_f32 / std::f32::consts::PI);
    if a < 0.0 {
        a + 360.0
    } else {
        a
    }
}

#[cube(launch)]
fn geometry(
    input: &[f32],
    output: &mut [f32],
    corrections: &mut [Atomic<u32>],
    #[comptime] op: usize,
    #[comptime] columns: usize,
    #[comptime] results: usize,
) {
    let row = ABSOLUTE_POS;
    let i = row * columns;
    let j = row * results;
    if j >= output.len() {
        terminate!();
    }
    let mut refine = false;
    // Compare magnitude bits to catch infinities and NaNs even with fast
    // math enabled. Include the boundary where narrowing may round down.
    #[unroll]
    for k in 0..columns {
        let magnitude = input[i + k].to_bits() & 0x7fff_ffffu32;
        refine = refine || magnitude >= comptime!(720.0_f32.to_bits());
    }
    let rad = std::f32::consts::PI / 180.0_f32;
    let deg = 180.0_f32 / std::f32::consts::PI;
    if comptime!(op == Operation::Direction as usize || op == Operation::Attitude as usize) {
        refine = refine || f32::abs(input[i + 1]) >= 89.99;
        let ra = input[i] * rad;
        let dec = input[i + 1] * rad;
        let ca = f32::cos(ra);
        let sa = f32::sin(ra);
        let cd = f32::cos(dec);
        let sd = f32::sin(dec);
        output[j] = ca * cd;
        if comptime!(op == Operation::Direction as usize) {
            output[j + 1] = sa * cd;
            output[j + 2] = sd;
        } else {
            let roll = input[i + 2] * rad;
            let cr = f32::cos(roll);
            let sr = f32::sin(roll);
            output[j + 1] = -ca * sd * sr - sa * cr;
            output[j + 2] = -ca * sd * cr + sa * sr;
            output[j + 3] = sa * cd;
            output[j + 4] = -sa * sd * sr + ca * cr;
            output[j + 5] = -sa * sd * cr - ca * sr;
            output[j + 6] = sd;
            output[j + 7] = cd * sr;
            output[j + 8] = cd * cr;
        }
    } else if comptime!(op == Operation::Coordinates as usize || op == Operation::Angles as usize) {
        let stride = comptime!(columns / 3);
        let x = input[i];
        let y = input[i + stride];
        let z = input[i + 2 * stride];
        let r = f32::sqrt(x * x + y * y);
        let ra = azimuth(y, x);
        let dec = f32::atan2(z, r) * deg;
        output[j] = ra;
        output[j + 1] = dec;
        refine = refine
            || near_wrap(ra)
            || f32::abs(dec) >= 89.99
            || f32::max(f32::abs(x), f32::abs(y)) <= 1e-15;
        if comptime!(op == Operation::Angles as usize) {
            let a = input[i + 1];
            let b = input[i + 4];
            let c = input[i + 7];
            // Project the second column on local east and north.
            let east = b * x - a * y;
            let north = c * r * r - z * (a * x + b * y);
            let roll = azimuth(north, east * f32::sqrt(r * r + z * z));
            output[j + 2] = roll;
            refine = refine || near_wrap(roll);
        }
    } else {
        let dra = (input[i + 2] - input[i]) * rad;
        let d1 = input[i + 1] * rad;
        let d2 = input[i + 3] * rad;
        let s1 = f32::sin(d1);
        let c1 = f32::cos(d1);
        let s2 = f32::sin(d2);
        let c2 = f32::cos(d2);
        let along = c2 * f32::cos(dra);
        let east = c2 * f32::sin(dra);
        let north = c1 * s2 - s1 * along;
        let cross = f32::sqrt(east * east + north * north);
        if comptime!(op == Operation::Separation as usize) {
            let angle = f32::atan2(cross, s1 * s2 + c1 * along) * deg;
            output[j] = angle;
            refine = refine || angle < 0.01 || angle >= 179.99;
        } else {
            // Position angle is ill-conditioned for coincident or opposite points.
            let angle = azimuth(east, north);
            output[j] = angle;
            refine = refine || cross < 0.02 || near_wrap(angle);
        }
    }

    #[unroll]
    for k in 0..results {
        let magnitude = output[j + k].to_bits() & 0x7fff_ffffu32;
        refine = refine || magnitude >= 0x7f80_0000u32;
    }
    if refine {
        // Stop contending for slots after overflow. Only the atomic increment
        // reserves a slot, so concurrent workgroups never alias an index.
        if (corrections[0].load() as usize) < corrections.len() {
            let slot = corrections[0].fetch_add(1u32) as usize + 1;
            if slot < corrections.len() {
                corrections[slot].store(row as u32);
            }
        }
    }
}

pub(super) fn compute<const N: usize, const M: usize>(
    op: Operation,
    rows: &[[f64; N]],
    cpu: fn([f64; N]) -> [f64; M],
) -> Result<Vec<[f64; M]>, String> {
    let client = cube::client()?;
    let width = cube::workgroup_width(&client);
    // Bound transfers even for a large broadcast. A tile uses at most 9 MiB
    // per buffer, including the 3x3 rotation matrix case.
    let capacity =
        (width as usize * client.properties().hardware.max_cube_count.0 as usize).min(1 << 18);
    let mut values = Vec::with_capacity(rows.len());
    for tile in rows.chunks(capacity) {
        let packed: Vec<_> = tile.as_flattened().iter().map(|&x| x as f32).collect();
        let input = cube::storage(&client, &packed);
        let len = tile.len() * M;
        let output = client.empty(len * size_of::<f32>());
        let words = tile.len().min(INDEX_CAPACITY) + 1;
        let corrections = client.create_from_slice(u32::as_bytes(&vec![0; words]));
        // The buffers contain the indicated number of contiguous f32s or u32s.
        geometry::launch(
            &client,
            CubeCount::Static(tile.len().div_ceil(width as usize) as u32, 1, 1),
            CubeDim::new_1d(width),
            unsafe { BufferArg::from_raw_parts(input, packed.len()) },
            unsafe { BufferArg::from_raw_parts(output.clone(), len) },
            unsafe { BufferArg::from_raw_parts(corrections.clone(), words) },
            op as usize,
            N,
            M,
        );
        let buffers = client
            .read(vec![output, corrections])
            .map_err(|e| format!("CubeCL geometry readback failed: {e}"))?;
        let indices: &[u32] = bytemuck::cast_slice(&buffers[1]);
        let count = indices[0] as usize;
        if count >= words {
            values.par_extend(tile.par_iter().copied().map(cpu));
            continue;
        }

        // Widen the output in one sequential pass, touching the original f64
        // inputs only at the indices reported by the kernel.
        let start = values.len();
        let results: &[f32] = bytemuck::cast_slice(&buffers[0]);
        values.extend(
            results
                .as_chunks::<M>()
                .0
                .iter()
                .map(|out| out.map(f64::from)),
        );
        for &index in &indices[1..1 + count] {
            let row = index as usize;
            values[start + row] = cpu(tile[row]);
        }
    }
    Ok(values)
}
