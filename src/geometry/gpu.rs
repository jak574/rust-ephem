//! One work item per broadcast row. CubeCL specialises the operation at
//! compile time so the device only evaluates the requested transformation.
use super::Operation;
use crate::constraints::gpu::cube;
use cubecl::prelude::*;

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
    let rad = std::f32::consts::PI / 180.0_f32;
    let deg = 180.0_f32 / std::f32::consts::PI;
    if comptime!(op == Operation::Direction as usize || op == Operation::Attitude as usize) {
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
        output[j] = azimuth(y, x);
        output[j + 1] = f32::atan2(z, r) * deg;
        if comptime!(op == Operation::Angles as usize) {
            let a = input[i + 1];
            let b = input[i + 4];
            let c = input[i + 7];
            // Project the second column on local east and north.
            let east = b * x - a * y;
            let north = c * r * r - z * (a * x + b * y);
            output[j + 2] = azimuth(north, east * f32::sqrt(r * r + z * z));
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
            output[j] = f32::atan2(cross, s1 * s2 + c1 * along) * deg;
        } else {
            // Position angle is ill-conditioned for coincident or opposite points.
            output[j] = if cross < 0.02_f32 {
                -1.0_f32
            } else {
                azimuth(east, north)
            };
        }
    }
}

fn refine(op: Operation, input: &[f64], output: &[f32]) -> bool {
    if input.iter().any(|x| !x.is_finite() || x.abs() > 720.)
        || output.iter().any(|x| !x.is_finite())
    {
        return true;
    }
    let near_wrap = |a: f32| !(0.001..359.999).contains(&a);
    match op {
        Operation::Direction | Operation::Attitude => input[1].abs() > 89.99,
        Operation::Coordinates | Operation::Angles => {
            let step = input.len() / 3;
            near_wrap(output[0])
                || output[1].abs() > 89.99
                || input[0].abs().max(input[step].abs()) < 1e-15
                || (matches!(op, Operation::Angles) && near_wrap(output[2]))
        }
        Operation::Separation => !(0.01..179.99).contains(&output[0]),
        Operation::PositionAngle => near_wrap(output[0]),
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
        // Both handles contain exactly the indicated number of contiguous f32s.
        geometry::launch(
            &client,
            CubeCount::Static(tile.len().div_ceil(width as usize) as u32, 1, 1),
            CubeDim::new_1d(width),
            unsafe { BufferArg::from_raw_parts(input, packed.len()) },
            unsafe { BufferArg::from_raw_parts(output.clone(), len) },
            op as usize,
            N,
            M,
        );
        let bytes = cube::read(&client, output)?;
        let results: &[f32] = bytemuck::cast_slice(&bytes);
        values.extend(
            tile.iter()
                .zip(results.as_chunks::<M>().0)
                .map(|(&row, out)| {
                    if refine(op, &row, out) {
                        cpu(row)
                    } else {
                        out.map(f64::from)
                    }
                }),
        );
    }
    Ok(values)
}
