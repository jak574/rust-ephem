//! NumPy-facing sky geometry. Rows are independent after broadcasting, so the
//! native CPU loop and CubeCL kernels use the same row-major input layout.
use crate::constraints::gpu::{enabled, TRIG_MIN_PAIRS};
use crate::utils::parallel::should_parallelize;
use crate::utils::vector_math::{
    cross_product, dot_product, euler_zyx_rotation_matrix, radec_to_unit_vector as direction,
    vector_to_radec,
};
use ndarray::IxDyn;
use numpy::{AllowTypeChange, IntoPyArray, PyArrayDyn, PyArrayLikeDyn, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(feature = "cubecl")]
mod gpu;

type Input<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;
type Output<'py> = Bound<'py, PyArrayDyn<f64>>;

#[derive(Clone, Copy)]
enum Operation {
    Direction,
    Coordinates,
    Separation,
    PositionAngle,
    Attitude,
    Angles,
}

struct Batch<const N: usize> {
    shape: Vec<usize>,
    rows: Vec<[f64; N]>,
}

impl<const N: usize> Batch<N> {
    /// Align trailing dimensions, including zero-length axes, as in NumPy.
    fn broadcast(inputs: [Input<'_>; N]) -> PyResult<Self> {
        let arrays = inputs.each_ref().map(|a| a.as_array());
        let ndim = arrays.iter().map(|a| a.ndim()).max().unwrap_or(0);
        let mut shape = vec![1; ndim];
        for a in &arrays {
            for (size, &n) in shape.iter_mut().rev().zip(a.shape().iter().rev()) {
                if *size == 1 {
                    *size = n;
                } else if n != 1 && n != *size {
                    return Err(PyValueError::new_err(
                        "incompatible shapes for broadcasting",
                    ));
                }
            }
        }
        let views = arrays.each_ref().map(|a| a.broadcast(IxDyn(&shape)));
        let Some(first) = &views[0] else {
            return Err(PyValueError::new_err("broadcast shape is too large"));
        };
        let mut iterators = views.each_ref().map(|v| v.as_ref().unwrap().iter());
        let mut rows = Vec::new();
        rows.try_reserve_exact(first.len())
            .map_err(|_| PyValueError::new_err("broadcast shape is too large"))?;
        for _ in 0..first.len() {
            rows.push(std::array::from_fn(|i| *iterators[i].next().unwrap()));
        }
        Ok(Self { shape, rows })
    }

    fn from_array(input: Input<'_>, tail: &[usize]) -> PyResult<Self> {
        let a = input.as_array();
        let shape = a.shape().strip_suffix(tail).ok_or_else(|| {
            PyValueError::new_err(format!("expected trailing dimensions {tail:?}"))
        })?;
        // Own the input before releasing the GIL. A contiguous batch needs
        // only a single copy. Other views are read in logical row order.
        let rows = if let Some(flat) = a.as_slice() {
            flat.as_chunks::<N>().0.to_vec()
        } else {
            let mut values = a.iter();
            (0..a.len() / N)
                .map(|_| std::array::from_fn(|_| *values.next().unwrap()))
                .collect()
        };
        Ok(Self {
            shape: shape.to_vec(),
            rows,
        })
    }

    fn compute<const M: usize>(
        &self,
        py: Python<'_>,
        op: Operation,
        f: fn([f64; N]) -> [f64; M],
    ) -> PyResult<Vec<[f64; M]>> {
        py.detach(|| {
            if self.rows.len() >= TRIG_MIN_PAIRS && enabled() {
                #[cfg(feature = "cubecl")]
                return gpu::compute(op, &self.rows, f).map_err(PyRuntimeError::new_err);
                #[cfg(not(feature = "cubecl"))]
                {
                    let _ = op;
                    return Err(PyRuntimeError::new_err(
                        crate::constraints::gpu::GPU_BUILD_REQUIRED,
                    ));
                }
            }
            Ok(if should_parallelize(self.rows.len(), 16_384) {
                self.rows.par_iter().copied().map(f).collect()
            } else {
                self.rows.iter().copied().map(f).collect()
            })
        })
    }

    fn output<'py, const M: usize>(
        mut self,
        py: Python<'py>,
        op: Operation,
        tail: &[usize],
        f: fn([f64; N]) -> [f64; M],
    ) -> PyResult<Output<'py>> {
        let values = self.compute(py, op, f)?;
        self.shape.extend_from_slice(tail);
        values
            .into_flattened()
            .into_pyarray(py)
            .reshape(IxDyn(&self.shape))
    }
}

fn column<'py, const N: usize>(
    py: Python<'py>,
    rows: &[[f64; N]],
    i: usize,
    shape: &[usize],
) -> PyResult<Output<'py>> {
    rows.iter()
        .map(|row| row[i])
        .collect::<Vec<_>>()
        .into_pyarray(py)
        .reshape(IxDyn(shape))
}

// The NumPy implementation returns a scalar declination for a single
// vector or matrix. The wrapped RA and roll are always arrays.
fn declination<'py, const N: usize>(
    py: Python<'py>,
    rows: &[[f64; N]],
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let dec = column(py, rows, 1, shape)?.into_any();
    if shape.is_empty() {
        dec.get_item(pyo3::types::PyTuple::empty(py))
    } else {
        Ok(dec)
    }
}

/// Unit vectors of shape (..., 3) toward the given RA and Dec in degrees.
#[pyfunction]
pub fn radec_to_unit_vector<'py>(
    py: Python<'py>,
    ra_deg: Input<'py>,
    dec_deg: Input<'py>,
) -> PyResult<Output<'py>> {
    Batch::broadcast([ra_deg, dec_deg])?.output(py, Operation::Direction, &[3], |[ra, dec]| {
        direction(ra, dec)
    })
}

/// RA in [0, 360) and Dec of vectors of shape (..., 3).
/// The vectors need not be normalised. RA is 0 at a pole.
#[pyfunction]
pub fn unit_vector_to_radec<'py>(
    py: Python<'py>,
    vectors: Input<'py>,
) -> PyResult<(Output<'py>, Bound<'py, PyAny>)> {
    let batch = Batch::from_array(vectors, &[3])?;
    let rows = batch.compute(py, Operation::Coordinates, |v| {
        let (ra, dec) = vector_to_radec(&v);
        [ra, dec]
    })?;
    Ok((
        column(py, &rows, 0, &batch.shape)?,
        declination(py, &rows, &batch.shape)?,
    ))
}

// Resolve the second direction along east, north and the first sight line.
// atan2 of the transverse and radial components stays accurate at both 0 and 180.
fn components([ra1, dec1, ra2, dec2]: [f64; 4]) -> [f64; 3] {
    let (s, c) = (ra2 - ra1).to_radians().sin_cos();
    let (s1, c1) = dec1.to_radians().sin_cos();
    let (s2, c2) = dec2.to_radians().sin_cos();
    [c2 * s, c1 * s2 - s1 * c2 * c, s1 * s2 + c1 * c2 * c]
}

/// Angle between two sky directions in degrees, in [0, 180].
#[pyfunction]
pub fn angular_separation<'py>(
    py: Python<'py>,
    ra1_deg: Input<'py>,
    dec1_deg: Input<'py>,
    ra2_deg: Input<'py>,
    dec2_deg: Input<'py>,
) -> PyResult<Output<'py>> {
    Batch::broadcast([ra1_deg, dec1_deg, ra2_deg, dec2_deg])?.output(
        py,
        Operation::Separation,
        &[],
        |v| {
            let [east, north, dot] = components(v);
            [east.hypot(north).atan2(dot).to_degrees()]
        },
    )
}

/// Position angle in [0, 360) of point 2 seen from point 1, east of north.
#[pyfunction]
pub fn position_angle<'py>(
    py: Python<'py>,
    ra1_deg: Input<'py>,
    dec1_deg: Input<'py>,
    ra2_deg: Input<'py>,
    dec2_deg: Input<'py>,
) -> PyResult<Output<'py>> {
    Batch::broadcast([ra1_deg, dec1_deg, ra2_deg, dec2_deg])?.output(
        py,
        Operation::PositionAngle,
        &[],
        |v| {
            let [east, north, _] = components(v);
            [wrap_degrees(east.atan2(north))]
        },
    )
}

fn wrap_degrees(radians: f64) -> f64 {
    let degrees = radians.to_degrees().rem_euclid(360.0);
    if degrees >= 360.0 {
        0.0
    } else {
        degrees
    }
}

/// Rotation matrices of shape (..., 3, 3). Columns are body +X, +Y and +Z
/// in the ICRS/GCRS axes, so matrix @ v takes a body-frame vector to the sky.
#[pyfunction]
pub fn attitude_matrix<'py>(
    py: Python<'py>,
    ra_deg: Input<'py>,
    dec_deg: Input<'py>,
    roll_deg: Input<'py>,
) -> PyResult<Output<'py>> {
    Batch::broadcast([ra_deg, dec_deg, roll_deg])?.output(
        py,
        Operation::Attitude,
        &[3, 3],
        |[ra, dec, roll]| {
            let [x, y, z] = euler_zyx_rotation_matrix(roll, -dec, ra);
            [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]]
        },
    )
}

/// RA, Dec and roll in degrees from attitude matrices of shape (..., 3, 3).
/// At a pole roll is measured from the east and north of RA 0.
#[pyfunction]
pub fn attitude_from_matrix<'py>(
    py: Python<'py>,
    matrix: Input<'py>,
) -> PyResult<(Output<'py>, Bound<'py, PyAny>, Output<'py>)> {
    let batch = Batch::<9>::from_array(matrix, &[3, 3])?;
    let rows = batch.compute(py, Operation::Angles, |m| {
        let (ra, dec) = vector_to_radec(&[m[0], m[3], m[6]]);
        let [x, y, z] = euler_zyx_rotation_matrix(0., -dec, ra);
        let side = [m[1], m[4], m[7]];
        let east = dot_product(&side, &[x[1], y[1], z[1]]);
        let north = dot_product(&side, &[x[2], y[2], z[2]]);
        [ra, dec, wrap_degrees(north.atan2(east))]
    })?;
    Ok((
        column(py, &rows, 0, &batch.shape)?,
        declination(py, &rows, &batch.shape)?,
        column(py, &rows, 2, &batch.shape)?,
    ))
}

/// Validate a proper rotation and invert Rz(yaw) Ry(pitch) Rx(twist).
#[pyfunction]
pub fn _mounting_angles(matrix: Input<'_>) -> PyResult<(f64, f64, f64)> {
    let m = matrix.as_array();
    let invalid = || PyValueError::new_err("matrix must be a 3x3 rotation matrix");
    if m.shape() != [3, 3] {
        return Err(invalid());
    }
    let row = |i: usize| [m[[i, 0]], m[[i, 1]], m[[i, 2]]];
    let rows = [row(0), row(1), row(2)];
    // Match allclose(M M^T, I, atol=1e-9), including its diagonal rtol.
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows[..=i].iter().enumerate() {
            let dot = dot_product(a, b);
            let close = if i == j {
                (dot - 1.).abs() <= 1e-9 + 1e-5
            } else {
                dot.abs() <= 1e-9
            };
            if !close {
                return Err(invalid());
            }
        }
    }
    let [x, y, z] = rows;
    if dot_product(&cross_product(&x, &y), &z) < 0.0 {
        return Err(invalid());
    }
    let tilt = x[0].hypot(y[0]);
    let (yaw, twist) = if tilt < 1e-12 {
        // Along body +/-Z yaw and twist turn about the same axis.
        (0.0, (-y[2]).atan2(y[1]))
    } else {
        (y[0].atan2(x[0]), z[1].atan2(z[2]))
    };
    Ok((
        (-z[0]).atan2(tilt).to_degrees(),
        yaw.to_degrees(),
        twist.to_degrees(),
    ))
}
