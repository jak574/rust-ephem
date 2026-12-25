use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;

#[pyclass]
// Store TEME information in a structure
pub struct PositionVelocityData {
    pub position: Array2<f64>,
    pub velocity: Array2<f64>,
}

#[pymethods]
impl PositionVelocityData {
    #[getter]
    fn position(&self, py: Python) -> Py<PyArray2<f64>> {
        self.position.clone().into_pyarray(py).to_owned().into()
    }

    #[getter]
    fn velocity(&self, py: Python) -> Py<PyArray2<f64>> {
        self.velocity.clone().into_pyarray(py).to_owned().into()
    }

    /// Right ascension of the position vector in degrees (0-360), one per row.
    #[getter]
    fn ra_deg(&self, py: Python) -> Py<PyArray1<f64>> {
        self.position
            .rows()
            .into_iter()
            .map(|p| p[1].atan2(p[0]).to_degrees().rem_euclid(360.0))
            .collect::<Vec<f64>>()
            .into_pyarray(py)
            .unbind()
    }

    /// Declination of the position vector in degrees, one per row.
    #[getter]
    fn dec_deg(&self, py: Python) -> Py<PyArray1<f64>> {
        self.position
            .rows()
            .into_iter()
            .map(|p| p[2].atan2(p[0].hypot(p[1])).to_degrees())
            .collect::<Vec<f64>>()
            .into_pyarray(py)
            .unbind()
    }

    /// Length of the position vector in km, one per row.
    #[getter]
    fn distance(&self, py: Python) -> Py<PyArray1<f64>> {
        self.position
            .rows()
            .into_iter()
            .map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt())
            .collect::<Vec<f64>>()
            .into_pyarray(py)
            .unbind()
    }

    #[getter]
    fn position_unit(&self) -> &str {
        "km" // kilometers
    }
    #[getter]
    fn velocity_unit(&self) -> &str {
        "km/s" // kilometers per second
    }
}

/// Motion of a body on the sky relative to the fixed stars, one entry per time.
#[pyclass]
#[derive(Default)]
pub struct BodyRates {
    pub ra: Vec<f64>,
    pub dec: Vec<f64>,
    pub ra_rate: Vec<f64>,
    pub dec_rate: Vec<f64>,
    pub rate: Vec<f64>,
    pub position_angle: Vec<f64>,
}

#[pymethods]
impl BodyRates {
    /// Right ascension of the body in degrees (0-360).
    #[getter]
    fn ra(&self, py: Python) -> Py<PyArray1<f64>> {
        self.ra.clone().into_pyarray(py).unbind()
    }

    /// Declination of the body in degrees.
    #[getter]
    fn dec(&self, py: Python) -> Py<PyArray1<f64>> {
        self.dec.clone().into_pyarray(py).unbind()
    }

    /// Eastward rate, d(RA)/dt x cos(Dec), in arcsec/s.
    #[getter]
    fn ra_rate(&self, py: Python) -> Py<PyArray1<f64>> {
        self.ra_rate.clone().into_pyarray(py).unbind()
    }

    /// Northward rate, d(Dec)/dt, in arcsec/s.
    #[getter]
    fn dec_rate(&self, py: Python) -> Py<PyArray1<f64>> {
        self.dec_rate.clone().into_pyarray(py).unbind()
    }

    /// Total rate in arcsec/s.
    #[getter]
    fn rate(&self, py: Python) -> Py<PyArray1<f64>> {
        self.rate.clone().into_pyarray(py).unbind()
    }

    /// Direction of motion in degrees east of north (0-360).
    #[getter]
    fn position_angle(&self, py: Python) -> Py<PyArray1<f64>> {
        self.position_angle.clone().into_pyarray(py).unbind()
    }
}
