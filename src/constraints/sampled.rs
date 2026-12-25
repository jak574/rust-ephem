/// Sampled constraint implementation: violation flags supplied by the caller
/// at given times, for a condition the library does not calculate.
use super::core::{track_violations, ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use chrono::{DateTime, Utc};
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};

/// Configuration for the sampled constraint.
///
/// The flags are a step function of time: `violated[i]` holds over
/// `times[i] <= t < times[i + 1]`, and the last one at `times[last]` only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampledConfig {
    /// Sample times, strictly increasing.
    pub times: Vec<DateTime<Utc>>,
    /// Whether the constraint is violated from each sample time on.
    pub violated: Vec<bool>,
}

impl SampledConfig {
    /// Check that the samples define a step function.
    pub fn validate(&self) -> Result<(), String> {
        if self.times.is_empty() {
            return Err("times must hold at least one sample".to_string());
        }
        if self.times.len() != self.violated.len() {
            return Err(format!(
                "times and violated must have the same length, got {} and {}",
                self.times.len(),
                self.violated.len()
            ));
        }
        if let Some(i) = (1..self.times.len()).find(|&i| self.times[i] <= self.times[i - 1]) {
            return Err(format!(
                "times must be strictly increasing: times[{i}] is not later than times[{}]",
                i - 1
            ));
        }
        Ok(())
    }
}

impl ConstraintConfig for SampledConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(SampledEvaluator {
            config: self.clone(),
        })
    }
}

/// Evaluator for the sampled constraint.
struct SampledEvaluator {
    config: SampledConfig,
}

impl SampledEvaluator {
    fn format_name(&self) -> String {
        format!("SampledConstraint(samples={})", self.config.times.len())
    }

    /// The flag of the latest sample at or before `time`, or `None` when
    /// `time` is outside the sampled span.
    fn flag_at(&self, time: &DateTime<Utc>) -> Option<bool> {
        let times = &self.config.times;
        // Number of samples at or before `time`.
        let count = times.partition_point(|sample| sample <= time);
        if count == 0 || time > &times[times.len() - 1] {
            return None;
        }
        Some(self.config.violated[count - 1])
    }

    /// The flag at every evaluated time.
    ///
    /// A time outside the sampled span has no flag, and nothing is evaluated
    /// then rather than extending the first or last sample.
    fn flags(&self, times: &[DateTime<Utc>]) -> Result<Vec<bool>, String> {
        let flags: Vec<Option<bool>> = times.iter().map(|time| self.flag_at(time)).collect();
        let uncovered: Vec<usize> = (0..flags.len()).filter(|&i| flags[i].is_none()).collect();
        let (Some(&first), Some(&last)) = (uncovered.first(), uncovered.last()) else {
            return Ok(flags.into_iter().flatten().collect());
        };
        let rfc3339 =
            |time: &DateTime<Utc>| time.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true);
        let samples = &self.config.times;
        Err(format!(
            "{}: {} of {} evaluated times (first {}, last {}) are outside the sampled span \
             {} to {}. Supply samples covering every evaluated time",
            self.format_name(),
            uncovered.len(),
            times.len(),
            rfc3339(&times[first]),
            rfc3339(&times[last]),
            rfc3339(&samples[0]),
            rfc3339(&samples[samples.len() - 1]),
        ))
    }

    /// The flags at the selected ephemeris times, with the error raised to
    /// Python as a `ValueError`.
    fn flags_at_indices(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        time_indices: Option<&[usize]>,
    ) -> PyResult<(Vec<DateTime<Utc>>, Vec<bool>)> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let flags = self
            .flags(&times)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok((times, flags))
    }
}

impl ConstraintEvaluator for SampledEvaluator {
    fn validate_time_coverage(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        indices: Option<&[usize]>,
    ) -> PyResult<()> {
        let times = ephemeris.get_times_at_indices(indices)?;
        let samples = &self.config.times;
        if times
            .iter()
            .any(|t| t < &samples[0] || t > &samples[samples.len() - 1])
        {
            // Reuse the leaf's detailed diagnostic only on the error path.
            self.flags(&times)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        Ok(())
    }

    fn is_target_dependent(&self) -> bool {
        false
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<super::diagonal::DiagonalEvaluation> {
        let indices = super::diagonal::time_indices(ephemeris, ras, decs, indices)?;
        let (_, flags) = self.flags_at_indices(ephemeris, Some(&indices))?;
        Ok(super::diagonal::DiagonalEvaluation::leaf(
            &self.name(),
            flags,
            std::collections::HashMap::new(),
        ))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ra: f64,
        _target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let (times, flags) = self.flags_at_indices(ephemeris, time_indices)?;
        let violations = track_violations(
            &times,
            |i| (flags[i], 1.0),
            |_, _| "Sampled constraint violated".to_string(),
        );
        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.format_name(),
            times,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        let (_, flags) = self.flags_at_indices(ephemeris, time_indices)?;
        Ok(Array2::from_shape_fn(
            (target_ras.len(), flags.len()),
            |(_, t)| flags[t],
        ))
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        if target_unit_vectors.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_unit_vectors must have shape (N, 3)",
            ));
        }
        let (_, flags) = self.flags_at_indices(ephemeris, time_indices)?;
        Ok(Some(Array2::from_shape_fn(
            (target_unit_vectors.nrows(), flags.len()),
            |(_, t)| flags[t],
        )))
    }

    fn name(&self) -> String {
        self.format_name()
    }

    fn ignores_explicit_roll(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn at(hour: u32, minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2024, 3, 20, hour, minute, 0).unwrap()
    }

    fn evaluator(samples: &[(DateTime<Utc>, bool)]) -> SampledEvaluator {
        let config = SampledConfig {
            times: samples.iter().map(|&(time, _)| time).collect(),
            violated: samples.iter().map(|&(_, flag)| flag).collect(),
        };
        config.validate().expect("valid config");
        SampledEvaluator { config }
    }

    #[test]
    fn each_sample_holds_until_the_next() {
        let sampled = evaluator(&[(at(3, 0), false), (at(4, 0), true), (at(5, 0), false)]);
        assert_eq!(sampled.flag_at(&at(3, 0)), Some(false));
        assert_eq!(sampled.flag_at(&at(3, 59)), Some(false));
        assert_eq!(sampled.flag_at(&at(4, 0)), Some(true));
        assert_eq!(sampled.flag_at(&at(4, 59)), Some(true));
        assert_eq!(sampled.flag_at(&at(5, 0)), Some(false));
    }

    #[test]
    fn times_outside_the_samples_have_no_flag() {
        let sampled = evaluator(&[(at(3, 0), true), (at(4, 0), true)]);
        assert_eq!(sampled.flag_at(&at(2, 59)), None);
        assert_eq!(sampled.flag_at(&at(4, 1)), None);
    }

    #[test]
    fn evaluating_an_uncovered_time_is_an_error() {
        let sampled = evaluator(&[(at(3, 0), false), (at(4, 0), true)]);
        assert_eq!(
            sampled.flags(&[at(3, 0), at(3, 30), at(4, 0)]),
            Ok(vec![false, false, true])
        );
        let error = sampled
            .flags(&[at(2, 0), at(3, 30), at(4, 30), at(5, 0)])
            .expect_err("three times are uncovered");
        assert!(error.contains("3 of 4 evaluated times"), "{error}");
        assert!(error.contains("first 2024-03-20T02:00:00Z"), "{error}");
        assert!(error.contains("last 2024-03-20T05:00:00Z"), "{error}");
        assert!(
            error.contains("2024-03-20T03:00:00Z to 2024-03-20T04:00:00Z"),
            "{error}"
        );
    }

    #[test]
    fn validate_rejects_bad_samples() {
        let config =
            |times: Vec<DateTime<Utc>>, violated: Vec<bool>| SampledConfig { times, violated };
        assert!(config(vec![at(3, 0)], vec![true]).validate().is_ok());
        assert!(config(vec![], vec![]).validate().is_err());
        assert!(config(vec![at(3, 0)], vec![true, false])
            .validate()
            .is_err());
        assert!(config(vec![at(3, 0), at(3, 0)], vec![true, false])
            .validate()
            .is_err());
        assert!(config(vec![at(4, 0), at(3, 0)], vec![true, false])
            .validate()
            .is_err());
    }
}
