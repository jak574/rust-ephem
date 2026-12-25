//! Evaluation-local geometry for coordinated roll sweeps. Cell indices always
//! refer to the original target/time grid, even as resolved cells are removed.
use super::core::{ConstraintEvaluator, EvaluationRoll};
use crate::ephemeris::ephemeris_common::EphemerisBase;
use ndarray::Array2;
use pyo3::PyResult;
use std::ops::{Index, IndexMut};

/// Uniform rolls cover the whole grid. Solar candidates pair each unresolved
/// cell with its own roll, in the same order for every child of the tree.
#[derive(Clone, Copy)]
pub enum Trial<'a> {
    Uniform(f64),
    Paired(&'a [RollCell], &'a [f64]),
}

type AttributedRollEvaluation<'a> =
    dyn Fn(Trial<'_>) -> PyResult<super::core::BatchWithCauses> + 'a;

pub struct PreparedAttributedRollEvaluator<'a>(Box<AttributedRollEvaluation<'a>>);

impl<'a> PreparedAttributedRollEvaluator<'a> {
    pub fn new(f: impl Fn(Trial<'_>) -> PyResult<super::core::BatchWithCauses> + 'a) -> Self {
        Self(Box::new(f))
    }

    pub fn trial(&self, trial: Trial<'_>) -> PyResult<super::core::BatchWithCauses> {
        (self.0)(trial)
    }

    pub fn evaluate(&self, roll: f64) -> PyResult<super::core::BatchWithCauses> {
        self.trial(Trial::Uniform(roll))
    }

    #[cfg(test)]
    pub fn evaluate_cell(
        &self,
        cell: RollCell,
        roll: f64,
    ) -> PyResult<super::core::BatchWithCauses> {
        self.trial(Trial::Paired(&[cell], &[roll]))
    }
}

/// Gather the directions and ephemeris rows of one bounded block.
fn gather(
    ras: &[f64],
    decs: &[f64],
    indices: Option<&[usize]>,
    cells: &[RollCell],
) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    let cell_ras = cells.iter().map(|&(i, _)| ras[i]).collect();
    let cell_decs = cells.iter().map(|&(i, _)| decs[i]).collect();
    let rows = cells
        .iter()
        .map(|&(_, j)| indices.map_or(j, |idx| idx[j]))
        .collect();
    (cell_ras, cell_decs, rows)
}

/// Use one paired call per solar limit instead of rebuilding a full set
/// of body states per cell. No continuous values are needed for a witness.
fn paired_leaf_mask<T: ConstraintEvaluator + ?Sized>(
    evaluator: &T,
    ephemeris: &dyn EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    indices: Option<&[usize]>,
    cells: &[RollCell],
    angles: &[f64],
) -> PyResult<Option<Vec<bool>>> {
    if !evaluator.paired_sweep_leaf() {
        return Ok(None);
    }
    let (ra, dec, rows) = gather(ras, decs, indices, cells);
    let fixed: Vec<_> = angles.iter().copied().map(Some).collect();
    evaluator.mask_diagonal(ephemeris, &ra, &dec, Some(&rows), Some(&fixed))
}

fn column(values: Vec<bool>) -> Array2<bool> {
    ndarray::Array1::from(values).insert_axis(ndarray::Axis(1))
}

pub fn prepare_with_causes<'a, T: ConstraintEvaluator + ?Sized>(
    evaluator: &'a T,
    ephemeris: &'a dyn EphemerisBase,
    ras: &'a [f64],
    decs: &'a [f64],
    indices: Option<&'a [usize]>,
) -> PyResult<PreparedAttributedRollEvaluator<'a>> {
    if !evaluator.follows_sweep_roll() {
        // Sweep candidates preserve configured fixed rolls, so these masks and
        // their cause tags are identical for every candidate angle.
        let result = evaluator.in_constraint_batch_with_causes(
            ephemeris,
            ras,
            decs,
            indices,
            Some(EvaluationRoll::Sweep(0.0)),
        )?;
        return Ok(PreparedAttributedRollEvaluator::new(move |trial| {
            let Trial::Paired(cells, _) = trial else {
                return Ok(result.clone());
            };
            let one = |mask: &Array2<bool>| column(cells.iter().map(|&cell| mask[cell]).collect());
            Ok(super::core::BatchWithCauses {
                violated: one(&result.violated),
                named: (result.named.iter())
                    .map(|(key, mask)| (key.clone(), one(mask)))
                    .collect(),
            })
        }));
    }
    if let Some(prepared) =
        evaluator.prepare_attributed_roll_sweep(ephemeris, ras, decs, indices)?
    {
        return Ok(prepared);
    }
    Ok(PreparedAttributedRollEvaluator::new(move |trial| {
        let (cells, rolls) = match trial {
            Trial::Uniform(roll) => {
                return evaluator.in_constraint_batch_with_causes(
                    ephemeris,
                    ras,
                    decs,
                    indices,
                    Some(EvaluationRoll::Sweep(roll)),
                )
            }
            Trial::Paired(cells, rolls) => (cells, rolls),
        };
        if let Some(mask) =
            paired_leaf_mask(evaluator, ephemeris, ras, decs, indices, cells, rolls)?
        {
            let violated = column(mask);
            // Boresight wrappers pass through the leaf's cause tag.
            let mut tags = evaluator.cause_tags();
            debug_assert_eq!(tags.len(), 1);
            let tag = tags.pop().expect("a paired sweep leaf has one cause");
            return Ok(super::core::BatchWithCauses {
                named: std::collections::HashMap::from([(tag, violated.clone())]),
                violated,
            });
        }
        // Preserve sweep semantics for wrappers containing pinned leaves.
        let mut violated = Array2::from_elem((cells.len(), 1), false);
        let mut named = std::collections::HashMap::new();
        for (k, (&(i, j), &roll)) in cells.iter().zip(rolls).enumerate() {
            let time = indices.map_or(j, |idx| idx[j]);
            let result = evaluator.in_constraint_batch_with_causes(
                ephemeris,
                &ras[i..=i],
                &decs[i..=i],
                Some(&[time]),
                Some(EvaluationRoll::Sweep(roll)),
            )?;
            violated[[k, 0]] = result.violated[[0, 0]];
            for (key, mask) in result.named {
                named
                    .entry(key)
                    .or_insert_with(|| Array2::from_elem((cells.len(), 1), false))[[k, 0]] =
                    mask[[0, 0]];
            }
        }
        Ok(super::core::BatchWithCauses { violated, named })
    }))
}

/// Adapt an existing prepared boolean kernel for a leaf's attributed sweep.
/// Geometry is retained per chunk; cell coordinates are regenerated in bounded
/// scratch space rather than stored for the entire target/time grid. Only leaves
/// use this adapter because their cause mask equals their combined mask.
pub fn prepare_attributed_leaf<'a, T: ConstraintEvaluator + ?Sized>(
    evaluator: &'a T,
    ephemeris: &'a dyn EphemerisBase,
    ras: &'a [f64],
    decs: &'a [f64],
    indices: Option<&'a [usize]>,
    time_invariant: bool,
) -> PyResult<Option<PreparedAttributedRollEvaluator<'a>>> {
    if ras.len() != decs.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target_ras and target_decs must have the same length",
        ));
    }
    let n_times = indices.map_or_else(
        || ephemeris.get_times().map(|times| times.len()),
        |idx| Ok(idx.len()),
    )?;
    let n_targets = ras.len();
    // Catalog-star projections are time-invariant: retain one cell per target
    // and broadcast the resulting row states only after evaluating a roll.
    let n_columns = if time_invariant { 1 } else { n_times };
    let len = n_targets * n_columns;
    if n_times == 0 || len == 0 || !evaluator.is_roll_dependent() {
        return Ok(None);
    }
    let mut chunks = Vec::new();
    for start in (0..len).step_by(MAX_PREPARED_CELLS) {
        let end = (start + MAX_PREPARED_CELLS).min(len);
        let cells: Vec<_> = (start..end)
            .map(|index| (index / n_columns, index % n_columns))
            .collect();
        let Some(prepared) = evaluator.prepare_roll_sweep(ephemeris, ras, decs, indices, &cells)?
        else {
            return Ok(None);
        };
        chunks.push((start, end, prepared));
    }
    let tag = super::core::value_key_prefix(&evaluator.name());
    Ok(Some(PreparedAttributedRollEvaluator::new(move |trial| {
        let roll = match trial {
            Trial::Uniform(roll) => roll,
            Trial::Paired(cells, rolls) => {
                // One call per contiguous run in the same prepared chunk.
                // Keeping input order also handles sparse and repeated cells.
                let chunk = |&(i, j): &RollCell| {
                    (i * n_columns + if time_invariant { 0 } else { j }) / MAX_PREPARED_CELLS
                };
                let mut values = Vec::with_capacity(cells.len());
                for group in cells.chunk_by(|a, b| chunk(a) == chunk(b)) {
                    let prepared = &chunks[chunk(&group[0])].2;
                    let angles = &rolls[values.len()..values.len() + group.len()];
                    values.extend(prepared.trial(group, Rolls::Paired(angles))?);
                }
                let violated = column(values);
                return Ok(super::core::BatchWithCauses {
                    named: std::collections::HashMap::from([(tag.clone(), violated.clone())]),
                    violated,
                });
            }
        };
        let mut values = vec![false; len];
        for (start, end, prepared) in &chunks {
            let cells: Vec<_> = (*start..*end)
                .map(|index| (index / n_columns, index % n_columns))
                .collect();
            let chunk = prepared.evaluate(&cells, roll)?;
            values[*start..*end].copy_from_slice(&chunk);
        }
        let violated = if time_invariant {
            Array2::from_shape_fn((n_targets, n_times), |(i, _)| values[i])
        } else {
            Array2::from_shape_vec((n_targets, n_times), values).unwrap()
        };
        Ok(super::core::BatchWithCauses {
            named: std::collections::HashMap::from([(tag.clone(), violated.clone())]),
            violated,
        })
    })))
}

pub type RollCell = (usize, usize);

/// Evaluate a time-invariant leaf once per active target at this roll. The
/// cache spans only this chunk's rows and is rebuilt at each candidate roll.
pub fn evaluate_per_target(
    cells: &[RollCell],
    first_row: usize,
    n_rows: usize,
    mut evaluate: impl FnMut(usize) -> bool,
) -> Vec<bool> {
    let mut answers = vec![None; n_rows];
    cells
        .iter()
        .map(|&(i, _)| *answers[i - first_row].get_or_insert_with(|| evaluate(i)))
        .collect()
}
// Bound temporary geometry independently of the size of the output matrix.
pub(super) const MAX_PREPARED_CELLS: usize = 65_536;
#[derive(Clone, Copy)]
pub enum Rolls<'a> {
    Uniform(f64),
    Paired(&'a [f64]),
}
type RollEvaluation<'a> = dyn Fn(&[RollCell], Rolls<'_>) -> PyResult<Vec<bool>> + 'a;

pub struct PreparedRollEvaluator<'a>(Box<RollEvaluation<'a>>);

impl<'a> PreparedRollEvaluator<'a> {
    #[cfg(test)]
    pub fn new(f: impl Fn(&[RollCell], f64) -> PyResult<Vec<bool>> + 'a) -> Self {
        Self::batched(move |cells, rolls| match rolls {
            Rolls::Uniform(roll) => f(cells, roll),
            Rolls::Paired(angles) => cells
                .iter()
                .zip(angles)
                .map(|(&cell, &roll)| Ok(f(&[cell], roll)?[0]))
                .collect(),
        })
    }

    pub fn batched(f: impl Fn(&[RollCell], Rolls<'_>) -> PyResult<Vec<bool>> + 'a) -> Self {
        Self(Box::new(f))
    }

    pub fn trial(&self, cells: &[RollCell], rolls: Rolls<'_>) -> PyResult<Vec<bool>> {
        (self.0)(cells, rolls)
    }

    pub fn evaluate(&self, cells: &[RollCell], roll_deg: f64) -> PyResult<Vec<bool>> {
        self.trial(cells, Rolls::Uniform(roll_deg))
    }
}

pub fn prepare<'a, T: ConstraintEvaluator + ?Sized>(
    evaluator: &'a T,
    ephemeris: &'a dyn EphemerisBase,
    ras: &'a [f64],
    decs: &'a [f64],
    time_indices: Option<&'a [usize]>,
    cells: &[RollCell],
) -> PyResult<PreparedRollEvaluator<'a>> {
    let independent = !evaluator.follows_sweep_roll();
    if !independent {
        if let Some(prepared) =
            evaluator.prepare_roll_sweep(ephemeris, ras, decs, time_indices, cells)?
        {
            return Ok(prepared);
        }
    }
    // Other evaluators, including boresight transforms, keep their existing
    // fixed-roll implementation. Limit its grid to rows/columns used by this
    // chunk rather than evaluating the entire original grid for every chunk.
    let mut rows: Vec<_> = cells.iter().map(|&(i, _)| i).collect();
    rows.sort_unstable();
    rows.dedup();
    let mut columns: Vec<_> = cells.iter().map(|&(_, j)| j).collect();
    columns.sort_unstable();
    columns.dedup();
    let n_times = time_indices.map_or_else(
        || {
            ephemeris
                .data()
                .times
                .as_ref()
                .map(Vec::len)
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available"))
        },
        |indices| Ok(indices.len()),
    )?;
    // Index only the original chunk span. Resolve local coordinates once, then
    // use direct array access as cells are pruned across candidate rolls.
    let mut local_cells = PreparedGrid::new(n_times, cells, (0, 0));
    for &(i, j) in cells {
        local_cells[(i, j)] = (
            rows.binary_search(&i).unwrap(),
            columns.binary_search(&j).unwrap(),
        );
    }
    let subset_ras: Vec<_> = rows.iter().map(|&i| ras[i]).collect();
    let subset_decs: Vec<_> = rows.iter().map(|&i| decs[i]).collect();
    let indices: Vec<_> = columns
        .iter()
        .map(|&j| time_indices.map_or(j, |idx| idx[j]))
        .collect();
    // Independent children need one compact mask per chunk, never a full
    // original-grid mask per nested child and chunk.
    let independent_mask = if independent {
        Some(evaluator.in_constraint_batch(ephemeris, &subset_ras, &subset_decs, Some(&indices))?)
    } else {
        None
    };
    let evaluate_one = move |(i, j): RollCell, roll| {
        let time = time_indices.map_or(j, |idx| idx[j]);
        let mask = evaluator.in_constraint_batch_at_roll(
            ephemeris,
            &ras[i..=i],
            &decs[i..=i],
            Some(&[time]),
            EvaluationRoll::Sweep(roll),
        )?;
        Ok::<_, pyo3::PyErr>(mask[[0, 0]])
    };
    Ok(PreparedRollEvaluator::batched(move |cells, rolls| {
        if let Some(mask) = &independent_mask {
            return Ok(cells.iter().map(|&cell| mask[local_cells[cell]]).collect());
        }
        let roll = match rolls {
            Rolls::Uniform(roll) if cells.len() == 1 => {
                return Ok(vec![evaluate_one(cells[0], roll)?])
            }
            Rolls::Uniform(roll) => roll,
            Rolls::Paired(angles) => {
                if let Some(mask) =
                    paired_leaf_mask(evaluator, ephemeris, ras, decs, time_indices, cells, angles)?
                {
                    return Ok(mask);
                }
                return cells
                    .iter()
                    .zip(angles)
                    .map(|(&cell, &roll)| evaluate_one(cell, roll))
                    .collect();
            }
        };
        let mask = evaluator.in_constraint_batch_at_roll(
            ephemeris,
            &subset_ras,
            &subset_decs,
            Some(&indices),
            EvaluationRoll::Sweep(roll),
        )?;
        Ok(cells.iter().map(|&cell| mask[local_cells[cell]]).collect())
    }))
}

/// A contiguous span of the original grid, storing only this chunk's geometry.
pub struct PreparedGrid<T> {
    values: Vec<T>,
    start: usize,
    n_times: usize,
}

impl<T: Clone> PreparedGrid<T> {
    pub fn new(n_times: usize, cells: &[RollCell], value: T) -> Self {
        let first = cells
            .iter()
            .map(|&(i, j)| i * n_times + j)
            .min()
            .unwrap_or(0);
        let end = cells
            .iter()
            .map(|&(i, j)| i * n_times + j + 1)
            .max()
            .unwrap_or(first);
        Self {
            values: vec![value; end - first],
            start: first,
            n_times,
        }
    }
}

impl<T> Index<RollCell> for PreparedGrid<T> {
    type Output = T;
    fn index(&self, (i, j): RollCell) -> &T {
        &self.values[i * self.n_times + j - self.start]
    }
}

impl<T> IndexMut<RollCell> for PreparedGrid<T> {
    fn index_mut(&mut self, (i, j): RollCell) -> &mut T {
        &mut self.values[i * self.n_times + j - self.start]
    }
}

/// Whether a sweep of `evaluator` tests any roll besides its uniform
/// candidates: whether the tree holds a free solar roll limit.
pub fn has_optimum_rolls<T: ConstraintEvaluator + ?Sized>(
    evaluator: &T,
    ephemeris: &dyn EphemerisBase,
) -> PyResult<bool> {
    // One list per limit, even for no elements.
    let limits = evaluator.solar_optimal_sweep_rolls(ephemeris, &[], &[], &[])?;
    Ok(!limits.is_empty())
}

/// The spacecraft rolls a sweep of `evaluator` tests at `cells` of the grid
/// besides its uniform candidates: one list per free solar roll limit of the
/// tree, in cell order (`ConstraintEvaluator::solar_optimal_sweep_rolls`).
pub fn optimum_rolls<T: ConstraintEvaluator + ?Sized>(
    evaluator: &T,
    ephemeris: &dyn EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    time_indices: Option<&[usize]>,
    cells: &[RollCell],
) -> PyResult<Vec<Vec<f64>>> {
    if !has_optimum_rolls(evaluator, ephemeris)? {
        return Ok(Vec::new());
    }
    let (cell_ras, cell_decs, rows) = gather(ras, decs, time_indices, cells);
    evaluator.solar_optimal_sweep_rolls(ephemeris, &cell_ras, &cell_decs, &rows)
}

/// Try both uniform and solar-optimal rolls on active cells. Boolean masks
/// need only one clear attitude. With fast paired kernels, trying the solar
/// optima first can clear a whole block before the uniform sweep begins.
/// The separate attributed sweep keeps the uniform witness order.
pub fn sweep_chunks<'a>(
    result: &mut Array2<bool>,
    active_value: bool,
    n_roll_samples: usize,
    optima_first: bool,
    mut prepare: impl FnMut(&[RollCell]) -> PyResult<PreparedRollEvaluator<'a>>,
    optimum_rolls: impl Fn(&[RollCell]) -> PyResult<Vec<Vec<f64>>>,
) -> PyResult<()> {
    let n_times = result.ncols();
    for start in (0..result.len()).step_by(MAX_PREPARED_CELLS) {
        let end = (start + MAX_PREPARED_CELLS).min(result.len());
        let mut cells: Vec<_> = (start..end)
            .filter_map(|index| {
                let cell = (index / n_times, index % n_times);
                (result[cell] == active_value).then_some(cell)
            })
            .collect();
        if cells.is_empty() {
            continue;
        }
        let prepared = prepare(&cells)?;
        for &cell in &cells {
            result[cell] = true;
        }
        if !optima_first {
            cells = sweep(&prepared, cells, result, n_roll_samples)?;
        }
        if cells.is_empty() {
            continue;
        }
        for rolls in optimum_rolls(&cells)? {
            let (active, angles): (Vec<_>, Vec<_>) = cells
                .iter()
                .copied()
                .zip(rolls)
                .filter(|&(cell, _)| result[cell])
                .unzip();
            if active.is_empty() {
                break;
            }
            let mask = prepared.trial(&active, Rolls::Paired(&angles))?;
            for (cell, violated) in active.into_iter().zip(mask) {
                result[cell] = violated;
            }
        }
        if optima_first {
            cells.retain(|&cell| result[cell]);
            sweep(&prepared, cells, result, n_roll_samples)?;
        }
    }
    Ok(())
}

/// Keep only cells still violated after each candidate roll, and return them.
/// Cleared cells never need another geometry calculation, but all children
/// share each candidate roll.
pub fn sweep(
    prepared: &PreparedRollEvaluator<'_>,
    mut cells: Vec<RollCell>,
    result: &mut Array2<bool>,
    n_roll_samples: usize,
) -> PyResult<Vec<RollCell>> {
    for step in 0..n_roll_samples {
        if cells.is_empty() {
            break;
        }
        let values = prepared.evaluate(&cells, step as f64 * (360.0 / n_roll_samples as f64))?;
        let mut index = 0;
        cells.retain(|&(i, j)| {
            let violated = values[index];
            index += 1;
            if !violated {
                result[[i, j]] = false;
            }
            violated
        });
    }
    Ok(cells)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::core::ConstraintResult;
    use crate::constraints::test_support::TestEphemeris;
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RecordingLeaf {
        cells: AtomicUsize,
        dependent: bool,
    }

    impl ConstraintEvaluator for RecordingLeaf {
        fn evaluate(
            &self,
            _: &dyn EphemerisBase,
            _: f64,
            _: f64,
            _: Option<&[usize]>,
        ) -> PyResult<ConstraintResult> {
            unreachable!()
        }
        fn in_constraint_batch(
            &self,
            eph: &dyn EphemerisBase,
            ras: &[f64],
            _: &[f64],
            indices: Option<&[usize]>,
        ) -> PyResult<Array2<bool>> {
            let indices = indices.map_or_else(
                || (0..eph.data().times.as_ref().unwrap().len()).collect(),
                <[usize]>::to_vec,
            );
            let count = ras.len() * indices.len();
            assert!(count <= 2 * MAX_PREPARED_CELLS);
            self.cells.fetch_add(count, Ordering::Relaxed);
            Ok(Array2::from_shape_fn(
                (ras.len(), indices.len()),
                |(i, j)| ras[i] >= indices[j] as f64,
            ))
        }
        fn is_roll_dependent(&self) -> bool {
            self.dependent
        }
        fn name(&self) -> String {
            "RecordingLeaf".to_owned()
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn attributed_leaf_kernels_match_ordinary_masks_and_causes() {
        use crate::constraints::core::ConstraintConfig;
        use crate::constraints::{
            body_proximity::BodyProximityConfig, bright_star::BrightStarConfig,
            solar_roll::SolarRollConfig,
        };
        let eph = TestEphemeris::new(5);
        let polygon = vec![[-10.0, -5.0], [10.0, -5.0], [10.0, 5.0], [-10.0, 5.0]];
        let mut leaves = vec![
            (
                BodyProximityConfig {
                    body: "sun".into(),
                    min_angle: None,
                    max_angle: None,
                    fov_polygon: Some(polygon.clone()),
                    roll_deg: None,
                }
                .to_evaluator(),
                false,
            ),
            (
                BrightStarConfig {
                    stars: vec![[0.0, 0.0], [90.0, 80.0], [359.0, -2.0]],
                    fov_radius: None,
                    fov_polygon: Some(polygon),
                    roll_deg: None,
                    min_stars: 1,
                }
                .to_evaluator(),
                true,
            ),
        ];
        for panel in [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.5]] {
            leaves.push((
                SolarRollConfig {
                    tolerance_deg: 20.0,
                    roll_deg: None,
                    panel_normal: panel,
                }
                .to_evaluator(),
                false,
            ));
        }
        let ras = [0.0, 5.0, 90.0, 180.0, 359.0];
        let decs = [0.0, 2.0, 89.999, -89.999, -3.0];
        for (leaf, time_invariant) in leaves {
            for indices in [None, Some(vec![4, 1, 1, 0])] {
                let prepared = prepare_attributed_leaf(
                    &*leaf,
                    &eph,
                    &ras,
                    &decs,
                    indices.as_deref(),
                    time_invariant,
                )
                .unwrap()
                .unwrap();
                for roll in [0.0, 15.0, 90.0, 180.0, 345.0] {
                    let expected = leaf
                        .in_constraint_batch_with_causes(
                            &eph,
                            &ras,
                            &decs,
                            indices.as_deref(),
                            Some(EvaluationRoll::Sweep(roll)),
                        )
                        .unwrap();
                    let actual = prepared.evaluate(roll).unwrap();
                    assert_eq!(
                        actual.violated,
                        expected.violated,
                        "{} at {roll}",
                        leaf.name()
                    );
                    assert_eq!(actual.named, expected.named, "{} at {roll}", leaf.name());
                    // Each cell evaluated alone is its cell of the grid.
                    for (cell, &violated) in expected.violated.indexed_iter() {
                        let one = prepared.evaluate_cell(cell, roll).unwrap();
                        assert_eq!(one.violated[[0, 0]], violated);
                        assert_eq!(one.named.len(), expected.named.len());
                        for (key, mask) in &expected.named {
                            assert_eq!(one.named[key][[0, 0]], mask[cell], "{key}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn attributed_leaf_adapter_handles_multiple_chunks_and_empty_grids() {
        use crate::constraints::{core::ConstraintConfig, solar_roll::SolarRollConfig};
        let eph = TestEphemeris::new(13);
        let ras = vec![90.0; 5042];
        let decs = vec![30.0; ras.len()];
        let leaf = SolarRollConfig {
            tolerance_deg: 20.0,
            roll_deg: None,
            panel_normal: [0.0, 1.0, 0.0],
        }
        .to_evaluator();
        let prepared = prepare_attributed_leaf(&*leaf, &eph, &ras, &decs, None, false)
            .unwrap()
            .unwrap();
        for roll in [0.0, 90.0] {
            let expected = leaf
                .in_constraint_batch_with_causes(
                    &eph,
                    &ras,
                    &decs,
                    None,
                    Some(EvaluationRoll::Sweep(roll)),
                )
                .unwrap();
            let actual = prepared.evaluate(roll).unwrap();
            assert_eq!(actual.violated, expected.violated);
            assert_eq!(actual.named, expected.named);
        }
        // Cross the preparation boundary in both directions and revisit a
        // cell at a different angle. Its own roll must travel with it.
        let cells = [(0, 0), (5041, 3), (5041, 5), (5041, 12), (0, 0)];
        let rolls = [0.0, 180.0, 15.0, 180.0, 180.0];
        let paired = prepared.trial(Trial::Paired(&cells, &rolls)).unwrap();
        for (k, (&cell, &roll)) in cells.iter().zip(&rolls).enumerate() {
            let one = prepared.evaluate_cell(cell, roll).unwrap();
            assert_eq!(paired.violated[[k, 0]], one.violated[[0, 0]]);
        }
        assert!(prepare_attributed_leaf(&*leaf, &eph, &[], &[], None, false)
            .unwrap()
            .is_none());
        assert!(
            prepare_attributed_leaf(&*leaf, &eph, &ras, &decs, Some(&[]), false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn attributed_body_and_time_invariant_leaves_cross_chunk_boundaries() {
        use crate::constraints::{
            body_proximity::BodyProximityConfig, bright_star::BrightStarConfig,
            core::ConstraintConfig,
        };
        let eph = TestEphemeris::new(13);
        let polygon = vec![[-10.0, -5.0], [10.0, -5.0], [10.0, 5.0], [-10.0, 5.0]];
        for (leaf, n_targets) in [
            (
                BrightStarConfig {
                    stars: vec![[90.0, 30.0], [91.0, 31.0]],
                    fov_radius: None,
                    fov_polygon: Some(polygon.clone()),
                    roll_deg: None,
                    min_stars: 1,
                }
                .to_evaluator(),
                // Time-invariant preparation chunks targets, rather than cells.
                MAX_PREPARED_CELLS + 1,
            ),
            (
                BodyProximityConfig {
                    body: "sun".into(),
                    min_angle: None,
                    max_angle: None,
                    fov_polygon: Some(polygon),
                    roll_deg: None,
                }
                .to_evaluator(),
                MAX_PREPARED_CELLS / 13 + 1,
            ),
        ] {
            let ras: Vec<_> = (0..n_targets).map(|i| (i % 360) as f64).collect();
            let decs = vec![30.0; n_targets];
            let prepared = prepare_with_causes(&*leaf, &eph, &ras, &decs, None).unwrap();
            for roll in [0.0, 90.0] {
                let actual = prepared.evaluate(roll).unwrap();
                let expected = leaf
                    .in_constraint_batch_with_causes(
                        &eph,
                        &ras,
                        &decs,
                        None,
                        Some(EvaluationRoll::Sweep(roll)),
                    )
                    .unwrap();
                assert_eq!(actual.violated, expected.violated, "{}", leaf.name());
                assert_eq!(actual.named, expected.named, "{}", leaf.name());
            }
        }
    }

    #[test]
    fn nested_independent_children_prepare_only_the_chunk_grid() {
        let eph = TestEphemeris::new(13);
        let ras = vec![20.0; 10_084];
        let decs = vec![0.0; ras.len()];
        let leaf = RecordingLeaf {
            cells: AtomicUsize::new(0),
            dependent: false,
        };
        let mut result = Array2::from_elem((ras.len(), 13), true);
        sweep_chunks(
            &mut result,
            true,
            12,
            false,
            |cells| prepare(&leaf, &eph, &ras, &decs, None, cells),
            |_| Ok(Vec::new()),
        )
        .unwrap();
        let work = leaf.cells.load(Ordering::Relaxed);
        assert!(work >= result.len());
        assert!(
            work <= result.len() + 4 * 13,
            "independent work repeated across chunks: {work}"
        );
        assert!(result.iter().all(|&v| v));
    }

    #[test]
    fn compact_cell_mapping_survives_reordering_and_pruning() {
        let eph = TestEphemeris::new(5);
        let ras = [0.0, 1.0, 2.0, 3.0];
        let decs = [0.0; 4];
        let indices = [4, 1, 4];
        let cells = [(1, 0), (1, 2), (2, 1)];
        for dependent in [false, true] {
            let leaf = RecordingLeaf {
                cells: AtomicUsize::new(0),
                dependent,
            };
            let prepared = prepare(&leaf, &eph, &ras, &decs, Some(&indices), &cells).unwrap();
            assert_eq!(
                prepared.evaluate(&cells, 0.0).unwrap(),
                [false, false, true]
            );
            assert_eq!(
                prepared.evaluate(&[(2, 1), (1, 0)], 45.0).unwrap(),
                [true, false]
            );
        }
    }

    #[test]
    fn time_invariant_leaf_runs_once_per_target_per_roll() {
        let cells = [(2, 0), (2, 1), (3, 4), (2, 5), (3, 6)];
        let mut calls = Vec::new();
        let result = evaluate_per_target(&cells, 2, 2, |i| {
            calls.push(i);
            i == 2
        });
        assert_eq!(calls, [2, 3]);
        assert_eq!(result, [true, true, false, true, false]);
        calls.clear();
        let next = evaluate_per_target(&[(3, 4), (3, 6)], 2, 2, |i| {
            calls.push(i);
            true
        });
        assert_eq!(calls, [3]);
        assert_eq!(next, [true, true]);
    }

    #[test]
    fn resolved_cells_are_removed_before_the_next_roll() {
        let calls = RefCell::new(Vec::new());
        let evaluator = PreparedRollEvaluator::new(|cells, roll| {
            calls.borrow_mut().push(cells.to_vec());
            Ok(cells.iter().map(|&(i, _)| roll < i as f64 * 90.0).collect())
        });
        let mut result = Array2::from_elem((4, 2), true);
        // (3, 0) was independently blocked; it must never enter the sweep.
        sweep(&evaluator, vec![(0, 1), (1, 0), (2, 1)], &mut result, 4).unwrap();
        assert_eq!(
            *calls.borrow(),
            vec![
                vec![(0, 1), (1, 0), (2, 1)],
                vec![(1, 0), (2, 1)],
                vec![(2, 1)]
            ]
        );
        assert!(!result[[0, 1]] && !result[[1, 0]] && !result[[2, 1]]);
        assert!(result[[3, 0]]);
    }

    #[test]
    fn paired_trials_prune_only_the_cells_they_clear() {
        // Two solar candidates clear the first two columns. The third
        // needs a uniform roll and the fourth is independently blocked.
        let mut result = Array2::from_elem((1, 4), false);
        result[[0, 3]] = true;
        let trials = RefCell::new(Vec::new());
        let check = |cells: &[RollCell], rolls: Rolls<'_>| {
            trials.borrow_mut().push(cells.to_vec());
            Ok(match rolls {
                Rolls::Paired(angles) => cells
                    .iter()
                    .zip(angles)
                    .map(|(&(_, j), &angle)| angle != j as f64 + 0.5)
                    .collect(),
                Rolls::Uniform(angle) => vec![angle != 90.0; cells.len()],
            })
        };
        sweep_chunks(
            &mut result,
            false,
            4,
            true,
            |_| Ok(PreparedRollEvaluator::batched(check)),
            |_| Ok(vec![vec![0.5, 0.5, 0.5], vec![1.5, 1.5, 1.5]]),
        )
        .unwrap();
        assert_eq!(result.row(0).to_vec(), [false, false, false, true]);
        assert_eq!(
            *trials.borrow(),
            vec![
                vec![(0, 0), (0, 1), (0, 2)],
                vec![(0, 1), (0, 2)],
                vec![(0, 2)],
                vec![(0, 2)],
            ]
        );
    }

    #[test]
    fn cells_no_uniform_roll_clears_are_tried_at_their_own_rolls() {
        // Row i is clear only within 0.1 degrees of roll i + 0.5.
        let band = |cells: &[RollCell], roll: f64| {
            Ok(cells
                .iter()
                .map(|&(i, _)| (roll - (i as f64 + 0.5)).abs() > 0.1)
                .collect())
        };
        let own_rolls = |cells: &[RollCell]| -> Vec<f64> {
            cells.iter().map(|&(i, _)| i as f64 + 0.5).collect()
        };
        let tried = RefCell::new(Vec::new());
        let mut result = Array2::from_elem((3, 2), true);
        result[[1, 1]] = false;
        sweep_chunks(
            &mut result,
            true,
            360,
            false,
            |_| Ok(PreparedRollEvaluator::new(band)),
            |cells| {
                tried.borrow_mut().push(cells.to_vec());
                // The first list misses every band; the second is each cell's own.
                Ok(vec![vec![200.0; cells.len()], own_rolls(cells)])
            },
        )
        .unwrap();
        assert_eq!(
            *tried.borrow(),
            vec![vec![(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]]
        );
        assert!(result.iter().all(|&v| !v));

        let mut result = Array2::from_elem((3, 2), true);
        sweep_chunks(
            &mut result,
            true,
            360,
            false,
            |_| Ok(PreparedRollEvaluator::new(band)),
            |_| Ok(Vec::new()),
        )
        .unwrap();
        assert!(result.iter().all(|&v| v));
    }

    #[test]
    fn geometry_is_prepared_in_bounded_chunks() {
        let sizes = RefCell::new(Vec::new());
        let mut result = Array2::from_elem((5042, 13), false);
        sweep_chunks(
            &mut result,
            false,
            12,
            false,
            |cells| {
                sizes.borrow_mut().push(cells.len());
                Ok(PreparedRollEvaluator::new(|cells, _| {
                    Ok(vec![false; cells.len()])
                }))
            },
            |_| Ok(Vec::new()),
        )
        .unwrap();
        assert_eq!(*sizes.borrow(), vec![MAX_PREPARED_CELLS, 10]);
        assert!(result.iter().all(|&v| !v));
    }
}
