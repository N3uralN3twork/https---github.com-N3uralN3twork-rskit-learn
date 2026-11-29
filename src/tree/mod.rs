//! Dense decision trees and bootstrapped random forests for classification.

mod engine;
mod random_state;
#[cfg(test)]
mod tests;

use std::error::Error;
use std::fmt;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use engine::{TrainingData, Tree, grow_tree};
use random_state::{RandomState, bootstrap_counts};

/// Number of candidate features sampled at each split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxFeatures {
    All,
    Sqrt,
    Count(usize),
}

/// Options for growing a dense Gini classification tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeOptions {
    pub seed: u32,
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub max_features: MaxFeatures,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
        }
    }
}

impl TreeOptions {
    fn validate(self, features: usize) -> Result<usize, ClassifierError> {
        if self.max_depth == Some(0) {
            return Err(ClassifierError::InvalidOption("max_depth must be positive"));
        }
        if self.min_samples_split < 2 {
            return Err(ClassifierError::InvalidOption(
                "min_samples_split must be at least 2",
            ));
        }
        if self.min_samples_leaf == 0 {
            return Err(ClassifierError::InvalidOption(
                "min_samples_leaf must be positive",
            ));
        }
        match self.max_features {
            MaxFeatures::All => Ok(features),
            MaxFeatures::Sqrt => Ok(features.isqrt()),
            MaxFeatures::Count(0) => Err(ClassifierError::InvalidOption(
                "max_features must be positive",
            )),
            MaxFeatures::Count(count) => Ok(count.min(features)),
        }
    }
}

/// Forest parameters. Every tree draws a full-size bootstrap sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomForestOptions {
    /// Controls both the forest seed and the tree growth options.
    pub tree: TreeOptions,
    pub n_estimators: usize,
    pub workers: usize,
}

impl Default for RandomForestOptions {
    fn default() -> Self {
        Self {
            tree: TreeOptions {
                max_features: MaxFeatures::Sqrt,
                ..TreeOptions::default()
            },
            n_estimators: 100,
            workers: 1,
        }
    }
}

/// An invalid input, option, or unavailable fitted classifier.
#[derive(Debug)]
pub enum ClassifierError {
    EmptyInput,
    SampleCountMismatch { features: usize, labels: usize },
    FeatureCountMismatch { expected: usize, actual: usize },
    TooManyRows,
    NonFiniteTrainingFeature,
    InfinitePredictionFeature,
    InvalidOption(&'static str),
    NotFitted,
    WorkerPool(rayon::ThreadPoolBuildError),
}

impl fmt::Display for ClassifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("expected at least one row and one feature"),
            Self::SampleCountMismatch { features, labels } => {
                write!(f, "expected {features} labels, found {labels}")
            }
            Self::FeatureCountMismatch { expected, actual } => {
                write!(f, "expected {expected} features, found {actual}")
            }
            Self::TooManyRows => f.write_str("expected at most i32::MAX training rows"),
            Self::NonFiniteTrainingFeature => f.write_str("training features must be finite"),
            Self::InfinitePredictionFeature => {
                f.write_str("prediction features cannot be infinite")
            }
            Self::InvalidOption(message) => f.write_str(message),
            Self::NotFitted => f.write_str("classifier has not been fitted"),
            Self::WorkerPool(error) => write!(f, "could not create forest worker pool: {error}"),
        }
    }
}

impl Error for ClassifierError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::WorkerPool(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct FittedModel<T> {
    trees: T,
    classes: Vec<i64>,
    features: usize,
}

fn prepare_fit(
    options: TreeOptions,
    x: ArrayView2<'_, f32>,
    y: ArrayView1<'_, i64>,
) -> Result<(TrainingData, usize), ClassifierError> {
    if x.is_empty() {
        return Err(ClassifierError::EmptyInput);
    }
    if x.nrows() != y.len() {
        return Err(ClassifierError::SampleCountMismatch {
            features: x.nrows(),
            labels: y.len(),
        });
    }
    if x.nrows() > i32::MAX as usize {
        return Err(ClassifierError::TooManyRows);
    }
    let max_features = options.validate(x.ncols())?;
    if x.iter().any(|value| !value.is_finite()) {
        return Err(ClassifierError::NonFiniteTrainingFeature);
    }
    Ok((TrainingData::new(x, y), max_features))
}

impl<T> FittedModel<T> {
    fn validate_prediction(&self, x: ArrayView2<'_, f32>) -> Result<(), ClassifierError> {
        if x.ncols() != self.features {
            return Err(ClassifierError::FeatureCountMismatch {
                expected: self.features,
                actual: x.ncols(),
            });
        }
        if x.is_empty() {
            return Err(ClassifierError::EmptyInput);
        }
        if x.iter().any(|value| value.is_infinite()) {
            return Err(ClassifierError::InfinitePredictionFeature);
        }
        Ok(())
    }

    fn class_label(&self, probabilities: &[f64]) -> i64 {
        let mut best = 0;
        for class in 1..probabilities.len() {
            if probabilities[class] > probabilities[best] {
                best = class;
            }
        }
        self.classes[best]
    }
}

/// A standalone decision tree for dense, single-output classification.
#[derive(Clone, Debug, Default)]
pub struct DecisionTreeClassifier {
    options: TreeOptions,
    fitted: Option<FittedModel<Tree>>,
}

impl DecisionTreeClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_options(mut self, options: TreeOptions) -> Self {
        self.options = options;
        self
    }

    pub fn fit(
        &mut self,
        x: ArrayView2<'_, f32>,
        y: ArrayView1<'_, i64>,
    ) -> Result<&mut Self, ClassifierError> {
        let (data, max_features) = prepare_fit(self.options, x, y)?;
        let tree = grow_tree(
            &data,
            &vec![1; y.len()],
            &self.options,
            max_features,
            self.options.seed,
        );
        self.fitted = Some(FittedModel {
            trees: tree,
            classes: data.classes,
            features: data.features,
        });
        Ok(self)
    }

    /// Sorted class labels, available after fitting.
    pub fn classes(&self) -> Option<&[i64]> {
        self.fitted.as_ref().map(|model| model.classes.as_slice())
    }

    pub fn predict(&self, x: ArrayView2<'_, f32>) -> Result<Array1<i64>, ClassifierError> {
        let model = self.fitted.as_ref().ok_or(ClassifierError::NotFitted)?;
        model.validate_prediction(x)?;
        Ok(Array1::from_iter(x.rows().into_iter().map(|row| {
            model.class_label(model.trees.probabilities(row))
        })))
    }

    /// One probability column per label returned by [Self::classes].
    pub fn predict_proba(&self, x: ArrayView2<'_, f32>) -> Result<Array2<f64>, ClassifierError> {
        let model = self.fitted.as_ref().ok_or(ClassifierError::NotFitted)?;
        model.validate_prediction(x)?;
        let mut output = Array2::zeros((x.nrows(), model.classes.len()));
        for (row, mut dest) in x.rows().into_iter().zip(output.rows_mut()) {
            dest.as_slice_mut()
                .unwrap()
                .copy_from_slice(model.trees.probabilities(row));
        }
        Ok(output)
    }
}

/// An ensemble of dense Gini trees trained on independent bootstrap samples.
#[derive(Clone, Debug, Default)]
pub struct RandomForestClassifier {
    options: RandomForestOptions,
    fitted: Option<FittedModel<Vec<Tree>>>,
}

impl RandomForestClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_options(mut self, options: RandomForestOptions) -> Self {
        self.options = options;
        self
    }

    pub fn fit(
        &mut self,
        x: ArrayView2<'_, f32>,
        y: ArrayView1<'_, i64>,
    ) -> Result<&mut Self, ClassifierError> {
        let options = self.options;
        if options.n_estimators == 0 {
            return Err(ClassifierError::InvalidOption(
                "n_estimators must be positive",
            ));
        }
        if options.workers == 0 {
            return Err(ClassifierError::InvalidOption("workers must be positive"));
        }
        let (data, max_features) = prepare_fit(options.tree, x, y)?;
        let mut rng = RandomState::new(options.tree.seed);
        let seeds: Vec<_> = (0..options.n_estimators).map(|_| rng.tree_seed()).collect();
        let train = |seed| {
            let weights = bootstrap_counts(seed, y.len());
            grow_tree(&data, &weights, &options.tree, max_features, seed)
        };
        let workers = options.workers.min(options.n_estimators);
        let trees = if workers == 1 {
            seeds.into_iter().map(train).collect()
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .map_err(ClassifierError::WorkerPool)?;
            pool.install(|| seeds.into_par_iter().map(train).collect())
        };
        self.fitted = Some(FittedModel {
            trees,
            classes: data.classes,
            features: data.features,
        });
        Ok(self)
    }

    /// Sorted class labels, available after fitting.
    pub fn classes(&self) -> Option<&[i64]> {
        self.fitted.as_ref().map(|model| model.classes.as_slice())
    }

    pub fn predict(&self, x: ArrayView2<'_, f32>) -> Result<Array1<i64>, ClassifierError> {
        let model = self.fitted.as_ref().ok_or(ClassifierError::NotFitted)?;
        model.validate_prediction(x)?;
        let classes = model.classes.len();
        if x.nrows() == 1 {
            let mut probabilities = vec![0.0; classes];
            model.average_into(x.row(0), &mut probabilities);
            return Ok(Array1::from_vec(vec![model.class_label(&probabilities)]));
        }
        let block_rows = model.prediction_block_rows().min(x.nrows());
        let mut probabilities = vec![0.0; block_rows * classes];
        let mut labels = Vec::with_capacity(x.nrows());
        for block in x.axis_chunks_iter(Axis(0), block_rows) {
            let totals = &mut probabilities[..block.nrows() * classes];
            model.average_block(block, totals);
            labels.extend(
                totals
                    .chunks_exact(classes)
                    .map(|row| model.class_label(row)),
            );
        }
        Ok(Array1::from_vec(labels))
    }

    /// Average tree probabilities in seed order, serially.
    pub fn predict_proba(&self, x: ArrayView2<'_, f32>) -> Result<Array2<f64>, ClassifierError> {
        let model = self.fitted.as_ref().ok_or(ClassifierError::NotFitted)?;
        model.validate_prediction(x)?;
        let classes = model.classes.len();
        let mut output = Array2::zeros((x.nrows(), classes));
        let probabilities = output.as_slice_mut().unwrap();
        if x.nrows() == 1 {
            model.average_into(x.row(0), probabilities);
        } else {
            let block_rows = model.prediction_block_rows().min(x.nrows());
            for (block, totals) in x
                .axis_chunks_iter(Axis(0), block_rows)
                .zip(probabilities.chunks_mut(block_rows * classes))
            {
                model.average_block(block, totals);
            }
        }
        Ok(output)
    }
}

impl FittedModel<Vec<Tree>> {
    fn prediction_block_rows(&self) -> usize {
        // Bound the scratch space in predict even when there are many classes.
        (16_384 / self.classes.len()).clamp(1, 512)
    }

    fn average_block(&self, x: ArrayView2<'_, f32>, totals: &mut [f64]) {
        totals.fill(0.0);
        // Both layouts add each tree's contribution in seed order.
        if let Some(values) = x.as_slice() {
            self.accumulate_contiguous_rows(values, totals);
        } else {
            let classes = self.classes.len();
            for tree in &self.trees {
                for (row, dest) in x.rows().into_iter().zip(totals.chunks_exact_mut(classes)) {
                    add_probabilities(dest, tree.probabilities(row));
                }
            }
        }
        let count = self.trees.len() as f64;
        for total in totals {
            *total /= count;
        }
    }

    fn accumulate_contiguous_rows(&self, values: &[f32], totals: &mut [f64]) {
        let classes = self.classes.len();
        let features = self.features;
        for tree in &self.trees {
            let mut rows = values.chunks_exact(2 * features);
            let mut sums = totals.chunks_exact_mut(2 * classes);
            for (row_pair, sum_pair) in rows.by_ref().zip(sums.by_ref()) {
                let (first, second) = row_pair.split_at(features);
                let (first_values, second_values) = tree.probabilities_for_pair(first, second);
                let (first_sum, second_sum) = sum_pair.split_at_mut(classes);
                add_probabilities(first_sum, first_values);
                add_probabilities(second_sum, second_values);
            }
            if !rows.remainder().is_empty() {
                add_probabilities(
                    sums.into_remainder(),
                    tree.probabilities_from_slice(rows.remainder()),
                );
            }
        }
    }

    fn average_into(&self, row: ArrayView1<'_, f32>, dest: &mut [f64]) {
        dest.fill(0.0);
        for tree in &self.trees {
            add_probabilities(dest, tree.probabilities(row));
        }
        let count = self.trees.len() as f64;
        for total in dest {
            *total /= count;
        }
    }
}

#[inline]
fn add_probabilities(totals: &mut [f64], probabilities: &[f64]) {
    for (total, &probability) in totals.iter_mut().zip(probabilities) {
        *total += probability;
    }
}
