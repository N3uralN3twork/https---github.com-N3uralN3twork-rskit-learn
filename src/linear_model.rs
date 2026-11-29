use std::error::Error;
use std::fmt;

use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Dense ordinary least-squares regression.
///
/// This intentionally mirrors the small core of
/// `sklearn.linear_model.LinearRegression`: validate dense `f64` arrays, solve
/// least squares, store coefficients/intercepts, and predict with
/// `X @ coef.T + intercept`.
#[derive(Debug, Clone)]
pub struct LinearRegression {
    fit_intercept: bool,
    coef: Option<Array2<f64>>,
    intercept: Option<Array1<f64>>,
    n_features_in: Option<usize>,
    rank: Option<usize>,
    singular_values: Option<Array1<f64>>,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearRegression {
    /// Create a linear regression estimator with `fit_intercept = true`.
    pub fn new() -> Self {
        Self {
            fit_intercept: true,
            coef: None,
            intercept: None,
            n_features_in: None,
            rank: None,
            singular_values: None,
        }
    }

    /// Set whether the estimator should learn an intercept.
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Fit a single-target dense linear regression model.
    pub fn fit(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
    ) -> Result<&mut Self, LinearRegressionError> {
        let y_2d = y.insert_axis(Axis(1));
        self.fit_multi(x, y_2d, None)
    }

    /// Fit a single-target dense linear regression model with sample weights.
    pub fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        sample_weight: ArrayView1<'_, f64>,
    ) -> Result<&mut Self, LinearRegressionError> {
        let y_2d = y.insert_axis(Axis(1));
        self.fit_multi(x, y_2d, Some(sample_weight))
    }

    /// Fit a dense linear regression model with one or more target columns.
    pub fn fit_multi(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        sample_weight: Option<ArrayView1<'_, f64>>,
    ) -> Result<&mut Self, LinearRegressionError> {
        validate_fit_inputs(x, y, sample_weight)?;

        let n_features = x.ncols();
        let n_targets = y.ncols();
        let x_offset = if self.fit_intercept {
            column_mean(x, sample_weight)
        } else {
            Ok(Array1::zeros(n_features))
        }?;
        let y_offset = if self.fit_intercept {
            column_mean(y, sample_weight)
        } else {
            Ok(Array1::zeros(n_targets))
        }?;

        let mut x_work = x.to_owned();
        let mut y_work = y.to_owned();
        if self.fit_intercept {
            center_columns(&mut x_work, &x_offset);
            center_columns(&mut y_work, &y_offset);
        }
        if let Some(weights) = sample_weight {
            rescale_rows(&mut x_work, weights);
            rescale_rows(&mut y_work, weights);
        }

        let least_squares = least_squares_svd(&x_work, &y_work)?;
        let coef = least_squares.solution.t().to_owned();
        let intercept = compute_intercept(&coef, &x_offset, &y_offset, self.fit_intercept);

        self.coef = Some(coef);
        self.intercept = Some(intercept);
        self.n_features_in = Some(n_features);
        self.rank = Some(least_squares.rank);
        self.singular_values = Some(least_squares.singular_values);
        Ok(self)
    }

    /// Predict target values for dense input data.
    ///
    /// Returns an `(n_samples, n_targets)` array. Use [`predict_single`] for a
    /// one-dimensional result from a single-target model.
    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>, LinearRegressionError> {
        let coef = self.coef.as_ref().ok_or(LinearRegressionError::NotFitted)?;
        let intercept = self
            .intercept
            .as_ref()
            .ok_or(LinearRegressionError::NotFitted)?;
        let n_features_in = self.n_features_in.ok_or(LinearRegressionError::NotFitted)?;

        validate_predict_inputs(x, n_features_in)?;
        let mut prediction = x.dot(&coef.t());
        for mut row in prediction.rows_mut() {
            row += intercept;
        }
        Ok(prediction)
    }

    /// Predict target values for a single-target fitted model.
    pub fn predict_single(
        &self,
        x: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>, LinearRegressionError> {
        let prediction = self.predict(x)?;
        if prediction.ncols() != 1 {
            return Err(LinearRegressionError::ExpectedSingleTarget {
                n_targets: prediction.ncols(),
            });
        }
        Ok(prediction.column(0).to_owned())
    }

    /// Learned coefficients with shape `(n_targets, n_features)`.
    pub fn coef(&self) -> Option<ArrayView2<'_, f64>> {
        self.coef.as_ref().map(Array2::view)
    }

    /// Learned intercepts with shape `(n_targets,)`.
    pub fn intercept(&self) -> Option<ArrayView1<'_, f64>> {
        self.intercept.as_ref().map(Array1::view)
    }

    /// Number of input features observed during fitting.
    pub fn n_features_in(&self) -> Option<usize> {
        self.n_features_in
    }

    /// Rank of the centered design matrix reported by the least-squares solver.
    pub fn rank(&self) -> Option<usize> {
        self.rank
    }

    /// Singular values reported by the least-squares solver.
    pub fn singular_values(&self) -> Option<ArrayView1<'_, f64>> {
        self.singular_values.as_ref().map(Array1::view)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LinearRegressionError {
    EmptyInput {
        axis: &'static str,
    },
    ShapeMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    FeatureMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidSampleWeight {
        reason: &'static str,
    },
    NonFiniteValue {
        input: &'static str,
    },
    NotFitted,
    ExpectedSingleTarget {
        n_targets: usize,
    },
    Linalg(String),
}

impl fmt::Display for LinearRegressionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { axis } => write!(formatter, "input has no {axis}"),
            Self::ShapeMismatch {
                expected,
                actual,
                context,
            } => write!(
                formatter,
                "{context} shape mismatch: expected {expected}, got {actual}"
            ),
            Self::FeatureMismatch { expected, actual } => write!(
                formatter,
                "feature mismatch: model was fit with {expected} features, got {actual}"
            ),
            Self::InvalidSampleWeight { reason } => {
                write!(formatter, "invalid sample_weight: {reason}")
            }
            Self::NonFiniteValue { input } => {
                write!(formatter, "{input} contains non-finite values")
            }
            Self::NotFitted => write!(formatter, "LinearRegression is not fitted"),
            Self::ExpectedSingleTarget { n_targets } => write!(
                formatter,
                "expected a single-target model, but model has {n_targets} targets"
            ),
            Self::Linalg(message) => write!(formatter, "linear algebra error: {message}"),
        }
    }
}

impl Error for LinearRegressionError {}

struct LeastSquares {
    solution: Array2<f64>,
    rank: usize,
    singular_values: Array1<f64>,
}

fn least_squares_svd(
    x: &Array2<f64>,
    y: &Array2<f64>,
) -> Result<LeastSquares, LinearRegressionError> {
    let a = DMatrix::from_row_slice(x.nrows(), x.ncols(), &array2_to_row_major_vec(x));
    let b = DMatrix::from_row_slice(y.nrows(), y.ncols(), &array2_to_row_major_vec(y));
    let svd = a.svd(true, true);
    let tolerance = svd_tolerance(x.nrows(), x.ncols(), svd.singular_values.as_slice());
    let rank = svd.rank(tolerance);
    let singular_values = Array1::from_vec(svd.singular_values.as_slice().to_vec());
    let solution = svd
        .solve(&b, tolerance)
        .map_err(|message| LinearRegressionError::Linalg(message.into()))?;

    Ok(LeastSquares {
        solution: dmatrix_to_array2(&solution),
        rank,
        singular_values,
    })
}

fn svd_tolerance(n_rows: usize, n_cols: usize, singular_values: &[f64]) -> f64 {
    let largest = singular_values.first().copied().unwrap_or(0.0).abs();
    f64::EPSILON * (n_rows.max(n_cols) as f64) * largest
}

fn array2_to_row_major_vec(matrix: &Array2<f64>) -> Vec<f64> {
    matrix.iter().copied().collect()
}

fn dmatrix_to_array2(matrix: &DMatrix<f64>) -> Array2<f64> {
    let values = (0..matrix.nrows())
        .flat_map(|row| (0..matrix.ncols()).map(move |column| matrix[(row, column)]))
        .collect();
    Array2::from_shape_vec((matrix.nrows(), matrix.ncols()), values)
        .expect("DMatrix row-major conversion creates the expected number of values")
}

fn validate_fit_inputs(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    sample_weight: Option<ArrayView1<'_, f64>>,
) -> Result<(), LinearRegressionError> {
    if x.nrows() == 0 {
        return Err(LinearRegressionError::EmptyInput { axis: "samples" });
    }
    if x.ncols() == 0 {
        return Err(LinearRegressionError::EmptyInput { axis: "features" });
    }
    if y.ncols() == 0 {
        return Err(LinearRegressionError::EmptyInput { axis: "targets" });
    }
    if x.nrows() != y.nrows() {
        return Err(LinearRegressionError::ShapeMismatch {
            expected: x.nrows(),
            actual: y.nrows(),
            context: "target row count",
        });
    }
    if !x.iter().all(|value| value.is_finite()) {
        return Err(LinearRegressionError::NonFiniteValue { input: "X" });
    }
    if !y.iter().all(|value| value.is_finite()) {
        return Err(LinearRegressionError::NonFiniteValue { input: "y" });
    }
    if let Some(weights) = sample_weight {
        validate_sample_weight(weights, x.nrows())?;
    }
    Ok(())
}

fn validate_predict_inputs(
    x: ArrayView2<'_, f64>,
    n_features_in: usize,
) -> Result<(), LinearRegressionError> {
    if x.nrows() == 0 {
        return Err(LinearRegressionError::EmptyInput { axis: "samples" });
    }
    if x.ncols() != n_features_in {
        return Err(LinearRegressionError::FeatureMismatch {
            expected: n_features_in,
            actual: x.ncols(),
        });
    }
    if !x.iter().all(|value| value.is_finite()) {
        return Err(LinearRegressionError::NonFiniteValue { input: "X" });
    }
    Ok(())
}

fn validate_sample_weight(
    sample_weight: ArrayView1<'_, f64>,
    n_samples: usize,
) -> Result<(), LinearRegressionError> {
    if sample_weight.len() != n_samples {
        return Err(LinearRegressionError::ShapeMismatch {
            expected: n_samples,
            actual: sample_weight.len(),
            context: "sample_weight length",
        });
    }
    if !sample_weight.iter().all(|value| value.is_finite()) {
        return Err(LinearRegressionError::NonFiniteValue {
            input: "sample_weight",
        });
    }
    if sample_weight.iter().any(|value| *value < 0.0) {
        return Err(LinearRegressionError::InvalidSampleWeight {
            reason: "weights must be non-negative",
        });
    }
    if sample_weight.sum() <= 0.0 {
        return Err(LinearRegressionError::InvalidSampleWeight {
            reason: "at least one weight must be positive",
        });
    }
    Ok(())
}

fn column_mean(
    matrix: ArrayView2<'_, f64>,
    sample_weight: Option<ArrayView1<'_, f64>>,
) -> Result<Array1<f64>, LinearRegressionError> {
    if let Some(weights) = sample_weight {
        let weight_sum = weights.sum();
        if weight_sum <= 0.0 {
            return Err(LinearRegressionError::InvalidSampleWeight {
                reason: "at least one weight must be positive",
            });
        }
        let mut mean = Array1::zeros(matrix.ncols());
        for (row, weight) in matrix.rows().into_iter().zip(weights.iter()) {
            mean += &(row.to_owned() * *weight);
        }
        mean /= weight_sum;
        Ok(mean)
    } else {
        Ok(matrix
            .mean_axis(Axis(0))
            .expect("non-empty input was validated before computing column means"))
    }
}

fn center_columns(matrix: &mut Array2<f64>, offset: &Array1<f64>) {
    for mut row in matrix.rows_mut() {
        row -= offset;
    }
}

fn rescale_rows(matrix: &mut Array2<f64>, sample_weight: ArrayView1<'_, f64>) {
    for (mut row, weight) in matrix.rows_mut().into_iter().zip(sample_weight.iter()) {
        row *= weight.sqrt();
    }
}

fn compute_intercept(
    coef: &Array2<f64>,
    x_offset: &Array1<f64>,
    y_offset: &Array1<f64>,
    fit_intercept: bool,
) -> Array1<f64> {
    if !fit_intercept {
        return Array1::zeros(y_offset.len());
    }

    let mut intercept = y_offset.clone();
    for (target_index, coef_row) in coef.rows().into_iter().enumerate() {
        intercept[target_index] -= coef_row.dot(x_offset);
    }
    intercept
}
