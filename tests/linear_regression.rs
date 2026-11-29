use ndarray::{Axis, arr1, arr2};
use rskit_learn::{LinearRegression, LinearRegressionError};

const TOLERANCE: f64 = 1e-9;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOLERANCE,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn fit_recovers_single_target_coefficients_and_intercept() {
    let x = arr2(&[[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 3.0]]);
    let y = arr1(&[6.0, 8.0, 9.0, 11.0]);
    let mut regression = LinearRegression::new();

    regression.fit(x.view(), y.view()).unwrap();

    let coef = regression.coef().unwrap();
    let intercept = regression.intercept().unwrap();
    assert_eq!(coef.shape(), &[1, 2]);
    assert_close(coef[[0, 0]], 1.0);
    assert_close(coef[[0, 1]], 2.0);
    assert_close(intercept[0], 3.0);
    assert_eq!(regression.n_features_in(), Some(2));
    assert!(regression.rank().is_some());
    assert!(regression.singular_values().is_some());

    let prediction = regression
        .predict_single(arr2(&[[3.0, 5.0], [4.0, 7.0]]).view())
        .unwrap();
    assert_close(prediction[0], 16.0);
    assert_close(prediction[1], 21.0);
}

#[test]
fn fit_without_intercept_keeps_zero_intercept() {
    let x = arr2(&[[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0]]);
    let y = arr1(&[2.0, -1.0, 3.0, 0.0]);
    let mut regression = LinearRegression::new().with_fit_intercept(false);

    regression.fit(x.view(), y.view()).unwrap();

    let coef = regression.coef().unwrap();
    assert_close(coef[[0, 0]], 2.0);
    assert_close(coef[[0, 1]], -1.0);
    assert_close(regression.intercept().unwrap()[0], 0.0);
}

#[test]
fn fit_multi_supports_multiple_targets() {
    let x = arr2(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0]]);
    let first = x.column(0).mapv(|value| 2.0 * value) + 1.0;
    let second = x.column(1).mapv(|value| -3.0 * value) + 4.0;
    let y = ndarray::stack(Axis(1), &[first.view(), second.view()]).unwrap();
    let mut regression = LinearRegression::new();

    regression.fit_multi(x.view(), y.view(), None).unwrap();

    let coef = regression.coef().unwrap();
    let intercept = regression.intercept().unwrap();
    assert_eq!(coef.shape(), &[2, 2]);
    assert_close(coef[[0, 0]], 2.0);
    assert_close(coef[[0, 1]], 0.0);
    assert_close(coef[[1, 0]], 0.0);
    assert_close(coef[[1, 1]], -3.0);
    assert_close(intercept[0], 1.0);
    assert_close(intercept[1], 4.0);

    let prediction = regression.predict(arr2(&[[3.0, 2.0]]).view()).unwrap();
    assert_close(prediction[[0, 0]], 7.0);
    assert_close(prediction[[0, 1]], -2.0);
}

#[test]
fn sample_weights_match_repeated_samples() {
    let x = arr2(&[[0.0], [1.0], [2.0], [10.0]]);
    let y = arr1(&[1.0, 3.0, 5.0, 100.0]);
    let weights = arr1(&[1.0, 1.0, 1.0, 0.0]);
    let mut weighted = LinearRegression::new();
    let mut unweighted = LinearRegression::new();

    weighted
        .fit_weighted(x.view(), y.view(), weights.view())
        .unwrap();
    unweighted
        .fit(x.slice(ndarray::s![0..3, ..]), y.slice(ndarray::s![0..3]))
        .unwrap();

    assert_close(
        weighted.coef().unwrap()[[0, 0]],
        unweighted.coef().unwrap()[[0, 0]],
    );
    assert_close(
        weighted.intercept().unwrap()[0],
        unweighted.intercept().unwrap()[0],
    );
}

#[test]
fn predict_before_fit_returns_error() {
    let regression = LinearRegression::new();
    let error = regression
        .predict(arr2(&[[1.0, 2.0]]).view())
        .expect_err("unfitted model should fail");

    assert_eq!(error, LinearRegressionError::NotFitted);
}

#[test]
fn predict_rejects_wrong_feature_count() {
    let x = arr2(&[[1.0, 1.0], [1.0, 2.0], [2.0, 2.0]]);
    let y = arr1(&[3.0, 5.0, 6.0]);
    let mut regression = LinearRegression::new();
    regression.fit(x.view(), y.view()).unwrap();

    let error = regression
        .predict(arr2(&[[1.0, 2.0, 3.0]]).view())
        .expect_err("wrong feature count should fail");

    assert_eq!(
        error,
        LinearRegressionError::FeatureMismatch {
            expected: 2,
            actual: 3
        }
    );
}

#[test]
fn fit_rejects_mismatched_target_rows() {
    let x = arr2(&[[1.0, 2.0], [3.0, 4.0]]);
    let y = arr1(&[1.0]);
    let mut regression = LinearRegression::new();

    let error = regression
        .fit(x.view(), y.view())
        .expect_err("mismatched row count should fail");

    assert_eq!(
        error,
        LinearRegressionError::ShapeMismatch {
            expected: 2,
            actual: 1,
            context: "target row count"
        }
    );
}
