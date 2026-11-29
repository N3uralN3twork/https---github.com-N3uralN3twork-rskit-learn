use ndarray::{Array2, arr1, arr2, s};
use serde::Deserialize;

use super::*;

#[derive(Deserialize)]
struct Fixtures {
    random: Vec<RandomFixture>,
    cases: Vec<ClassifierFixture>,
}

#[derive(Deserialize)]
struct RandomFixture {
    seed: u32,
    seeds: Vec<u32>,
    counts: Vec<u32>,
}

#[derive(Deserialize)]
struct ClassifierFixture {
    name: String,
    seed: u32,
    options: FixtureOptions,
    x: Vec<Vec<f32>>,
    y: Vec<i64>,
    test: Vec<Vec<Option<f32>>>,
    classes: Vec<i64>,
    tree: TreeFixture,
    tree_labels: Vec<i64>,
    tree_proba: Vec<f64>,
    forest_seeds: Vec<u32>,
    forest_trees: Vec<TreeFixture>,
    forest_labels: Vec<i64>,
    forest_proba: Vec<f64>,
}

#[derive(Deserialize)]
struct FixtureOptions {
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    min_samples_split: usize,
    max_features: Option<FeatureFixture>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FeatureFixture {
    Name(String),
    Count(usize),
}

#[derive(Deserialize)]
struct TreeFixture {
    left: Vec<isize>,
    right: Vec<isize>,
    feature: Vec<isize>,
    threshold: Vec<f64>,
    missing_left: Vec<u8>,
    impurity: Vec<f64>,
    samples: Vec<usize>,
    weight: Vec<f64>,
    values: Vec<f64>,
}

fn fixtures() -> Fixtures {
    serde_json::from_str(include_str!("../../tests/classifier_fixtures.json")).unwrap()
}

fn close(actual: f64, expected: f64, location: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 + 1e-12 * expected.abs(),
        "{location}: got {actual}, expected {expected}"
    );
}

fn compare_values(actual: &[f64], expected: &[f64], location: &str) {
    assert_eq!(actual.len(), expected.len(), "{location}");
    for (&actual, &expected) in actual.iter().zip(expected) {
        close(actual, expected, location);
    }
}

fn compare_tree(actual: &Tree, expected: &TreeFixture, name: &str) {
    assert_eq!(
        actual.nodes.len(),
        expected.left.len(),
        "{name}: node count"
    );
    for (index, node) in actual.nodes.iter().enumerate() {
        let location = format!("{name}: node {index}");
        assert_eq!(node.left as isize, expected.left[index], "{location}: left");
        assert_eq!(
            node.right as isize, expected.right[index],
            "{location}: right"
        );
        let feature = if node.feature == usize::MAX {
            -2
        } else {
            node.feature as isize
        };
        assert_eq!(feature, expected.feature[index], "{location}: feature");
        assert_eq!(
            node.threshold, expected.threshold[index],
            "{location}: threshold"
        );
        assert_eq!(
            u8::from(node.missing_left),
            expected.missing_left[index],
            "{location}: NaN"
        );
        assert_eq!(node.samples, expected.samples[index], "{location}: samples");
        close(node.weight, expected.weight[index], &location);
        close(node.impurity, expected.impurity[index], &location);
    }
    compare_values(&actual.values, &expected.values, name);
}

#[test]
fn random_state_matches_pinned_seed_sequences_and_bootstrap_counts() {
    for fixture in fixtures().random {
        let mut random = RandomState::new(fixture.seed);
        let seeds: Vec<_> = (0..fixture.seeds.len())
            .map(|_| random.tree_seed())
            .collect();
        assert_eq!(seeds, fixture.seeds);
        assert_eq!(
            bootstrap_counts(fixture.seed, fixture.counts.len()),
            fixture.counts
        );
    }
}

#[test]
fn trees_and_forests_match_pinned_topology_and_predictions() {
    for case in fixtures().cases {
        let max_features = match case.options.max_features {
            None => MaxFeatures::All,
            Some(FeatureFixture::Count(count)) => MaxFeatures::Count(count),
            Some(FeatureFixture::Name(name)) if name == "sqrt" => MaxFeatures::Sqrt,
            _ => panic!("unknown feature option"),
        };
        let tree_options = TreeOptions {
            seed: case.seed,
            max_depth: case.options.max_depth,
            min_samples_leaf: case.options.min_samples_leaf,
            min_samples_split: case.options.min_samples_split,
            max_features,
        };
        let features = case.x[0].len();
        let x = Array2::from_shape_vec(
            (case.x.len(), features),
            case.x.into_iter().flatten().collect(),
        )
        .unwrap();
        let y = Array1::from_vec(case.y);
        let test = Array2::from_shape_vec(
            (case.test.len(), features),
            case.test
                .into_iter()
                .flatten()
                .map(|value| value.unwrap_or(f32::NAN))
                .collect(),
        )
        .unwrap();
        let mut tree = DecisionTreeClassifier::new().with_options(tree_options);
        tree.fit(x.view(), y.view()).unwrap();
        assert_eq!(tree.classes().unwrap(), case.classes);
        compare_tree(&tree.fitted.as_ref().unwrap().trees, &case.tree, &case.name);
        assert_eq!(
            tree.predict(test.view()).unwrap().to_vec(),
            case.tree_labels
        );
        compare_values(
            tree.predict_proba(test.view()).unwrap().as_slice().unwrap(),
            &case.tree_proba,
            &case.name,
        );

        let mut random = RandomState::new(case.seed);
        let n_estimators = case.forest_trees.len();
        let seeds: Vec<_> = (0..n_estimators).map(|_| random.tree_seed()).collect();
        assert_eq!(seeds, case.forest_seeds);
        let options = RandomForestOptions {
            tree: tree_options,
            n_estimators,
            workers: 1,
        };
        let mut forest = RandomForestClassifier::new().with_options(options);
        forest.fit(x.view(), y.view()).unwrap();
        assert_eq!(forest.classes().unwrap(), case.classes);
        for (index, (actual, expected)) in forest
            .fitted
            .as_ref()
            .unwrap()
            .trees
            .iter()
            .zip(&case.forest_trees)
            .enumerate()
        {
            compare_tree(
                actual,
                expected,
                &format!("{} forest tree {index}", case.name),
            );
        }
        let probabilities = forest.predict_proba(test.view()).unwrap();
        let labels = forest.predict(test.view()).unwrap();
        compare_values(
            probabilities.as_slice().unwrap(),
            &case.forest_proba,
            &case.name,
        );
        assert_eq!(labels.to_vec(), case.forest_labels, "{}", case.name);
        let mut parallel = RandomForestClassifier::new().with_options(RandomForestOptions {
            workers: 4,
            ..options
        });
        parallel.fit(x.view(), y.view()).unwrap();
        assert_eq!(parallel.fitted, forest.fitted);
        assert_eq!(parallel.predict_proba(test.view()).unwrap(), probabilities);
        assert_eq!(parallel.predict(test.view()).unwrap(), labels);
    }
}

#[test]
fn validation_and_failed_refit_preserve_the_fitted_model() {
    let x = arr2(&[[0., 20.], [0., 21.], [1., 19.], [1., 18.]]);
    let y = arr1(&[7, 7, -4, -4]);
    let reversed = x.slice(s![..;-1, ..;-1]);
    let reversed_labels = y.slice(s![..;-1]);
    let mut tree = DecisionTreeClassifier::new();
    assert!(matches!(
        tree.predict(x.view()),
        Err(ClassifierError::NotFitted)
    ));
    tree.fit(reversed, reversed_labels).unwrap();
    let predictions = tree.predict(reversed).unwrap();
    assert_eq!(predictions, reversed_labels);
    assert!(matches!(
        tree.fit(arr2(&[[f32::NAN], [0.], [0.], [1.]]).view(), y.view()),
        Err(ClassifierError::NonFiniteTrainingFeature)
    ));
    assert!(matches!(
        tree.fit(Array2::zeros((0, 2)).view(), y.view()),
        Err(ClassifierError::EmptyInput)
    ));
    assert!(matches!(
        tree.predict(arr2(&[[0.]]).view()),
        Err(ClassifierError::FeatureCountMismatch { .. })
    ));
    assert_eq!(tree.predict(reversed).unwrap(), predictions);

    let mut forest = RandomForestClassifier::new();
    forest.fit(x.view(), y.view()).unwrap();
    let predictions = forest.predict(x.view()).unwrap();
    assert!(matches!(
        forest.fit(x.view(), y.slice(s![..2])),
        Err(ClassifierError::SampleCountMismatch { .. })
    ));
    assert!(matches!(
        forest.predict_proba(arr2(&[[f32::INFINITY, 0.]]).view()),
        Err(ClassifierError::InfinitePredictionFeature)
    ));
    assert_eq!(forest.predict(x.view()).unwrap(), predictions);
}

#[test]
fn forest_batches_match_single_rows_across_strides_and_block_boundaries() {
    let training = Array2::from_shape_fn((24, 3), |(row, col)| ((row + col * 3) % 7) as f32);
    let labels = Array1::from_shape_fn(24, |row| [-7, 2, 9][row % 3]);
    let mut forest = RandomForestClassifier::new().with_options(RandomForestOptions {
        n_estimators: 13,
        ..RandomForestOptions::default()
    });
    forest.fit(training.view(), labels.view()).unwrap();
    let inputs = Array2::from_shape_fn((1025, 3), |(row, col)| {
        if (row + col) % 7 == 0 {
            f32::NAN
        } else {
            training[[row % training.nrows(), col]]
        }
    });
    let padded = Array2::from_shape_fn((inputs.nrows(), 6), |(row, col)| inputs[[row, col / 2]]);
    for input in [inputs.view(), padded.slice(s![..;-1, ..;2])] {
        let batch_labels = forest.predict(input).unwrap();
        let batch_probabilities = forest.predict_proba(input).unwrap();
        for (index, row) in input.rows().into_iter().enumerate() {
            let single = row.insert_axis(Axis(0));
            assert_eq!(batch_labels[index], forest.predict(single).unwrap()[0]);
            let probabilities = forest.predict_proba(single).unwrap();
            for (class, actual) in batch_probabilities.row(index).iter().enumerate() {
                assert_eq!(actual.to_bits(), probabilities[[0, class]].to_bits());
            }
        }
    }
}
