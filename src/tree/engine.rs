// Adapted from the Rust dense-tree splitter in scikit-learn-1.9.1/sklearn/tree.
// Authors: The scikit-learn developers
// SPDX-License-Identifier: BSD-3-Clause

use ndarray::{ArrayView1, ArrayView2};

use super::TreeOptions;
use super::random_state::RandomState;

const FEATURE_THRESHOLD: f32 = 1e-7;
const LEAF: usize = usize::MAX;

pub(super) struct TrainingData {
    rows: usize,
    columns: Vec<f32>,
    labels: Vec<usize>,
    pub(super) classes: Vec<i64>,
    pub(super) features: usize,
}

impl TrainingData {
    pub(super) fn new(x: ArrayView2<'_, f32>, y: ArrayView1<'_, i64>) -> Self {
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        let labels = y
            .iter()
            .map(|label| classes.binary_search(label).unwrap())
            .collect();
        let columns = (0..x.ncols())
            .flat_map(|feature| x.column(feature).to_owned())
            .collect();
        Self {
            rows: x.nrows(),
            columns,
            labels,
            classes,
            features: x.ncols(),
        }
    }

    fn column(&self, feature: usize) -> &[f32] {
        &self.columns[feature * self.rows..][..self.rows]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Node {
    pub(super) left: usize,
    pub(super) right: usize,
    pub(super) feature: usize,
    pub(super) threshold: f64,
    pub(super) missing_left: bool,
    pub(super) impurity: f64,
    pub(super) samples: usize,
    pub(super) weight: f64,
}

impl Node {
    #[inline]
    fn child(&self, value: f32) -> usize {
        let left = if value.is_nan() {
            self.missing_left
        } else {
            f64::from(value) <= self.threshold
        };
        if left { self.left } else { self.right }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Tree {
    pub(super) nodes: Vec<Node>,
    pub(super) values: Vec<f64>,
    classes: usize,
}

impl Tree {
    pub(super) fn probabilities(&self, row: ArrayView1<'_, f32>) -> &[f64] {
        self.probabilities_from(0, |feature| row[feature])
    }

    #[inline]
    pub(super) fn probabilities_from_slice(&self, row: &[f32]) -> &[f64] {
        self.probabilities_from(0, |feature| row[feature])
    }

    #[inline]
    pub(super) fn probabilities_for_pair(&self, first: &[f32], second: &[f32]) -> (&[f64], &[f64]) {
        let (mut first_index, mut second_index) = (0, 0);
        loop {
            let first_node = &self.nodes[first_index];
            let second_node = &self.nodes[second_index];
            if first_node.left == LEAF || second_node.left == LEAF {
                break;
            }
            // Each row has an independent chain of node reads.
            first_index = first_node.child(first[first_node.feature]);
            second_index = second_node.child(second[second_node.feature]);
        }
        (
            self.probabilities_from(first_index, |feature| first[feature]),
            self.probabilities_from(second_index, |feature| second[feature]),
        )
    }

    #[inline]
    fn probabilities_from(&self, mut index: usize, value_at: impl Fn(usize) -> f32) -> &[f64] {
        loop {
            let node = &self.nodes[index];
            if node.left == LEAF {
                return &self.values[index * self.classes..][..self.classes];
            }
            index = node.child(value_at(node.feature));
        }
    }
}

struct PendingNode {
    start: usize,
    end: usize,
    depth: usize,
    parent: Option<(usize, bool)>,
    known_constants: usize,
    impurity: f64,
}

struct Split {
    feature: usize,
    position: usize,
    threshold: f64,
    left_impurity: f64,
    right_impurity: f64,
    left_weight: f64,
}

struct Splitter<'a> {
    data: &'a TrainingData,
    weights: &'a [u32],
    samples: Vec<u32>,
    features: Vec<usize>,
    constant_features: Vec<usize>,
    ordered: Vec<(f32, u32)>,
    total: Vec<f64>,
    left: Vec<f64>,
    seed: u32,
    max_features: usize,
    min_samples_leaf: usize,
}

#[inline]
fn squared_counts(counts: &[f64]) -> f64 {
    counts.iter().map(|count| count * count).sum()
}

#[inline]
fn gini(squared: f64, weight: f64) -> f64 {
    1.0 - squared / (weight * weight)
}

impl Splitter<'_> {
    fn draw_feature(&mut self, low: usize, high: usize) -> usize {
        // The splitter's xorshift starts from a separate RandomState draw.
        if self.seed == 0 {
            self.seed = 1;
        }
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        low + (self.seed & 0x7fff_ffff) as usize % (high - low)
    }

    fn best_split(&mut self, node: &PendingNode, weight: f64) -> (Option<Split>, usize) {
        let size = node.end - node.start;
        let known = node.known_constants;
        let mut constants = known;
        let mut drawn_constants = 0;
        let mut visited = 0;
        let mut remaining = self.features.len();
        let mut best = None;
        let mut best_score = f64::NEG_INFINITY;
        let total_squared = squared_counts(&self.total);
        // Below this limit, all products and sums of squared integer counts
        // are exact in f64. Larger nodes sum squares in reference class order.
        let exact_squares = weight <= 94_906_265.0;

        // Keep the permutation across nodes, including draws of known constants.
        while remaining > constants
            && (visited < self.max_features || visited <= constants - known + drawn_constants)
        {
            visited += 1;
            let discovered = constants - known;
            let mut index = self.draw_feature(drawn_constants, remaining - discovered);
            if index < known {
                self.features.swap(drawn_constants, index);
                drawn_constants += 1;
                continue;
            }
            index += discovered;
            let feature = self.features[index];
            let column = self.data.column(feature);
            let ordered = &mut self.ordered[..size];
            for (entry, &sample) in ordered.iter_mut().zip(&self.samples[node.start..node.end]) {
                *entry = (column[sample as usize], sample);
            }
            ordered.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            if ordered[size - 1].0 <= ordered[0].0 + FEATURE_THRESHOLD {
                self.features.swap(index, constants);
                constants += 1;
                continue;
            }

            remaining -= 1;
            self.features.swap(remaining, index);
            self.left.fill(0.0);
            let mut left_weight = 0.0;
            let mut left_squared = 0.0;
            let mut right_squared = total_squared;
            let last_position = size - self.min_samples_leaf;
            for (offset, pair) in ordered[..=last_position].windows(2).enumerate() {
                let (previous, sample) = pair[0];
                let position = offset + 1;
                let sample = sample as usize;
                let class = self.data.labels[sample];
                let sample_weight = f64::from(self.weights[sample]);
                let old_left = self.left[class];
                let old_right = self.total[class] - old_left;
                self.left[class] += sample_weight;
                left_weight += sample_weight;
                left_squared += sample_weight * (2.0 * old_left + sample_weight);
                right_squared -= sample_weight * (2.0 * old_right - sample_weight);

                let next = pair[1].0;
                if position < self.min_samples_leaf || next <= previous + FEATURE_THRESHOLD {
                    continue;
                }
                let right_weight = weight - left_weight;
                let (left_sum, right_sum) = if exact_squares {
                    (left_squared, right_squared)
                } else {
                    let right_sum = self
                        .total
                        .iter()
                        .zip(&self.left)
                        .map(|(total, left)| {
                            let count = total - left;
                            count * count
                        })
                        .sum();
                    (squared_counts(&self.left), right_sum)
                };
                let left_impurity = gini(left_sum, left_weight);
                let right_impurity = gini(right_sum, right_weight);
                // Preserve floating-point operation order and strict comparison for ties.
                let score = -right_weight * right_impurity - left_weight * left_impurity;
                if score > best_score {
                    best_score = score;
                    best = Some(Split {
                        feature,
                        position: node.start + position,
                        threshold: f64::from(previous) / 2.0 + f64::from(next) / 2.0,
                        left_impurity,
                        right_impurity,
                        left_weight,
                    });
                }
            }
        }

        self.features[..known].copy_from_slice(&self.constant_features[..known]);
        self.constant_features[known..constants].copy_from_slice(&self.features[known..constants]);
        (best, constants)
    }

    fn partition(&mut self, node: &PendingNode, split: &Split) {
        let column = self.data.column(split.feature);
        let (mut left, mut right) = (node.start, node.end);
        while left < right {
            if f64::from(column[self.samples[left] as usize]) <= split.threshold {
                left += 1;
            } else {
                right -= 1;
                self.samples.swap(left, right);
            }
        }
        debug_assert_eq!(left, split.position);
    }
}

pub(super) fn grow_tree(
    data: &TrainingData,
    weights: &[u32],
    options: &TreeOptions,
    max_features: usize,
    seed: u32,
) -> Tree {
    let classes = data.classes.len();
    let samples: Vec<_> = weights
        .iter()
        .enumerate()
        .filter_map(|(row, &weight)| (weight != 0).then_some(row as u32))
        .collect();
    let size = samples.len();
    let mut splitter = Splitter {
        data,
        weights,
        samples,
        features: (0..data.features).collect(),
        constant_features: vec![0; data.features],
        ordered: vec![(0.0, 0); size],
        total: vec![0.0; classes],
        left: vec![0.0; classes],
        seed: RandomState::new(seed).tree_seed(),
        max_features,
        min_samples_leaf: options.min_samples_leaf,
    };
    let mut tree = Tree {
        nodes: Vec::new(),
        values: Vec::new(),
        classes,
    };
    let mut stack = vec![PendingNode {
        start: 0,
        end: size,
        depth: 0,
        parent: None,
        known_constants: 0,
        impurity: 0.0,
    }];
    let max_depth = options.max_depth.unwrap_or(usize::MAX);
    let min_split = options
        .min_samples_split
        .max(options.min_samples_leaf.saturating_mul(2));
    let root_weight = data.rows as f64;
    while let Some(node) = stack.pop() {
        let size = node.end - node.start;
        let mut weight = 0.0;
        splitter.total.fill(0.0);
        for &sample in &splitter.samples[node.start..node.end] {
            let sample = sample as usize;
            let count = f64::from(weights[sample]);
            splitter.total[data.labels[sample]] += count;
            weight += count;
        }
        let impurity = if node.parent.is_none() {
            gini(squared_counts(&splitter.total), weight)
        } else {
            node.impurity
        };
        tree.values
            .extend(splitter.total.iter().map(|count| count / weight));
        let index = tree.nodes.len();
        tree.nodes.push(Node {
            left: LEAF,
            right: LEAF,
            feature: LEAF,
            threshold: -2.0,
            impurity,
            samples: size,
            weight,
            missing_left: false,
        });
        if let Some((parent, is_left)) = node.parent {
            let parent = &mut tree.nodes[parent];
            if is_left {
                parent.left = index;
            } else {
                parent.right = index;
            }
        }

        if node.depth >= max_depth || size < min_split || impurity <= f64::EPSILON {
            continue;
        }
        let (split, known_constants) = splitter.best_split(&node, weight);
        let Some(split) = split else { continue };
        let improvement = weight / root_weight
            * (impurity
                - (weight - split.left_weight) / weight * split.right_impurity
                - split.left_weight / weight * split.left_impurity);
        if improvement + f64::EPSILON < 0.0 {
            continue;
        }

        splitter.partition(&node, &split);
        let current = &mut tree.nodes[index];
        current.feature = split.feature;
        current.threshold = split.threshold;
        current.missing_left = split.position - node.start > node.end - split.position;
        stack.push(PendingNode {
            start: split.position,
            end: node.end,
            depth: node.depth + 1,
            parent: Some((index, false)),
            known_constants,
            impurity: split.right_impurity,
        });
        stack.push(PendingNode {
            start: node.start,
            end: split.position,
            depth: node.depth + 1,
            parent: Some((index, true)),
            known_constants,
            impurity: split.left_impurity,
        });
    }
    tree
}
