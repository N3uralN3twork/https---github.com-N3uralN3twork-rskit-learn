//! Small, scikit-learn-inspired estimators.

pub mod linear_model;
pub mod tree;

pub use linear_model::{LinearRegression, LinearRegressionError};
pub use tree::{
    ClassifierError, DecisionTreeClassifier, MaxFeatures, RandomForestClassifier,
    RandomForestOptions, TreeOptions,
};
