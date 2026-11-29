"""Regenerate the native classifier fixtures with the pinned PyPI wheels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.tree import DecisionTreeClassifier, _tree

SEED_LIMIT = np.iinfo(np.int32).max


def tree_record(model: DecisionTreeClassifier) -> dict[str, Any]:
    tree = model.tree_
    return {
        "left": tree.children_left.tolist(),
        "right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "missing_left": tree.missing_go_to_left.tolist(),
        "impurity": tree.impurity.tolist(),
        "samples": tree.n_node_samples.tolist(),
        "weight": tree.weighted_n_node_samples.tolist(),
        "values": tree.value[:, 0, :].ravel().tolist(),
    }


def fixture(
    name: str,
    x: NDArray[np.float32],
    y: NDArray[np.int64],
    test: NDArray[np.float32],
    seed: int,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: str | int | None = None,
) -> dict[str, Any]:
    options = {
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
    }
    tree = DecisionTreeClassifier(random_state=seed, **options).fit(x, y)
    forest = RandomForestClassifier(
        n_estimators=9, random_state=seed, n_jobs=1, **options
    )
    forest.fit(x, y)
    forest4 = RandomForestClassifier(
        n_estimators=9, random_state=seed, n_jobs=4, **options
    )
    forest4.fit(x, y)
    assert [tree_record(tree) for tree in forest.estimators_] == [
        tree_record(tree) for tree in forest4.estimators_
    ]
    if name == "rare-class":
        assert any(
            estimator.tree_.value[0, 0, -1] == 0 for estimator in forest.estimators_
        )
    return {
        "name": name,
        "seed": seed,
        "options": options,
        "x": x.tolist(),
        "y": y.tolist(),
        "test": [
            [None if np.isnan(value) else float(value) for value in row] for row in test
        ],
        "classes": tree.classes_.tolist(),
        "tree": tree_record(tree),
        "tree_labels": tree.predict(test).tolist(),
        "tree_proba": tree.predict_proba(test).ravel().tolist(),
        "forest_seeds": [estimator.random_state for estimator in forest.estimators_],
        "forest_trees": [tree_record(estimator) for estimator in forest.estimators_],
        "forest_labels": forest.predict(test).tolist(),
        "forest_proba": forest.predict_proba(test).ravel().tolist(),
    }


def main() -> None:
    assert sklearn.__version__ == "1.9.1" and np.__version__ == "2.5.5"
    assert not hasattr(_tree, "set_tree_backend"), _tree.__file__
    tied = np.array([[0, 0, 1], [1, 1, 1], [2, 2, 1], [3, 3, 1]], dtype=np.float32)
    rare = np.array([[i % 3, 1, i] for i in range(9)], dtype=np.float32)
    rng = np.random.RandomState(935)
    mixed = rng.randint(-5, 8, (43, 7)).astype(np.float32)
    mixed[:, 0] *= np.float32(8e-8)
    mixed[:, 1] = 42
    classes = np.array([-17, 4, 2**53 + 7], dtype=np.int64)
    mixed_labels = classes[rng.randint(0, 3, len(mixed))]
    tests = [
        fixture(
            "tied-splits",
            tied,
            np.array([-10, 9, -10, 9], dtype=np.int64),
            np.vstack((tied, [[np.nan, np.nan, 1]])).astype(np.float32),
            0,
            max_depth=1,
        ),
        fixture(
            "rare-class",
            rare,
            np.array([0, 0, 1, 0, 1, 0, 1, 0, 12], dtype=np.int64),
            np.vstack((rare, [[np.nan, 1, np.nan]])).astype(np.float32),
            999,
            max_features="sqrt",
        ),
        fixture(
            "weighted-stopping-and-close-values",
            mixed,
            mixed_labels,
            np.vstack((mixed[:12], np.full((1, 7), np.nan, dtype=np.float32))),
            2**32 - 1,
            max_depth=5,
            min_samples_split=6,
            min_samples_leaf=3,
            max_features=4,
        ),
        fixture(
            "single-row",
            np.array([[4]], dtype=np.float32),
            np.array([-1], dtype=np.int64),
            np.array([[np.nan], [0]], dtype=np.float32),
            2**31,
        ),
    ]
    random = []
    for seed, rows in [(0, 1), (42, 9), (2**32 - 1, 1025)]:
        rng = np.random.RandomState(seed)
        seeds = rng.randint(0, SEED_LIMIT, size=640 if rows > 9 else 16).tolist()
        counts = np.bincount(
            _generate_sample_indices(seed, rows, rows, None), minlength=rows
        )
        random.append({"seed": seed, "seeds": seeds, "counts": counts.tolist()})
    output = Path(__file__).with_name("classifier_fixtures.json")
    with output.open("w", encoding="utf-8", newline="\n") as file:
        print('{"reference": "scikit-learn 1.9.1, NumPy 2.5.5", "random": [', file=file)
        print(",\n".join(map(json.dumps, random)), file=file)
        print('], "cases": [', file=file)
        print(",\n".join(map(json.dumps, tests)), file=file)
        print("]}", file=file)


if __name__ == "__main__":
    main()
