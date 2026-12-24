"""Export only the public research models. KNN includes its training examples.
Do not use with private data. Run from the repo root after retraining.
"""
import json
import math
from engine import ROOT, FIELDS, LIMITS, CATEGORIES, load, feature_columns


def tree(estimator, regression=False):
    t = estimator.tree_
    return [
        [int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]), int(t.children_right[i])]
        if t.children_left[i] >= 0 else float(t.value[i, 0, 0 if regression else 1])
        for i in range(t.node_count)
    ]


def export():
    lr, scale = load("logistic_regression"), load("scaler")
    gb, knn = load("gradient_boosting"), load("knn")
    ensemble = load("voting_ensemble")
    assert list(ensemble.named_estimators_) == ["gb", "et", "knn"]
    assert knn.weights == "distance" and knn.effective_metric_ == "euclidean"
    prior = float(gb.init_.class_prior_[1])
    data = dict(
        fields=FIELDS, limits=LIMITS, categories=CATEGORIES, columns=list(feature_columns()),
        mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
        coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
        gb=[tree(t, True) for t in gb.estimators_[:, 0]],
        rate=gb.learning_rate, initial=math.log(prior/(1-prior)),
        rf=[tree(t) for t in load("random_forest").estimators_],
        et=[tree(t) for t in load("extra_trees").estimators_],
        k=knn.n_neighbors, x=knn._fit_X.tolist(), y=knn._y.tolist(),
        weights=ensemble.weights,
    )
    (ROOT/"ui"/"models-v1.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    export()
