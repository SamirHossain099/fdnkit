import warnings

import numpy as np
import pandas as pd
import pytest

from fdnkit.classify import classify, classify_dataframe, make_classifier


def _make_dataset(n_subjects=6, per_subject=12, sep=2.5, seed=0):
    """Two-class data with a real, subject-independent signal (separable)."""
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    for s in range(n_subjects):
        for _ in range(per_subject):
            label = rng.integers(0, 2)
            center = sep if label else -sep
            X.append(rng.standard_normal(4) + center)
            y.append(label)
            groups.append(f"S{s}")
    return np.array(X), np.array(y), np.array(groups)


def test_loso_requires_groups():
    X, y, _ = _make_dataset()
    with pytest.raises(ValueError):
        classify(X, y, cv="loso")


def test_loso_detects_real_signal():
    X, y, g = _make_dataset(sep=2.5)
    res = classify(X, y, groups=g, cv="loso", n_permutations=200)
    assert res.honest
    assert res.balanced_accuracy > 0.8
    assert res.permutation_p is not None and res.permutation_p < 0.05
    assert res.ci95 is not None


def test_loso_null_signal_not_significant():
    X, y, g = _make_dataset(sep=0.0, seed=1)  # no class separation
    res = classify(X, y, groups=g, cv="loso", n_permutations=300)
    # With no signal, honest CV should sit near chance and not be significant.
    assert res.permutation_p > 0.01


def test_loo_is_flagged_optimistic():
    X, y, _ = _make_dataset()
    res = classify(X, y, cv="loo", permutation=False)
    assert not res.honest
    assert "leakage" in res.notes.lower()


def test_group_kfold_runs():
    X, y, g = _make_dataset()
    res = classify(X, y, groups=g, cv="group_kfold", n_splits=3, n_permutations=100)
    assert res.honest
    assert np.isfinite(res.balanced_accuracy)


def test_per_group_reported():
    X, y, g = _make_dataset()
    res = classify(X, y, groups=g, cv="loso", permutation=False)
    assert len(res.per_group) == len(np.unique(g))


def test_summary_is_string():
    X, y, g = _make_dataset()
    res = classify(X, y, groups=g, cv="loso", permutation=False, bootstrap=False)
    assert isinstance(res.summary(), str)
    assert "balanced accuracy" in res.summary()


def test_classify_dataframe():
    X, y, g = _make_dataset()
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["label"] = y
    df["group"] = g
    res = classify_dataframe(df, cv="loso", permutation=False)
    assert res.n == len(y)


def test_single_class_rejected():
    X = np.random.default_rng(0).standard_normal((10, 3))
    with pytest.raises(ValueError):
        classify(X, np.zeros(10), groups=np.arange(10))


def _imbalanced_dataset(seed=0):
    """Six subjects, 70% positive, with a weak real signal on one feature."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(6), 10)
    y = np.tile([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], 6)
    X = rng.standard_normal((60, 3))
    X[:, 0] += 1.5 * y
    return X, y, g


@pytest.mark.parametrize(
    "encode",
    [
        lambda y: y + 1,
        lambda y: 2 * y - 1,
        lambda y: np.where(y == 1, "seizure", "rest"),
        lambda y: y.astype(float),
    ],
    ids=["1/2", "-1/+1", "strings", "float"],
)
def test_metrics_do_not_depend_on_label_encoding(encode):
    # Relabelling the two classes, keeping their order, cannot change any
    # metric. Labels of -1/+1 used to give a majority baseline of 0.6 here
    # instead of 0.7, and 1/2 gave 1.7.
    X, y, g = _imbalanced_dataset()
    ref = classify(X, y, groups=g, cv="loso", n_permutations=50)
    res = classify(X, encode(y), groups=g, cv="loso", n_permutations=50)
    assert ref.majority_baseline == pytest.approx(0.7)
    for attr in ("accuracy", "balanced_accuracy", "auc", "majority_baseline",
                 "permutation_p", "permutation_chance", "ci95", "per_group"):
        assert getattr(res, attr) == getattr(ref, attr), attr


def test_classify_dataframe_accepts_string_labels():
    X, y, g = _imbalanced_dataset()
    df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    df["label"] = np.where(y == 1, "seizure", "rest")
    df["group"] = g
    res = classify_dataframe(df, cv="loso", permutation=False)
    assert res.majority_baseline == pytest.approx(0.7)


def test_multiclass_rejected():
    X, _, g = _imbalanced_dataset()
    with pytest.raises(ValueError, match="binary"):
        classify(X, np.tile([0, 1, 2], 20), groups=g, permutation=False)


def test_make_classifier_is_fittable():
    clf = make_classifier()
    X = np.random.default_rng(0).standard_normal((20, 3))
    y = (X[:, 0] > 0).astype(int)
    clf.fit(X, y)
    assert clf.predict(X).shape == (20,)


@pytest.mark.parametrize("C", [0.1, 1.0, 10.0])
def test_make_classifier_applies_C_without_deprecation_warnings(C):
    # scikit-learn 1.10 renamed the regularisation parameter. Check the strength
    # through the condition that defines it, w = C * X'(y - p) at the optimum,
    # so the test means the same thing whichever name the library uses.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 3))
    y = (X[:, 0] + rng.standard_normal(200) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        # Solve tightly: C multiplies the solver's leftover gradient in the check.
        clf = make_classifier(C=C).set_params(logisticregression__tol=1e-10).fit(X, y)
    Xs = clf[0].transform(X)
    w = clf[-1].coef_.ravel()
    residual = y - clf.predict_proba(X)[:, 1]
    assert np.allclose(w, C * Xs.T @ residual, atol=1e-5 * np.abs(w).max())


@pytest.mark.parametrize("cv", ["loso", "group_kfold"])
def test_permutation_runs_when_one_subject_holds_a_whole_class(cv):
    # Every class-1 trial comes from subject A, so the fold that holds A out
    # trains on class 0 alone. classify predicts the training class there, and
    # the default permutation test refits the same folds, so it must too
    # rather than stopping with a solver error.
    rng = np.random.default_rng(0)
    groups = np.repeat(["A", "B", "C", "D"], 10)
    y = (groups == "A").astype(int)
    X = rng.standard_normal((40, 3)) + y[:, None]
    res = classify(X, y, groups=groups, cv=cv, n_splits=4, n_permutations=50)
    assert res.permutation_p is not None
    assert 0.0 < res.permutation_p <= 1.0
    assert np.isfinite(res.permutation_chance)


def test_permutation_p_matches_scikit_learn_on_ordinary_folds():
    # Where no training fold is single-class the fallback must not change the
    # permutation test at all.
    from sklearn.model_selection import LeaveOneGroupOut, permutation_test_score

    X, y, g = _make_dataset(sep=0.5, seed=3)
    res = classify(X, y, groups=g, cv="loso", n_permutations=100, bootstrap=False)
    _, perm_scores, p = permutation_test_score(
        make_classifier(), X, y, groups=g, cv=LeaveOneGroupOut(),
        scoring="accuracy", n_permutations=100, random_state=0, n_jobs=1,
    )
    assert res.permutation_p == pytest.approx(p)
    assert res.permutation_chance == pytest.approx(float(np.mean(perm_scores)))
