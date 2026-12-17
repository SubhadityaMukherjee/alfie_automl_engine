import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from autogluon.tabular import TabularPredictor

from app.core.exceptions import AutoMLConfigError, AutoMLDataError
from app.ml_engine.trainer import (
    AutoGluonTrainer,
    MultilabelTabularPredictor,
    _compute_multilabel_test_metrics,
    _compute_tabular_test_metrics,
    parse_target_columns,
)


class _FakeTabularPredictor:
    """Minimal AutoGluon predictor stand-in for metric-suite tests."""

    def __init__(self, problem_type, proba=None, pred=None, **attrs):
        self.problem_type = problem_type
        self._proba = proba
        self._pred = pred
        for key, value in attrs.items():
            setattr(self, key, value)

    def predict_proba(self, data):
        if self._proba is None:
            raise RuntimeError("no probabilities available")
        return self._proba

    def predict(self, data):
        if self._pred is None:
            raise RuntimeError("no predictions available")
        return self._pred


@pytest.fixture
def trainer_class():
    tmpdir = tempfile.mkdtemp()
    trainer = AutoGluonTrainer(save_model_path=tmpdir)
    yield trainer
    shutil.rmtree(tmpdir)  # cleanup after test


def test_check_if_save_model_path_exists(trainer_class: AutoGluonTrainer):
    assert isinstance(str(trainer_class.save_model_path), str)


@pytest.fixture
def small_df():
    return pd.DataFrame.from_dict(
        {"feature": [1, 2, 3, 4, 5], "target": [1, 1, 0, 0, 1]}
    )


@pytest.mark.parametrize(
    "test_df, expected_train_shape, expected_test_shape",
    [
        (None, (4, 2), (1, 2)),
        ("same", (5, 2), (5, 2)),
    ],
)
def test_train_test_split(
    trainer_class, small_df, test_df, expected_train_shape, expected_test_shape
):
    if test_df == "same":
        test_df = small_df
    final_train_df, final_test_df = trainer_class.train_test_split(
        train_df=small_df, test_df=test_df
    )
    assert isinstance(final_train_df, pd.DataFrame)
    assert isinstance(final_test_df, pd.DataFrame)
    assert final_train_df.shape == expected_train_shape
    assert final_test_df.shape == expected_test_shape


@pytest.mark.parametrize(
    "train_df,test_df,expected_error", [(None, None, AutoMLDataError)]
)
def test_train_test_split_raises_exceptions(
    trainer_class, train_df, test_df, expected_error
):
    with pytest.raises(expected_error):
        trainer_class.train_test_split(train_df=train_df, test_df=test_df)


@pytest.mark.parametrize(
    "time_limit,expected_error",
    [
        ("10", AutoMLConfigError),
        ("target", AutoMLConfigError),
        (0, AutoMLConfigError),
        (-1, AutoMLConfigError),
    ],
)
@pytest.mark.slow
def test_train_invalid_time(
    trainer_class,
    small_df,
    time_limit,
    expected_error,
):
    with pytest.raises(expected_error):
        trainer_class.train(
            train_df=small_df,
            test_df=small_df,
            target_column="target",
            time_limit=time_limit,
        )


@pytest.mark.parametrize(
    "train_df,test_df,target_column,time_limit,expected_error",
    [
        (None, None, "target", 10, AutoMLDataError),
        (None, None, None, 10, AutoMLDataError),
    ],
)
@pytest.mark.slow
def test_train_invalid_inputs(
    trainer_class,
    train_df,
    test_df,
    target_column,
    time_limit,
    expected_error,
):
    with pytest.raises(expected_error):
        trainer_class.train(
            train_df=train_df,
            test_df=test_df,
            target_column=target_column,
            time_limit=time_limit,
        )


@pytest.mark.parametrize(
    "target_column,expected_error",
    [
        (None, AutoMLDataError),
        ("no_target", AutoMLDataError),
    ],
)
@pytest.mark.slow
def test_train_invalid_target_column(
    trainer_class,
    small_df,
    target_column,
    expected_error,
):
    with pytest.raises(expected_error):
        trainer_class.train(
            train_df=small_df,
            test_df=small_df,
            target_column=target_column,
            time_limit=10,
        )


@pytest.mark.slow
def test_train_leaderboard_works(
    trainer_class: AutoGluonTrainer, small_df: pd.DataFrame
):
    leaderboard, _, test_metrics, train_acc = trainer_class.train(
        train_df=small_df, test_df=None, target_column="target", time_limit=20
    )
    for key in ["model", "eval_metric", "score_val", "score_test", "fit_time"]:
        assert key in leaderboard
    # Binary target -> the test-set metric suite is computed.
    assert "accuracy" in test_metrics
    assert 0.0 <= test_metrics["accuracy"] <= 1.0
    # Binary target -> training accuracy of the best model is reported.
    assert train_acc is not None
    assert 0.0 <= train_acc <= 1.0


def test_train_leaderboard_exception(
    trainer_class: AutoGluonTrainer, small_df: pd.DataFrame
):
    with pytest.raises(AutoMLDataError):
        trainer_class.train(
            train_df=small_df, test_df=None, target_column="wrong_target", time_limit=2
        )


# ---------------------------------------------------------------------------
# _compute_tabular_test_metrics
# ---------------------------------------------------------------------------


def test_tabular_test_metrics_binary():
    test_df = pd.DataFrame({"target": [0, 1, 1]})
    proba = pd.DataFrame({"0": [0.9, 0.3, 0.2], "1": [0.1, 0.7, 0.8]})
    predictor = _FakeTabularPredictor(
        "binary", proba=proba, positive_class=1, class_labels=["0", "1"]
    )

    metrics = _compute_tabular_test_metrics(predictor, test_df, "target")

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert "f1_macro" in metrics
    assert "matthews_corrcoef" in metrics


def test_tabular_test_metrics_binary_reorders_positive_class_last():
    # Positive class is column 0 (not last): the helper must swap the columns
    # so ROC-AUC uses P(positive), and accuracy must still line up.
    test_df = pd.DataFrame({"target": [0, 1]})
    proba = pd.DataFrame({"0": [0.9, 0.7], "1": [0.1, 0.3]})
    predictor = _FakeTabularPredictor(
        "binary", proba=proba, positive_class=0, class_labels=["0", "1"]
    )

    metrics = _compute_tabular_test_metrics(predictor, test_df, "target")

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_tabular_test_metrics_regression():
    import math

    test_df = pd.DataFrame({"target": [1.0, 2.0, 3.0]})
    predictor = _FakeTabularPredictor("regression", pred=pd.Series([1.0, 2.0, 5.0]))

    metrics = _compute_tabular_test_metrics(predictor, test_df, "target")

    assert metrics["r2"] == pytest.approx(-1.0)
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(4 / 3))
    assert "mape" in metrics
    assert "median_absolute_error" in metrics
    assert "explained_variance" in metrics


def test_tabular_test_metrics_skips_unknown_problem_type():
    test_df = pd.DataFrame({"target": [1.0, 2.0]})
    predictor = _FakeTabularPredictor("quantile", pred=pd.Series([1.0, 2.0]))

    assert _compute_tabular_test_metrics(predictor, test_df, "target") == {}


def test_tabular_test_metrics_survives_predictor_errors():
    test_df = pd.DataFrame({"target": [0, 1]})
    predictor = _FakeTabularPredictor("binary", proba=None)

    assert _compute_tabular_test_metrics(predictor, test_df, "target") == {}


def test_tabular_test_metrics_excludes_out_of_vocabulary_labels():
    test_df = pd.DataFrame({"target": [0, 1, "unknown"]})
    proba = pd.DataFrame({"0": [0.9, 0.2, 0.5], "1": [0.1, 0.8, 0.5]})
    predictor = _FakeTabularPredictor(
        "binary", proba=proba, positive_class=1, class_labels=["0", "1"]
    )

    metrics = _compute_tabular_test_metrics(predictor, test_df, "target")

    assert metrics["accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# emissions tracking
# ---------------------------------------------------------------------------


class _FakePredictorForEmissions:
    """Predictor stand-in for emissions wiring tests (no real AutoGluon)."""

    problem_type = ""  # unknown type -> the metrics suite is skipped

    def __init__(self, label=None, path=None):
        self.label = label
        self.path = path

    def fit(self, train_data=None, time_limit=None, num_gpus=None, num_cpus=None):
        return self

    def clone_for_deployment(self, path):
        # Raise so train() falls back to the base predictor (warning path).
        raise RuntimeError("clone unsupported in fake")

    def leaderboard(self, data):
        return pd.DataFrame({"model": ["FakeModel"], "score_val": [0.9]})


def test_train_writes_emissions_csv_and_summary(tmp_path, monkeypatch, small_df):
    """train() writes emissions.csv into save_model_path and stores the
    summary on trainer.emissions_summary."""
    import csv

    monkeypatch.setenv("EMISSIONS_TRACKING_ENABLED", "true")
    save_path = tmp_path / "automl_model"
    save_path.mkdir()

    header = [
        "timestamp",
        "project_name",
        "duration",
        "emissions",
        "energy_consumed",
        "country_name",
        "country_iso_code",
    ]

    def fake_tracker(**kwargs):
        output_file = Path(kwargs["output_dir"]) / kwargs["output_file"]

        class _Fake:
            def start(self):
                pass

            def stop(self):
                with open(output_file, "w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=header)
                    writer.writeheader()
                    writer.writerow(
                        {
                            "project_name": kwargs["project_name"],
                            "duration": "2.5",
                            "emissions": "5e-07",
                            "energy_consumed": "8e-07",
                            "country_name": "Netherlands",
                            "country_iso_code": "NLD",
                        }
                    )
                return 5e-07

        return _Fake()

    monkeypatch.setattr("app.core.emissions._load_tracker", fake_tracker)

    trainer = AutoGluonTrainer(
        save_model_path=save_path, PredictorClass=_FakePredictorForEmissions
    )
    _, _, _, _ = trainer.train(
        train_df=small_df, test_df=None, target_column="target", time_limit=20
    )

    assert trainer.emissions_summary is not None
    assert trainer.emissions_summary["emissions_kg"] == 5e-07
    assert trainer.emissions_summary["duration_seconds"] == 2.5
    assert trainer.emissions_summary["country_iso_code"] == "NLD"
    # The CSV lives in save_model_path, so serialize_and_zip_predictor ships
    # it inside automl_predictor.zip.
    assert (save_path / "emissions.csv").exists()


def test_train_emissions_disabled_writes_no_csv(tmp_path, small_df):
    """With tracking disabled (root conftest default) no CSV is written and
    the summary stays None — never a fake zero."""
    save_path = tmp_path / "automl_model"
    save_path.mkdir()

    trainer = AutoGluonTrainer(
        save_model_path=save_path, PredictorClass=_FakePredictorForEmissions
    )
    _, _, _, _ = trainer.train(
        train_df=small_df, test_df=None, target_column="target", time_limit=20
    )

    assert trainer.emissions_summary is None
    assert not (save_path / "emissions.csv").exists()


# ---------------------------------------------------------------------------
# parse_target_columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("spam", ["spam"]),
        ("spam, urgent", ["spam", "urgent"]),
        (" spam ,  urgent ", ["spam", "urgent"]),
        ("spam,,urgent", ["spam", "urgent"]),
        ("spam, spam", ["spam"]),
        ("spam, spam, urgent", ["spam", "urgent"]),
        ("", []),
        (" , , ", []),
        (None, []),
    ],
)
def test_parse_target_columns(raw, expected):
    assert parse_target_columns(raw) == expected


# ---------------------------------------------------------------------------
# Multilabel training
# ---------------------------------------------------------------------------


class _RecordingTabularPredictor:
    """Stand-in predictor that records one fit call per label column."""

    problem_type = "binary"
    positive_class = 1
    class_labels = ["0", "1"]
    fit_calls: list[dict] = []

    def __init__(self, label=None, path=None):
        self.label = label
        self.path = path

    def fit(self, train_data=None, time_limit=None, num_gpus=None, num_cpus=None):
        _RecordingTabularPredictor.fit_calls.append(
            {
                "label": self.label,
                "path": self.path,
                "time_limit": time_limit,
                "columns": sorted(str(column) for column in train_data.columns),
            }
        )
        return self

    def clone_for_deployment(self, path):
        raise RuntimeError("clone unsupported in fake")

    def leaderboard(self, data):
        return pd.DataFrame(
            {
                "model": [f"Model_{self.label}"],
                "eval_metric": ["accuracy"],
                "score_val": [0.8],
                "score_test": [0.7],
            }
        )

    def predict_proba(self, data):
        n = len(data)
        return pd.DataFrame({"0": [0.8] * n, "1": [0.2] * n})

    def predict(self, data):
        return pd.Series([0] * len(data), index=data.index)


@pytest.fixture
def multilabel_df():
    return pd.DataFrame(
        {
            "f1": [1, 2, 3, 4, 5, 6],
            "spam": [0, 1, 0, 1, 0, 1],
            "urgent": [1, 0, 1, 0, 1, 0],
        }
    )


def test_train_multilabel_with_fake_predictors(tmp_path, multilabel_df):
    _RecordingTabularPredictor.fit_calls = []
    trainer = AutoGluonTrainer(
        save_model_path=tmp_path, PredictorClass=_RecordingTabularPredictor
    )

    leaderboard, wrapper, test_metrics, train_acc = trainer.train(
        train_df=multilabel_df,
        test_df=None,
        target_column="spam, urgent",
        time_limit=30,
    )

    assert isinstance(wrapper, MultilabelTabularPredictor)
    assert wrapper.labels == ["spam", "urgent"]
    assert wrapper.problem_type == "multilabel"

    # One fit per label; the other label column is dropped (no leakage).
    fits = {call["label"]: call for call in _RecordingTabularPredictor.fit_calls}
    assert set(fits) == {"spam", "urgent"}
    assert fits["spam"]["columns"] == ["f1", "spam"]
    assert fits["urgent"]["columns"] == ["f1", "urgent"]
    # The caller's time budget is split evenly across labels.
    assert fits["spam"]["time_limit"] == 15
    assert fits["urgent"]["time_limit"] == 15

    # One leaderboard per label with a leading label column.
    assert "label" in leaderboard.columns
    assert set(leaderboard["label"]) == {"spam", "urgent"}

    # Per-label suites plus multilabel aggregates.
    assert "spam:accuracy" in test_metrics
    assert "urgent:accuracy" in test_metrics
    for key in ("hamming_accuracy", "exact_match_accuracy", "micro_f1", "macro_f1"):
        assert key in test_metrics
    assert train_acc is not None
    assert 0.0 <= train_acc <= 1.0

    # Metadata sidecar mapping (clone unsupported in fake -> base dirs).
    assert wrapper.predictor_dirs == {
        "spam": "labels/label_0",
        "urgent": "labels/label_1",
    }
    assert wrapper.to_metadata()["labels"] == ["spam", "urgent"]

    # Wrapper prediction drops other label columns before delegating.
    preds = wrapper.predict(multilabel_df)
    assert list(preds.columns) == ["spam", "urgent"]


def test_train_multilabel_missing_label_column(tmp_path, multilabel_df):
    trainer = AutoGluonTrainer(
        save_model_path=tmp_path, PredictorClass=_RecordingTabularPredictor
    )
    with pytest.raises(AutoMLDataError, match="urgent"):
        trainer.train(
            train_df=multilabel_df,
            test_df=None,
            target_column="spam, nope",
            time_limit=30,
        )


def test_train_trailing_comma_stays_single_label(tmp_path, multilabel_df):
    _RecordingTabularPredictor.fit_calls = []
    trainer = AutoGluonTrainer(
        save_model_path=tmp_path, PredictorClass=_RecordingTabularPredictor
    )
    trainer.train(
        train_df=multilabel_df.drop(columns=["urgent"]),
        test_df=None,
        target_column="spam, ",
        time_limit=10,
    )
    fits = _RecordingTabularPredictor.fit_calls
    assert len(fits) == 1
    assert fits[0]["label"] == "spam"


# ---------------------------------------------------------------------------
# _compute_multilabel_test_metrics
# ---------------------------------------------------------------------------


def _perfect_binary_fake(label):
    """Binary fake whose probabilities reproduce the column exactly."""
    values = {"spam": [0, 1, 1, 0], "urgent": [1, 0, 0, 1]}[label]
    proba = pd.DataFrame(
        {
            "0": [0.9 if value == 0 else 0.1 for value in values],
            "1": [0.1 if value == 0 else 0.9 for value in values],
        }
    )
    return _FakeTabularPredictor(
        "binary",
        proba=proba,
        pred=pd.Series(values),
        positive_class=1,
        class_labels=["0", "1"],
    )


def test_multilabel_test_metrics_perfect_fakes():
    test_df = pd.DataFrame({"spam": [0, 1, 1, 0], "urgent": [1, 0, 0, 1]})
    wrapper = MultilabelTabularPredictor(
        labels=["spam", "urgent"],
        predictors={
            "spam": _perfect_binary_fake("spam"),
            "urgent": _perfect_binary_fake("urgent"),
        },
        predictor_dirs={"spam": "labels/label_0", "urgent": "labels/label_1"},
    )

    metrics = _compute_multilabel_test_metrics(wrapper, test_df, ["spam", "urgent"])

    assert metrics["spam:accuracy"] == pytest.approx(1.0)
    assert metrics["urgent:accuracy"] == pytest.approx(1.0)
    assert metrics["hamming_accuracy"] == pytest.approx(1.0)
    assert metrics["exact_match_accuracy"] == pytest.approx(1.0)
    assert metrics["micro_f1"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)


def test_multilabel_test_metrics_one_wrong_label():
    # 'urgent' predictions flip one row: 7/8 correct cells, 3/4 exact rows.
    test_df = pd.DataFrame({"spam": [0, 1, 1, 0], "urgent": [1, 0, 0, 1]})
    urgent = _perfect_binary_fake("urgent")
    urgent._pred = pd.Series([1, 0, 0, 0])  # last row predicted 0 instead of 1
    urgent._proba = pd.DataFrame({"0": [0.1, 0.9, 0.9, 0.9], "1": [0.9, 0.1, 0.1, 0.1]})
    wrapper = MultilabelTabularPredictor(
        labels=["spam", "urgent"],
        predictors={"spam": _perfect_binary_fake("spam"), "urgent": urgent},
        predictor_dirs={"spam": "labels/label_0", "urgent": "labels/label_1"},
    )

    metrics = _compute_multilabel_test_metrics(wrapper, test_df, ["spam", "urgent"])

    assert metrics["hamming_accuracy"] == pytest.approx(7 / 8)
    assert metrics["exact_match_accuracy"] == pytest.approx(3 / 4)
    assert metrics["urgent:accuracy"] == pytest.approx(3 / 4)


def test_multilabel_test_metrics_mixed_problem_types():
    # A regression label contributes its suite but is excluded from the
    # binary indicator aggregates.
    test_df = pd.DataFrame({"spam": [0, 1, 1, 0], "score": [1.0, 2.0, 3.0, 4.0]})
    wrapper = MultilabelTabularPredictor(
        labels=["spam", "score"],
        predictors={
            "spam": _perfect_binary_fake("spam"),
            "score": _FakeTabularPredictor(
                "regression", pred=pd.Series([1.0, 2.0, 5.0, 4.0])
            ),
        },
        predictor_dirs={"spam": "labels/label_0", "score": "labels/label_1"},
    )

    metrics = _compute_multilabel_test_metrics(wrapper, test_df, ["spam", "score"])

    assert "score:r2" in metrics
    assert "spam:accuracy" in metrics
    assert metrics["hamming_accuracy"] == pytest.approx(1.0)
    assert metrics["exact_match_accuracy"] == pytest.approx(1.0)


@pytest.mark.slow
def test_train_multilabel_real_autogluon(tmp_path):
    """End-to-end multilabel fit with real AutoGluon (small budget)."""
    rng = np.random.default_rng(7)
    n = 80
    signal = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "f1": signal,
            "f2": rng.normal(size=n),
            "spam": (signal > np.median(signal)).astype(int),
            "urgent": (np.abs(signal) > 1.0).astype(int),
        }
    )
    trainer = AutoGluonTrainer(save_model_path=tmp_path)

    leaderboard, wrapper, test_metrics, train_acc = trainer.train(
        train_df=df, test_df=None, target_column="spam, urgent", time_limit=40
    )

    assert isinstance(wrapper, MultilabelTabularPredictor)
    assert "label" in leaderboard.columns
    assert set(leaderboard["label"]) == {"spam", "urgent"}
    for key in (
        "hamming_accuracy",
        "exact_match_accuracy",
        "micro_f1",
        "macro_f1",
        "spam:accuracy",
        "urgent:accuracy",
    ):
        assert key in test_metrics, test_metrics
    assert train_acc is not None
    assert 0.0 <= train_acc <= 1.0

    # Every sub-predictor is a vanilla TabularPredictor loadable from disk.
    for label, rel_dir in wrapper.predictor_dirs.items():
        loaded = TabularPredictor.load(path=str(tmp_path / rel_dir))
        assert loaded.label == label

    # Wrapper prediction yields one column per label.
    preds = wrapper.predict(df.head(5))
    assert list(preds.columns) == ["spam", "urgent"]
