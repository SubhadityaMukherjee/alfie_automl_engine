import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer

from app.core.exceptions import (
    AutoMLDataError,
    AutoMLRuntimeError,
    AutoMLSerializationError,
    AutoMLValidationError,
)
from app.ml_engine.trainer import MultilabelTabularPredictor
from app.tabular_automl.services import (
    build_upload_payload,
    convert_leaderboard_safely,
    deployment_instructions,
    extract_tabular_metrics_for_autodw,
    extract_text_feature_mapping,
    load_table,
    serialize_and_zip_predictor,
    validate_tabular_inputs,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_data():
    return pd.DataFrame.from_dict(
        {"col_1": [3, 2, 1, 0], "col_2": ["a", "b", "c", "d"]}
    )


@pytest.fixture(params=["csv", "excel", "parquet", "json"], ids=lambda x: f"{x}_file")
def file_fixture(request, fake_data, tmp_path):
    file = tmp_path / f"test.{request.param if request.param != 'excel' else 'xlsx'}"

    if request.param == "csv":
        fake_data.to_csv(file, index=False)
    elif request.param == "excel":
        fake_data.to_excel(file, index=False)
    elif request.param == "parquet":
        fake_data.to_parquet(file)
    elif request.param == "json":
        fake_data.to_json(file, orient="records")

    return file


# ---------------------------------------------------------------------------
# load_table
# ---------------------------------------------------------------------------


def test_load_table(file_fixture, fake_data):
    df = load_table(file_fixture)
    assert isinstance(df, pd.DataFrame)
    assert list(df["col_1"]) == list(fake_data["col_1"])


@pytest.mark.parametrize(
    "make_path",
    [
        pytest.param(lambda tmp: tmp / "nonexistent.csv", id="file_not_found"),
        pytest.param(lambda tmp: tmp, id="directory"),
        pytest.param(
            lambda tmp: (_f := tmp / "empty.csv", _f.write_text(""), _f)[2],
            id="empty_file",
        ),
    ],
)
def test_load_table_raises_data_error(tmp_path, make_path):
    with pytest.raises(AutoMLDataError):
        load_table(make_path(tmp_path))


def test_load_table_malformed_csv(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text('col_1\n"unclosed')
    with pytest.raises((AutoMLDataError, AutoMLRuntimeError)):
        load_table(bad)


def test_load_table_unsupported_extension_fallback(tmp_path, fake_data):
    file = tmp_path / "data.txt"
    fake_data.to_csv(file, index=False)
    df = load_table(file)
    assert isinstance(df, pd.DataFrame)
    assert list(df["col_1"]) == list(fake_data["col_1"])


def test_load_table_zip_wrapped_csv(tmp_path, fake_data):
    # AutoDW split downloads: ZIP bytes even though metadata says csv.
    csv_buf = tmp_path / "inner.csv"
    fake_data.to_csv(csv_buf, index=False)
    zip_path = tmp_path / "download.csv"  # extension lies; content is ZIP
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(csv_buf, arcname="train.csv")
    df = load_table(zip_path)
    assert list(df["col_1"]) == list(fake_data["col_1"])


def test_load_table_zip_skips_macosx_members(tmp_path, fake_data):
    csv_buf = tmp_path / "inner.csv"
    fake_data.to_csv(csv_buf, index=False)
    zip_path = tmp_path / "download.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("__MACOSX/._junk.csv", "junk")
        zf.writestr("._junk2.csv", "junk")
        zf.write(csv_buf, arcname="train.csv")
    df = load_table(zip_path)
    assert list(df["col_1"]) == list(fake_data["col_1"])


def test_load_table_zip_without_tabular_member_raises(tmp_path):
    zip_path = tmp_path / "no_tables.csv"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.txt", "no tables here")
    with pytest.raises(AutoMLDataError, match="no tabular files"):
        load_table(zip_path)


# ---------------------------------------------------------------------------
# validate_tabular_inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_type , target_col, expected",
    [
        ("tabular_regression", "col_1", None),
        ("tabular_classification", "col_1", None),
        ("tabular_time_series", "col_1", None),
        (
            "tabular_classification",
            "col_not",
            "Target column 'col_not' not found. Available columns: col_1, col_2",
        ),
        # Multi-label: comma-separated target columns.
        ("tabular_multilabel", "col_1, col_2", None),
        ("tabular_multilabel", " col_1 ,  col_2 ", None),
        ("tabular_multilabel", "col_1,col_2,", None),
        (
            "tabular_multilabel",
            "col_1",
            "task_type 'tabular_multilabel' requires at least two "
            "comma-separated target columns in target_column_name",
        ),
        (
            "tabular_multilabel",
            "col_1, col_1",
            "task_type 'tabular_multilabel' requires at least two "
            "comma-separated target columns in target_column_name",
        ),
        (
            "tabular_multilabel",
            "col_1, col_missing",
            "Target column 'col_missing' not found. Available columns: col_1, col_2",
        ),
        (
            "tabular_multilabel",
            "nope, col_missing",
            "Target columns ['nope', 'col_missing'] not found. "
            "Available columns: col_1, col_2",
        ),
        (
            "tabular_classification",
            "col_1, col_2",
            "Multiple comma-separated target columns are only supported with "
            "task_type 'tabular_multilabel'",
        ),
        (
            "tabular_classification",
            "col_1, col_missing",
            "Multiple comma-separated target columns are only supported with "
            "task_type 'tabular_multilabel'",
        ),
        (
            "tabular_classification",
            ",,,",
            "target_column_name must contain at least one column name",
        ),
    ],
)
def test_validate_tabular_inputs_task_type(
    task_type, target_col, expected, file_fixture
):
    temp = validate_tabular_inputs(
        Path(file_fixture), target_col, task_type=task_type, time_stamp_column_name=None
    )
    assert temp == expected


@pytest.mark.parametrize(
    "task_type, target_col, keyword, setup",
    [
        pytest.param(
            "tabular_classification",
            "col_1",
            "not found",
            lambda tmp: tmp / "no_file.csv",
            id="missing_file",
        ),
        pytest.param(
            "invalid_task",
            "col_1",
            "Invalid",
            None,
            id="invalid_task_type",
        ),
        pytest.param(
            "tabular_classification",
            "",
            "target_column_name",
            None,
            id="empty_target",
        ),
        pytest.param(
            "tabular_classification",
            None,
            "target_column_name",
            None,
            id="none_target",
        ),
    ],
)
def test_validate_tabular_inputs_returns_error(
    task_type, target_col, keyword, setup, file_fixture, tmp_path
):
    path = setup(tmp_path) if setup else file_fixture
    result = validate_tabular_inputs(path, target_col, task_type=task_type)
    assert result is not None
    assert keyword in result


def test_validate_empty_dataframe(tmp_path):
    empty_csv = tmp_path / "empty_data.csv"
    pd.DataFrame(columns=["col_1", "col_2"]).to_csv(empty_csv, index=False)
    result = validate_tabular_inputs(
        empty_csv, "col_1", task_type="tabular_classification"
    )
    assert result is not None
    assert "empty" in result.lower()


@pytest.mark.parametrize(
    "ts_col, should_error",
    [
        pytest.param("nonexistent_ts", True, id="ts_not_found"),
        pytest.param("col_2", False, id="ts_found"),
    ],
)
def test_validate_timestamp_column(file_fixture, ts_col, should_error):
    result = validate_tabular_inputs(
        file_fixture,
        "col_1",
        task_type="tabular_time_series",
        time_stamp_column_name=ts_col,
    )
    if should_error:
        assert result is not None
        assert "Timestamp column" in result
    else:
        assert result is None


# ---------------------------------------------------------------------------
# convert_leaderboard_safely
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "input_val, expect_models, expect_str",
    [
        pytest.param(
            pd.DataFrame({"model": ["A", "B"], "score": [0.9, 0.8]}),
            True,
            None,
            id="dataframe",
        ),
        pytest.param(
            "some string result",
            False,
            "some string result",
            id="string",
        ),
    ],
)
def test_convert_leaderboard_safely(input_val, expect_models, expect_str):
    json_out, str_out = convert_leaderboard_safely(input_val)
    if expect_models:
        assert isinstance(json_out, dict)
        assert len(json_out["models"]) == 2
        assert json_out["test_metrics"] == {}
    else:
        assert isinstance(json_out, dict)
        assert "result" in json_out
    if expect_str:
        assert str_out == expect_str


def test_convert_leaderboard_safely_with_test_metrics():
    leaderboard = pd.DataFrame({"model": ["A"], "score": [0.9]})
    test_metrics = {"accuracy": 0.87, "f1_macro": 0.85}

    json_out, str_out = convert_leaderboard_safely(leaderboard, test_metrics)

    assert json_out["models"] == [{"model": "A", "score": 0.9}]
    assert json_out["test_metrics"] == test_metrics
    assert "### Test metrics" in str_out
    assert "**accuracy**: 0.87" in str_out
    assert "**f1_macro**: 0.85" in str_out


def test_convert_leaderboard_safely_includes_emissions():
    leaderboard = pd.DataFrame({"model": ["A"], "score": [0.9]})
    emissions = {"emissions_kg": 2e-06, "duration_seconds": 30.0}

    json_out, str_out = convert_leaderboard_safely(
        leaderboard, {"accuracy": 0.9}, emissions=emissions
    )

    assert json_out["emissions"] == emissions
    assert "### Emissions" in str_out
    assert "**emissions_kg**: 2e-06" in str_out
    assert "**duration_seconds**: 30.0" in str_out


def test_convert_leaderboard_safely_emissions_default_empty():
    # No emissions tracked -> key present but empty; no markdown section.
    json_out, str_out = convert_leaderboard_safely(
        pd.DataFrame({"model": ["A"], "score": [0.9]}), {}
    )
    assert json_out["emissions"] == {}
    assert "### Emissions" not in str_out


# ---------------------------------------------------------------------------
# serialize_and_zip_predictor
# ---------------------------------------------------------------------------


def test_serialize_and_zip_creates_zip(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    zip_path = serialize_and_zip_predictor({"model": True}, model_dir, tmp_path)
    assert zip_path.exists()
    assert zip_path.suffix == ".zip"
    assert zipfile.is_zipfile(zip_path)


def test_serialize_and_zip_contains_pickle(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    zip_path = serialize_and_zip_predictor({"foo": "bar"}, model_dir, tmp_path)
    with zipfile.ZipFile(zip_path) as zf:
        assert "predictor.pkl" in zf.namelist()


def test_serialize_and_zip_contains_text_feature_mapping(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    zip_path = serialize_and_zip_predictor({"foo": "bar"}, model_dir, tmp_path)
    with zipfile.ZipFile(zip_path) as zf:
        assert "text_feature_mapping.json" in zf.namelist()
        with zf.open("text_feature_mapping.json") as f:
            data = json.load(f)
        assert data == {"ngram_features": {}, "multimodal_text_model_dirs": []}


def test_serialize_and_zip_multilabel_writes_metadata(tmp_path):
    wrapper = MultilabelTabularPredictor(
        labels=["spam", "urgent"],
        predictors={"spam": {}, "urgent": {}},
        predictor_dirs={"spam": "labels/label_0", "urgent": "labels/label_1"},
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    zip_path = serialize_and_zip_predictor(wrapper, model_dir, tmp_path)

    metadata = json.loads((model_dir / "multilabel_metadata.json").read_text())
    assert metadata["task_type"] == "tabular_multilabel"
    assert metadata["labels"] == ["spam", "urgent"]
    assert metadata["predictor_dirs"] == {
        "spam": "labels/label_0",
        "urgent": "labels/label_1",
    }
    # The sidecar points consumers at the in-zip loading recipe.
    assert "tabular_deployment_instructions.md" in metadata["note"]
    # The sidecar ships inside the uploaded zip, next to the wrapper pickle.
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    assert "multilabel_metadata.json" in names
    assert "predictor.pkl" in names


# ---------------------------------------------------------------------------
# deployment instructions (multi-label aware rendering)
# ---------------------------------------------------------------------------


def _render_instructions_or_skip(**kwargs) -> str:
    """Render the deployment-instructions template, or skip the test.

    The template lives under JINJAPATH (set in CI and the local .env); when
    it cannot be loaded the service degrades to a fallback string and the
    content assertions below would be meaningless.
    """
    rendered = deployment_instructions(**kwargs)
    if rendered.startswith("No instructions"):
        pytest.skip("prompt templates not available (JINJAPATH)")
    return rendered


def test_deployment_instructions_multilabel_leads_with_recipe():
    doc = _render_instructions_or_skip(multilabel=True)

    assert "Multi-label model - Loading" in doc
    assert "multilabel_metadata.json" in doc
    # The generic single-predictor snippet does not appear for multilabel
    # models — loading it would not work for them.
    assert "## Tabular model - Loading" not in doc
    # The per-label recipe comes before the (shared) deployment section.
    assert doc.index("Multi-label model - Loading") < doc.index(
        "Tabular model - Deployment"
    )
    assert "apply to each per-label sub-predictor" in doc


def test_deployment_instructions_default_keeps_generic_and_reference():
    doc = _render_instructions_or_skip()

    # Generic rendering: single-predictor loading first, then the multi-label
    # reference section for users of the static instructions endpoint.
    assert "## Tabular model - Loading" in doc
    assert "Multi-label models (task type `tabular_multilabel`)" in doc
    assert doc.index("Tabular model - Loading") < doc.index("Multi-label models")
    assert "Multi-label model - Loading" not in doc.split("Multi-label models")[0]


def test_serialize_and_zip_multilabel_instructions_lead_with_recipe(tmp_path):
    _render_instructions_or_skip(multilabel=True)  # skip when no templates

    wrapper = MultilabelTabularPredictor(
        labels=["spam", "urgent"],
        predictors={"spam": {}, "urgent": {}},
        predictor_dirs={"spam": "labels/label_0", "urgent": "labels/label_1"},
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    serialize_and_zip_predictor(wrapper, model_dir, tmp_path)

    instructions = (model_dir / "tabular_deployment_instructions.md").read_text()
    assert "Multi-label model - Loading" in instructions
    assert "## Tabular model - Loading" not in instructions
    # The same file ships inside the uploaded zip.
    with zipfile.ZipFile(tmp_path / "automl_predictor.zip") as zf:
        assert "tabular_deployment_instructions.md" in zf.namelist()


def test_serialize_and_zip_generic_instructions_stay_default(tmp_path):
    _render_instructions_or_skip()  # skip when no templates

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    serialize_and_zip_predictor({"foo": "bar"}, model_dir, tmp_path)

    instructions = (model_dir / "tabular_deployment_instructions.md").read_text()
    assert "## Tabular model - Loading" in instructions
    assert "Multi-label model - Loading" not in instructions


def test_build_upload_payload_renders_task_specific_instructions(monkeypatch):
    """The AutoDW upload's deployment_instructions field is multilabel-first
    for multilabel models and the generic rendering for everything else."""
    calls: list[bool] = []

    def _recorder(multilabel=False):
        calls.append(multilabel)
        return "instructions"

    monkeypatch.setattr(
        "app.tabular_automl.services.deployment_instructions", _recorder
    )

    _, multilabel_payload = build_upload_payload(
        "ds1", "v1", {}, "tabular_multilabel", {"models": []}
    )
    _, generic_payload = build_upload_payload(
        "ds1", "v1", {}, "tabular_classification", {"models": []}
    )

    assert calls == [True, False]
    assert multilabel_payload["deployment_instructions"] == "instructions"
    assert generic_payload["deployment_instructions"] == "instructions"


# ---------------------------------------------------------------------------
# extract_text_feature_mapping
# ---------------------------------------------------------------------------


class _FakeNgramGenerator:
    """Stand-in matching AutoGluon's TextNgramFeatureGenerator surface."""

    def __init__(self):
        vec = CountVectorizer(ngram_range=(1, 1))
        vec.fit(["alpha beta gamma", "beta gamma delta"])
        self.vectorizer_features = ["__nlp__"]
        self.vectorizers = [vec]


def _build_fake_predictor_with_ngrams():
    class TextNgramFeatureGenerator(_FakeNgramGenerator):
        pass

    class FakeBulk:
        generators = [[TextNgramFeatureGenerator()]]

    class FakeLearner:
        feature_generator = FakeBulk()

    class FakePredictor:
        _learner = FakeLearner()

    return FakePredictor()


def test_extract_text_feature_mapping_empty(tmp_path):
    out = extract_text_feature_mapping(object(), tmp_path)
    assert out == {"ngram_features": {}, "multimodal_text_model_dirs": []}


def test_extract_text_feature_mapping_picks_up_ngram_vocab(tmp_path):
    predictor = _build_fake_predictor_with_ngrams()
    out = extract_text_feature_mapping(predictor, tmp_path)
    assert "__nlp__" in out["ngram_features"]
    vocab = out["ngram_features"]["__nlp__"]["vocabulary"]
    assert "alpha" in vocab
    assert "delta" in vocab
    assert out["ngram_features"]["__nlp__"]["feature_names"]
    assert out["multimodal_text_model_dirs"] == []


def test_extract_text_feature_mapping_picks_up_multimodal_dirs(tmp_path):
    model_root = tmp_path / "TextDistilBERT"
    model_root.mkdir(parents=True)
    (model_root / "tokenizer.json").write_text("{}")
    (model_root / "vocab.txt").write_text("a\nb\n")

    out = extract_text_feature_mapping(object(), tmp_path)
    assert out["ngram_features"] == {}
    assert "TextDistilBERT" in out["multimodal_text_model_dirs"]


def test_extract_text_feature_mapping_resilient_to_predictor_errors(tmp_path):
    class BoomPredictor:
        @property
        def _learner(self):
            raise RuntimeError("boom")

    out = extract_text_feature_mapping(BoomPredictor(), tmp_path)
    assert out == {"ngram_features": {}, "multimodal_text_model_dirs": []}


@pytest.mark.parametrize(
    "predictor, model_path_factory",
    [
        pytest.param(
            None,
            lambda tmp: (tmp / "model").mkdir() or tmp / "model",
            id="none_predictor",
        ),
        pytest.param(
            MagicMock, lambda tmp: tmp / "does_not_exist", id="missing_model_path"
        ),
    ],
)
def test_serialize_and_zip_raises_validation_error(
    tmp_path, predictor, model_path_factory
):
    model_path = model_path_factory(tmp_path)
    pred = predictor() if isinstance(predictor, type) else predictor
    with pytest.raises(AutoMLValidationError):
        serialize_and_zip_predictor(pred, model_path, tmp_path)


# ---------------------------------------------------------------------------
# build_upload_payload
# ---------------------------------------------------------------------------


def test_build_upload_payload_returns_tuple():
    model_id, data = build_upload_payload(
        dataset_id="ds-123",
        dataset_version="v2",
        metadata={},
        task_type="tabular_classification",
        leaderboard_json=[{"model": "A", "score": 0.9}],
    )
    assert isinstance(model_id, str)
    assert model_id.startswith("automl_ds-123_")
    assert data["model_id"] == model_id
    assert data["framework"] == "sklearn"
    assert data["model_type"] == "tabular_classification"
    assert "leaderboard" in data


def test_build_upload_payload_without_version():
    _, data = build_upload_payload(
        dataset_id="ds-456",
        dataset_version=None,
        metadata={"version": "v3"},
        task_type="tabular_regression",
        leaderboard_json={},
    )
    assert data["training_dataset_version"] == "v3"


def test_build_upload_payload_includes_deployment_instructions(monkeypatch):
    from app.tabular_automl import services as svc

    monkeypatch.setattr(
        svc, "deployment_instructions", lambda multilabel=False: "deploy me"
    )
    _, data = build_upload_payload(
        dataset_id="ds-789",
        dataset_version="v1",
        metadata={},
        task_type="tabular_classification",
        leaderboard_json=[],
    )
    assert data.get("deployment_instructions") == "deploy me"


@pytest.mark.parametrize(
    "kwargs, expected_exc",
    [
        pytest.param(
            dict(
                dataset_id="", task_type="tabular_classification", leaderboard_json=[]
            ),
            AutoMLValidationError,
            id="empty_dataset_id",
        ),
        pytest.param(
            dict(
                dataset_id=None, task_type="tabular_classification", leaderboard_json=[]
            ),  # type: ignore[arg-type]
            AutoMLValidationError,
            id="none_dataset_id",
        ),
        pytest.param(
            dict(dataset_id="ds-1", task_type="", leaderboard_json=[]),
            AutoMLValidationError,
            id="empty_task_type",
        ),
        pytest.param(
            dict(
                dataset_id="ds-1",
                task_type="tabular_classification",
                leaderboard_json=type("Bad", (), {"__str__": lambda s: "bad"})(),
            ),
            AutoMLSerializationError,
            id="non_serializable_leaderboard",
        ),
    ],
)
def test_build_upload_payload_raises(kwargs, expected_exc):
    with pytest.raises(expected_exc):
        build_upload_payload(
            dataset_version="v1",
            metadata={},
            **kwargs,
        )


# ---------------------------------------------------------------------------
# extract_tabular_metrics_for_autodw
# ---------------------------------------------------------------------------


def test_extract_tabular_metrics_from_leaderboard_best_row():
    leaderboard = pd.DataFrame(
        [
            {"model": "WeightedEnsemble_L2", "score_val": 0.91, "score_test": 0.88},
            {"model": "LightGBM", "score_val": 0.85, "score_test": 0.83},
        ]
    )
    metrics, algorithm = extract_tabular_metrics_for_autodw(leaderboard)
    assert metrics == {"train_acc": None, "val_acc": 0.91, "test_acc": 0.88}
    assert algorithm == "WeightedEnsemble_L2"


def test_extract_tabular_metrics_includes_train_accuracy():
    leaderboard = pd.DataFrame(
        [{"model": "WeightedEnsemble_L2", "score_val": 0.91, "score_test": 0.88}]
    )
    metrics, _ = extract_tabular_metrics_for_autodw(leaderboard, train_acc=0.97)
    assert metrics["train_acc"] == pytest.approx(0.97)


def test_extract_tabular_metrics_falls_back_to_test_metrics_accuracy():
    leaderboard = pd.DataFrame(
        [{"model": "XGBoost", "score_val": 0.8}]  # no score_test column
    )
    metrics, algorithm = extract_tabular_metrics_for_autodw(
        leaderboard, {"accuracy": 0.77, "f1_macro": 0.75}
    )
    assert metrics == {"train_acc": None, "val_acc": 0.8, "test_acc": 0.77}
    assert algorithm == "XGBoost"


def test_extract_tabular_metrics_missing_values_degrade_to_none():
    leaderboard = pd.DataFrame([{"model": "RF", "score_val": None}])
    metrics, algorithm = extract_tabular_metrics_for_autodw(leaderboard)
    assert metrics == {"train_acc": None, "val_acc": None, "test_acc": None}
    assert algorithm == "RF"


def test_extract_tabular_metrics_empty_leaderboard():
    metrics, algorithm = extract_tabular_metrics_for_autodw(pd.DataFrame())
    assert metrics == {"train_acc": None, "val_acc": None, "test_acc": None}
    assert algorithm is None


def test_extract_tabular_metrics_numpy_scalars():
    # pandas row dicts carry numpy scalars; they must survive float conversion.
    leaderboard = pd.DataFrame(
        [{"model": "CatBoost", "score_val": 0.5, "score_test": 0.4}]
    )
    metrics, _ = extract_tabular_metrics_for_autodw(leaderboard)
    assert metrics["val_acc"] == 0.5
    assert metrics["test_acc"] == 0.4
    assert all(isinstance(v, float) for k, v in metrics.items() if k != "train_acc")


def test_extract_tabular_metrics_multilabel_means_per_label():
    # Multilabel leaderboards: one AutoGluon board per label with a leading
    # "label" column — val/test scores are per-label best-row means.
    leaderboard = pd.DataFrame(
        {
            "label": ["spam", "spam", "urgent", "urgent"],
            "model": ["BestSpam", "SecondSpam", "BestUrgent", "SecondUrgent"],
            "score_val": [0.9, 0.8, 0.7, 0.6],
            "score_test": [0.8, 0.7, 0.6, 0.5],
        }
    )
    metrics, algorithm = extract_tabular_metrics_for_autodw(leaderboard, train_acc=0.95)
    assert metrics["val_acc"] == pytest.approx((0.9 + 0.7) / 2)
    assert metrics["test_acc"] == pytest.approx((0.8 + 0.6) / 2)
    assert metrics["train_acc"] == pytest.approx(0.95)
    # Best model of the best-scoring label.
    assert algorithm == "BestSpam"


def test_extract_tabular_metrics_multilabel_falls_back_to_hamming():
    leaderboard = pd.DataFrame(
        {
            "label": ["spam", "urgent"],
            "model": ["BestSpam", "BestUrgent"],
            "score_val": [0.9, 0.7],
        }
    )
    metrics, _ = extract_tabular_metrics_for_autodw(
        leaderboard, {"hamming_accuracy": 0.75}
    )
    # No AutoGluon test scores -> engine-computed hamming accuracy.
    assert metrics["test_acc"] == pytest.approx(0.75)
    assert metrics["val_acc"] == pytest.approx(0.8)
    assert metrics["train_acc"] is None


def test_build_upload_payload_forwards_tabular_metrics():
    metrics = {"train_acc": 0.97, "val_acc": 0.91, "test_acc": 0.88}
    _, data = build_upload_payload(
        "ds1",
        "v1",
        {},
        "tabular_classification",
        {"models": []},
        metrics=metrics,
        algorithm="WeightedEnsemble_L2",
    )
    assert data["training_accuracy"] == pytest.approx(0.97)
    assert data["validation_accuracy"] == pytest.approx(0.91)
    assert data["test_accuracy"] == pytest.approx(0.88)
    assert data["algorithm"] == "WeightedEnsemble_L2"
