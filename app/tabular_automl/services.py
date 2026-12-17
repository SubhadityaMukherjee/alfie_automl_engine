"""Service layer for tabular AutoML workflows.

Wraps the AutoGluon trainer with validation, leaderboard conversion, artifact
packaging, and the instruction templates, and re-exports the shared AutoDW
helpers so the orchestrator has one import surface.
"""

import json
import logging
import os
import pickle
import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

from app.core.exceptions import (
    AutoMLConfigError,
    AutoMLDataError,
    AutoMLRuntimeError,
    AutoMLSerializationError,
    AutoMLValidationError,
)
from app.core.service_helpers import (  # noqa: F401 – re-exported for router
    build_upload_payload as _core_build_upload_payload,
    download_dataset as _core_download_dataset,
    fetch_dataset_metadata,
    resolve_download_url,
    upload_model,
)
from app.core.utils import jinja_environment, render_template
from app.ml_engine.model import SUPPORTED_TABULAR_TASK_TYPES
from app.ml_engine.trainer import (
    AutoGluonTrainer,
    MultilabelTabularPredictor,
    parse_target_columns,
)

logger = logging.getLogger(__name__)


UPLOAD_ROOT = Path("uploaded_data")
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

SUPPORTED_FILE_TYPES = {"csv", "tsv", "parquet"}

_TABLE_MEMBER_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".pq", ".json"}


def _first_table_member(member_names: list[str]) -> str | None:
    """Return the first ZIP member that looks like a tabular file, if any."""
    for name in member_names:
        if name.endswith("/"):
            continue
        if "__MACOSX" in name:
            continue
        base = name.rsplit("/", 1)[-1]
        if base.startswith("."):
            continue
        if Path(name).suffix.lower() in _TABLE_MEMBER_SUFFIXES:
            return name
    return None


def _load_table_by_suffix(suffix: str, source: Path | BytesIO) -> pd.DataFrame:
    """Load a table from a path or file-like object by its suffix."""
    if suffix in [".csv"]:
        logging.debug("csv file loaded")
        return pd.read_csv(source)
    if suffix in [".tsv"]:
        logging.debug("tsv file loaded")
        return pd.read_csv(source, sep="\t")
    if suffix in [".xlsx"]:
        logging.debug("excel file loaded")
        return pd.read_excel(source)
    if suffix in [".parquet", ".pq"]:
        logging.debug("Parquet file loaded")
        return pd.read_parquet(source)
    if suffix in [".json"]:
        logging.debug("Json file loaded")
        return pd.read_json(source)
    # Fallback: try csv to keep previous behavior
    return pd.read_csv(source)


def _load_table_from_zip(file_path: Path) -> pd.DataFrame:
    """Load the first tabular file inside a ZIP archive.

    AutoDW returns split downloads (and some folder datasets) as ZIP bytes even
    when metadata reports ``file_type=csv`` / a ``.csv`` ``original_filename``.
    Detect that case by content, not by extension.
    """
    with zipfile.ZipFile(file_path) as archive:
        member = _first_table_member(archive.namelist())
        if member is None:
            raise AutoMLDataError(
                f"ZIP archive contains no tabular files (.csv/.tsv/.parquet/...): {file_path}"
            )
        logger.info(
            "Loading tabular member '%s' from ZIP archive %s", member, file_path
        )
        suffix = Path(member).suffix.lower()
        with archive.open(member) as handle:
            payload = BytesIO(handle.read())
        return _load_table_by_suffix(suffix, payload)


def load_table(file_path: Path) -> pd.DataFrame:
    """Load a table file into a DataFrame based on file extension.

    Also accepts ZIP archives that wrap a single tabular file (AutoDW split
    downloads), regardless of whether the on-disk name ends in ``.zip``.
    """
    if not file_path.exists():
        raise AutoMLDataError(f"File not found: {file_path}")

    if not file_path.is_file():
        raise AutoMLDataError(f"Path is not a file: {file_path}")

    try:
        # OOXML formats (.xlsx/…) are ZIP containers themselves — only sniff
        # for a wrapped table when the name does not already say spreadsheet.
        suffix = file_path.suffix.lower()
        if suffix not in (".xlsx", ".xlsm", ".xlsb") and zipfile.is_zipfile(file_path):
            return _load_table_from_zip(file_path)
        return _load_table_by_suffix(suffix, file_path)
    except pd.errors.EmptyDataError:
        logging.error(f"File is empty: {file_path}")
        raise AutoMLDataError(f"File is empty: {file_path}") from None
    except pd.errors.ParserError as e:
        logging.error(f"Failed to parse file {file_path}: {e}")
        raise AutoMLDataError(f"Failed to parse file: {e}") from e
    except AutoMLDataError:
        raise
    except Exception as e:
        logging.error(f"Unexpected error loading table from {file_path}: {e}")
        raise AutoMLRuntimeError(f"Failed to load table: {e}") from e


def validate_tabular_inputs(
    train_path: Path,
    target_column_name: str,
    time_stamp_column_name: str | None = None,
    task_type: str = "tabular_classification",
) -> str | None:
    """Validate required columns and task type for tabular training.

    ``target_column_name`` stays a comma-separated *string* on the wire (the
    endpoint never receives a list); it is parsed here purely for
    validation. Multi-label training (``task_type='tabular_multilabel'``)
    requires at least two comma-separated columns, and a comma-separated
    list is rejected for every other task type.
    """

    if not train_path.exists():
        logger.error(f"Training file not found: {train_path}")
        return f"Training file not found: {train_path}"

    if not target_column_name or not isinstance(target_column_name, str):
        logger.error("target_column_name must be a non-empty string")
        return "target_column_name must be a non-empty string"

    if task_type not in SUPPORTED_TABULAR_TASK_TYPES:
        logger.error(f"Invalid task type {task_type}")
        return f"Invalid task_type '{task_type}'. Must be one of: {SUPPORTED_TABULAR_TASK_TYPES}"

    try:
        train_df = load_table(train_path)
    except AutoMLDataError as e:
        logging.error(f"Training file not found: {e}")
        return f"Training file not found: {e}"
    except Exception as e:
        logging.error(f"Unexpected error reading training data: {e}")
        return f"Unexpected error reading training data: {e}"

    if train_df.empty:
        logger.error("Training dataframe is empty")
        return "Training dataframe is empty"

    target_columns = parse_target_columns(target_column_name)
    if not target_columns:
        logger.error("target_column_name must contain at least one column name")
        return "target_column_name must contain at least one column name"

    if task_type == "tabular_multilabel" and len(target_columns) < 2:
        message = (
            "task_type 'tabular_multilabel' requires at least two "
            "comma-separated target columns in target_column_name"
        )
        logger.error(message)
        return message

    if task_type != "tabular_multilabel" and len(target_columns) > 1:
        message = (
            "Multiple comma-separated target columns are only supported with "
            "task_type 'tabular_multilabel'"
        )
        logger.error(message)
        return message

    missing_columns = [
        column for column in target_columns if column not in train_df.columns
    ]
    if missing_columns:
        available_columns = ", ".join(train_df.columns.tolist())
        if len(missing_columns) == 1:
            logger.error(
                f"Target column '{missing_columns[0]}' not found. "
                f"Available columns: {available_columns}"
            )
            return (
                f"Target column '{missing_columns[0]}' not found. "
                f"Available columns: {available_columns}"
            )
        logger.error(
            f"Target columns {missing_columns} not found. "
            f"Available columns: {available_columns}"
        )
        return (
            f"Target columns {missing_columns} not found. "
            f"Available columns: {available_columns}"
        )

    if time_stamp_column_name and time_stamp_column_name not in train_df.columns:
        available_columns = ", ".join(train_df.columns.tolist())
        logger.error(
            f"Timestamp column '{time_stamp_column_name}' not found. Available columns: {available_columns}"
        )
        return f"Timestamp column '{time_stamp_column_name}' not found. Available columns: {available_columns}"

    return None


def convert_leaderboard_safely(
    leaderboard,
    test_metrics: dict[str, float] | None = None,
    emissions: dict | None = None,
) -> tuple[dict, str]:
    """Turn a leaderboard into a JSON-ready structure plus a markdown string.

    DataFrames become ``{"models": [...], "test_metrics": {...}, "emissions": {...}}``
    plus a markdown table; when test metrics were computed a "Test metrics" section
    is appended to the markdown, and when emissions were tracked an
    "Emissions" section follows. Anything else falls back to its plain string
    form.
    """
    test_metrics = test_metrics or {}
    if isinstance(leaderboard, pd.DataFrame):
        leaderboard_json: dict = {
            "models": leaderboard.to_dict(orient="records"),
            "test_metrics": test_metrics,
            "emissions": emissions or {},
        }
        leaderboard_str = str(leaderboard.to_markdown())
        if test_metrics:
            metrics_md = "\n".join(
                f"- **{name}**: {value:.6g}"
                for name, value in sorted(test_metrics.items())
            )
            leaderboard_str = f"{leaderboard_str}\n\n### Test metrics\n\n{metrics_md}"
        if emissions:
            emissions_md = "\n".join(
                f"- **{name}**: {value}" for name, value in sorted(emissions.items())
            )
            leaderboard_str = f"{leaderboard_str}\n\n### Emissions\n\n{emissions_md}"
    else:
        leaderboard_json = {"result": str(leaderboard)}
        leaderboard_str = str(leaderboard)
    return leaderboard_json, leaderboard_str


def download_dataset(download_url: str, dest_path: Path) -> None:
    """Stream-download a dataset file to dest_path."""
    _core_download_dataset(download_url, dest_path)


def train_automl(
    dataset_path: Path,
    save_model_path: Path,
    target_column_name: str,
    task_type: str,
    time_budget: int,
    num_cpus: int | str = "auto",
    num_gpus: int | str = "auto",
):
    """Train an AutoML model and return (leaderboard, predictor, test_metrics, train_acc)."""

    if not target_column_name or not isinstance(target_column_name, str):
        raise AutoMLDataError("target_column_name must be a non-empty string")

    if not isinstance(time_budget, int) or time_budget <= 0:
        raise AutoMLConfigError("time_budget must be a positive integer")

    try:
        os.makedirs(save_model_path, exist_ok=True)
    except OSError as e:
        logger.error(f"Failed to create model directory {save_model_path}: {e}")
        raise AutoMLRuntimeError(f"Failed to create model directory: {e}") from e

    try:
        trainer = AutoGluonTrainer(save_model_path=save_model_path)
    except AutoMLConfigError as e:
        logger.error(f"Failed to initialize AutoML trainer: {e}")
        raise AutoMLRuntimeError(f"Failed to initialize trainer: {e}") from e

    try:
        train_df = load_table(dataset_path)
    except AutoMLDataError as e:
        logger.error(f"Failed to load training data: {e}")
        raise AutoMLRuntimeError(f"Failed to load training data: {e}") from e

    try:
        return trainer.train(
            train_df=train_df,
            test_df=None,
            target_column=target_column_name,
            time_limit=int(time_budget),
            num_cpus=num_cpus,
            num_gpus=num_gpus,
        )
    except AutoMLValidationError as e:
        logger.error(f"Training validation error: {e}")
        raise
    except AutoMLRuntimeError as e:
        logger.error(f"Training runtime error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during training: {e}")
        raise AutoMLRuntimeError(f"Unexpected error during training: {e}") from e


def deployment_instructions(multilabel: bool = False) -> str:
    """Return the deployment instructions from a markdown file.

    With ``multilabel=True`` the template renders the multi-label loading
    recipe first (per-label predictor directories + ``multilabel_metadata.json``)
    instead of the single-predictor snippet, which does not apply to
    multi-label models. Used for the in-zip instructions file and the AutoDW
    upload payload of multi-label fits; the static ``/deployment_instructions/``
    endpoint renders the default (both sections).
    """
    if jinja_environment is not None:
        try:
            return render_template(
                jinja_environment,
                "tabular_deployment_instructions.md",
                multilabel=multilabel,
            )
        except Exception as e:
            logger.error(f"Failed to render deployment instructions: {e}")
            return "No instructions available"
    else:
        logger.warning("jinja_environment is None, returning default instructions")
        return "No instructions found"


def tabular_data_instructions() -> str:
    """Return the instructions from what kind of data is accepted by the tabular AutoML engine"""
    if jinja_environment is not None:
        try:
            return render_template(jinja_environment, "tabular_accepted_format.md")
        except Exception as e:
            logger.error(f"Failed to render accepted format instructions: {e}")
            return "No accepted format instructions available"
    else:
        logger.warning("jinja_environment is None, returning default formats")
        return "Ask the agent for help"


_MULTIMODAL_TOKENIZER_MARKERS = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "vocab.json",
        "spiece.model",
        "special_tokens_map.json",
    }
)


def extract_text_feature_mapping(predictor, save_model_path: Path) -> dict:
    """Extract text-feature mappings from a fitted AutoGluon ``TabularPredictor``.

    Captures both text-handling paths AutoGluon may take:

      * ``ngram_features``: word/n-gram -> column-index vocabulary pulled from any
        ``TextNgramFeatureGenerator`` in the default tabular feature pipeline.
      * ``multimodal_text_model_dirs``: relative paths under ``save_model_path``
        that contain transformer tokenizer artifacts (``tokenizer.json`` etc.),
        indicating deep-embedding text models. The tokenizer vocab files for
        those models are already part of the saved artifacts and ship inside
        the zip; this entry just points consumers at them.

    Returns a dict with both keys always present (empty when the corresponding
    path was not used) so callers can rely on JSON serialization succeeding.
    """
    mapping: dict = {
        "ngram_features": {},
        "multimodal_text_model_dirs": [],
    }
    try:
        mapping["ngram_features"] = _extract_ngram_vocab(predictor)
    except Exception as e:
        logger.warning(f"Failed to extract n-gram text vocabulary: {e}")
    try:
        mapping["multimodal_text_model_dirs"] = _scan_multimodal_tokenizer_dirs(
            save_model_path
        )
    except Exception as e:
        logger.warning(f"Failed to scan multimodal text-model artifacts: {e}")
    return mapping


def _get_feature_generator(predictor):
    """Return the fitted feature generator, or ``None`` if it cannot be reached.

    AutoGluon 1.x exposes the generator on the ``Learner`` (``predictor._learner``)
    rather than on the public ``TabularPredictor`` surface. ``_learner`` is
    private but stable across the 1.x line; we guard defensively so a future
    restructure degrades to a warning instead of breaking training.
    """
    learner = getattr(predictor, "_learner", None)
    if learner is None:
        return None
    return getattr(learner, "feature_generator", None)


def _find_ngram_generators(root) -> list:
    """Depth-first walk of a feature-generator pipeline, collecting n-gram generators."""
    found: list = []
    visited: set[int] = set()

    def _walk(node) -> None:
        if node is None:
            return
        node_id = id(node)
        if node_id in visited:
            return
        visited.add(node_id)

        if type(node).__name__ == "TextNgramFeatureGenerator":
            found.append(node)

        for attr in (
            "generators",
            "feature_generators",
            "pre_generators",
            "post_generators",
        ):
            sub = getattr(node, attr, None)
            if not sub:
                continue
            if isinstance(sub, (list, tuple)):
                for group in sub:
                    items = group if isinstance(group, (list, tuple)) else [group]
                    for item in items:
                        _walk(item)

    _walk(root)
    return found


def _json_safe_vocab(vocab) -> dict[str, int]:
    """Convert a sklearn ``vocabulary_`` mapping to plain JSON-serializable types.

    Vectorizers often store ``numpy.int64`` indices; those break ``json.dump``
    mid-write and can leave a truncated ``text_feature_mapping.json`` that still
    gets packaged into ``automl_predictor.zip``.
    """
    if not vocab:
        return {}
    safe: dict[str, int] = {}
    for key, value in dict(vocab).items():
        safe[str(key)] = int(value)
    return safe


def _extract_ngram_vocab(predictor) -> dict:
    """Pull word/n-gram -> column-index vocabularies out of any fitted n-gram generators."""
    feature_generator = _get_feature_generator(predictor)
    if feature_generator is None:
        logger.info(
            "No feature_generator accessible on predictor; skipping n-gram vocab extraction"
        )
        return {}

    ngram_gens = _find_ngram_generators(feature_generator)
    if not ngram_gens:
        logger.info(
            "No TextNgramFeatureGenerator found — text was either dropped, "
            "deep-embedded via multimodal, or no text columns were present"
        )
        return {}

    out: dict = {}
    for ngram_gen in ngram_gens:
        feature_names = list(getattr(ngram_gen, "vectorizer_features", []) or [])
        vectorizers = list(getattr(ngram_gen, "vectorizers", []) or [])
        for feat_name, vectorizer in zip(feature_names, vectorizers):
            vocab = getattr(vectorizer, "vocabulary_", None)
            try:
                vocab_features = [
                    str(name) for name in vectorizer.get_feature_names_out()
                ]
            except Exception:
                vocab_features = []
            out[str(feat_name)] = {
                "vocabulary": _json_safe_vocab(vocab),
                "feature_names": vocab_features,
            }
    return out


def _write_json_atomic(mapping: dict, mapping_path: Path) -> None:
    """Serialize ``mapping`` to JSON, validate it, then atomically replace ``mapping_path``.

    Builds the full payload in memory first so a serialization failure never
    leaves a half-written sidecar next to the predictor (which
    ``shutil.make_archive`` would otherwise zip into ``automl_predictor.zip``).
    Used for the text-feature mapping sidecar and for the multilabel metadata.
    """
    payload = json.dumps(mapping, indent=2, sort_keys=True, ensure_ascii=False)
    # Round-trip before touching disk so consumers never see invalid JSON.
    json.loads(payload)

    tmp_path = mapping_path.with_suffix(mapping_path.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, mapping_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Confirm the on-disk sidecar is complete before the zip step.
    with open(mapping_path, encoding="utf-8") as handle:
        json.load(handle)


def _scan_multimodal_tokenizer_dirs(save_model_path: Path) -> list:
    """List relative paths under ``save_model_path`` containing tokenizer artifacts."""
    if not save_model_path.exists() or not save_model_path.is_dir():
        return []
    hits: set[str] = set()
    for candidate in save_model_path.rglob("*"):
        if not candidate.is_file():
            continue
        if candidate.name in _MULTIMODAL_TOKENIZER_MARKERS:
            rel = candidate.parent.relative_to(save_model_path)
            hits.add(str(rel))
    return sorted(hits)


def serialize_and_zip_predictor(
    predictor, save_model_path: Path, tmp_path: Path
) -> Path:
    """Pickle the predictor and zip the model directory. Returns the zip path."""

    if predictor is None:
        raise AutoMLValidationError("predictor cannot be None")

    if not save_model_path.exists():
        raise AutoMLValidationError(
            f"save_model_path does not exist: {save_model_path}"
        )

    predictor_path = save_model_path / "predictor.pkl"

    try:
        with open(predictor_path, "wb") as f:
            pickle.dump(predictor, f)
        logger.debug(f"Predictor serialized to {predictor_path}")
    except IOError as e:
        logger.error(f"Failed to write predictor pickle: {e}")
        raise AutoMLSerializationError(f"Failed to serialize predictor: {e}") from e
    except pickle.PicklingError as e:
        logger.error(f"Failed to pickle predictor: {e}")
        raise AutoMLSerializationError(f"Failed to pickle predictor: {e}") from e

    # Multilabel fits: ship a JSON sidecar describing the per-label
    # sub-predictor directories, so consumers can load each one as a plain
    # AutoGluon TabularPredictor without needing this engine's code.
    if isinstance(predictor, MultilabelTabularPredictor):
        metadata_path = save_model_path / "multilabel_metadata.json"
        try:
            _write_json_atomic(predictor.to_metadata(), metadata_path)
            logger.debug(f"Multilabel metadata written to {metadata_path}")
        except Exception as e:
            logger.warning(
                f"Failed to write multilabel metadata (omitted from zip): {e}"
            )

    try:
        instructions_path = save_model_path / "tabular_deployment_instructions.md"
        # Multi-label zips lead with the per-label loading recipe — the
        # generic single-predictor snippet does not apply to them.
        with open(instructions_path, "w") as f:
            f.write(
                deployment_instructions(
                    multilabel=isinstance(predictor, MultilabelTabularPredictor)
                )
            )
        logger.debug(f"Deployment instructions written to {instructions_path}")
    except Exception as e:
        logger.debug(f"No deployment_instructions found, {e}")

    mapping_path = save_model_path / "text_feature_mapping.json"
    try:
        mapping = extract_text_feature_mapping(predictor, save_model_path)
        _write_json_atomic(mapping, mapping_path)
        logger.debug(
            "Text feature mapping written to %s (%s bytes)",
            mapping_path,
            mapping_path.stat().st_size,
        )
    except Exception as e:
        # Never ship a truncated/invalid sidecar inside automl_predictor.zip.
        if mapping_path.exists():
            try:
                mapping_path.unlink()
            except OSError:
                pass
        logger.warning("Failed to write text feature mapping (omitted from zip): %s", e)

    zip_path = tmp_path / "automl_predictor.zip"

    try:
        base_name = str(zip_path).replace(".zip", "")
        shutil.make_archive(
            base_name=base_name,
            format="zip",
            root_dir=save_model_path,
        )
        logger.debug(f"Model zipped to {zip_path}")
    except Exception as e:
        logger.error(f"Failed to create zip archive: {e}")
        raise AutoMLSerializationError(f"Failed to zip model: {e}") from e

    if not zip_path.exists():
        raise AutoMLSerializationError(f"Zip file was not created at {zip_path}")

    return zip_path


def build_upload_payload(
    dataset_id: str,
    dataset_version: str | None,
    metadata: dict,
    task_type: str,
    leaderboard_json: list | dict,
    metrics: dict | None = None,
    algorithm: str | None = None,
    emissions: dict | None = None,
) -> tuple[str, dict]:
    """Return (model_id, form_data_dict) for the AutoDW upload request.

    For multi-label models the ``deployment_instructions`` form field carries
    the multi-label-first rendering, matching what the user finds inside the
    uploaded zip.
    """
    instructions = deployment_instructions(
        multilabel=(task_type == "tabular_multilabel")
    )
    extra = {}
    if isinstance(instructions, str):
        extra["deployment_instructions"] = instructions

    return _core_build_upload_payload(
        dataset_id,
        dataset_version,
        metadata,
        task_type,
        leaderboard_json,
        name=f"AutoML Model - {dataset_id}",
        description="AutoML trained model for tabular data",
        framework="sklearn",
        extra_fields=extra,
        metrics=metrics,
        algorithm=algorithm,
        emissions=emissions,
    )


def to_float_or_none(value) -> float | None:
    """Best-effort float conversion for AutoGluon / pandas scalar values."""
    try:
        if value is None:
            return None
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError):
        return None


def _column_scores(frame: pd.DataFrame, column: str) -> list[float | None]:
    """Best-effort float conversion of one leaderboard column (empty if absent)."""
    if column not in frame.columns:
        return []
    return [to_float_or_none(value) for value in frame[column]]


def _mean_or_none(values: list[float | None]) -> float | None:
    """Mean of the non-None entries, or None when there are none."""
    scores = [value for value in values if value is not None]
    return sum(scores) / len(scores) if scores else None


def _extract_multilabel_metrics_for_autodw(
    leaderboard: pd.DataFrame,
    test_metrics: dict[str, float] | None = None,
    train_acc: float | None = None,
) -> tuple[dict, str | None]:
    """Aggregate a multilabel (per-label) leaderboard into AutoDW fields.

    Multilabel leaderboards carry one AutoGluon board per label column under
    a leading ``label`` column. Each label's best row (boards are sorted
    best-first, like the single-label fit's ``iloc[0]``) contributes its
    scores; ``val_acc``/``test_acc`` are the means across labels,
    ``test_acc`` falling back to the engine-computed ``hamming_accuracy``.
    ``algorithm`` is the best model of the best-scoring label, and
    ``train_acc`` passes through (the trainer already reports the per-label
    mean). Missing values degrade to ``None`` — metadata extraction must
    never fail an upload.
    """
    test_metrics = test_metrics or {}
    per_label_best = leaderboard.groupby("label", sort=False).head(1)

    test_acc = _mean_or_none(_column_scores(per_label_best, "score_test"))
    if test_acc is None:
        test_acc = to_float_or_none(test_metrics.get("hamming_accuracy"))

    if "score_val" in per_label_best.columns:
        best_row = per_label_best.sort_values("score_val", ascending=False).iloc[0]
    else:
        best_row = per_label_best.iloc[0]
    algorithm = best_row.get("model")

    metrics: dict = {
        "train_acc": to_float_or_none(train_acc),
        "val_acc": _mean_or_none(_column_scores(per_label_best, "score_val")),
        "test_acc": test_acc,
    }
    return metrics, str(algorithm) if algorithm is not None else None


def extract_tabular_metrics_for_autodw(
    leaderboard,
    test_metrics: dict[str, float] | None = None,
    train_acc: float | None = None,
) -> tuple[dict, str | None]:
    """Pull best-row scores from an AutoGluon leaderboard for AutoDW fields.

    Returns ``(metrics, algorithm)`` where ``metrics`` uses the internal keys
    expected by ``build_upload_payload`` (``val_acc`` / ``test_acc`` /
    ``train_acc``) and ``algorithm`` is the best model's name. ``score_val``
    maps to the validation field, ``score_test`` to the test field (falling
    back to the engine's computed test ``accuracy`` when AutoGluon did not
    report a test score), and ``train_acc`` is the best model's accuracy on
    its own training data. Multilabel leaderboards (a per-label board with a
    ``label`` column) are aggregated by
    ``_extract_multilabel_metrics_for_autodw``. Missing values degrade to
    ``None`` — metadata extraction must never fail an upload.
    """
    best_row: dict = {}
    if isinstance(leaderboard, pd.DataFrame) and not leaderboard.empty:
        if "label" in leaderboard.columns:
            return _extract_multilabel_metrics_for_autodw(
                leaderboard, test_metrics, train_acc
            )
        best_row = leaderboard.iloc[0].to_dict()

    algorithm = best_row.get("model")
    test_acc = to_float_or_none(best_row.get("score_test"))
    if test_acc is None and test_metrics:
        test_acc = to_float_or_none(test_metrics.get("accuracy"))
    metrics: dict = {
        "train_acc": to_float_or_none(train_acc),
        "val_acc": to_float_or_none(best_row.get("score_val")),
        "test_acc": test_acc,
    }
    return metrics, str(algorithm) if algorithm is not None else None
