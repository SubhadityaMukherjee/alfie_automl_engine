"""Best-effort ONNX export of trained torch models.

Vision, text, and audio runs all train thin ``nn.Module`` wrappers around
HF transformers (``app.ml_engine.model``). After the best trial is selected,
``run_optuna_search`` reloads the winning ``model.pt`` and tries to export it
to ``model.onnx`` inside ``workdir/model/`` so it ships in the uploaded zip.

Everything here is best-effort: any failure is logged and the export is
skipped — ``model.pt`` always ships regardless. Tabular (AutoGluon)
predictors have no generic ONNX path and are never exported.
"""

import logging
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)

# Opset 17 covers everything the HF wrappers use (attention ops, LayerNorm)
# while staying loadable by onnxruntime releases still in common use.
_DEFAULT_OPSET = 17

# Batch size for the dummy inputs used to trace the export graph.
_SAMPLE_BATCH = 1


def _sample_inputs_for_task(
    model: nn.Module, task_type: str
) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, str]], list[str]] | None:
    """Build tiny dummy inputs matching the wrapper's forward signature.

    Returns ``(args_dict, dynamic_axes, input_names)`` or ``None`` when the
    task has no known export signature (the multimodal dual-encoder etc.).
    """
    output_axes: dict[str, dict[int, str]] = {"output": {0: "batch"}}

    if task_type in (
        "image_classification",
        "image_segmentation",
        "object_detection",
        "keypoint_detection",
    ):
        # ViT-family image models: [B, 3, H, W] with H/W fixed per model.
        config = getattr(getattr(model, "model", None), "config", None)
        image_size = getattr(config, "image_size", 224)
        if isinstance(image_size, (tuple, list)):
            image_size = image_size[-1]
        return (
            {"pixel_values": torch.randn(_SAMPLE_BATCH, 3, image_size, image_size)},
            {"pixel_values": {0: "batch"}} | output_axes,
            ["pixel_values"],
        )
    if task_type == "video_classification":
        # Video Swin / TimeSformer-style: [B, C, T, H, W].
        return (
            {"pixel_values": torch.randn(_SAMPLE_BATCH, 3, 16, 224, 224)},
            {"pixel_values": {0: "batch"}} | output_axes,
            ["pixel_values"],
        )
    if task_type == "audio_classification":
        # wav2vec2-family: [B, samples] at the usual 16 kHz rate.
        return (
            {"input_values": torch.randn(_SAMPLE_BATCH, 16000)},
            {"input_values": {0: "batch", 1: "sequence"}} | output_axes,
            ["input_values"],
        )
    if task_type in (
        "text_classification",
        "question_answering",
        "causal_lm",
        "seq2seq_lm",
        "masked_lm",
    ):
        sequence_axes = {0: "batch", 1: "sequence"}
        return (
            {
                "input_ids": torch.ones(_SAMPLE_BATCH, 16, dtype=torch.long),
                "attention_mask": torch.ones(_SAMPLE_BATCH, 16, dtype=torch.long),
            },
            {"input_ids": sequence_axes, "attention_mask": sequence_axes} | output_axes,
            ["input_ids", "attention_mask"],
        )
    logger.info("No ONNX export signature for task %s; skipping", task_type)
    return None


def export_model_to_onnx(
    model: nn.Module,
    out_path: Path,
    task_type: str,
) -> bool:
    """Export ``model`` to ``out_path`` as ONNX. Never raises.

    Returns True when ``out_path`` was written, False otherwise (unsupported
    task/model, or the export itself failed — both are logged and skipped).
    """
    built = _sample_inputs_for_task(model, task_type)
    if built is None:
        return False
    inputs, dynamic_axes, input_names = built

    model = model.cpu().eval()
    try:
        torch.onnx.export(
            model,
            (inputs,),
            str(out_path),
            input_names=input_names,
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            opset_version=_DEFAULT_OPSET,
            export_params=True,
        )
        logger.info("Exported ONNX model to %s", out_path)
        return True
    except Exception as e:
        logger.warning(
            "ONNX export failed for task %s (model.pt still ships): %s",
            task_type,
            e,
        )
        # Clean up any partial file so the zip never contains a broken .onnx.
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove partial ONNX file %s", out_path)
        return False


def export_best_model_if_enabled(
    model_pt_path: Path,
    task_type: str,
) -> bool:
    """Load ``model.pt`` (full pickled module) and export it next to itself.

    Convenience hook used by ``run_optuna_search``: given the winning trial's
    ``model.pt`` already copied into ``workdir/model/``, write the sibling
    ``model.onnx``. Best-effort, never raises.
    """
    if not model_pt_path.exists():
        logger.debug("No %s to export; skipping ONNX export", model_pt_path)
        return False
    try:
        model = torch.load(model_pt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        logger.warning(
            "Could not reload %s for ONNX export (model.pt still ships): %s",
            model_pt_path,
            e,
        )
        return False
    return export_model_to_onnx(model, model_pt_path.parent / "model.onnx", task_type)
