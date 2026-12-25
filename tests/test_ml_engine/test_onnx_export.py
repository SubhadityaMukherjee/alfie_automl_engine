"""Tests for best-effort ONNX export (app.ml_engine.onnx_export)."""

from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest
import torch
from torch import nn

from app.core.config import Settings
from app.ml_engine.onnx_export import (
    _sample_inputs_for_task,
    export_best_model_if_enabled,
    export_model_to_onnx,
)


class TinyImageModel(nn.Module):
    """Minimal stand-in for the HF wrappers (pixel_values -> logits).

    Declares ``model.config.image_size = 8`` the way the real wrappers do,
    so the export helper builds [B, 3, 8, 8] dummy inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 8 * 8, 4)
        self.model = _FakeInner()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        return self.proj(pixel_values.reshape(b, -1))


class _FakeInner:
    config = SimpleNamespace(image_size=8)


class BrokenModel(nn.Module):
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("boom")


def test_settings_flag_defaults_on():
    assert Settings().onnx_export_enabled is True


def test_export_model_to_onnx_writes_valid_file(tmp_path: Path):
    out = tmp_path / "model.onnx"
    ok = export_model_to_onnx(TinyImageModel(), out, "image_classification")
    assert ok is True
    assert out.exists()
    # The saved file parses as ONNX.
    graph = onnx.load(str(out))
    onnx.checker.check_model(graph)


def test_export_model_to_onnx_failure_returns_false_and_cleans_up(tmp_path):
    out = tmp_path / "model.onnx"
    ok = export_model_to_onnx(BrokenModel(), out, "image_classification")
    assert ok is False
    assert not out.exists()


def test_export_model_to_onnx_unknown_task_returns_false(tmp_path):
    out = tmp_path / "model.onnx"
    ok = export_model_to_onnx(TinyImageModel(), out, "image_classification_multimodal")
    assert ok is False
    assert not out.exists()


def test_sample_inputs_for_text_tasks_use_int_ids():
    class FakeConfig:
        pass

    class FakeInner:
        config = FakeConfig()

    class FakeModel(nn.Module):
        model = FakeInner()

        def forward(self, *args):  # pragma: no cover - unused
            raise AssertionError

    built = _sample_inputs_for_task(FakeModel(), "text_classification")
    assert built is not None
    inputs, _axes, names = built
    assert names == ["input_ids", "attention_mask"]
    assert inputs["input_ids"].dtype == torch.long


def test_sample_inputs_unknown_task_returns_none():
    assert _sample_inputs_for_task(TinyImageModel(), "flying_toaster") is None


def test_export_best_model_if_enabled_roundtrip(tmp_path):
    model = TinyImageModel()
    pt = tmp_path / "model.pt"
    torch.save(model, pt)

    ok = export_best_model_if_enabled(pt, "image_classification")
    assert ok is True
    assert (tmp_path / "model.onnx").exists()


def test_export_best_model_if_enabled_missing_pt(tmp_path):
    assert (
        export_best_model_if_enabled(tmp_path / "nope.pt", "image_classification")
        is False
    )


@pytest.mark.parametrize(
    "task_type",
    [
        "image_classification",
        "image_segmentation",
        "object_detection",
        "keypoint_detection",
        "video_classification",
        "audio_classification",
        "text_classification",
        "question_answering",
        "causal_lm",
        "seq2seq_lm",
        "masked_lm",
    ],
)
def test_all_supported_engine_tasks_have_signatures(task_type):
    assert _sample_inputs_for_task(TinyImageModel(), task_type) is not None
