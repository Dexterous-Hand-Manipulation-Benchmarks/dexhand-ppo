"""Tests of the process provenance record and the evaluation result file: the torch matmul precision is recorded."""
import json
from types import SimpleNamespace

import pytest
import torch

from dexhand_ppo.eval_dexmachina import write_result
from dexhand_ppo.provenance import process_record

PRECISION_KEYS = {"float32_matmul_precision", "cuda_matmul_allow_tf32", "cudnn_allow_tf32"}


@pytest.fixture
def restore_precision():
    """Tests that change torch's global matmul precision get it (and the TF32 flags) back, whatever happens."""
    precision = torch.get_float32_matmul_precision()
    cuda_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    yield
    torch.set_float32_matmul_precision(precision)
    torch.backends.cuda.matmul.allow_tf32 = cuda_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32


def fake_evaluation():
    return SimpleNamespace(metrics=lambda: {"score": 0.5}, provenance=lambda: {"note": "fake"},
                           evaluated_state=SimpleNamespace(sha="a" * 40))


def test_process_record_has_exactly_the_three_torch_precision_entries_read_from_torch(tmp_path):
    # catches: missing key, extra/misnamed keys, or values not taken from torch's current state
    record = process_record(tmp_path)["torch_precision"]
    assert set(record) == PRECISION_KEYS, "torch_precision has exactly the three spec'd entries"
    assert record["float32_matmul_precision"] == torch.get_float32_matmul_precision()
    assert record["cuda_matmul_allow_tf32"] is torch.backends.cuda.matmul.allow_tf32
    assert record["cudnn_allow_tf32"] is torch.backends.cudnn.allow_tf32


def test_process_record_reflects_the_precision_at_call_time(tmp_path, restore_precision):
    # catches: a value cached at import time or hard-coded "highest"
    torch.set_float32_matmul_precision("high")
    high = process_record(tmp_path)["torch_precision"]
    assert high["float32_matmul_precision"] == "high", "record follows set_float32_matmul_precision('high')"
    assert high["cuda_matmul_allow_tf32"] is True, "torch ties cuda matmul TF32 to 'high'"
    torch.set_float32_matmul_precision("highest")
    highest = process_record(tmp_path)["torch_precision"]
    assert highest["float32_matmul_precision"] == "highest", "record follows the reset to 'highest'"
    assert highest["cuda_matmul_allow_tf32"] is False


def test_process_record_with_torch_precision_is_json_serialisable_without_default(tmp_path):
    # catches: enum/torch objects in the record that only default=str would hide
    json.dumps(process_record(tmp_path)["torch_precision"])


def test_write_result_evaluation_section_carries_the_torch_precision_at_call_time(tmp_path, restore_precision):
    # catches: write_result building the evaluation section without the process record's torch_precision
    torch.set_float32_matmul_precision("high")
    path = write_result(tmp_path / "model_1.pt", fake_evaluation(), torch.device("cpu"))
    assert path.parent == tmp_path
    section = json.loads(path.read_text())["evaluation"]
    assert section["torch_precision"]["float32_matmul_precision"] == "high", "result file records 'high'"
    assert set(section["torch_precision"]) == PRECISION_KEYS
    assert section["torch_precision"]["cuda_matmul_allow_tf32"] is True
