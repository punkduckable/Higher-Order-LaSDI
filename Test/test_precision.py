"""Check TF32 configuration without requiring a GPU."""

import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from HLaSDI.Schemas import PrecisionConfig
from HLaSDI.Utilities.Precision import configure_tf32


@pytest.fixture(autouse=True)
def preserve_precision_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Restore process-wide flags and remove external overrides for each test."""

    matmul_precision: str = torch.get_float32_matmul_precision()
    cudnn_tf32: bool = torch.backends.cudnn.allow_tf32
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    yield
    torch.set_float32_matmul_precision(matmul_precision)
    torch.backends.cudnn.allow_tf32 = cudnn_tf32


@pytest.mark.parametrize("matmul_tf32", [False, True])
@pytest.mark.parametrize("cudnn_tf32", [False, True])
def test_nvidia_controls_are_independent_and_keep_fp32(
    matmul_tf32: bool, cudnn_tf32: bool,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Apply both flags, including disabling state left by another experiment."""

    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.version, "hip", None)
    torch.backends.cuda.matmul.allow_tf32 = not matmul_tf32
    torch.backends.cudnn.allow_tf32 = not cudnn_tf32
    tensor: torch.Tensor = torch.ones(2, dtype=torch.float32)
    default_dtype: torch.dtype = torch.get_default_dtype()
    config: PrecisionConfig = PrecisionConfig(
        cuda_matmul_allow_tf32=matmul_tf32, cudnn_allow_tf32=cudnn_tf32,
    )

    with caplog.at_level(logging.INFO):
        configure_tf32(config)

    assert torch.backends.cuda.matmul.allow_tf32 is matmul_tf32
    assert torch.backends.cudnn.allow_tf32 is cudnn_tf32
    assert torch.get_float32_matmul_precision() == ("high" if matmul_tf32 else "highest")
    assert tensor.dtype == torch.float32
    assert torch.get_default_dtype() == default_dtype
    assert "TF32 controls (NVIDIA)" in caplog.text
    # Check the reported values without requiring a specific whitespace style.
    report_text: str = "".join(caplog.text.split())
    assert f"cuda_matmul_allow_tf32={matmul_tf32}" in report_text
    assert f"cudnn_allow_tf32={cudnn_tf32}" in report_text
    assert f"float32_matmul_precision={'high' if matmul_tf32 else 'highest'}" in report_text
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


@pytest.mark.parametrize("cuda_version, hip_version, backend", [
    (None, "6.2", "ROCm"),
    ("12.4", "6.2", "ROCm"),
    (None, None, "CPU/MPS"),
])
@pytest.mark.parametrize("matmul_tf32, cudnn_tf32", [
    (False, False), (True, False), (False, True), (True, True),
])
def test_unsupported_backends_leave_flags_unchanged(
    cuda_version: str | None, hip_version: str | None, backend: str,
    matmul_tf32: bool, cudnn_tf32: bool,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """ROCm and CPU/MPS do not reinterpret TF32 or apply NVIDIA backend flags."""

    monkeypatch.setattr(torch.version, "cuda", cuda_version)
    monkeypatch.setattr(torch.version, "hip", hip_version)
    torch.backends.cuda.matmul.allow_tf32 = not matmul_tf32
    torch.backends.cudnn.allow_tf32 = not cudnn_tf32
    config: PrecisionConfig = PrecisionConfig(
        cuda_matmul_allow_tf32=matmul_tf32, cudnn_allow_tf32=cudnn_tf32,
    )

    with caplog.at_level(logging.INFO):
        configure_tf32(config)

    assert torch.backends.cuda.matmul.allow_tf32 is (not matmul_tf32)
    assert torch.backends.cudnn.allow_tf32 is (not cudnn_tf32)
    assert f"TF32 controls ({backend}): not applicable" in caplog.text
    warnings: list[logging.LogRecord] = [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]
    assert len(warnings) == int(matmul_tf32 or cudnn_tf32)


@pytest.mark.parametrize("name", ["NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"])
@pytest.mark.parametrize("value", ["0", "1"])
def test_nvidia_environment_overrides_are_reported(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn that external settings can take precedence over the Python flags."""

    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv(name, value)
    with caplog.at_level(logging.INFO):
        configure_tf32(PrecisionConfig(cuda_matmul_allow_tf32=False, cudnn_allow_tf32=False))

    assert name in caplog.text
    assert "override the requested precision settings" in caplog.text
    assert "TF32 controls (NVIDIA)" in caplog.text


@pytest.mark.parametrize("field", ["cuda_matmul_allow_tf32", "cudnn_allow_tf32"])
@pytest.mark.parametrize("value", [0, 1, "true", "false", None])
def test_precision_requires_boolean_values(field: str, value: object) -> None:
    """Reject integers, strings, and null instead of inferring precision choices."""

    data: dict[str, object] = {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False}
    data[field] = value
    with pytest.raises(ValidationError, match=field):
        PrecisionConfig.model_validate(data)
