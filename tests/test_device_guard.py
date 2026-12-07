"""A call whose tensors are not on the current device is refused, never launched.

The SK1 and fp8 linear launches run on the current device's stream with code objects loaded per arch, so a
tensor on another gfx12 GPU would be launched against the wrong device. These tests make `torch.cuda.current_device`
report another index; the tensors stay on the real device. They are skipped when there is no gfx1201 GPU or no HIP
runtime.
"""
import pytest
import torch


def _have_gfx1201():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
    return arch.split(":", 1)[0] == "gfx1201"


pytestmark = pytest.mark.skipif(not _have_gfx1201(), reason="needs a gfx1201 GPU and a HIP runtime")


def _other_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.cuda.device_count())


def _qkv(dtype=torch.float16):
    g = torch.Generator(device="cuda").manual_seed(0)
    return [torch.randn(1, 4, 256, 128, device="cuda", dtype=dtype, generator=g) for _ in range(3)]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_refuses_other_device(monkeypatch, dtype):
    from sageattention.sk1_backend import try_sk1_t1
    q, k, v = _qkv(dtype)
    out, reason = try_sk1_t1(q, k, v)
    assert out is not None and reason is None
    _other_device(monkeypatch)
    assert try_sk1_t1(q, k, v) == (None, "device")
    assert try_sk1_t1(q, k, v, strict=True) == (None, "device")


def test_prologue_refuses_other_device(monkeypatch):
    from sageattention.sk1_backend import hip_prologue
    _, k, v = _qkv()
    assert hip_prologue.HipPrologue.check(None, k, v, 256, True) is None
    _other_device(monkeypatch)
    assert hip_prologue.HipPrologue.check(None, k, v, 256, True) == "device"


def test_fp8_linear_refuses_other_device(monkeypatch):
    from sageattention import fp8_linear
    x = torch.randn(32, 256, device="cuda", dtype=torch.float16)
    w8 = torch.randn(128, 256, device="cuda").to(torch.float8_e4m3fn)
    w_scale = torch.ones((), device="cuda")
    y = fp8_linear.linear(x, w8, w_scale)
    assert y is not None and y.shape == (32, 128)
    _other_device(monkeypatch)
    assert fp8_linear.linear(x, w8, w_scale) is None
