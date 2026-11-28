"""TorchTPU (PrivateUse1 `tpu` backend) runtime, OOM and peak-table tests."""
import types
import unittest
from unittest.mock import patch

import torch

from torchpeak import runtime
from torchpeak.harness import classify_error, is_oom
from torchpeak.peaks import load_peak_entries, match_peak


def _fake_tpu_device(index=None):
    return types.SimpleNamespace(type="tpu", index=index)


def _fake_tpu_module():
    def _forbidden(*_args, **_kwargs):
        raise RuntimeError("internal to TorchTPU; use torch.accelerator instead")

    props = types.SimpleNamespace(name="TPU v5e", total_memory=17179869184, multi_processor_count=1)
    return types.SimpleNamespace(
        is_available=_forbidden,
        current_device=_forbidden,
        device_count=_forbidden,
        get_device_name=lambda _idx=0: "TPU v5e",
        get_device_properties=lambda _idx=0: props,
        synchronize=_forbidden,
    )


def _fake_accelerator(calls=None):
    calls = calls if calls is not None else []
    cur = _fake_tpu_device()

    def _rec(name, ret=None):
        def fn(*args):
            calls.append((name, args))
            return ret
        return fn

    return types.SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: cur,
        current_device_index=lambda: 0,
        synchronize=_rec("synchronize"),
        reset_peak_memory_stats=_rec("reset_peak_memory_stats"),
        max_memory_allocated=_rec("max_memory_allocated", 2_500_000_000),
        max_memory_reserved=_rec("max_memory_reserved", 3_000_000_000),
        empty_cache=_rec("empty_cache"),
        get_memory_info=lambda _idx=0: (16_000_000_000, 17_179_869_184),
    )


class TpuSupportTests(unittest.TestCase):
    def test_pick_device_auto_uses_accelerator_without_calling_tpu_is_available(self):
        fake_tpu = _fake_tpu_module()
        fake_acc = _fake_accelerator()
        with patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch, "xpu", types.SimpleNamespace(is_available=lambda: False), create=True), \
                patch.object(torch.backends, "mps", None, create=True), \
                patch.object(torch, "tpu", fake_tpu, create=True), \
                patch.object(torch, "accelerator", fake_acc, create=True), \
                patch.object(torch, "device", side_effect=lambda s: _fake_tpu_device() if s == "tpu" else torch.device(s)):
            dev = runtime.pick_device("auto")
        self.assertEqual(dev.type, "tpu")

    def test_device_info_reads_tpu_properties_via_accelerator_index(self):
        fake_tpu = _fake_tpu_module()
        fake_acc = _fake_accelerator()
        with patch.object(torch, "tpu", fake_tpu, create=True), \
                patch.object(torch, "accelerator", fake_acc, create=True), \
                patch("importlib.metadata.version", side_effect=lambda pkg: "0.2.0" if pkg == "torch_tpu" else "0"):
            info = runtime.device_info(_fake_tpu_device())
        self.assertEqual(info["device_type"], "tpu")
        self.assertEqual(info["device_index"], 0)
        self.assertEqual(info["name"], "TPU v5e")
        self.assertEqual(info["total_mem_gb"], 17.2)
        self.assertEqual(info["backend"], "tpu 0.2.0")
        self.assertEqual(info["compute_units"], 1)
        self.assertNotIn("info_error", info)

    def test_memory_and_cache_helpers_fallback_to_accelerator_on_tpu_only(self):
        calls = []
        fake_tpu = _fake_tpu_module()
        fake_acc = _fake_accelerator(calls)
        tpu_dev = _fake_tpu_device()
        cpu_dev = torch.device("cpu")
        with patch.object(torch, "tpu", fake_tpu, create=True), \
                patch.object(torch, "accelerator", fake_acc, create=True):
            runtime.sync(tpu_dev)
            runtime.reset_peak(tpu_dev)
            self.assertEqual(runtime.peak_gb(tpu_dev), 2.5)
            self.assertEqual(runtime.peak_reserved_gb(tpu_dev), 3.0)
            runtime.empty_cache(tpu_dev)
            # CPU runs must never query the TPU accelerator
            calls_before_cpu = len(calls)
            runtime.sync(cpu_dev)
            runtime.reset_peak(cpu_dev)
            self.assertIsNone(runtime.peak_gb(cpu_dev))
            self.assertIsNone(runtime.peak_reserved_gb(cpu_dev))
            runtime.empty_cache(cpu_dev)
            self.assertEqual(len(calls), calls_before_cpu)
        self.assertEqual([c[0] for c in calls], [
            "synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved", "empty_cache"
        ])

    def test_tpu_oom_classification(self):
        err = RuntimeError("RESOURCE_EXHAUSTED: HBM allocation failed")
        self.assertTrue(is_oom(err))
        self.assertEqual(classify_error(err), "resource")

    def test_tpu_v5e_peak_table_entry(self):
        entries, _ = load_peak_entries()
        spec = match_peak({"name": "TPU v5e"}, entries)
        self.assertIsNotNone(spec)
        self.assertEqual(spec["tflops"]["bf16"], 197.0)
        self.assertEqual(spec["int8_tops"], 393.0)
        self.assertEqual(spec["bw_gbs"], 819.0)


if __name__ == "__main__":
    unittest.main()
