"""CPU/CUDA correctness checks for PTQ arithmetic and checkpoint round trips."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch import nn
from utils.quantization import Int8Linear, quantize_rows, export_int8, load_int8
from utils.generation_utils import _generate_samples_single_batch
from configs.config import Config, SamplingConfig


class QuantizationTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_native_padded_shapes_and_autocast(self):
        for shape, outputs in [((1, 5), 7), ((2, 17, 33), 19), ((1, 32, 256), 128)]:
            torch.manual_seed(19)
            layer = Int8Linear(nn.Linear(shape[-1], outputs).cuda(), "w8a8", "native").eval()
            x = torch.randn(shape, device="cuda")
            x.reshape(-1, shape[-1])[0].zero_()
            qx, sx = quantize_rows(x)
            integer = qx.cpu().to(torch.int32).reshape(-1, shape[-1]) @ layer.qweight.cpu().to(torch.int32).t()
            expected = (integer.double() * sx.cpu().reshape(-1, 1).double() * layer.weight_scale.cpu().t().double() + layer.bias.cpu().double()).float().reshape(*shape[:-1], outputs)
            with torch.inference_mode():
                actual = layer(x)
                torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=2e-5)
                self.assertEqual(actual.dtype, torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    low = layer(x)
                self.assertEqual(low.dtype, torch.bfloat16)
                torch.testing.assert_close(low, actual.to(torch.bfloat16), rtol=0, atol=0)
            self.assertNotIn("_packed_weight", layer.state_dict())
            self.assertEqual(layer._packed_weight.dtype, torch.int8)
            self.assertEqual(layer._packed_weight.stride(0), 1)
            layer.load_state_dict(layer.state_dict())
            self.assertIsNone(layer._packed_weight)
            layer.cpu()
            with self.assertRaises(RuntimeError):
                layer(x.cpu())

    def test_native_backend_roundtrip_metadata(self):
        original = nn.Sequential(nn.Linear(5, 7)).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.pt"
            export_int8(original, path, "w8a8", backend="native")
            loaded = copy.deepcopy(original)
            metadata = load_int8(loaded, path)
            self.assertEqual(metadata["execution_backend"], "native")
            self.assertEqual(loaded[0].backend, "native")
            self.assertEqual(loaded[0].qweight.dtype, torch.int8)
        with self.assertRaises(ValueError):
            Int8Linear(nn.Linear(5, 7), "w8", "native")

    def test_sde_observers_preserve_rng_and_fp32_updates(self):
        class Toy(nn.Module):
            def forward(self, x, t, **kwargs):
                return x[..., :4] * 0.2 + x[..., 4:] * 0.05, None
        config = Config()
        config.self_cond_prob = 0.5
        config.use_bf16 = False
        sc = SamplingConfig(sampling_method="sde", sde_gamma=1.5)
        calls, states = [], []
        def velocity(z, t, previous, v, prediction):
            calls.append((z.clone(), t.clone(), previous.clone(), v.clone()))
        def trajectory(i, z, previous):
            self.assertEqual(z.dtype, torch.float32)
            states.append(z.clone())
        kwargs = dict(model=Toy(), z=torch.ones(1, 8, 4), t_steps=torch.linspace(0, 1, 5),
                      cond_seq=None, cond_seq_mask=None, config=config, sampling_config=sc,
                      cfg_scale=1, self_cond_cfg_scale=3)
        observed = _generate_samples_single_batch(**kwargs, generator=torch.Generator().manual_seed(4),
                        velocity_observer=velocity, trajectory_observer=trajectory)
        plain = _generate_samples_single_batch(**kwargs, generator=torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(observed, plain))
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(states), 4)
        self.assertAlmostEqual(calls[1][1].item(), .25 * (1 - 1.5 * .25))

    def test_per_channel_error_and_zero(self):
        weight = torch.tensor([[0., 0., 0.], [-1., .125, 2.], [-100., 1., 50.]])
        q, scale = quantize_rows(weight)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scale.shape, (3, 1))
        self.assertTrue(torch.isfinite(scale).all())
        self.assertTrue(((q.float() * scale - weight).abs() <= scale / 2 + 1e-6).all())

    def test_both_modes_roundtrip(self):
        torch.manual_seed(7)
        original = nn.Sequential(nn.Linear(5, 7), nn.SiLU(), nn.Linear(7, 3, bias=False)).eval()
        x = torch.randn(2, 4, 5)
        before = copy.deepcopy(original.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("w8", "w8a8"):
                path = Path(directory) / (mode + ".pt")
                export_int8(original, path, mode)
                first, second = copy.deepcopy(original), copy.deepcopy(original)
                load_int8(first, path, mode)
                load_int8(second, path, mode)
                self.assertTrue(torch.equal(first(x), second(x)))
                self.assertEqual(first[0].qweight.dtype, torch.int8)
                self.assertNotIn("0.weight", first.state_dict())
                layer = first[0]
                expected_x = x
                if mode == "w8a8":
                    qx, scale = quantize_rows(x)
                    expected_x = qx.float() * scale
                expected = nn.functional.linear(expected_x, layer.qweight.float() * layer.weight_scale, layer.bias)
                torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
                with self.assertRaises(ValueError):
                    load_int8(copy.deepcopy(original), path, "w8" if mode == "w8a8" else "w8a8")
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


if __name__ == "__main__":
    unittest.main()
