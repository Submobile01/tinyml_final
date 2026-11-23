"""Arithmetic and baseline-integrity checks for the lab-style W8A8 experiment."""
import unittest
import torch
from torch import nn
from prepare_tensorrt import StaticLinear, search_salient_scales


class SalientQuantizationTests(unittest.TestCase):
    def test_scaled_linear_against_integer_accumulation(self):
        torch.manual_seed(14)
        layer = nn.Linear(8, 3).eval().requires_grad_(False)
        x = torch.randn(7, 8)
        scales = torch.tensor([1., 4., 1., 1., 2., 1., 1., 1.])
        maxima = x.abs().amax(0).tolist()
        quantized = StaticLinear(layer, 0., maxima, input_scale=scales).eval()
        # Independent integer arithmetic, not a floating dequantized GEMM.
        qx = ((x/scales)/quantized.activation_scale).round().clamp(-128,127).int()
        accumulated = qx @ quantized.qweight.int().t()
        expected = accumulated.float() * (quantized.activation_scale * quantized.weight_scale) + layer.bias
        with torch.no_grad():
            actual = quantized(x)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        self.assertEqual(quantized.qweight.dtype, torch.int8)
        # The balancing transformation itself is exact before rounding.
        torch.testing.assert_close((x/scales) @ (layer.weight*scales).t(), x @ layer.weight.t())

    def test_search_preserves_baseline_and_precision(self):
        torch.manual_seed(23)
        model = nn.Sequential(nn.Linear(8, 3)).eval().requires_grad_(False)
        before = {k:v.clone() for k,v in model.state_dict().items()}
        x = torch.randn(16, 8)
        original_precision = torch.get_float32_matmul_precision()
        scales, report = search_salient_scales(model, {'0':x.abs().amax(0).tolist()},
            {'0':torch.tensor([1.,2.,3.,8.,5.,6.,7.,9.])}, {'0':[x]}, 0.25)
        self.assertEqual(set(report['0']['salient_indices']), {3,7})
        self.assertEqual(torch.get_float32_matmul_precision(), original_precision)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))
        self.assertTrue(all(scales['0'][i] == 1 for i in (0,1,2,4,5,6)))


if __name__ == '__main__':
    unittest.main()
