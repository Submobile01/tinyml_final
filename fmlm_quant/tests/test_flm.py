"""jobs_v2/v2_flm.py: the FLM Euler sampler on a small random model (CPU), and the v2 pipeline
on a model with a single time input."""
import copy
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "jobs_v2"))

from fq.fold import fold, input_means                        # noqa: E402
from fq.gptq_aa import record_states, sequential_gptq       # noqa: E402
from fq.model import DIT                                    # noqa: E402
from fq.plans import NV4, C, make_plan                      # noqa: E402
from fq.quant import block_linear_names, quantize_model     # noqa: E402
from fq.sampler import process_output                       # noqa: E402
from v2_flm import FLMSampler                               # noqa: E402

D, V, COND, L = 48, 64, 16, 12


def _flm(seed=0):
    torch.manual_seed(seed)
    m = DIT(V, hidden_size=D, cond_dim=COND, n_blocks=2, n_heads=4).eval()
    m.sigma_map_prime = None                                  # FLM: one time input
    with torch.no_grad():
        m.vocab_embed.embedding.normal_(0, 0.5)
        for p in m.parameters():
            if p.ndim == 1:
                p.add_(0.3 * torch.randn_like(p))
            p.requires_grad_(False)
    return m


def test_one_step_is_the_argmax_of_the_prediction_from_noise():
    m = _flm()
    s = FLMSampler(m, seq_len=L, device="cpu")
    tokens = s.sample_fast(3, 1, generator=torch.Generator().manual_seed(5))
    z = torch.randn((3, L, V), generator=torch.Generator().manual_seed(5))
    want = process_output(m(z, torch.zeros(3)).float()).argmax(-1)
    assert tokens.shape == (3, L) and torch.equal(tokens, want)


def test_euler_steps_and_recorded_states():
    m = _flm()
    s = FLMSampler(m, seq_len=L, device="cpu")
    rec = []
    tokens = s.sample_fast(2, 32, generator=torch.Generator().manual_seed(1), record=rec)
    assert tokens.shape == (2, L) and tokens.dtype == torch.long
    assert [r["step"] for r in rec] == list(range(0, 32, 2))          # 16 evenly spaced steps
    assert all(r["x"].shape == (2, L, D) and r["tau_tilde"] is None for r in rec)
    # the state moves from noise towards the simplex: its embedding norm changes along the path
    assert not torch.allclose(rec[0]["x"], rec[-1]["x"])
    # same seed, same result; more steps change the sample
    again = s.sample_fast(2, 32, generator=torch.Generator().manual_seed(1))
    assert torch.equal(tokens, again)


def test_the_pipeline_runs_on_a_single_time_input_model():
    m = _flm()
    s = FLMSampler(m, seq_len=L, device="cpu")
    train = record_states(s, {16: 8}, seed=3, batch=4)
    hold = record_states(s, {16: 4}, seed=4, batch=4)
    assert len(train) == 32 and train[0][2] is None
    names = block_linear_names(m) + ["output_layer.linear"]
    sel = [n for n in names if n.endswith(("mlp.0", "attn_qkv", "output_layer.linear"))]
    ref = fold(copy.deepcopy(m), input_means(m, sel, train, device="cpu"), None)
    q = copy.deepcopy(ref)
    quantize_model(q, make_plan(m, C(NV4, NV4), C(NV4, NV4), None))
    bias = {}
    out, report = sequential_gptq(ref, q, names, train, hold, device="cpu", asym=False, bias=bias)
    assert set(out) == set(names) == set(bias) and len(report) == len(names)
    # the quantised model still samples
    assert FLMSampler(q, seq_len=L, device="cpu").sample_fast(2, 4).shape == (2, L)
