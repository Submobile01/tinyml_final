"""Job 004c: try to enable torch.compile on Windows (triton-windows from PyPI) and test
FlexAttention with the model's tanh soft-cap, plus a compiled transformer trunk."""
import json
import subprocess
import sys
import textwrap

from fq.common import RESULTS, log

r = subprocess.run([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "triton-windows"],
                   capture_output=True, text=True)
log("pip install triton-windows rc=", r.returncode)
log(r.stdout[-1500:], r.stderr[-1500:])

TEST = textwrap.dedent(r'''
import json, time, torch, traceback
from fq.common import setup_torch, load_all, Timer
setup_torch()
out = {}
try:
    import triton
    out["triton"] = triton.__version__
    f = torch.compile(lambda x: torch.tanh(x) * 2 + 1)
    x = torch.randn(1024, device="cuda")
    out["compile_simple"] = bool(torch.allclose(f(x), torch.tanh(x) * 2 + 1, atol=1e-5))
except Exception as e:
    out["compile_simple"] = "FAIL " + repr(e)[:400]
    print(json.dumps(out)); raise SystemExit(0)

from fq.model import softcap_attention
B, H, S, D = 8, 12, 1024, 64
q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
v = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
ref = softcap_attention(q, k, v, 50.0)
try:
    from torch.nn.attention.flex_attention import flex_attention
    def softcap(score, b, h, qi, ki):
        return 50.0 * torch.tanh(score / 50.0)
    flex = torch.compile(flex_attention, dynamic=False)
    def run_flex():
        o = flex(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), score_mod=softcap)
        return o.transpose(1, 2)
    o = run_flex()
    out["flex_rel_err_vs_custom"] = float(((o.float() - ref.float()).norm() / ref.float().norm()).item())
    def bench(fn, n=20):
        for _ in range(3): fn()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000
    out["attn_ms_custom"] = bench(lambda: softcap_attention(q, k, v, 50.0))
    out["attn_ms_flex"] = bench(run_flex)
except Exception as e:
    out["flex"] = "FAIL " + traceback.format_exc()[-800:]

try:
    model, tok, P = load_all()
    x = torch.randn(16, 1024, 768, device="cuda")
    tc = model.cond(torch.zeros(16, device="cuda"), torch.ones(16, device="cuda"))
    def eager():
        return model.trunk(x, tc)
    ctrunk = torch.compile(model.trunk, dynamic=False)
    h1 = eager(); h2 = ctrunk(x, tc)
    out["compiled_trunk_rel_diff"] = float(((h1 - h2).norm() / h1.norm()).item())
    def bench2(fn, n=10):
        for _ in range(3): fn()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000
    out["trunk_ms_eager_b16"] = bench2(eager)
    out["trunk_ms_compiled_b16"] = bench2(lambda: ctrunk(x, tc))
except Exception as e:
    out["compiled_trunk"] = "FAIL " + traceback.format_exc()[-800:]
print("TRITON_RESULT " + json.dumps(out))
''')
r = subprocess.run([sys.executable, "-u", "-c", TEST], capture_output=True, text=True)
log(r.stdout[-4000:])
log(r.stderr[-4000:])
res = {}
for line in r.stdout.splitlines():
    if line.startswith("TRITON_RESULT "):
        res = json.loads(line[len("TRITON_RESULT "):])
(RESULTS / "triton.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
log("TRITON_DONE", res)
