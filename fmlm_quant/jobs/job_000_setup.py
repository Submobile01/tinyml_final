"""Job 000: create the project virtual environment and install dependencies.

Runs with the system Python (3.13). Installs a CUDA build of PyTorch that
supports Blackwell (sm_120), plus the small set of packages the project needs.
"""
import os
import pathlib
import platform
import shutil
import subprocess
import sys

ROOT = pathlib.Path(os.environ.get("FQ_ROOT", pathlib.Path(__file__).resolve().parents[2]))
VENV = ROOT / ".venv"
PY = VENV / "Scripts" / "python.exe"

CHECK = r'''
import torch, json
assert torch.cuda.is_available(), "CUDA not available"
p = torch.cuda.get_device_properties(0)
info = dict(torch=torch.__version__, cuda=torch.version.cuda, device=p.name,
            capability=list(torch.cuda.get_device_capability(0)),
            mem_gb=round(p.total_memory / 2**30, 2), archs=torch.cuda.get_arch_list())
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
info["bf16_matmul"] = bool(torch.isfinite(c).all().item())
assert "sm_120" in info["archs"] or "compute_120" in info["archs"] or info["capability"] != [12, 0], "torch build lacks sm_120"
print("TORCH_CHECK", json.dumps(info))
'''


def run(cmd, check=True):
    cmd = [str(c) for c in cmd]
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed rc={r.returncode}: {' '.join(cmd)}")
    return r.returncode


def main():
    print("platform:", platform.platform(), flush=True)
    print("system python:", sys.version, flush=True)
    total, used, free = shutil.disk_usage(str(ROOT))
    print(f"disk F: total={total/2**30:.1f} GiB free={free/2**30:.1f} GiB", flush=True)
    run(["nvidia-smi"], check=False)

    if not PY.exists():
        run([sys.executable, "-m", "venv", VENV])
    run([PY, "-m", "pip", "install", "--progress-bar", "off", "--upgrade", "pip", "setuptools", "wheel"])

    ok = False
    for idx in ("https://download.pytorch.org/whl/cu132",
                "https://download.pytorch.org/whl/cu130",
                "https://download.pytorch.org/whl/cu128"):
        print(f"=== trying torch from {idx}", flush=True)
        rc = run([PY, "-m", "pip", "install", "--progress-bar", "off", "torch", "--index-url", idx], check=False)
        if rc != 0:
            continue
        rc = run([PY, "-c", CHECK], check=False)
        if rc == 0:
            ok = True
            break
        run([PY, "-m", "pip", "uninstall", "-y", "torch"], check=False)
    if not ok:
        raise SystemExit("could not install a working CUDA torch build")

    run([PY, "-m", "pip", "install", "--progress-bar", "off",
         "numpy", "scipy", "safetensors", "huggingface_hub[hf_xet]",
         "transformers==4.57.3", "einops", "tqdm", "psutil", "matplotlib"])
    run([PY, "-c", "import torch, transformers, scipy, safetensors, huggingface_hub, einops; "
         "print('DEPS_OK', torch.__version__, transformers.__version__, huggingface_hub.__version__)"])
    run([PY, "-m", "pip", "freeze"], check=False)
    print("SETUP_DONE", flush=True)


if __name__ == "__main__":
    main()
