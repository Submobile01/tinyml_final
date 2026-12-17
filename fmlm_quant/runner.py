"""FMLM quantization project - job runner.

Runs job files placed in .\\jobs (named job_*.py or job_*.ps1), one at a time,
in name order. Each job's output is written to .\\logs\\<job>.log and its
status to .\\logs\\<job>.status.json. Finished job files move to .\\jobs\\done.

Close this window to stop everything.
"""
import datetime as dt
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
JOBS = ROOT / "jobs"
DONE = JOBS / "done"
LOGS = ROOT / "logs"
for d in (JOBS, DONE, LOGS):
    d.mkdir(parents=True, exist_ok=True)

VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
SYS_PY = pathlib.Path(sys.executable)


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def job_env():
    e = os.environ.copy()
    e["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
    e["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    e["HF_HUB_DISABLE_TELEMETRY"] = "1"
    e["PYTHONUTF8"] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONPATH"] = str(ROOT)
    e["FQ_ROOT"] = str(ROOT)
    e["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    e["TOKENIZERS_PARALLELISM"] = "false"
    return e


def log_runner(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(LOGS / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def heartbeat(text):
    try:
        (LOGS / "heartbeat.txt").write_text(f"{now()} {text}\n", encoding="utf-8")
    except OSError:
        pass


def run_job(job):
    name = job.stem
    dest = DONE / job.name
    if dest.exists():
        dest = DONE / f"{job.stem}.{int(time.time())}{job.suffix}"
    shutil.move(str(job), str(dest))
    if job.suffix == ".py":
        use_sys = name.startswith("job_000") or not VENV_PY.exists()
        py = SYS_PY if use_sys else VENV_PY
        cmd = [str(py), "-u", str(dest)]
    else:
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
               "-File", str(dest)]
    log_path = LOGS / f"{name}.log"
    status_path = LOGS / f"{name}.status.json"
    log_runner(f"START {name}")
    t0 = time.time()
    status = {"job": name, "start": now(), "state": "running", "cmd": cmd}
    status_path.write_text(json.dumps(status, indent=1), encoding="utf-8")
    killed = False
    with open(log_path, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=job_env(),
                             stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(2)
            heartbeat(f"running {name} pid={p.pid} "
                      f"elapsed={int(time.time() - t0)}s")
            kill_file = JOBS / "KILL"
            if kill_file.exists():
                kill_file.unlink(missing_ok=True)
                p.kill()
                killed = True
        rc = p.returncode
    state = "killed" if killed else ("ok" if rc == 0 else "failed")
    status.update(state=state, rc=rc, end=now(),
                  seconds=round(time.time() - t0, 1))
    status_path.write_text(json.dumps(status, indent=1), encoding="utf-8")
    log_runner(f"END {name} rc={rc} {state} {status['seconds']}s")


def pending_jobs():
    out = []
    for p in JOBS.iterdir():
        if not p.is_file() or not p.name.startswith("job_"):
            continue
        if p.suffix not in (".py", ".ps1"):
            continue
        # Skip files that may still be being written.
        if time.time() - p.stat().st_mtime < 4:
            continue
        out.append(p)
    return sorted(out, key=lambda q: q.name)


def main():
    log_runner(f"runner started in {ROOT} (python {sys.version.split()[0]})")
    print("Close this window to stop all experiments.", flush=True)
    while True:
        stop = JOBS / "STOP"
        if stop.exists():
            stop.unlink(missing_ok=True)
            log_runner("STOP file found, runner exiting")
            break
        heartbeat("idle")
        jobs = pending_jobs()
        if jobs:
            try:
                run_job(jobs[0])
            except Exception as exc:  # keep the runner alive
                log_runner(f"runner error: {exc!r}")
                time.sleep(5)
        else:
            time.sleep(3)


if __name__ == "__main__":
    main()
