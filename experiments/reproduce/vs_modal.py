"""Run vs_llamacpp.py on Modal (https://modal.com): one T4, 4 CPUs, 32 GB RAM requested, like Kaggle's T4 machines.

  pip install modal && modal setup           # once: signs you in to your Modal account in the browser
  modal run experiments/reproduce/vs_modal.py --model mixtral-8x7b

The container installs Vahana from GitHub at this checkout's commit (so Modal's image cache can never serve an older
build: a new commit is a new image), downloads both models into its own disk, runs the comparison and prints the table.
results/ (JSON and logs) comes back to ./modal_results/ on your machine. Modal bills what the run uses (it may burst
above the requested CPUs and RAM); a T4 run of about 3 hours costs a few dollars of Modal's monthly free credits, and
the function's timeout caps it.
"""
import io
import os
import subprocess
import tarfile

import modal


def _commit() -> str:
    """This checkout's commit (it must be pushed). VAHANA_COMMIT overrides; in the container the image is already built."""
    if os.environ.get("VAHANA_COMMIT"):
        return os.environ["VAHANA_COMMIT"]
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "main"


SHA = _commit()
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgomp1", "libcurl4")
    .pip_install(f"vahana[gpu] @ git+https://github.com/vahana-ai/Vahana@{SHA}", "huggingface_hub")
    .run_commands(f"git clone -q https://github.com/vahana-ai/Vahana /opt/Vahana && git -C /opt/Vahana checkout -q {SHA}")
)
app = modal.App("vahana-vs-llamacpp", image=image)


@app.function(gpu="T4", cpu=4, memory=32768, timeout=6 * 3600)
def compare(model: str = "qwen3-30b") -> bytes:
    subprocess.run("git -C /opt/Vahana log --oneline -1; python -c 'import vahana; print(vahana.__file__)'", shell=True)
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; nproc; df -h /tmp", shell=True)
    subprocess.run("vahana selftest --device cuda 2>&1 | tail -1", shell=True)
    subprocess.run(["python", "/opt/Vahana/experiments/reproduce/vs_llamacpp.py", "--model", model,
                    "--dir", "/tmp/vs", "--yes"])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        if os.path.isdir("/tmp/vs/results"):
            tf.add("/tmp/vs/results", arcname="results")
    return buf.getvalue()


@app.local_entrypoint()
def main(model: str = "qwen3-30b"):
    if SHA != "main" and SHA not in subprocess.run(["git", "ls-remote", "https://github.com/vahana-ai/Vahana"],
                                                   capture_output=True, text=True).stdout:
        raise SystemExit(f"commit {SHA[:7]} is not on GitHub yet: push it first (the container installs from there)")
    print(f"Vahana commit {SHA[:7]}")
    data = compare.remote(model)
    os.makedirs("modal_results", exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall("modal_results", filter="data")
        else:                                       # Python < 3.12: our own archive, written above
            tf.extractall("modal_results")
    print("results written to ./modal_results/results")
