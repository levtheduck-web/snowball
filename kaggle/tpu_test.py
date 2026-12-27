"""Kaggle TPU speed test (idea 5, 2026-12-27): does training/train.py run on the free TPU, and how fast?

Push with:  .venv/bin/python -I kaggle/tpu_test.py push      (then: kaggle kernels status <user>/snowball-tpu-test)
In the kernel it runs the pilot setup (same data, model, batch) for a fixed number of steps on one TPU core and
writes the log to /kaggle/working/tpu1/. Compare with the T4 pilot log (about 5.4 s per step).
The current train.py is packed into the kernel, so the uploaded bundle does not need re-uploading.
"""
import base64, json, os, shutil, subprocess, sys, time

TRAIN_B64 = "__TRAIN__"
STEPS = 120


def kernel():
    t0 = time.time()
    def log(m): print(f"[tpu-test {time.time()-t0:6.0f}s] {m}", flush=True)
    try:
        import torch, torch_xla
        log(f"torch {torch.__version__}, torch_xla {torch_xla.__version__}")
    except Exception as e:
        log(f"torch_xla missing ({e}); installing")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]"], check=False)
    bundle = None
    for d, _, fs in os.walk("/kaggle/input"):
        if "snowball_bundle.json" in fs:
            bundle = d; break
    log(f"bundle {bundle}")
    code = "/tmp/snowball_code"
    shutil.copytree(bundle, code, symlinks=True, ignore=shutil.ignore_patterns("data"))
    open(os.path.join(code, "training", "train.py"), "wb").write(base64.b64decode(TRAIN_B64))
    data = "/tmp/data"; os.makedirs(data, exist_ok=True)
    for f in ("pilot.txt", "pilot.txt.tok.bin", "pilot.txt.tok.bin.json"):
        os.symlink(os.path.join(bundle, "data", f), os.path.join(data, f))
    out = "/kaggle/working/tpu1"
    cmd = [sys.executable, "-u", "training/train.py", "--data", f"{data}/pilot.txt", "--out", out, "--seed", "0",
           "--device", "xla", "--max_steps", str(STEPS), "--log_every", "10", "--snapshots", "1.0"]
    log("RUN " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=code, timeout=3 * 3600)
    log(f"exit {r.returncode}")
    json.dump({"exit": r.returncode, "seconds": time.time() - t0}, open("/kaggle/working/tpu_test.json", "w"))


def push():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, os.path.join(root, "kaggle"))
    import launch
    user = launch.username()
    k = os.path.join(launch.BUILD, "kernel-tpu-test")
    shutil.rmtree(k, ignore_errors=True); os.makedirs(k)
    src = open(__file__).read().replace('TRAIN_B64 = "__TRAIN__"', 'TRAIN_B64 = "' +
          base64.b64encode(open(os.path.join(root, "training", "train.py"), "rb").read()).decode() + '"', 1)
    open(os.path.join(k, "tpu_test.py"), "w").write(src)
    json.dump({"id": f"{user}/snowball-tpu-test", "title": "snowball-tpu-test", "code_file": "tpu_test.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
               "enable_tpu": True, "enable_internet": True, "machine_shape": "TpuV5E8",
               "dataset_sources": [f"{user}/snowball-bundle"], "competition_sources": [], "kernel_sources": [],
               "model_sources": []}, open(os.path.join(k, "kernel-metadata.json"), "w"), indent=1)
    print(launch.sh(["kaggle", "kernels", "push", "-p", k]))


if __name__ == "__main__":
    push() if sys.argv[1:] == ["push"] else kernel()
