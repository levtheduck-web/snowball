"""Snowball Kaggle runner: one setup + its probes, resumable across sessions (owner: f86cbd).

kaggle/launch.py copies this file into the kernel with PLAN_NAME filled in. It also runs locally for smoke tests:
  .venv/bin/python -I kaggle/runner.py --plan smoke --bundle kaggle/build/bundle --work <scratch dir>

Stages, each skipped when its result already exists:
  1. train          training/train.py (it resumes by itself from last.pt)
  2. bgquiz_<f>     zero-shot quiz on all background facts at snapshot f (probe.py --cap 0)
  3. probe_<f>      the probe at snapshot f (probe.py)
State from an earlier session is read from an input folder holding snowball_state.json (uploaded by launch.py).
Nothing secret is used here: no tokens and no internet.
"""
import argparse, json, os, shutil, subprocess, sys, time

PLAN_NAME = "__PLAN__"  # launch.py replaces this
START = time.time()


def find_dir(marker, roots=("/kaggle/input",)):
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if marker in filenames:
                return dirpath
    return None


def log(msg):
    print(f"[runner {time.time() - START:7.0f}s] {msg}", flush=True)


def remaining(plan):
    return plan["session_seconds"] - (time.time() - START)


def gpu_count(py):
    try:
        r = subprocess.run(py + ["-c", "import torch; print(torch.cuda.device_count())"], capture_output=True, text=True, timeout=120)
        return int(r.stdout.strip() or 0)
    except Exception:
        return 0


def run(cmd, plan, cwd, env=None):
    """Run a stage; stop it before the session limit so outputs get saved. Returns True if it finished."""
    budget = remaining(plan) - plan["save_margin_seconds"]
    if budget <= 60:
        log("no time left for: " + " ".join(cmd[:3]))
        return False
    log("RUN " + " ".join(cmd))
    try:
        p = subprocess.run(cmd, cwd=cwd, timeout=budget, env=env)
    except subprocess.TimeoutExpired:
        log("stopped at the session time limit; will resume next session")
        return False
    if p.returncode != 0:
        raise SystemExit(f"stage failed with exit code {p.returncode}: {' '.join(cmd)}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=PLAN_NAME)
    ap.add_argument("--bundle", default=None, help="folder with snowball_bundle.json (default: search /kaggle/input)")
    ap.add_argument("--state", default=None, help="folder with snowball_state.json (default: search /kaggle/input)")
    ap.add_argument("--work", default="/kaggle/working", help="outputs (downloaded after the session)")
    ap.add_argument("--code", default=None, help="scratch copy of the code (default: /tmp/snowball_code, not downloaded)")
    a = ap.parse_args()

    bundle = a.bundle or find_dir("snowball_bundle.json")
    if not bundle:
        raise SystemExit("bundle not found (expected snowball_bundle.json in an input dataset)")
    plan = json.load(open(os.path.join(bundle, "plans", f"{a.plan}.json")))
    log(f"plan {a.plan}: {json.dumps(plan)}")

    # Code is copied to a writable place; big data files are linked, not copied.
    code = a.code or "/tmp/snowball_code"
    if not os.path.isdir(code):
        shutil.copytree(bundle, code, symlinks=True, ignore=shutil.ignore_patterns("data"))
        os.makedirs(os.path.join(code, "data"), exist_ok=True)
        for f in os.listdir(os.path.join(bundle, "data")):
            os.symlink(os.path.join(bundle, "data", f), os.path.join(code, "data", f))
    out = os.path.join(a.work, "out", a.plan)
    os.makedirs(out, exist_ok=True)

    state = a.state or find_dir("snowball_state.json")
    if state and os.path.isdir(os.path.join(state, a.plan)):
        log(f"restoring state from {state}")
        shutil.copytree(os.path.join(state, a.plan), out, dirs_exist_ok=True)

    py = [sys.executable, "-I"]
    data = os.path.join(code, "data", plan["data"])
    train_dir = os.path.join(out, "train")
    fracs = plan["snapshots"]
    status = {"plan": a.plan, "done": False, "stages": {}}

    def write_status():
        status["elapsed_seconds"] = round(time.time() - START)
        json.dump(status, open(os.path.join(out, "status.json"), "w"), indent=1)

    train_cmd = py + [os.path.join(code, "training", "train.py"), "--data", data, "--out", train_dir,
                      "--seed", str(plan["seed"]), "--snapshots", ",".join(str(f) for f in fracs)] + plan.get("train_args", [])
    if plan.get("cdi"):
        train_cmd += ["--cdi", os.path.join(code, "data", plan["cdi"])]
    final_snap = os.path.join(train_dir, f"snap_{max(fracs):.3f}.pt")

    def stages(f):
        """The quiz and probe commands for snapshot f, as (name, result path, command)."""
        snap = os.path.join(train_dir, f"snap_{f:.3f}.pt")
        for stage, items, extra in (
                ("bgquiz", plan.get("bgquiz", "facts/background_quiz.jsonl"), ["--cap", "0"]),
                ("probe", plan.get("items", "facts/probe_items.jsonl"), plan.get("probe_args", []))):
            if stage == "probe" and f not in plan.get("probe_at", fracs):
                continue
            name = f"{stage}_{f:.3f}"
            res = os.path.join(out, f"{name}.json")
            yield name, res, py + [os.path.join(code, "probes", "probe.py"), "--snapshot", snap,
                                   "--items", os.path.join(code, items), "--world", os.path.join(code, "facts", "world.json"),
                                   "--replay", data, "--seed", str(plan["seed"]), "--out", res + ".partial"] + extra

    def do_stages(f, env=None):
        for name, res, cmd in stages(f):
            if not os.path.exists(res):
                if not run(cmd, plan, code, env):
                    status["stages"][name] = "incomplete"
                    write_status()
                    return False
                os.replace(res + ".partial", res)
            status["stages"][name] = "done"
            write_status()
        return True

    overlap = plan.get("overlap", "auto")
    if overlap == "auto":
        overlap = gpu_count(py) >= 2
    if overlap and not os.path.exists(final_snap):
        # Two GPUs: training keeps going on GPU 0 while GPU 1 quizzes and probes each finished snapshot.
        # Same commands and results as the one-GPU order; only the waiting overlaps.
        log("overlap mode: training on GPU 0, probes on GPU 1")
        tr = subprocess.Popen(train_cmd, cwd=code, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        gpu1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
        try:
            for f in sorted(fracs):
                snap = os.path.join(train_dir, f"snap_{f:.3f}.pt")
                while not os.path.exists(snap):
                    if tr.poll() is not None:
                        break
                    if remaining(plan) - plan["save_margin_seconds"] <= 60:
                        log("session time limit while training; will resume next session")
                        status["stages"]["train"] = "incomplete"
                        write_status()
                        return
                    time.sleep(20)
                if not os.path.exists(snap):
                    raise SystemExit(f"training ended (exit {tr.returncode}) without {os.path.basename(snap)}")
                if not do_stages(f, gpu1):
                    return
            left = remaining(plan) - plan["save_margin_seconds"]
            try:
                tr.wait(timeout=max(1, left))
            except subprocess.TimeoutExpired:
                log("session time limit while training; will resume next session")
                status["stages"]["train"] = "incomplete"
                write_status()
                return
            if tr.returncode != 0:
                raise SystemExit(f"training failed with exit code {tr.returncode}")
        finally:
            if tr.poll() is None:
                tr.terminate()
                try:
                    tr.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    tr.kill()

    # 1. train (one GPU, or the overlap run above already finished it)
    if not os.path.exists(final_snap):
        if not run(train_cmd, plan, code) or not os.path.exists(final_snap):
            status["stages"]["train"] = "incomplete"
            write_status()
            return
    status["stages"]["train"] = "done"
    write_status()

    # 2-3. quizzes and probes, earliest snapshot first (anything not done yet)
    for f in sorted(fracs):
        if not do_stages(f):
            return

    status["done"] = True
    write_status()
    # The resume state is no longer needed once everything is done; keep the downloads small.
    for f in ("last.pt",):
        p = os.path.join(train_dir, f)
        if os.path.exists(p) and plan.get("drop_resume_state_when_done", True):
            os.remove(p)
    log("ALL STAGES DONE")


if __name__ == "__main__":
    main()
