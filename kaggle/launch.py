"""Launch Snowball runs on Kaggle from the laptop and collect the results (owner: f86cbd).

Uses the Kaggle command-line tool that is already signed in on this Mac. It never reads or prints the token.

  .venv/bin/python kaggle/launch.py bundle            # build kaggle/build/bundle and upload it as a dataset
  .venv/bin/python kaggle/launch.py run pilot         # push -> wait -> download -> repeat until the plan is done
  .venv/bin/python kaggle/launch.py status pilot      # one status check
  .venv/bin/python kaggle/launch.py fetch pilot       # download the latest outputs into results/kaggle/pilot/

Between sessions, the downloaded out/<plan>/ folder is uploaded as dataset <user>/snowball-state-<plan>,
so the next session picks up where the last one stopped (train.py resumes from last.pt; finished stages are skipped).
"""
import argparse, json, os, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD = os.path.join(ROOT, "kaggle", "build")
CODE_DIRS = ["generators", "models", "training", "probes", "analysis", "facts"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def sh(cmd, check=True, capture=True):
    p = subprocess.run(cmd, capture_output=capture, text=True)
    if check and p.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return (p.stdout or "") + (p.stderr or "")


def username():
    for line in sh(["kaggle", "config", "view"]).splitlines():
        if "username:" in line:
            return line.split(":", 1)[1].strip()
    raise SystemExit("Kaggle tool is not signed in")


def plan_files():
    d = os.path.join(ROOT, "kaggle", "plans")
    return {f[:-5]: json.load(open(os.path.join(d, f))) for f in os.listdir(d) if f.endswith(".json")}


def build_bundle():
    b = os.path.join(BUILD, "bundle")
    shutil.rmtree(b, ignore_errors=True)
    os.makedirs(os.path.join(b, "data"))
    for d in CODE_DIRS:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(b, d), ignore=SKIP)
    shutil.copytree(os.path.join(ROOT, "kaggle", "plans"), os.path.join(b, "plans"))
    need = set()
    for p in plan_files().values():
        need.add(p["data"])
        need.update(p["data"] + s for s in (".tok.bin", ".tok.bin.json"))
        if p.get("cdi"):
            need.add(p["cdi"])
    missing = []
    for f in sorted(need):
        src = os.path.join(ROOT, "data", "clean", f)
        if os.path.exists(src):
            os.link(src, os.path.join(b, "data", f))  # hard link: no extra disk space
        elif not f.endswith((".tok.bin", ".tok.bin.json")):
            missing.append(f)
    if missing:
        raise SystemExit(f"missing data files in data/clean/: {missing}")
    if not os.path.exists(os.path.join(b, "models", "tokenizer.json")):
        raise SystemExit("models/tokenizer.json missing")
    git = sh(["git", "-C", ROOT, "rev-parse", "HEAD"], check=False).strip()
    json.dump({"git_commit": git, "built": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(b, "snowball_bundle.json"), "w"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(b) for f in fs)
    print(f"bundle built: {size / 1e6:.0f} MB, commit {git[:8]}")
    return b


def upload_dataset(folder, slug, title):
    user = username()
    json.dump({"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]},
              open(os.path.join(folder, "dataset-metadata.json"), "w"))
    exists = sh(["kaggle", "datasets", "status", f"{user}/{slug}"], check=False)
    if "ready" in exists.lower() or "pending" in exists.lower():
        print(sh(["kaggle", "datasets", "version", "-p", folder, "-m", time.strftime("%Y-%m-%d %H:%M"),
                  "--dir-mode", "zip", "-q"]))
    else:
        print(sh(["kaggle", "datasets", "create", "-p", folder, "--dir-mode", "zip", "-q"]))
    # Wait until Kaggle serves THIS version: "ready" alone can still describe the previous one (2026-12-27: a run
    # started on the old bundle). The new version's files carry a fresh timestamp; wait for every file to show.
    want = {os.path.relpath(os.path.join(r, f), folder) for r, _, fs in os.walk(folder) for f in fs} - {"dataset-metadata.json"}
    t0 = time.time()
    for _ in range(120):
        time.sleep(15)
        st = sh(["kaggle", "datasets", "status", f"{user}/{slug}"], check=False).lower()
        listed = sh(["kaggle", "datasets", "files", f"{user}/{slug}", "--page-size", "1000", "--csv"], check=False)
        names = {l.split(",")[0] for l in listed.splitlines()[1:]}
        if "ready" in st and want <= names and time.time() - t0 > 60:
            return
    raise SystemExit(f"dataset {slug} not ready after 30 min")


def slug(plan):
    return plan.replace("_", "-")      # Kaggle turns "_" into "-" in a notebook's address (main_s0 -> main-s0)


def kernel_ref(plan):
    return f"{username()}/snowball-{slug(plan)}"


def push(plan, with_state):
    user = username()
    k = os.path.join(BUILD, f"kernel-{plan}")
    shutil.rmtree(k, ignore_errors=True)
    os.makedirs(k)
    src = open(os.path.join(ROOT, "kaggle", "runner.py")).read().replace('PLAN_NAME = "__PLAN__"', f'PLAN_NAME = "{plan}"')
    open(os.path.join(k, "runner.py"), "w").write(src)
    sources = [f"{user}/snowball-bundle"] + ([f"{user}/snowball-state-{slug(plan)}"] if with_state else [])
    json.dump({"id": f"{user}/snowball-{slug(plan)}", "title": f"snowball-{slug(plan)}", "code_file": "runner.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
               "enable_internet": False, "machine_shape": "NvidiaTeslaT4", "dataset_sources": sources,
               "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(os.path.join(k, "kernel-metadata.json"), "w"), indent=1)
    while True:      # Kaggle runs at most 2 GPU jobs at once: wait for a free slot instead of failing
        out = sh(["kaggle", "kernels", "push", "-p", k], check=False)
        if "Maximum batch GPU session count" not in out:
            break
        print(time.strftime("%H:%M"), "both Kaggle GPU slots busy; retrying in 5 min", flush=True); time.sleep(300)
    if "successfully pushed" not in out:
        raise SystemExit("push failed: " + out)
    print(out)


def status(plan):
    out = sh(["kaggle", "kernels", "status", kernel_ref(plan)], check=False).lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in out:
            return s
    return out.strip()


def fetch(plan):
    d = os.path.join(ROOT, "results", "kaggle", plan)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    sh(["kaggle", "kernels", "output", kernel_ref(plan), "-p", d], check=False)
    st = os.path.join(d, "out", plan, "status.json")
    return d, (json.load(open(st)) if os.path.exists(st) else None)


def save_state(plan, d):
    s = os.path.join(BUILD, f"state-{plan}")
    shutil.rmtree(s, ignore_errors=True)
    shutil.copytree(os.path.join(d, "out"), s)
    json.dump({"plan": plan}, open(os.path.join(s, "snowball_state.json"), "w"))
    upload_dataset(s, f"snowball-state-{slug(plan)}", f"snowball-state-{slug(plan)}")


def run_plan(plan, max_sessions):
    with_state = False
    for session in range(1, max_sessions + 1):
        print(f"--- session {session}: pushing {plan}")
        push(plan, with_state)
        time.sleep(30)
        while (s := status(plan)) in ("running", "queued"):
            time.sleep(60)
        print(f"session {session} ended: {s}")
        d, st = fetch(plan)
        if s != "complete" or st is None:
            log = [f for f in os.listdir(d) if f.endswith(".log")]
            raise SystemExit(f"session failed ({s}); see {d}/{log[0] if log else ''}")
        print(json.dumps(st["stages"]))
        if st["done"]:
            print(f"plan {plan} DONE; results in {d}")
            return
        save_state(plan, d)
        with_state = True
    raise SystemExit(f"plan {plan} not done after {max_sessions} sessions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bundle", "run", "status", "fetch", "push"])
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--max-sessions", type=int, default=6)
    ap.add_argument("--from", dest="src", default=None, help="bundle: upload this prebuilt folder instead (smoke tests)")
    a = ap.parse_args()
    if a.cmd == "bundle":
        upload_dataset(a.src or build_bundle(), "snowball-bundle", "snowball-bundle")
    elif a.cmd == "run":
        run_plan(a.plan, a.max_sessions)
    elif a.cmd == "push":
        push(a.plan, with_state=False)
    elif a.cmd == "status":
        print(status(a.plan))
    elif a.cmd == "fetch":
        print(fetch(a.plan))


if __name__ == "__main__":
    main()
