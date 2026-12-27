"""Wait for a plan already pushed to Kaggle, then continue it like `launch.py run` (owner: f25963).
  .venv/bin/python -I kaggle/watch.py pilot [--max-sessions 3]
Unlike `run`, it does not push first, so it can pick up a session that is already queued or running."""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launch as L

def main(plan, max_sessions=3):
    for session in range(1, max_sessions + 1):
        while True:
            s = L.status(plan)
            if s in ("running", "queued"):
                time.sleep(60); continue
            if "cannot access" in s or "authentication" in s or "denied" in s:   # Kaggle sign-in blips (2026-12-27 ~04:40)
                print(time.strftime("%H:%M"), "kaggle access blip; retrying in 5 min", flush=True)
                time.sleep(300); continue
            break
        print(time.strftime("%H:%M"), f"session {session} ended: {s}", flush=True)
        d, st = L.fetch(plan)
        if s != "complete" or st is None:
            raise SystemExit(f"session failed ({s}); outputs in {d}")
        print(json.dumps(st["stages"]), flush=True)
        if st["done"]:
            return print(f"plan {plan} DONE; results in {d}")
        L.save_state(plan, d); L.push(plan, True); time.sleep(30)
    raise SystemExit(f"plan {plan} not done after {max_sessions} sessions")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
