"""A4 diagnostic: frozen g1() on the background quiz at every checkpoint of main seed 0. Probe files are not read."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_gate as P
d = sys.argv[1]; out = {}
for p in sorted(glob.glob(os.path.join(d, "bgquiz_*.json"))):
    bg = json.load(open(p)); g = P.g1(bg); out[round(bg["snapshot_fraction"], 3)] = g
    print(f"{bg['snapshot_fraction']:.3f}: revealed {g['acc_revealed']:.3f} unrevealed {g['acc_unrevealed']:.3f} diff p {g['p_diff_le_0']:.3f} "
          f"dose rho {g['spearman_rho']:+.2f} (p {g['spearman_p']:.3f})  G1 {'PASS' if g['pass'] else 'fail'}")
json.dump(out, open(os.path.join(d, "a4_diagnostic.json"), "w"), indent=1)
