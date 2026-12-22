"""Quick reproducibility check (about one minute on one core).

Re-runs a sample of stored experiments with the simulator in this repository and requires an EXACT match with the
raw records in results/ and results_revision/.  Exit code 0 = all reproduced.
    python check_reproducibility.py
"""
import json, os, sys
import numpy as np
import ecoedge_sim as E

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
L = lambda p: [json.loads(l) for l in open(p)]
W = lambda p: (lambda w: {k: w[k] for k in w.files})(np.load(p))
KEYS = ["success", "n_tasks", "fail_deadline", "fail_capacity", "fail_security", "energy_exec_J", "energy_think_J", "energy_coord_J", "mean_latency_ms"]
same = lambda a, b: all(a[k] == b[k] for k in KEYS)
base, tw, p400 = W("ppo_weights.npz"), W("weights/ppo_twin_sec_N1000.npz"), W("weights/ppo_N400.npz")
sc = {(r["algo"], r["n_edge"], r["seed"]): r for r in L("results/scale.jsonl")}
cp = {(r["algo"], r["seed"]): r for r in L("results_revision/compare.jsonl")}
res = []
for algo, seed, n in [("ECO_EDGE", 7, 1000), ("PPO_FIT", 7, 1000), ("DQN_FIT", 7, 400), ("NEXT_FIT", 3, 200), ("RANDOM_FIT", 3, 200)]:
    r = E.run(algo, E.Config(n_edge=n), seed, ppo_weights=base if algo == "PPO_FIT" else None)
    res.append((f"results/scale.jsonl  {algo} N={n} seed={seed}", same(r.__dict__, sc[(algo, n, seed)])))
for algo, label, cfg, w in [("PPO_TWIN_SEC", "PPO_TWIN_SEC_N1000", E.Config(n_edge=1000), tw), ("PPO_FIT", "PPO_FIT_N400", E.Config(n_edge=1000), p400),
                            ("ECO_EDGE", "ECO_NONSLM", E.Config(n_edge=1000, no_slm=True), None), ("PPO_SEC", "PPO_SEC", E.Config(n_edge=1000), base)]:
    r = E.run(algo, cfg, 5, ppo_weights=w, label=label)
    res.append((f"results_revision/compare.jsonl  {label} seed=5", same(r.__dict__, cp[(label, 5)])))
for name, ok in res: print("PASS" if ok else "FAIL", name)
sys.exit(0 if all(ok for _, ok in res) else 1)
