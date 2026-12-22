"""Revision experiments (OJ-COMS R1/R2).  Resumable; each record is one run (JSON line).

  python run_revision.py --exp compare   # PPO variants, non-SLM control, per-scale PPO  (N=1000, 50 seeds)
  python run_revision.py --exp tiercost  # E_think / tau_think scaling                    (N=1000, 20 seeds)
  python run_revision.py --exp rtt       # twin round-trip latency                         (N=1000, 20 seeds)
  python run_revision.py --exp semantic  # richer model-quality channel, tier policies      (N=1000, 20 seeds)
  python run_revision.py --exp detect    # Security-Critic detection-rate sweep             (N=1000, 20 seeds)
Use --part i/n to split an experiment into chunks.
"""
import argparse, json, os, time
import numpy as np
import ecoedge_sim as E

W = lambda p: (lambda w: {k: w[k] for k in w.files})(np.load(p))
def weights():
    return dict(base=W("ppo_weights.npz"), tw200=W("weights/ppo_twin_sec_N200.npz"),
                p400=W("weights/ppo_N400.npz"), p1000=W("weights/ppo_N1000.npz"),
                tw1000=W("weights/ppo_twin_sec_N1000.npz") if os.path.exists("weights/ppo_twin_sec_N1000.npz") else None)

def jobs(exp, w, seeds20, seeds50):
    N = 1000
    J = []   # (label, algo, cfg, weights, extra)
    if exp == "compare":
        for s in seeds50:
            c = E.Config(n_edge=N)
            J += [(s, "PPO_FIT", "PPO_FIT", c, w["base"], {}),
                  (s, "PPO_SEC", "PPO_SEC", c, w["base"], {}),
                  (s, "PPO_TWIN_SEC", "PPO_TWIN_SEC_N200", c, w["tw200"], {}),
                  (s, "PPO_FIT", "PPO_FIT_N400", c, w["p400"], {}),
                  (s, "PPO_FIT", "PPO_FIT_N1000", c, w["p1000"], {}),
                  (s, "ECO_EDGE", "ECO_NONSLM", E.Config(n_edge=N, no_slm=True), None, {}),
                  (s, "ECO_EDGE", "ECO_EDGE", c, None, {}),
                  (s, "NEXT_FIT", "NEXT_FIT", c, None, {}),
                  (s, "DQN_FIT", "DQN_FIT", c, None, {})]
            if w["tw1000"] is not None:
                J.append((s, "PPO_TWIN_SEC", "PPO_TWIN_SEC_N1000", c, w["tw1000"], {}))
    elif exp == "tiercost":
        for sc in (0.0, 0.5, 1.0, 1.5, 2.0):
            for s in seeds20:
                J.append((s, "ECO_EDGE", f"ECO_both_x{sc}", E.Config(n_edge=N, think_e_scale=sc, think_t_scale=sc), None, dict(e_scale=sc, t_scale=sc)))
        for sc in (0.5, 2.0):
            for s in seeds20:
                J.append((s, "ECO_EDGE", f"ECO_E_x{sc}", E.Config(n_edge=N, think_e_scale=sc), None, dict(e_scale=sc, t_scale=1.0)))
                J.append((s, "ECO_EDGE", f"ECO_T_x{sc}", E.Config(n_edge=N, think_t_scale=sc), None, dict(e_scale=1.0, t_scale=sc)))
    elif exp == "rtt":
        for rtt in (0.0, 5.0, 10.0, 20.0, 40.0):
            for s in seeds20:
                J.append((s, "ECO_EDGE", f"ECO_rtt{rtt}", E.Config(n_edge=N, twin_rtt_ms=rtt), None, dict(rtt=rtt)))
                J.append((s, "PPO_TWIN_SEC", f"PPOTWIN_rtt{rtt}", E.Config(n_edge=N, twin_rtt_ms=rtt), w["tw200"], dict(rtt=rtt)))
    elif exp == "semantic":
        pol = {"elastic": {}, "fixed0.5B": dict(use_elastic=False, fixed_tier="0.5B"),
               "fixed1.1B": dict(use_elastic=False, fixed_tier="1.1B"), "fixed2.7B": dict(use_elastic=False, fixed_tier="2.7B")}
        for tn in (0.0, 0.4):
            for pc in (0.0, 0.3, 0.6):
                for name, kw in pol.items():
                    for s in seeds20:
                        c = E.Config(n_edge=N, semantic=(pc > 0), p_complex=pc, twin_noise=tn, **kw)
                        J.append((s, "ECO_EDGE", f"sem_{name}", c, None, dict(policy=name, p_complex=pc, twin_noise=tn)))
    elif exp == "detect":
        for pd in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            for s in seeds20:
                J.append((s, "ECO_EDGE", f"ECO_det{pd}", E.Config(n_edge=N, sec_detect=pd), None, dict(sec_detect=pd)))
                J.append((s, "PPO_SEC", f"PPOSEC_det{pd}", E.Config(n_edge=N, sec_detect=pd), w["base"], dict(sec_detect=pd)))
    return J

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--out", default="results_revision")
    ap.add_argument("--budget", type=float, default=270.0, help="seconds before stopping (resumable)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/{a.exp}.jsonl"
    done = set()
    if os.path.exists(path):
        for l in open(path):
            d = json.loads(l); done.add((d["algo"], d["seed"], json.dumps(d.get("_key"), sort_keys=True)))
    w = weights(); t0 = time.time(); n = 0; total = 0
    J = jobs(a.exp, w, range(1, 21), range(1, 51))
    with open(path, "a") as f:
        for (seed, algo, label, cfg, wt, extra) in J:
            total += 1
            key = dict(extra, cfgsig=[cfg.think_e_scale, cfg.think_t_scale, cfg.twin_rtt_ms, cfg.semantic, cfg.p_complex, cfg.twin_noise, cfg.sec_detect, cfg.use_elastic, cfg.fixed_tier])
            if (label, seed, json.dumps(key, sort_keys=True)) in done: continue
            if time.time() - t0 > a.budget: continue
            r = E.run(algo, cfg, seed, ppo_weights=wt, label=label)
            d = E.result_to_dict(r); d.update(extra); d["exp"] = a.exp; d["_key"] = key
            f.write(json.dumps(d) + "\n"); f.flush(); n += 1
    left = total - len(done) - n
    print(f"{a.exp}: ran {n} this call, ~{left} remaining of {total}")
