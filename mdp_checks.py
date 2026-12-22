"""Additional MDP checks for the revision (R1-6, R1-9, R2-6).
 (a) convergence in the number of SoC bins, (b) distribution of the value gap over states,
 (c) sensitivity to the calibrated w2, (d) does the long-horizon term ever matter (drain scaling)?"""
import json, numpy as np
import mdp_vi as vi

GAMMA = 0.99
def configured_policy(nb, lo=0.3, hi=0.7):
    B = (np.arange(nb) + 0.5) / nb; pol = np.zeros((nb, 3), dtype=int)
    for k in range(3):
        pol[:, k] = np.minimum(np.where(B > hi, 2, np.where(B >= lo, 1, 0)), k)
    return pol
def gap_stats(V, Vc):
    g = 100 * (V - Vc) / np.abs(V)
    return dict(mean=float(g.mean()), p50=float(np.percentile(g, 50)), p90=float(np.percentile(g, 90)),
                p99=float(np.percentile(g, 99)), max=float(g.max()), frac_states_gap_gt_1pct=float((g > 1).mean()),
                frac_states_gap_zero=float((np.abs(g) < 1e-9).mean()))
def first_change(pol, k, nb):
    return [round((i + 0.5) / nb, 3) for i in range(1, nb) if pol[i, k] != pol[i - 1, k]]
out = {}

# (a)+(b) bin-count convergence and gap distribution
out["bins"] = {}
for nb in (100, 200, 400, 800, 1600):
    vi.NB = nb
    w2 = vi.greedy_w2_for_upper_threshold(0.7)
    V, Q, pol, it = vi.value_iteration(w2, GAMMA)
    gp = vi.greedy_policy(w2); Vc = vi.policy_value(configured_policy(nb), w2, GAMMA)
    out["bins"][nb] = dict(w2=float(w2), iters=it, policy_differs_from_greedy_frac=float((pol != gp).mean()),
                           vi_thresholds_mid=first_change(pol, 1, nb), vi_thresholds_slow=first_change(pol, 2, nb),
                           deployed_vs_optimal_gap=gap_stats(V, Vc))
    print("bins", nb, out["bins"][nb]["vi_thresholds_mid"], out["bins"][nb]["vi_thresholds_slow"], out["bins"][nb]["deployed_vs_optimal_gap"]["mean"], flush=True)

# (c) sensitivity to the calibrated w2 (R1-6: w2 was set to reproduce the deployed upper threshold)
vi.NB = 400; w2c = vi.greedy_w2_for_upper_threshold(0.7); out["w2_sweep"] = {}
for mult in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
    w2 = w2c * mult
    V, Q, pol, it = vi.value_iteration(w2, GAMMA); Vc = vi.policy_value(configured_policy(400), w2, GAMMA)
    out["w2_sweep"][mult] = dict(w2=float(w2), vi_thresholds_mid=first_change(pol, 1, 400), vi_thresholds_slow=first_change(pol, 2, 400),
                                 deployed_vs_optimal_gap=gap_stats(V, Vc))
    print("w2 x", mult, out["w2_sweep"][mult]["vi_thresholds_mid"], out["w2_sweep"][mult]["vi_thresholds_slow"], round(out["w2_sweep"][mult]["deployed_vs_optimal_gap"]["mean"], 2), flush=True)

# (d) does the Bellman term matter? scale the per-decision drain until it can
vi.NB = 400; w2 = w2c; gp = vi.greedy_policy(w2); out["drain_scaling"] = {}
E_CAP0 = vi.E_CAP
for scale in (1, 100, 1000, 3000):
    vi.E_CAP = E_CAP0 / scale
    V, Q, pol, it = vi.value_iteration(w2, GAMMA)
    drain_frac = (vi.E_EXEC + vi.TIERS[1]["E"] + vi.E_COORD) / vi.E_CAP
    out["drain_scaling"][scale] = dict(drain_fraction_per_decision=float(drain_frac), policy_differs_from_greedy_frac=float((pol != gp).mean()))
    print("drain x", scale, f"{drain_frac:.2e}", (pol != gp).mean(), flush=True)
vi.E_CAP = E_CAP0
json.dump(out, open("analysis_revision/mdp_checks.json", "w"), indent=1)
