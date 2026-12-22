"""Aggregate the revision experiments -> analysis_revision/summary.md + summary.json"""
import json, os, sys
import numpy as np
from scipy import stats
R = "results_revision"; OUT = "analysis_revision"; os.makedirs(OUT, exist_ok=True)
def load(p): return [json.loads(l) for l in open(p)]
def by(rows, key):
    d = {}
    for r in rows: d.setdefault(key(r), {})[r["seed"]] = r
    return d
tot = lambda r: r["energy_exec_J"] + r["energy_think_J"] + r["energy_coord_J"]
ms = lambda x: f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}"
out = {}; md = []

# ------------------------------------------------------------ 1. comparison -------------
C = by(load(f"{R}/compare.jsonl"), lambda r: r["algo"])
W = (0.4, 0.3, 0.3)
def dB(r, r0):
    s = r["success"]/r["n_tasks"]; s0 = r0["success"]/r0["n_tasks"]
    return W[0]*(s-s0)/s0 + W[1]*(r0["mean_latency_ms"]-r["mean_latency_ms"])/r0["mean_latency_ms"] + W[2]*(r0["energy_exec_J"]-r["energy_exec_J"])/r0["energy_exec_J"]
def omega(r, r0): return (r["energy_think_J"]+r["energy_coord_J"])/r0["energy_exec_J"]
order = ["NEXT_FIT","DQN_FIT","PPO_FIT","PPO_FIT_N400","PPO_FIT_N1000","PPO_SEC","PPO_TWIN_SEC_N200","PPO_TWIN_SEC_N1000","ECO_NONSLM","ECO_EDGE"]
md.append("## 1. N=1000, 50 seeds (mean ± std)\n")
md.append("| Orchestrator | Succ % | Lat cond (ms) | Lat benign (ms) | Lat penalised (ms) | p95 benign | Adv exec % | Eexec kJ | Ethink kJ | Etot kJ |\n|---|---|---|---|---|---|---|---|---|---|")
S = {}
for a in order:
    if a not in C: continue
    rs = [C[a][s] for s in sorted(C[a])]
    row = dict(succ=[100*r["success"]/r["n_tasks"] for r in rs], lat=[r["mean_latency_ms"] for r in rs],
               latb=[r["mean_latency_benign_ms"] for r in rs], latp=[r["mean_latency_pen_ms"] for r in rs],
               p95b=[r["p95_latency_benign_ms"] for r in rs], adv=[100*r["adv_executed"]/max(1,r["adv_total"]) for r in rs],
               ex=[r["energy_exec_J"]/1e3 for r in rs], th=[r["energy_think_J"]/1e3 for r in rs], tot=[tot(r)/1e3 for r in rs])
    S[a] = row
    md.append(f"| {a} | {ms(row['succ'])} | {ms(row['lat'])} | {ms(row['latb'])} | {ms(row['latp'])} | {ms(row['p95b'])} | {ms(row['adv'])} | {ms(row['ex'])} | {np.mean(row['th']):.2f} | {ms(row['tot'])} |")
out["comparison"] = {a: {k: float(np.mean(v)) for k, v in r.items()} for a, r in S.items()}

md.append("\n## 2. Agentic efficiency: benefit and cost separately, two references (per-seed paired)\n")
md.append("| Orchestrator | ΔB vs Next-Fit | Ω vs Next-Fit | η_A (Next-Fit ref) | ΔB vs PPO | Ω vs PPO | η_A (PPO ref) |\n|---|---|---|---|---|---|---|")
eta = {}
for a in order:
    if a not in C or a in ("NEXT_FIT",): continue
    cells = []
    for ref in ("NEXT_FIT", "PPO_FIT"):
        if a == ref: cells += ["0", "–", "0"]; continue
        seeds = sorted(set(C[a]) & set(C[ref]))
        b = np.array([dB(C[a][s], C[ref][s]) for s in seeds]); o = np.array([omega(C[a][s], C[ref][s]) for s in seeds])
        e = b/o; eta[(a, ref)] = e
        cells += [f"{b.mean():.3f}", f"{o.mean():.4f}", f"{e.mean():.1f}"]
    md.append(f"| {a} | " + " | ".join(cells) + " |")
out["eta"] = {f"{a}|{r}": float(v.mean()) for (a, r), v in eta.items()}

md.append("\n## 3. Paired tests at N=1000, ECO_EDGE vs each (paired t, Cohen's d_z of paired differences)\n")
md.append("| vs | Δ success (pp) | 95% CI | d_z | Δ latency benign (ms) | d_z | Δ Etot (kJ) | d_z |\n|---|---|---|---|---|---|---|---|")
def paired(a, b, key):
    s = sorted(set(C[a]) & set(C[b])); x = np.array([key(C[a][i]) for i in s]) - np.array([key(C[b][i]) for i in s])
    se = x.std(ddof=1)/np.sqrt(len(x)); h = stats.t.ppf(.975, len(x)-1)*se
    return x.mean(), (x.mean()-h, x.mean()+h), x.mean()/x.std(ddof=1)
for b in [o for o in order if o != "ECO_EDGE" and o in C]:
    m1, ci1, d1 = paired("ECO_EDGE", b, lambda r: 100*r["success"]/r["n_tasks"])
    m2, ci2, d2 = paired("ECO_EDGE", b, lambda r: r["mean_latency_benign_ms"])
    m3, ci3, d3 = paired("ECO_EDGE", b, lambda r: tot(r)/1e3)
    md.append(f"| {b} | {m1:+.2f} | [{ci1[0]:+.2f}, {ci1[1]:+.2f}] | {d1:.1f} | {m2:+.1f} | {d2:.1f} | {m3:+.1f} | {d3:.1f} |")

# ------------------------------------------------ 4. original ablation: effect sizes ---------
if os.path.exists("results/ablation.jsonl"):
    A = by(load("results/ablation.jsonl"), lambda r: r["algo"]); full = A["A_full"]
    md.append("\n## 4. Ablation effect sizes (paired by seed vs full ECO-EDGE, N=1000, 50 seeds)\n")
    md.append("| Configuration | Δ success (pp) | 95% CI | d_z | practical? (|Δ|≥1 pp) |\n|---|---|---|---|---|")
    for k in A:
        if k == "A_full": continue
        s = sorted(set(A[k]) & set(full)); x = np.array([100*(A[k][i]["success"]/A[k][i]["n_tasks"] - full[i]["success"]/full[i]["n_tasks"]) for i in s])
        h = stats.t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        md.append(f"| {k} | {x.mean():+.2f} | [{x.mean()-h:+.2f}, {x.mean()+h:+.2f}] | {x.mean()/x.std(ddof=1):.1f} | {'yes' if abs(x.mean())>=1 else 'no (statistically detectable only)'} |")

# -------------------------------------------------------------- 5. tier-cost scaling -----------
T = load(f"{R}/tiercost.jsonl")
ref_ppo = np.mean(S["PPO_FIT"]["tot"]); ref_ppo_s = np.mean(S["PPO_FIT"]["succ"]); ref_ppo_l = np.mean(S["PPO_FIT"]["latb"])
md.append(f"\n## 5. Scaling of SLM inference energy / latency (20 seeds; PPO reference: Etot {ref_ppo:.1f} kJ, success {ref_ppo_s:.1f}%, benign latency {ref_ppo_l:.1f} ms)\n")
md.append("| Setting | Succ % | Lat benign (ms) | Ethink kJ | Etot kJ | Etot gap vs PPO |\n|---|---|---|---|---|---|")
g = {}
for r in T: g.setdefault(r["algo"], []).append(r)
def key_t(n): return (0 if "both" in n else 1, float(n.split("x")[-1]), n)
for n in sorted(g, key=key_t):
    rs = g[n]; s = [100*r["success"]/r["n_tasks"] for r in rs]; l = [r["mean_latency_benign_ms"] for r in rs]
    th = np.mean([r["energy_think_J"] for r in rs])/1e3; et = np.mean([tot(r) for r in rs])/1e3
    md.append(f"| {n} | {np.mean(s):.1f} | {np.mean(l):.1f} | {th:.2f} | {et:.1f} | {100*(et/ref_ppo-1):+.0f}% |")

# -------------------------------------------------------------- 6. twin RTT --------------------
Rr = load(f"{R}/rtt.jsonl"); g = {}
for r in Rr: g.setdefault((r["algo"].split("_rtt")[0], r["rtt"]), []).append(r)
md.append("\n## 6. Twin round-trip latency per decision (20 seeds)\n")
md.append("| RTT (ms) | ECO-EDGE succ % | ECO-EDGE lat benign | PPO+twin+sec succ % | PPO+twin+sec lat benign |\n|---|---|---|---|---|")
for rtt in sorted({k[1] for k in g}):
    e = g[("ECO", rtt)]; p = g[("PPOTWIN", rtt)]
    md.append(f"| {rtt:g} | {np.mean([100*r['success']/r['n_tasks'] for r in e]):.1f} | {np.mean([r['mean_latency_benign_ms'] for r in e]):.1f} | {np.mean([100*r['success']/r['n_tasks'] for r in p]):.1f} | {np.mean([r['mean_latency_benign_ms'] for r in p]):.1f} |")

# -------------------------------------------------------------- 7. semantic channel ------------
Sm = load(f"{R}/semantic.jsonl"); g = {}
for r in Sm: g.setdefault((r["twin_noise"], r["p_complex"], r["policy"]), []).append(r)
md.append("\n## 7. Richer model-quality channel: share of demanding intents p_complex, tier policy (20 seeds)\n")
md.append("| twin error | p_complex | policy | Succ % | Ethink kJ |\n|---|---|---|---|---|")
for k in sorted(g):
    rs = g[k]; md.append(f"| {k[0]:g} | {k[1]:g} | {k[2]} | {np.mean([100*r['success']/r['n_tasks'] for r in rs]):.1f} | {np.mean([r['energy_think_J'] for r in rs])/1e3:.2f} |")

# -------------------------------------------------------------- 8. detection rate -----------
D = load(f"{R}/detect.jsonl"); g = {}
for r in D: g.setdefault((r["algo"].split("_det")[0], r["sec_detect"]), []).append(r)
md.append("\n## 8. Security-Critic detection rate (20 seeds; 'succ' counts blocked requests as failures)\n")
md.append("| P_det | ECO-EDGE succ % | ECO-EDGE adv exec % | PPO+sec succ % | PPO+sec adv exec % |\n|---|---|---|---|---|")
for pd in sorted({k[1] for k in g}):
    row = [pd]
    for a in ("ECO", "PPOSEC"):
        rs = g[(a, pd)]; row += [np.mean([100*r["success"]/r["n_tasks"] for r in rs]), np.mean([100*r["adv_executed"]/max(1, r["adv_total"]) for r in rs])]
    md.append(f"| {row[0]:g} | {row[1]:.1f} | {row[2]:.1f} | {row[3]:.1f} | {row[4]:.1f} |")

open(f"{OUT}/summary.md", "w").write("\n".join(md)); json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)
print("\n".join(md))
