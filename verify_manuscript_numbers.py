"""Recompute the manuscript's tabulated numbers from the raw run files and compare them with main.tex.

    python verify_manuscript_numbers.py path/to/main.tex

Reads results/scale.jsonl, results/ablation.jsonl and results_revision/*.jsonl.  Never modifies any file.
A value passes when it equals the recomputed value rounded to the precision printed in the manuscript.
"""
import json, os, re, sys
import numpy as np
from scipy import stats

TEX = open(sys.argv[1] if len(sys.argv) > 1 else "main.tex").read()
ROOT = os.path.dirname(os.path.abspath(__file__))
L = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p))]
sr = lambda r: 100 * r["success"] / r["n_tasks"]
tot = lambda r: (r["energy_exec_J"] + r["energy_think_J"] + r["energy_coord_J"]) / 1e3
adv = lambda r: 100 * r["adv_executed"] / max(1, r["adv_total"])
ms = lambda x: (float(np.mean(x)), float(np.std(x, ddof=1)))
W = (0.4, 0.3, 0.3)
def dB(r, r0):
    s, s0 = r["success"] / r["n_tasks"], r0["success"] / r0["n_tasks"]
    return W[0]*(s-s0)/s0 + W[1]*(r0["mean_latency_ms"]-r["mean_latency_ms"])/r0["mean_latency_ms"] + W[2]*(r0["energy_exec_J"]-r["energy_exec_J"])/r0["energy_exec_J"]
def om(r, r0): return (r["energy_think_J"] + r["energy_coord_J"]) / r0["energy_exec_J"]
def by(rows, key=lambda r: r["algo"]):
    d = {}
    for r in rows: d.setdefault(key(r), {})[r["seed"]] = r
    return d
def env(label):
    k = TEX.index("\\label{%s}" % label); i = max(TEX.rfind("\\begin{table*}", 0, k), TEX.rfind("\\begin{table}", 0, k))
    return TEX[i:re.compile(r"\\end\{table\*?\}").search(TEX, k).end()]
def rows(label):
    out = []
    for ln in env(label).split("\n"):
        if "&" in ln and ln.strip().endswith("\\\\"): out.append(ln)
    return out
def toks(cell_text):
    t = cell_text.replace("$-$", "-").replace("\\pm", " ").replace("$", " ").replace("\\%", " ").replace("\\,", " ")
    return re.findall(r"[-+]?\d+\.?\d*", t)
fails = []; n_ok = 0
def check(name, exp, row_text):
    global n_ok
    got = toks(row_text)
    for i, e in enumerate(exp):
        if e is None: continue
        if i >= len(got): fails.append((name, i, e, "missing")); continue
        dec = len(got[i].split(".")[1]) if "." in got[i] else 0
        if abs(round(e, dec) - float(got[i])) > 1e-9 and abs(e - float(got[i])) > 0.5 * 10 ** (-dec) + 1e-9:
            fails.append((name, i, round(e, dec), got[i]))
        else: n_ok += 1
def find_row(label, needle):
    for ln in rows(label):
        cell = ln.split("&")[0]
        if re.sub(r"[^a-z0-9]", "", cell.lower().replace("\\ecoedge{}", "ecoedge").replace("eco-edge", "ecoedge")) == re.sub(r"[^a-z0-9]", "", needle.lower().replace("eco-edge", "ecoedge")):
            return "&".join(ln.split("&")[1:])
    raise KeyError((label, needle))

# ---------------- Table 7 (main comparison) and Table 9 (ablation), from the first-release runs
S = by([r for r in L("results/scale.jsonl") if r["n_edge"] == 1000])
names = {"NEXT_FIT": "Next-Fit", "RANDOM_FIT": "Random-Fit", "DQN_FIT": "Q-learning (DQN-Fit)", "PPO_FIT": "PPO", "ECO_EDGE": "Eco-Edge"}
for a, nm in names.items():
    rs = [S[a][k] for k in sorted(S[a])]
    eta = [dB(S[a][k], S["NEXT_FIT"][k]) / om(S[a][k], S["NEXT_FIT"][k]) for k in sorted(S[a])]
    e = [*ms([sr(r) for r in rs]), *ms([r["mean_latency_ms"] for r in rs]), *ms([r["p95_latency_ms"] for r in rs]), *ms([adv(r) for r in rs]),
         *ms([r["energy_exec_J"]/1e3 for r in rs]), *ms([r["energy_think_J"]/1e3 for r in rs]), *ms([tot(r) for r in rs]), *ms(eta)]
    check("T7 " + nm, e, find_row("tab:main", nm))
A = by(L("results/ablation.jsonl")); full = A["A_full"]
abl = {"A_full": "Full Eco-Edge", "B_no_elastic": "No Elastic (fixed 2.7B)", "B2_fixed_0.5B": "Fixed 0.5B tier", "B3_soc_only": "SoC-only tier policy",
       "H_vi_optimal": "VI-optimal thresholds (0.12, 0.70)", "C_no_security": "No Security-Critic", "D_no_critic": "No Critic", "E_no_twin": "No Digital Twin",
       "F_no_affinity": "No Role-Affinity", "G_no_critic_no_twin": "No Critic + No Twin"}
for a, nm in abl.items():
    rs = [A[a][k] for k in sorted(A[a])]
    eta = [dB(A[a][k], S["NEXT_FIT"][k]) / om(A[a][k], S["NEXT_FIT"][k]) for k in sorted(A[a])]
    d = np.mean([sr(A[a][k]) - sr(full[k]) for k in A[a]])
    e = [*ms([sr(r) for r in rs]), d, *ms([r["mean_latency_ms"] for r in rs]), *ms([adv(r) for r in rs]), *ms([r["energy_exec_J"]/1e3 for r in rs]),
         *ms([r["energy_think_J"]/1e3 for r in rs]), *ms(eta)]
    check("T9 " + nm, e, find_row("tab:ablation", nm))

# ---------------- revision tables
C = by(L("results_revision/compare.jsonl"))
t11 = [("NEXT_FIT","Next-Fit"),("DQN_FIT","Q-learning"),("PPO_FIT","PPO (N=200, main)"),("PPO_FIT_N400","PPO (N=400)"),("PPO_FIT_N1000","PPO (N=1000)"),("PPO_SEC","PPO+Sec"),
       ("PPO_TWIN_SEC_N200","PPO+Twin+Sec (N=200)"),("PPO_TWIN_SEC_N1000","PPO+Twin+Sec (N=1000)"),("ECO_NONSLM","ecoedge pipeline, non-SLM unit"),("ECO_EDGE","ecoedge (SLM)")]
for a, nm in t11:
    rs = [C[a][k] for k in sorted(C[a])]
    e = [*ms([sr(r) for r in rs]), np.mean([r["mean_latency_ms"] for r in rs]), *ms([r["mean_latency_benign_ms"] for r in rs]), np.mean([r["mean_latency_pen_ms"] for r in rs]),
         np.mean([adv(r) for r in rs]), np.mean([r["energy_exec_J"]/1e3 for r in rs]), np.mean([r["energy_think_J"]/1e3 for r in rs]), *ms([tot(r) for r in rs])]
    check("T11 " + nm, e, find_row("tab:controls", nm))
def pair(a, b, k):
    s = sorted(set(C[a]) & set(C[b])); x = np.array([k(C[a][i]) - k(C[b][i]) for i in s]); h = stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    return [x.mean(), x.mean()-h, x.mean()+h]
lat = lambda r: r["mean_latency_benign_ms"]
p12 = [("ecoedge - PPO (N=200)","ECO_EDGE","PPO_FIT"),("ecoedge - PPO (N=1000)","ECO_EDGE","PPO_FIT_N1000"),("ecoedge - PPO+Sec","ECO_EDGE","PPO_SEC"),
       ("ecoedge - PPO+Twin+Sec (N=200)","ECO_EDGE","PPO_TWIN_SEC_N200"),("ecoedge - PPO+Twin+Sec (N=1000)","ECO_EDGE","PPO_TWIN_SEC_N1000"),
       ("ecoedge - non-SLM pipeline","ECO_EDGE","ECO_NONSLM"),("PPO+Twin+Sec (N=200) - PPO (N=200)","PPO_TWIN_SEC_N200","PPO_FIT"),
       ("Non-SLM pipeline - PPO+Twin+Sec (N=1000)","ECO_NONSLM","PPO_TWIN_SEC_N1000")]
for nm, a, b in p12:
    check("T12 " + nm, pair(a, b, sr) + pair(a, b, lat) + pair(a, b, tot), find_row("tab:paired", nm))
def eta_row(a, ref):
    s = sorted(set(C[a]) & set(C[ref])); b = np.array([dB(C[a][i], C[ref][i]) for i in s]); o = np.array([om(C[a][i], C[ref][i]) for i in s]); return [b.mean(), o.mean(), (b/o).mean()]
for nm, a in [("Q-learning","DQN_FIT"),("PPO (N=200)","PPO_FIT"),("PPO (N=1000)","PPO_FIT_N1000"),("PPO+Sec","PPO_SEC"),("PPO+Twin+Sec (N=1000)","PPO_TWIN_SEC_N1000"),("Non-SLM pipeline","ECO_NONSLM"),("ecoedge (SLM)","ECO_EDGE")]:
    e = eta_row(a, "NEXT_FIT") + (eta_row(a, "PPO_FIT") if a != "PPO_FIT" else [])
    check("T13 " + nm, e, find_row("tab:eta2", nm))
T = by(L("results_revision/tiercost.jsonl")); ppo_tot = np.mean([tot(r) for r in C["PPO_FIT"].values()])
for lab, key in [("both $\\times0$","ECO_both_x0.0"),("both $\\times0.5$","ECO_both_x0.5"),("both $\\times1$ (default)","ECO_both_x1.0"),("both $\\times1.5$","ECO_both_x1.5"),("both $\\times2$","ECO_both_x2.0"),
                 ("E $\\times0.5$","ECO_E_x0.5"),("E $\\times2$","ECO_E_x2.0"),("T $\\times0.5$","ECO_T_x0.5"),("T $\\times2$","ECO_T_x2.0")]:
    rs = list(T[key].values()); t = [tot(r) for r in rs]
    e = [*ms([sr(r) for r in rs]), np.mean([r["mean_latency_benign_ms"] for r in rs]), np.mean([r["energy_think_J"]/1e3 for r in rs]), *ms(t), 100*(np.mean(t)/ppo_tot-1)]
    check("T14 " + lab, e, find_row("tab:tiercost", lab))
R = by(L("results_revision/rtt.jsonl"))
for rtt in (0, 5, 10, 20, 40):
    e_, p_ = list(R[f"ECO_rtt{float(rtt)}"].values()), list(R[f"PPOTWIN_rtt{float(rtt)}"].values())
    check(f"T15 rtt {rtt}", [*ms([sr(r) for r in e_]), np.mean([r["mean_latency_benign_ms"] for r in e_]), *ms([sr(r) for r in p_]), np.mean([r["mean_latency_benign_ms"] for r in p_])], find_row("tab:rtt", str(rtt)))
Sm = by(L("results_revision/semantic.jsonl"), key=lambda r: (r["twin_noise"], r["p_complex"], r["policy"]))
srows = [ln for ln in rows("tab:semantic") if "&" in ln][1:]
i = 0
for tn in (0.0, 0.4):
    for pc in (0.0, 0.3, 0.6):
        mean = lambda p: np.mean([sr(r) for r in Sm[(tn, pc, p)].values()])
        a, b = Sm[(tn, pc, "elastic")], Sm[(tn, pc, "fixed0.5B")]; x = np.array([sr(a[k]) - sr(b[k]) for k in sorted(a)]); h = stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
        check(f"T16 {tn},{pc}", [tn, pc, mean("elastic"), mean("fixed0.5B"), mean("fixed1.1B"), mean("fixed2.7B"), x.mean(), x.mean()-h, x.mean()+h], srows[i]); i += 1
for a, nm in [("B_no_elastic","No elastic (fixed 2.7 B)"),("B3_soc_only","SoC-only tier policy"),("D_no_critic","No critic"),("G_no_critic_no_twin","No critic, no twin"),("E_no_twin","No digital twin"),
              ("B2_fixed_0.5B","Fixed 0.5 B tier"),("C_no_security","No Security-Critic"),("F_no_affinity","No role affinity"),("H_vi_optimal","VI-optimal thresholds")]:
    x = np.array([sr(A[a][k]) - sr(full[k]) for k in sorted(A[a])]); h = stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    try: row = find_row("tab:effect", nm)
    except KeyError: row = find_row("tab:effect", nm.replace(" 2.7 B", " 2.7B").replace(" 0.5 B", " 0.5B"))
    check("T17 " + nm, [x.mean(), x.mean()-h, x.mean()+h, x.mean()/x.std(ddof=1)], row)

# ---------------- Table 6 (outcome breakdown), Table 8 (tests vs baselines), Table 10 (twin error / grounding), first release
for a, nm in names.items():
    rs = [S[a][k] for k in sorted(S[a])]
    n = lambda r: r["n_tasks"]
    pct = lambda f: float(np.mean([100 * f(r) / n(r) for r in rs]))
    e = [pct(lambda r: r["success"]), pct(lambda r: r["fail_deadline"]), pct(lambda r: r["fail_capacity"])]
    if a == "ECO_EDGE": e.append(pct(lambda r: r["fail_security"]))
    e += [pct(lambda r: r["success"] + r["fail_deadline"]), float(np.mean([100 * r["success"] / (r["n_tasks"] - r["fail_security"]) for r in rs]))]
    check("T6 " + nm, e, find_row("tab:failures", nm))
metrics = {"Success rate (%)": sr, "Mean latency (ms)": lambda r: r["mean_latency_ms"], "Total energy (kJ)": tot, "Adversarial executed (%)": adv}
norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
trows = [ln.split("&") for ln in rows("tab:tests")][1:]
for mname, f in metrics.items():
    for b in ("NEXT_FIT", "DQN_FIT", "PPO_FIT"):
        if mname.startswith("Adversarial") is False and False: pass
        row = [c for c in trows if norm(c[0]).startswith(norm(mname).replace("kj", "kj")) and norm(c[1]) == norm(names[b])]
        if not row: continue
        k = sorted(set(S["ECO_EDGE"]) & set(S[b])); x = np.array([f(S["ECO_EDGE"][i]) for i in k]); y = np.array([f(S[b][i]) for i in k])
        tw = stats.ttest_ind(x, y, equal_var=False).statistic; tp = stats.ttest_rel(x, y).statistic
        d = (x.mean() - y.mean()) / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        z = x - y; h = stats.t.ppf(.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
        check(f"T8 {mname} vs {b}", [x.mean(), y.mean(), tw, tp, d, z.mean() - h, z.mean() + h], "&".join(row[0][2:]))
X = L("results/sensitivity_extra.jsonl"); xrows = [ln for ln in rows("tab:sens_extra")][1:]
groups = [("twin_noise", tn) for tn in (0.0, 0.05, 0.1, 0.2, 0.4)] + [("mu_set", m) for m in ("mu_low", "mu_default", "mu_high", "mu_perfect")]
for (key, val), ln in zip(groups, xrows):
    rs = [r for r in X if (r.get("twin_noise") == val if key == "twin_noise" else r.get("mu_set") == val) and r["exp"] == ("twin_noise" if key == "twin_noise" else "mu")]
    sx = np.array([sr(r) for r in rs]); h = stats.t.ppf(.975, len(sx) - 1) * sx.std(ddof=1) / np.sqrt(len(sx))
    lead = [val] if key == "twin_noise" else list(rs[0]["mu"])
    check(f"T10 {key}={val}", lead + [sx.mean(), h, np.mean([r["mean_latency_ms"] for r in rs]), np.mean([r["energy_exec_J"] / 1e3 for r in rs])], ln)
print(f"checked values OK: {n_ok}; mismatches: {len(fails)}")
for f in fails: print("MISMATCH", f)
sys.exit(1 if fails else 0)
