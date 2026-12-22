# ECO-EDGE: simulator, baselines and reproduction package

Code, trained policies, raw results and analysis scripts for the manuscript **"Eco-Edge: Twin-Validated Small-Language-Model Orchestration for Edge Computing and Its Modelled Inference Cost"**
(M. Nouman, M. Ibrahim, T. Ahmed, C. Choi, Y. Wang; under review at IEEE Open Journal of the Communications Society; the title is as in the latest revision).

Every number in the manuscript's tables is produced from this repository, and `verify_manuscript_numbers.py` re-checks them against the raw runs.

## Scope and honest limitations

* **Everything here is simulation.** The SLM latency/energy values (22/45/120 ms; 0.15/0.31/0.84 J) and grounding accuracies are *assumed*, not measured on any device.
* In the simulator a language model contributes only through latency, energy and a grounding probability (plus the optional "semantic" channel). The code therefore evaluates the **cost** of an SLM decision unit, not its language capability.
* The main finding of the study is negative for SLM-based placement: a PPO policy trained on the same simulator outperforms ECO-EDGE on success, latency and total energy, and the same validation pipeline with a non-SLM decision unit does better than with the SLM.
* The 55-prompt security corpus was written together with the rules; it is not an independent benchmark.

## Repository layout

```
ecoedge_sim.py          discrete-event simulator + orchestrators (ECO_EDGE, NEXT_FIT, RANDOM_FIT, DQN_FIT = tabular
                        Q-learning, PPO_FIT, and the revision controls PPO_SEC, PPO_TWIN_SEC; Config switches
                        no_slm, think_e_scale, think_t_scale, twin_rtt_ms, semantic, ...)
ppo_train.py            NumPy PPO trainer (options: --n-edge, --twin, --sec, --resume)
ppo_weights.npz         first-release PPO policy (1e6 decisions, N=200)
weights/                revision PPO policies: ppo_N400, ppo_N1000, ppo_twin_sec_N200, ppo_twin_sec_N1000 (+ logs)
run_experiments.py      first-release sweeps: scale, ablation, sensitivity (resumable)
run_extra_sensitivity.py, run_vi_ablation.py    twin-error / grounding sweeps; value-iteration-threshold ablation
run_revision.py         revision experiments: compare, tiercost, rtt, semantic, detect (resumable)
analyze.py              first-release tables and figures -> analysis/
analyze_revision.py     revision tables -> analysis_revision/summary.md
mdp_vi.py, mdp_checks.py    value iteration for the tier-selection MDP and its robustness checks
verify_manuscript_numbers.py   recompute the manuscript's tabulated values from the raw runs and compare with main.tex
check_reproducibility.py       one-minute exact-reproduction check of stored runs
results/                raw runs of the first release (scale 2,500; ablation 500; sensitivity ...)
results_revision/       raw runs of the revision (compare 500; tiercost 180; rtt 200; semantic 480; detect 240)
experiments/            Security-Critic evaluation (55 adversarial + 30 benign prompts); qualitative cross-lingual demo (needs Ollama)
prototype/              LangGraph/LangChain research prototype of the ActSimSecCrit pipeline (needs Ollama + Phi-3:mini);
                        not used for any quantitative result
figures/                architecture diagrams
```

## Installation

```
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt                          # numpy, scipy, matplotlib
python check_reproducibility.py                          # ~1 min; must print PASS for every line
```

Tested with Python 3.12.3, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2 on one CPU core. No GPU, PyTorch or Java is needed.
The prototype in `prototype/` has separate requirements (`prototype/requirements.txt`).

## Reproducing the results

Seeds are fixed (1..50 for the main comparison and ablation; 1..20 for sweeps) and every run is deterministic given its seed.
All runners are resumable: records already present are skipped.

First-release results (Tables 4-10, Figs. 3-6):

```
python ppo_train.py --steps 1000000 --n-edge 200 --out ppo_weights.npz     # ~5 min
python run_experiments.py --exp all --seeds 50                             # ~2 h
python run_extra_sensitivity.py results/sensitivity_extra.jsonl 20       # twin error / grounding sweeps (Table 10)
python analyze.py --results results --out analysis
python experiments/evaluate_adversarial_55.py --mode rules                 # Table 5
```

Revision results (Tables 11-17, section VI-H):

```
python ppo_train.py --steps 1000000 --n-edge 400  --out weights/ppo_N400.npz
python ppo_train.py --steps 1000000 --n-edge 1000 --out weights/ppo_N1000.npz
python ppo_train.py --steps 1000000 --n-edge 200  --twin --sec --out weights/ppo_twin_sec_N200.npz
python ppo_train.py --steps 1000000 --n-edge 1000 --twin --sec --out weights/ppo_twin_sec_N1000.npz     # each ~5 min
for e in compare tiercost rtt semantic detect; do python run_revision.py --exp $e --budget 100000; done   # ~65 min in total
python analyze_revision.py
python mdp_checks.py
python verify_manuscript_numbers.py path/to/main.tex                       # expects: mismatches: 0
```

**Reproducibility note.** The four PPO policies in `weights/` were trained in several sessions resumed from checkpoints (`--resume`; a resume starts a new training-episode seed), so retraining them in one uninterrupted run will give a similar but not bit-identical policy. The released weights are the ones used for every reported number. The first-release `ppo_weights.npz` was trained in one uninterrupted run. With all revision options at their defaults, `ecoedge_sim.py` reproduces the first-release results exactly.

## Mapping from manuscript to code

| Manuscript item | Script | Data |
|---|---|---|
| Tables 3-4 (parameters) | `ecoedge_sim.py` (`TIERS`, `Config`) | - |
| Table 5 (Security-Critic corpus) | `experiments/evaluate_adversarial_55.py` | `experiments/adversarial_*.json` |
| Tables 6-8, Figs. 3-4 | `run_experiments.py --exp scale`, `analyze.py` | `results/scale.jsonl` |
| Table 9, Fig. 5 | `run_experiments.py --exp ablation`, `run_vi_ablation.py`, `analyze.py` | `results/ablation.jsonl` |
| Table 17 (effect sizes) | `analyze_revision.py` | `results/ablation.jsonl` |
| Fig. 6 | `run_experiments.py --exp sensitivity` | `results/sensitivity.jsonl` |
| Table 10 | `run_extra_sensitivity.py` | `results/sensitivity_extra.jsonl` |
| Tables 11-13 | `run_revision.py --exp compare`, `analyze_revision.py` | `results_revision/compare.jsonl` |
| Tables 14, 15, 16 | `--exp tiercost`, `--exp rtt`, `--exp semantic` | `results_revision/*.jsonl` |
| Detection-rate sweep (text, VI-H) | `--exp detect` | `results_revision/detect.jsonl` |
| MDP checks (IV-C) | `mdp_vi.py`, `mdp_checks.py` | `analysis_revision/mdp_checks.json` |

## What the simulator models

Edge devices with heterogeneous compute, bandwidth, power, accelerator specialisation and (for 40% of devices) a battery; MEC servers with a shared uplink; three task classes with Poisson arrivals and 2% adversarial resource-exhaustion requests; FIFO queues with capacity limits, transfer delays with access-point contention, accelerator-dependent processing, deadlines, battery drain and node depletion. Orchestrator decision costs: SLM tiers (assumed values above), heuristics 1 ms / 1 mJ, RL 2 ms / 5 mJ. Energy is charged only for the Tier-1 decision and coordination messages (the Tier-2 planner, twin and Security-Critic computation are not charged). No orchestrator is given a success probability.

## Citation and license

See `CITATION.cff` and `LICENSE`. An archived snapshot will be deposited on Zenodo; the DOI will be added here and in the manuscript once it has been minted.
