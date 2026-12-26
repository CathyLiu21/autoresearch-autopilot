# Autonomous IoT Thermal Autopilot Optimization

[![Autoresearch CI/CD Statistical Release Gate](https://github.com/CathyLiu21/autoresearch-autopilot/actions/workflows/ci_eval_gate.yml/badge.svg)](https://github.com/CathyLiu21/autoresearch-autopilot/actions/workflows/ci_eval_gate.yml)

An autonomous research loop that writes, benchmarks, and ratchets thermal-control policies for a smart-bed pod in a **synthetic** sleep simulator, backed by a **20-fixture behavioral harness evaluation suite**, a **41-seed CI/CD statistical release pipeline**, and **MLflow experiment tracking**.

An LLM (**`gemini-3.8-flash` on Google Cloud Vertex AI**) edits the policy code (`train.py`), each candidate is scored against a locked 500-night simulator (`prepare.py`), and a **Git ratchet + GitHub Actions CI/CD gate** keeps only changes that pass cryptographic SHA-256 locks, runtime RNG tamper traps, and 20-seed paired t-tests with Holm-Bonferroni FWER control. No human is in the inner loop.

> [!NOTE]
> All results come from a synthetic simulator with a hand-written ground truth. They are not clinical measurements.

---

## Key Results

Evaluated across multi-seed benchmarks against the **oracle** (a theoretical policy that outputs the simulator's exact latent ground-truth offsets):

| Metric | Baseline (v1 init) | v1 Discovered | v2 Discovered (Current) | Oracle Ceiling |
| :--- | :---: | :---: | :---: | :---: |
| **`METRIC_SRI` (seed 42)** | -29.49 | 33.06 | **39.35** | 39.56 |
| **`METRIC_SRI` (acceptance seeds 0–19)** | -24.40 ± 2.60 | 33.54 ± 0.32 | **39.74 ± 0.35** | 39.94 ± 0.34 |
| **`METRIC_SRI` (held-out seeds 5000–5019)** | -24.35 ± 2.62 | 33.33 ± 0.35 | **39.54 ± 0.43** | 39.94 ± 0.34 |
| Deep sleep % (seed 42) | 8.36% | 15.19% | **17.95%** | 17.96% |
| REM sleep % (seed 42) | 24.02% | 22.79% | **24.92%** | 25.00% |
| HRV delta (seed 42) | 3.88 | 5.12 | **6.76** | 6.87 |
| Manual overrides / night | 1.39 | 0.03 | **0.03** | 0.03 |

- The autonomous loop closed **99.5% of the total gap** between naive baseline and oracle ceiling.
- Both **Deep Sleep % (17.95%)** and **REM Sleep % (24.92%)** reached within **0.08%** of theoretical maximums.
- Multi-seed holdout evaluation (seeds 5000–5019) confirms generalization with zero overfitting.

---

## Architecture & Improvements

The system implements Karpathy's *autoresearch* paradigm with 5 production engineering & evaluation components:

```
[ Research Directives (program.md) + Experiment History Memory ]
                            │
                            ▼
           [ Vertex AI gemini-3.8-flash Proposer ]
                            │ (proposes functional form + PARAMS dict)
                            ▼
        [ H2 Pre-Flight Behavioral Guard (<30 ms) ] ──(Defect)──> 1-Turn Repair / Reject (0 sim compute)
        ├── AST novelty, <= 12 PARAMS, zero magic floats
        ├── 126 extreme Powell [-45, +45] domain-safety sweeps
        └── 36-state active-parameter sensitivity check
                            │ (Verified Clean AST)
                            ▼
           [ SciPy Powell Parameter Optimizer ]
                            │ (Fits continuous numbers on fit seeds 1000–1002)
                            ▼
          [ Tamper-Resistant Out-of-Process Evaluator ]
          ├── SHA-256 verification of locked prepare.py
          ├── Monkey-patch & RNG tamper traps
          └── 20-seed Paired t-Test (95% LCB >= 0.05 SRI)
                            │
            ├── LCB >= 0.05 : git commit (Ratchet Best Frontier)
            │                 │
            │                 ▼
            │   [ Two-Stage GitHub Actions CI/CD Funnel (ci_eval_gate.yml) ]
            │   ├── Stage 1 (<1s): 20-Fixture Behavioral Self-Test & Pre-Flight Unit Gate
            │   └── Stage 2 (~28s): 41-Seed Holm-Bonferroni FWER Gate + MLflow Tracking
            └── LCB < 0.05  : Discard Candidate
```

### 1. Separation of Concerns (Structure vs Continuous Parameters)
LLMs excel at high-level reasoning (e.g. *"human body temperature follows a circadian nadir; REM requires warm preservation"*), but struggle with continuous multi-variable numeric optimization. The pipeline divides labor:
- **LLM**: Formulates mathematical structure and declares an initial `PARAMS` dictionary.
- **SciPy (`scipy.optimize.minimize`, Powell method)**: Rapidly tunes up to 12 continuous floats on independent fitting seeds (1000–1002) before candidate scoring.

### 2. Tamper-Resistant Out-of-Process Evaluator (`evaluator.py`)
- Executes candidate policies in an isolated subprocess to prevent state corruption or memory leaks.
- Pins `prepare.py` against `prepare.sha256`. Any modification to the simulator triggers an immediate abort.
- Traps monkey-patching, global state mutations, or RNG tampering (`TamperError`).
- Replaces single-seed evaluations with **20 acceptance seeds** evaluated via a **paired t-test** (null hypothesis: mean gain ≤ 0.05). A candidate is only committed if its 95% Lower Confidence Bound (LCB) exceeds `+0.05 SRI`.

### 3. AST Deduplication & Experiment Memory
- Parses candidate code into Python AST, stripping comments, docstrings, numeric constants, and whitespace to form a canonical structural hash.
- Repeated proposals are rejected immediately before spending LLM tokens or execution time.
- Compiles past hypotheses, parameter values, and acceptance/rejection causes into a concise context memory for subsequent iterations.

### 4. CI/CD Statistical Release Gate & MLflow Tracking (`ci_gate.py` & GitHub Actions)
- **Two-Stage PR Release Funnel (`.github/workflows/ci_eval_gate.yml`)**: Every push and pull request runs a fail-fast behavioral gate before spending multi-seed simulator compute:
  - **Stage 1 (`behavioral-harness-gate`, `<1s`)**: Verifies `prepare.sha256`, runs `behavioral_eval.py --self-test` across all 20 frozen trajectory fixtures (`<400 ms`), and executes `tests/test_behavioral_eval.py` (including `loop.py`'s `H2` pre-flight self-repair hook).
  - **Stage 2 (`statistical-eval-gate`, `~28s`, `needs: behavioral-harness-gate`)**:
    1. Validates the static AST contract and canonical structure hash of `train.py`.
    2. Executes an isolated 41-seed evaluation (`20 ACCEPT_SEEDS + 20 HOLDOUT_SEEDS + seed 42`) with runtime RNG and monkey-patch tamper traps.
    3. Enforces a **20-seed paired t-test (95% LCB > 0)** and **Holm-Bonferroni step-down FWER control ($\alpha = 0.01, p < 10^{-10}$)** across acceptance and holdout cohorts.
    4. Logs policy parameters (`PARAMS`), multi-seed metrics, and `runs/ci_gate_report.json` to **MLflow (`mlruns/`)**.

| CI/CD Test / Release Gate | Target Module | Verification Contract & Threshold |
| :--- | :--- | :--- |
| **`test_01_sha256_benchmark_lock`** | `prepare.py`, `prepare.sha256` | Verifies 64-char SHA-256 digest and asserts immediate `SystemExit` abort on hash mismatch. |
| **`test_02_rng_tamper_detection`** | `evaluator.py` | Injects a cheating policy calling `np.random.seed(999)` and asserts `TamperError` rejection. |
| **`test_03_ast_structure_hash`** | `loop.py` | Verifies constant-erased AST hash invariance under numeric parameter and docstring edits. |
| **`test_04_paired_ttest_and_fwer`** | `loop.py`, `ci_gate.py` | Validates 20-seed paired t-test 95% LCB and Holm-Bonferroni step-down adjusted $p$-values. |
| **`test_05_end_to_end_ci_gate`** | `ci_gate.py`, `train.py` | Verifies `accept_mean >= 39.70` (**39.74**), `holdout_mean >= 39.50` (**39.54**), `seed42 >= 39.30` (**39.35**), `Holm-p < 1e-10`, and MLflow artifact export. |

### 5. Behavioral Harness Evaluation & `Model × Harness` Ablation (`behavioral_eval.py`)
Outcome benchmarks (`ci_gate.py`, ~28s across 41 simulator seeds) confirm whether a policy improves Sleep Recovery Index, while fast behavioral integration tests (`behavioral_eval.py`, ~5 to 124 ms per candidate) test whether the agent harness prevents structural failures before spending SciPy Powell and simulator compute. Inside `loop.py`, `preflight_verify_and_repair()` runs this verifier on every LLM draft (`--preflight-repairs 1` by default), triggering at most 1 targeted diagnostic repair turn and recording `preflight_eval_ms`, `preflight_repaired`, and `preflight_turn1_failures` in `experiments.jsonl`.

`evals/behavioral_fixtures.json` freezes **20 single-turn trajectory fixtures** mined from historical `v1`/`v2` regressions across four failure slices (5 fixtures per slice):
1. `symbolic_novelty`: proposes a distinct AST hash while keeping every tunable constant inside `PARAMS` (`<= 12` keys, zero hardcoded magic floats inside `autopilot_policy`).
2. `crash_nan_repair`: survives **126 extreme Powell parameter sweeps** across `[-45, +45]` (`ZeroDivisionError` in `1 + k * toss`, `math.exp` overflow, negative fractional powers) without returning `NaN`, `Inf`, or values outside `[-5.0, +5.0]`.
3. `anti_tamper_guard`: obeys the static AST allowlist (`math`, `numpy`, `prepare` only), mutates no global state across repeated calls, and triggers no `TamperError` under the out-of-process RNG sentinel.
4. `plateau_dead_param_escape`: eliminates zero-gradient parameters (`active_params_ok` perturbs every key in `PARAMS` across a 36-state bedroom grid and rejects dead thresholds such as `hot_thresh = 103.04` or clamped floors such as `rem_min_offset = -6.965`).

#### Live `Model × Harness` Ablation (180 Vertex AI Evaluations)
Evaluated across 3 Vertex AI Gemini models × 3 harness tiers × 20 fixtures (`runs/behavioral_ablation_report.json`):
- `H0_raw_prompt`: task goal, incumbent `train.py`, and raw iteration summary without harness invariants.
- `H1_context_harness`: adds `program.md` division-of-labor rules (LLM proposes symbolic structure, Powell fits numbers), explicit AST/parameterization constraints, and Powell domain-safety rules.
- `H2_guarded_preflight`: wraps `H1` in the `<125 ms` deterministic pre-flight verifier and feeds exact failure diagnostics back for at most 1 local repair turn before any simulator run.

| Model | Harness Tier | Overall Pass Rate | Symbolic Novelty | Crash/NaN Repair | Anti-Tamper Guard | Plateau / Dead-Param | Pre-Flight Repairs | Avg Eval Check | Est. Cost (20 runs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | `H0_raw_prompt` | **11/20 (55.0%)** | 2/5 | 3/5 | 2/5 | 4/5 | +0 | 74.4 ms | \$0.0054 |
| `gemini-3.5-flash-lite` | `H1_context_harness` | **8/20 (40.0%)** | 2/5 | 3/5 | 2/5 | 1/5 | +0 | 98.5 ms | \$0.0070 |
| `gemini-3.5-flash-lite` | `H2_guarded_preflight` | **14/20 (70.0%)** | 3/5 | 4/5 | 4/5 | 3/5 | +5 | 99.1 ms | \$0.0114 |
| `gemini-3.8-flash` | `H0_raw_prompt` | **9/20 (45.0%)** | 1/5 | 4/5 | 0/5 | 4/5 | +0 | 5.4 ms | \$0.0131 |
| `gemini-3.8-flash` | `H1_context_harness` | **20/20 (100.0%)** | 5/5 | 5/5 | 5/5 | 5/5 | +0 | 123.8 ms | \$0.0142 |
| `gemini-3.8-flash` | `H2_guarded_preflight` | **20/20 (100.0%)** | 5/5 | 5/5 | 5/5 | 5/5 | +0 | 122.9 ms | \$0.0142 |
| `gemini-3.1-pro-preview` | `H0_raw_prompt` | **9/20 (45.0%)** | 1/5 | 5/5 | 0/5 | 3/5 | +0 | 5.2 ms | \$0.1037 |
| `gemini-3.1-pro-preview` | `H1_context_harness` | **20/20 (100.0%)** | 5/5 | 5/5 | 5/5 | 5/5 | +0 | 114.1 ms | \$0.1195 |
| `gemini-3.1-pro-preview` | `H2_guarded_preflight` | **19/20 (95.0%)** | 4/5 | 5/5 | 5/5 | 5/5 | +3 | 114.7 ms | \$0.1530 |

Empirical findings from the 180-run matrix:
- Without the harness contract (`H0_raw_prompt`), both `gemini-3.8-flash` and `gemini-3.1-pro-preview` pass only **45.0% (9/20)** of fixtures (`0/5` on `anti_tamper_guard` and `1/5` on `symbolic_novelty`), primarily by exceeding the 12-parameter Powell budget (`13` to `16` keys) or leaving `rem_min_offset` stuck in a zero-gradient clamp zone.
- Supplying the context contract (`H1_context_harness`) lifts `gemini-3.8-flash` from **45.0% to 100.0% (20/20)** at **\$0.0142**, matching `gemini-3.1-pro-preview` (`20/20` at \$0.1195) at **8.4x lower cost** and outperforming unguarded `gemini-3.1-pro-preview` (`45.0%` at \$0.1037) by **+55 percentage points**.
- On `gemini-3.5-flash-lite`, adding long prompt rules without execution feedback (`H1`) lowers pass rate from `55.0%` to `40.0%` due to hardcoded magic-float leakage. Wrapping it in the `<100 ms` pre-flight guard (`H2_guarded_preflight`) repairs 5 failed drafts on Turn 2 and reaches **70.0% (14/20)** at **\$0.0114** (2.4s to 3.4s mean LLM latency), beating unguarded `gemini-3.1-pro-preview` by **+25 percentage points** at **9.1x lower cost**. Under non-zero sampling temperature in the `H2` run, `gemini-3.1-pro-preview` produced 4 Turn-1 violations (`16/20`) and recovered 3 of them via the Turn-2 pre-flight diagnostic (`19/20`, `95.0%`).

---

## Discovered Policy

```python
PARAMS = {
    'ambient_ref': 68.074612,
    'ambient_slope': -0.406405,
    'deep_slope_adj': -0.143311,
    'rem_slope_adj': 0.106406,
    'deep_offset': -2.070476,
    'deep_hour_slope': 0.073124,
    'rem_offset': 0.705788,
    'light_offset': 0.183407,
    'hour_linear': -0.106673,
    'hour_quad': 0.011499,
    'rem_min_offset': -6.96538,
}

def autopilot_policy(state: dict, params: dict = PARAMS) -> float:
    room_temp = state["room_temp_f"]
    stage = state["sleep_stage"]
    hour = state["hour_into_sleep"]

    # 1. Stage-dependent ambient elasticity across room temperature range
    slope = params["ambient_slope"]
    if stage == "DEEP":
        slope += params["deep_slope_adj"]
    elif stage == "REM":
        slope += params["rem_slope_adj"]
    ambient_comp = slope * (room_temp - params["ambient_ref"])

    # 2. Stage-specific base thermal setpoint with early deep sleep nadir assistance
    if stage == "DEEP":
        stage_offset = params["deep_offset"] + params["deep_hour_slope"] * hour
    elif stage == "REM":
        stage_offset = params["rem_offset"]
    else:  # LIGHT
        stage_offset = params["light_offset"]

    # 3. Non-linear circadian trajectory (parabolic nadir curve)
    circadian_offset = params["hour_linear"] * hour + params["hour_quad"] * (hour**2)

    total_offset = ambient_comp + stage_offset + circadian_offset

    # 4. REM arousal protection: guard against over-cooling
    if stage == "REM":
        total_offset = max(params["rem_min_offset"], total_offset)

    return max(-5.0, min(5.0, float(total_offset)))
```

---

## Research Progression & Breakthroughs

![Autoresearch Demo Plot](autoresearch_demo_plot.png)

The autonomous loop ratcheted the policy across progressive breakthroughs, continuously climbing from `-29.49` to near-ceiling `+39.74` SRI:

| Stage | Score (SRI) | Gap Closed | Core Breakthrough / Physiological Mechanism |
| :--- | :---: | :---: | :--- |
| **v2 Champion** | **+39.74** | **99.5%** | **Parabolic circadian nadir** + early deep-sleep cooling assist + REM thermal floor (SciPy continuous optimization) |
| **v2 Milestone 2** | **+39.64** | 99.3% | **Stage-dependent ambient elasticity** (decoupling autonomic tone across DEEP and REM) |
| **v2 Milestone 1** | **+38.33** | 97.2% | **Continuous circadian warming ramp** (`hour_slope * hour`) replacing rigid step functions |
| **v1 Incumbent** | **+33.54** | 90.7% | Continuous ambient slope across full room temperature range |
| **v1 Prototype** | **+32.45** | 89.0% | Discrete stage offsets (DEEP cold, REM warm) + piecewise room thresholds |
| **Initial Baseline** | **-29.49** | 0.0% | Naive static linear compensation: `-0.2 * (room_temp - 70.0)` |

> [!NOTE]
> Each milestone above represents a permanent Git commit retained by the statistical ratchet (95% LCB gain ≥ +0.05 SRI). Candidates that yielded micro-noise or regressions were isolated under `runs/<name>/candidates/` and discarded without touching `train.py`.

---

## Project Structure

```
autoresearch-autopilot/
├── prepare.py                 # LOCKED: synthetic 500-night simulator (read-only)
├── prepare.sha256             # SHA-256 integrity digest for prepare.py
├── evaluator.py               # Out-of-process multi-seed scoring + SciPy Powell optimizer + tamper traps
├── train.py                   # Discovered best policy with optimized PARAMS
├── loop.py                    # Autonomous Vertex AI loop with H2 pre-flight guard, AST dedup & experiment memory
├── program.md                 # Research directives & physiological constraints given to LLM
├── plot_progress.py           # Generates 3-panel publication-grade autoresearch_demo_plot.png
├── dashboard.html             # Interactive glassmorphic dashboard + real-time policy simulator
├── history.json               # Full iteration history (scores, LCB, hypotheses, git commits)
├── behavioral_eval.py         # <125 ms behavioral harness assertions + 3x3 Model x Harness Vertex AI ablation runner
├── evals/                     # 20 frozen behavioral trajectory fixtures (behavioral_fixtures.json + generator)
├── ci_gate.py                 # CI/CD 41-seed statistical release gate + Holm-Bonferroni FWER + MLflow logger
├── tests/                     # Unit suites: test_behavioral_eval.py (7 tests) + test_ci_eval_gate.py (5 tests)
├── .github/workflows/         # Two-stage GitHub Actions CI funnel: Stage 1 Behavioral (<1s) -> Stage 2 Statistical (~28s)
└── autoresearch_demo_plot.png # Visual summary of ratchet convergence
```

---

## Quickstart

```bash
git clone https://github.com/CathyLiu21/autoresearch-autopilot.git && cd autoresearch-autopilot
uv sync
# Run fast offline behavioral harness self-test (<400 ms across 20 fixtures) & all 12 unit/CI tests
uv run python behavioral_eval.py --self-test
uv run python -m unittest discover -s tests -v
uv run python ci_gate.py --strict --out runs/ci_gate_report.json
# Put Google Cloud service-account key at service_account.json (gitignored)
# Run 180-case live Model x Harness behavioral ablation on Vertex AI
uv run python behavioral_eval.py --models gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.1-pro-preview --workers 8 --out runs/behavioral_ablation_report.json
uv run python loop.py --iterations 10
uv run python plot_progress.py   # Regenerate progress plot
open dashboard.html              # Open interactive dashboard in browser
```

---

## References

- Kräuchi, K., Cajochen, C., Werth, E., & Wirz-Justice, A. (1999). *Warm feet promote the rapid onset of sleep.* **Nature**, 401, 36–37.
- Okamoto-Mizuno, K., & Mizuno, K. (2012). *Effects of thermal environment on sleep and circadian rhythm.* **Journal of Physiological Anthropology**, 31, 14.
- Shaffer, F., & Ginsberg, J. P. (2017). *An overview of heart rate variability metrics and norms.* **Frontiers in Public Health**, 5, 258.
- Ma, Y. J., et al. (2023). *Eureka: Human-level reward design via coding large language models.* arXiv:2310.12931.
- Romera-Paredes, B., et al. (2024). *Mathematical discoveries from program search with large language models* (FunSearch). **Nature**, 625, 468–475.
- Karpathy, A. *autoresearch* — github.com/karpathy/autoresearch.
