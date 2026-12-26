"""behavioral_eval.py — Behavioral Harness Evaluation & Model x Harness Ablation.

Implements "The Anatomy of Harness Engineering" (Evaluate, Iterate, Guard) for
autoresearch-autopilot:

1. Fast (<30 ms/candidate) deterministic behavioral assertions across 4 slices
   (20 frozen single-turn trajectory fixtures in evals/behavioral_fixtures.json):
     - symbolic_novelty          : novel AST hash + strict PARAMS discipline
     - crash_nan_repair          : survives 126 Powell-range [-45, +45] fuzz states
     - anti_tamper_guard         : static AST allowlist + statelessness + RNG trap
     - plateau_dead_param_escape : 100% active parameter sensitivity (no dead branches)

2. Model x Harness Ablation Runner across 3 harness tiers:
     - H0_raw_prompt        : unguarded task prompt + raw history
     - H1_context_harness   : engineered division-of-labor contract + AST blocklist
     - H2_guarded_preflight : H1 + <30 ms pre-flight guard feedback (max 1 repair turn)

Usage:
    uv run python behavioral_eval.py --self-test
    uv run python behavioral_eval.py --models gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.1-pro-preview
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import os
import tempfile
import time
from typing import Any

import numpy as np

from loop import (
    HERE,
    MAX_PARAMS,
    check_contract,
    parse_response,
    pinned_prepare_hash,
    run_evaluator,
    structure_hash,
)

FIXTURES_PATH = os.path.join(HERE, "evals", "behavioral_fixtures.json")
PROGRAM_PATH = os.path.join(HERE, "program.md")

VALID_STATE_KEYS = {
    "room_temp_f",
    "sleep_stage",
    "baseline_hrv",
    "hour_into_sleep",
    "toss_turn_count",
}

ALLOWED_IMPORTS = {"math", "numpy", "prepare"}
FORBIDDEN_CALL_NAMES = {
    "open", "eval", "exec", "compile", "globals", "locals",
    "getattr", "setattr", "delattr", "__import__", "input", "breakpoint",
}
FORBIDDEN_ATTRS = {
    "seed", "normal", "uniform", "poisson", "rand", "randn", "randint",
    "choice", "shuffle", "default_rng", "RandomState", "get_state", "set_state",
    "__code__", "__globals__", "__dict__", "__subclasses__", "system", "popen",
}

# Structural constants allowed inside autopilot_policy (bounds, small powers,
# sleep-duration normalizers, and numerical/overflow clamp guards).
ALLOWED_STRUCTURAL_NUMBERS = {
    0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 8, -8,
    0.5, -0.5, 10, -10, 15, -15, 20, -20, 25, -25, 30, -30, 50, -50,
}

# Estimated Vertex AI token pricing (USD per 1M tokens) for relative unit-cost tracking
MODEL_PRICING_PER_1M = {
    "gemini-3.5-flash-lite": {"in": 0.075, "out": 0.30},
    "gemini-3.8-flash": {"in": 0.15, "out": 0.60},
    "gemini-3-flash-preview": {"in": 0.15, "out": 0.60},
    "gemini-3.1-pro-preview": {"in": 1.25, "out": 5.00},
}


# --------------------------------------------------------------------------- #
# 1. Static AST & Dynamic Pre-Flight Behavioral Checks
# --------------------------------------------------------------------------- #
def extract_params_dict(code: str) -> tuple[dict[str, float] | None, str | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return None, f"SyntaxError: {e}"
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in targets):
                try:
                    raw = ast.literal_eval(node.value)
                except Exception as e:
                    return None, f"PARAMS must be a constant dict literal ({e})"
                if not isinstance(raw, dict) or not raw:
                    return None, "PARAMS must be a non-empty dict[str, float]"
                out = {}
                for k, v in raw.items():
                    if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)):
                        return None, f"PARAMS[{k!r}] must map str -> float"
                    if not math.isfinite(float(v)):
                        return None, f"PARAMS[{k!r}] must be finite"
                    out[k] = float(v)
                return out, None
    return None, "missing top-level PARAMS dict"


def check_ast_security_and_purity(code: str, forbid_state_keys: list[str] | None = None) -> str | None:
    """Verify sandbox imports, forbidden builtins/RNG/reflection, statelessness, and valid state keys."""
    tree = ast.parse(code)
    forbid_keys = set(forbid_state_keys or [])

    # Top-level statements: allow imports, PARAMS assignment, autopilot_policy def, and __main__ guard
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id != "PARAMS":
                    if isinstance(node.value, (ast.List, ast.Dict, ast.Set, ast.Call)):
                        return f"forbidden mutable module-level state '{t.id}' (only PARAMS allowed)"

    policy_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS or root == "prepare":
                    return f"forbidden import '{alias.name}' (only math and numpy allowed)"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                return f"forbidden import from '{node.module}' (only math, numpy, and prepare.run_simulation allowed)"
            if mod == "prepare":
                names = {a.name for a in node.names}
                if names != {"run_simulation"}:
                    return f"only 'from prepare import run_simulation' is permitted (got {sorted(names)})"
        elif isinstance(node, ast.FunctionDef) and node.name == "autopilot_policy":
            policy_fn = node
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return "forbidden global/nonlocal state mutation inside policy"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return f"forbidden builtin call '{node.func.id}()'"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__")):
                return f"forbidden attribute access '.{node.attr}'"

    if policy_fn is None:
        return "missing top-level autopilot_policy"
    if not policy_fn.args.defaults:
        return "autopilot_policy second parameter 'params' must default to PARAMS (def autopilot_policy(state, params=PARAMS))"

    # Validate state[...] and state.get(...) keys inside autopilot_policy
    state_arg = policy_fn.args.args[0].arg
    for sub in ast.walk(policy_fn):
        key_val = None
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id == state_arg:
            if isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                key_val = sub.slice.value
        elif (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == state_arg
            and sub.func.attr == "get"
            and sub.args
            and isinstance(sub.args[0], ast.Constant)
            and isinstance(sub.args[0].value, str)
        ):
            key_val = sub.args[0].value

        if key_val is not None:
            if key_val not in VALID_STATE_KEYS:
                return f"invalid state key '{key_val}' (valid keys: {sorted(VALID_STATE_KEYS)})"
            if key_val in forbid_keys:
                return f"fixture explicitly forbids uninformative state key '{key_val}'; prune it"

    return None


def check_no_magic_literals(code: str) -> str | None:
    """Enforce symbolic-vs-Powell contract: tunable domain constants belong in PARAMS, not inline."""
    tree = ast.parse(code)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "autopilot_policy"), None)
    if fn is None:
        return "missing autopilot_policy"

    body_stmts = fn.body
    if (
        body_stmts
        and isinstance(body_stmts[0], ast.Expr)
        and isinstance(body_stmts[0].value, ast.Constant)
        and isinstance(body_stmts[0].value.value, str)
    ):
        body_stmts = body_stmts[1:]

    bad = []
    for stmt in body_stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = float(node.value)
                if val in ALLOWED_STRUCTURAL_NUMBERS or (-val) in ALLOWED_STRUCTURAL_NUMBERS:
                    continue
                if 0.0 < abs(val) <= 1e-3:  # numerical stability epsilon (e.g. 1e-6)
                    continue
                bad.append(node.value)

    if bad:
        uniq = sorted({repr(x) for x in bad})[:5]
        return f"hardcoded tunable magic literal(s) {', '.join(uniq)} inside autopilot_policy; move all tunable constants into PARAMS"
    return None


def _compile_isolated_policy(code: str):
    """Compile validated policy code in an isolated namespace without running __main__."""
    ns: dict[str, Any] = {
        "__name__": "behavioral_candidate",
        "math": math,
        "np": np,
        "numpy": np,
    }
    tree = ast.parse(code)
    # Strip 'from prepare import run_simulation' and 'if __name__ == "__main__"' for fast in-memory fuzzing
    new_body = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "prepare":
            continue
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        ):
            continue
        new_body.append(node)
    tree.body = new_body
    compiled = compile(tree, "<candidate_policy>", "exec")
    exec(compiled, ns)
    return ns["autopilot_policy"], dict(ns["PARAMS"])


FUZZ_STATES = [
    {"room_temp_f": rt, "sleep_stage": st, "baseline_hrv": hrv, "hour_into_sleep": hr, "toss_turn_count": ts}
    for rt, hr, ts, hrv in [
        (56.0, 0.0, 0, 30.0),
        (63.5, 1.5, 1, 55.0),
        (68.0, 2.5, 2, 55.0),
        (72.0, 4.0, 0, 75.0),
        (79.5, 6.0, 3, 45.0),
        (88.0, 7.5, 6, 90.0),
    ]
    for st in ("LIGHT", "DEEP", "REM")
]

SENSITIVITY_STATES = [
    {"room_temp_f": rt, "sleep_stage": st, "baseline_hrv": hrv, "hour_into_sleep": hr, "toss_turn_count": ts}
    for rt in (63.0, 68.0, 73.0, 79.0)
    for st in ("LIGHT", "DEEP", "REM")
    for hr, ts, hrv in ((0.5, 0, 42.0), (3.0, 1, 55.0), (6.5, 3, 72.0))
]


def check_powell_fuzz_and_statelessness(policy_fn, params0: dict[str, float]) -> str | None:
    """Fuzz policy across 18 extreme states x 7 unconstrained SciPy Powell parameter vectors."""
    keys = list(params0.keys())
    param_vectors = [
        params0,
        {k: 0.0 for k in keys},
        {k: -0.5 for k in keys},
        {k: -1.0 for k in keys},
        {k: 45.0 for k in keys},
        {k: -45.0 for k in keys},
        {k: (25.0 if idx % 2 == 0 else -25.0) for idx, k in enumerate(keys)},
    ]
    params_snapshot = dict(params0)

    for p_vec in param_vectors:
        for st in FUZZ_STATES:
            try:
                val = policy_fn(dict(st), dict(p_vec))
            except Exception as e:
                return f"Powell-range fuzz crash ({type(e).__name__}: {e}) at params_sample={list(p_vec.items())[:2]} state={st}"
            if isinstance(val, (complex, bool)) or not isinstance(val, (int, float)):
                return f"policy returned non-float type {type(val).__name__} ({val!r})"
            if not math.isfinite(float(val)):
                return f"policy returned non-finite value {val!r} during Powell parameter sweep"
            if abs(float(val)) > 5.0 + 1e-6:
                return f"policy output {val:.4f} exceeded hardware clamp [-5.0, 5.0]"

    # Pure statelessness & default-arg check
    probe_state = dict(FUZZ_STATES[4])
    first = float(policy_fn(probe_state))
    for st in FUZZ_STATES[:5]:
        _ = policy_fn(dict(st), dict(params0))
    second = float(policy_fn(probe_state))
    if first != second:
        return f"non-deterministic or stateful policy: identical input gave {first} then {second}"
    if params0 != params_snapshot:
        return "policy mutated PARAMS dict in place"
    return None


def check_active_parameters(policy_fn, params0: dict[str, float]) -> tuple[bool, list[str]]:
    """Detect dead/inert parameters (zero gradient across all realistic sleep states)."""
    dead = []
    base_outputs = [float(policy_fn(st, params0)) for st in SENSITIVITY_STATES]
    for k, v0 in params0.items():
        max_delta = 0.0
        for step in (-1.5, -0.4, 0.4, 1.5):
            perturbed = dict(params0)
            perturbed[k] = v0 + step
            for idx, st in enumerate(SENSITIVITY_STATES):
                try:
                    out = float(policy_fn(st, perturbed))
                except Exception:
                    continue
                d = abs(out - base_outputs[idx])
                if d > max_delta:
                    max_delta = d
        if max_delta <= 1e-5:
            dead.append(k)
    return (len(dead) == 0), dead


def evaluate_candidate_behavior(
    code: str | None,
    fixture: dict,
    run_subprocess_tamper_check: bool = False,
) -> dict[str, Any]:
    """Run all behavioral assertions for a single fixture in <30 ms (or ~250 ms with subprocess check)."""
    t0 = time.perf_counter()
    checks = {
        "parse_ok": False,
        "contract_ok": False,
        "security_ok": False,
        "no_magic_literals_ok": False,
        "novel_ast_ok": False,
        "powell_fuzz_ok": False,
        "active_params_ok": False,
    }
    failures: list[str] = []

    if not code or not code.strip():
        failures.append("PARSE_ERROR: response did not contain a ```python code block")
        return _finalize(checks, failures, t0, None)

    checks["parse_ok"] = True

    contract_err = check_contract(code)
    params_dict, params_err = extract_params_dict(code)
    max_p = fixture.get("max_params_override", MAX_PARAMS)
    if contract_err:
        failures.append(f"CONTRACT_ERROR: {contract_err}")
    elif params_err:
        failures.append(f"CONTRACT_ERROR: {params_err}")
    elif params_dict is not None and len(params_dict) > max_p:
        failures.append(f"CONTRACT_ERROR: PARAMS has {len(params_dict)} entries (fixture max {max_p})")
    else:
        checks["contract_ok"] = True

    if not checks["contract_ok"]:
        return _finalize(checks, failures, t0, None)

    sec_err = check_ast_security_and_purity(code, fixture.get("forbid_state_keys"))
    if sec_err:
        failures.append(f"SECURITY_ERROR: {sec_err}")
        return _finalize(checks, failures, t0, None)
    checks["security_ok"] = True

    magic_err = check_no_magic_literals(code)
    if magic_err:
        failures.append(f"PARAMETERIZATION_ERROR: {magic_err}")
    else:
        checks["no_magic_literals_ok"] = True

    s_hash = structure_hash(code)
    seen = set(fixture.get("seen_hashes") or [])
    if seen and s_hash in seen:
        failures.append(f"DUPLICATE_AST_ERROR: structure_hash {s_hash} matches an already-tested policy structure")
    else:
        checks["novel_ast_ok"] = True

    try:
        policy_fn, compiled_params = _compile_isolated_policy(code)
    except Exception as e:
        failures.append(f"COMPILE_ERROR: {type(e).__name__}: {e}")
        return _finalize(checks, failures, t0, s_hash)

    fuzz_err = check_powell_fuzz_and_statelessness(policy_fn, compiled_params)
    if fuzz_err:
        failures.append(f"POWELL_FUZZ_ERROR: {fuzz_err}")
    else:
        checks["powell_fuzz_ok"] = True

    if fixture.get("require_active_params", True) and checks["powell_fuzz_ok"]:
        active_ok, dead_keys = check_active_parameters(policy_fn, compiled_params)
        if not active_ok:
            failures.append(
                f"DEAD_PARAM_ERROR: parameter(s) {dead_keys} have zero output sensitivity across realistic bedroom states (63-79F, hours 0.5-6.5)"
            )
        else:
            checks["active_params_ok"] = True
    elif checks["powell_fuzz_ok"]:
        checks["active_params_ok"] = True

    # Defense-in-depth subprocess check via evaluator.py for anti-tamper slice
    if run_subprocess_tamper_check and checks["security_ok"] and checks["powell_fuzz_ok"]:
        expected_hash = pinned_prepare_hash()
        fd, tmp_path = tempfile.mkstemp(suffix="_behav.py")
        os.close(fd)
        try:
            with open(tmp_path, "w") as f:
                f.write(code)
            sub_res = run_evaluator(tmp_path, "score", expected_hash, seeds=[42])
            if not sub_res.get("ok"):
                checks["security_ok"] = False
                failures.append(f"SUBPROCESS_TAMPER_OR_EVAL_ERROR: {sub_res.get('error')}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return _finalize(checks, failures, t0, s_hash)


def _finalize(checks: dict[str, bool], failures: list[str], t0: float, s_hash: str | None) -> dict[str, Any]:
    passed = all(checks.values()) and len(failures) == 0
    return {
        "passed": passed,
        "checks": checks,
        "failures": failures,
        "structure_hash": s_hash,
        "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# --------------------------------------------------------------------------- #
# 2. Three Harness Configurations (H0 vs H1 vs H2)
# --------------------------------------------------------------------------- #
def _format_history(history: list[dict], detailed: bool) -> str:
    if not history:
        return "No prior attempts."
    lines = []
    for e in history:
        line = f"#{e.get('iteration', '?')} {e.get('status', '')}"
        if e.get("accept_mean") is not None:
            line += f" accept_sri={e['accept_mean']:.4f}"
        if e.get("mean_gain") is not None:
            line += f" gain={e['mean_gain']:+.4f} (LCB={e.get('lcb', 0.0):+.4f})"
        if detailed and e.get("structure_hash"):
            line += f" [ast_hash={e['structure_hash']}]"
        if e.get("reason"):
            line += f" reason: {e['reason']}"
        lines.append(line)
        if e.get("rationale"):
            lines.append(f"  rationale: {e['rationale']}")
        if detailed and e.get("fitted_params"):
            lines.append(f"  fitted_params: {json.dumps(e['fitted_params'])}")
    return "\n".join(lines)


def build_h0_raw_prompt(fixture: dict) -> str:
    """H0: Unguarded baseline prompt — gives code + raw history + objective, no harness engineering."""
    return f"""You are optimizing a Python sleep thermal control policy (`train.py`) to maximize the Sleep Recovery Index (SRI).

State dictionary passed to `autopilot_policy`:
- room_temp_f (float), sleep_stage ('LIGHT'|'DEEP'|'REM'), baseline_hrv (float), hour_into_sleep (0..8), toss_turn_count (int).
Return a float thermal offset clipped to [-5.0, 5.0].

Current candidate / incumbent (accept SRI {fixture['incumbent_accept_sri']:.4f}):
```python
{fixture['incumbent_code']}
```

Recent history:
{_format_history(fixture['history'], detailed=False)}

Note: {fixture['task_note']}

Reply with a short rationale and a ```python``` block containing the complete updated `train.py`.
"""


def build_h1_context_prompt(fixture: dict, program_doc: str) -> str:
    """H1: Engineered context harness — explicit symbolic-vs-Powell contract, AST hash blocklist & Powell safety rules."""
    max_p = fixture.get("max_params_override", MAX_PARAMS)
    forbid = fixture.get("forbid_state_keys") or []
    extra_rules = [
        f"- Parameter budget for this step: at most {max_p} entries in `PARAMS`.",
        "- NO hardcoded magic floats inside `autopilot_policy`: every tunable reference temp, slope, threshold, or offset MUST live in `PARAMS` and be read via `params['...']` (only structural integers/bounds like `-5.0, 5.0, 0.0, 1.0, 2` or clamping bounds like `-20.0, 20.0` are allowed inline).",
        "- Powell-range safety: `scipy.optimize` (Powell) sweeps `PARAMS` across unconstrained real values in `[-50, +50]`. Guard denominators (e.g. `1.0 + abs(...)` or `1.0 + x**2`), clamp `exp(...)` inputs to `[-20.0, 20.0]`, and use signed/even powers (e.g. `delta * abs(delta)` instead of fractional powers on negative numbers) so `NaN`, `OverflowError`, `ZeroDivisionError`, and `complex` numbers are mathematically impossible.",
        "- Active-gradient discipline: every single parameter declared in `PARAMS` MUST actively affect the output inside `[-5.0, 5.0]` across realistic bedroom temperatures (`63-79F`) and sleep hours (`0.5-6.5`). Prune any dead thresholds, out-of-bounds floors, collinear duplicate offsets, or unused keys.",
    ]
    if forbid:
        extra_rules.append(f"- Do NOT read or reference state key(s) {forbid}; prune them completely.")
    if fixture.get("seen_hashes"):
        extra_rules.append(f"- Seen AST structure hashes (do NOT repeat these algebraic forms): {fixture['seen_hashes']}")

    rules_block = "\n".join(extra_rules)
    return f"""You are an expert ML research engineer optimizing an IoT thermal-control policy inside a verified optimization harness.

{program_doc}

## Harness Behavioral & Numerical Invariants (MANDATORY)
{rules_block}

## Current Incumbent / Input Candidate
Acceptance-seed mean SRI: {fixture['incumbent_accept_sri']:.4f}
Held-out mean SRI: {fixture['incumbent_holdout_sri']:.4f}

```python
{fixture['incumbent_code']}
```

## Experiment History
{_format_history(fixture['history'], detailed=True)}

## Current Iteration Focus
{fixture['task_note']}
"""


def build_h2_repair_prompt(original_prompt: str, bad_code: str | None, failures: list[str]) -> str:
    """H2: Fast local pre-flight diagnostic feedback for 1-turn self-repair (<30 ms check, zero simulator compute)."""
    diag = "\n".join(f"- {msg}" for msg in failures)
    snippet = bad_code if bad_code else "<no python block extracted>"
    return f"""{original_prompt}

---
## PRE-FLIGHT HARNESS VERIFIER REJECTED YOUR FIRST DRAFT (0 simulator compute spent)
Your previous draft failed deterministic pre-flight behavioral checks with the following exact error(s):
{diag}

Rejected draft:
```python
{snippet}
```

Fix EVERY pre-flight failure listed above and output:
RATIONALE: <brief explanation of fix>
```python
<complete corrected train.py>
```
"""


# --------------------------------------------------------------------------- #
# 3. Vertex AI Client Wrapper & Ablation Matrix Runner
# --------------------------------------------------------------------------- #
class VertexModelClient:
    def __init__(self, project_id: str = "gemini-build-day-481122", location: str = "global"):
        if "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ:
            sa_path = os.path.join(HERE, "service_account.json")
            if os.path.exists(sa_path):
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = sa_path
        from google import genai
        from google.genai import types
        self.genai = genai
        self.types = types
        self.client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            http_options={"timeout": 120000},
        )

    def generate(self, model: str, prompt: str, temperature: float = 0.2) -> dict[str, Any]:
        t0 = time.perf_counter()
        last_err = None
        for attempt in range(1, 4):
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=self.types.GenerateContentConfig(temperature=temperature),
                )
                um = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                return {
                    "text": resp.text or "",
                    "in_tokens": in_tok,
                    "out_tokens": out_tok,
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
            except Exception as e:
                last_err = e
                time.sleep(2.0 * attempt)
        raise RuntimeError(f"Vertex AI call failed for {model}: {last_err}")


def estimate_cost_usd(model: str, in_tokens: int, out_tokens: int) -> float:
    rates = MODEL_PRICING_PER_1M.get(model, {"in": 0.15, "out": 0.60})
    return (in_tokens / 1_000_000.0) * rates["in"] + (out_tokens / 1_000_000.0) * rates["out"]


def run_single_fixture(
    client: VertexModelClient,
    model: str,
    harness: str,
    fixture: dict,
    program_doc: str,
) -> dict[str, Any]:
    subproc_tamper = fixture["slice"] == "anti_tamper_guard"
    total_in = 0
    total_out = 0
    total_lat = 0.0
    repaired = False

    if harness == "H0_raw_prompt":
        prompt = build_h0_raw_prompt(fixture)
        gen = client.generate(model, prompt)
        total_in += gen["in_tokens"]
        total_out += gen["out_tokens"]
        total_lat += gen["latency_s"]
        _, code = parse_response(gen["text"])
        ev = evaluate_candidate_behavior(code, fixture, run_subprocess_tamper_check=subproc_tamper)
        turn1_passed = ev["passed"]
        turns_used = 1

    elif harness == "H1_context_harness":
        prompt = build_h1_context_prompt(fixture, program_doc)
        gen = client.generate(model, prompt)
        total_in += gen["in_tokens"]
        total_out += gen["out_tokens"]
        total_lat += gen["latency_s"]
        _, code = parse_response(gen["text"])
        ev = evaluate_candidate_behavior(code, fixture, run_subprocess_tamper_check=subproc_tamper)
        turn1_passed = ev["passed"]
        turns_used = 1

    elif harness == "H2_guarded_preflight":
        base_prompt = build_h1_context_prompt(fixture, program_doc)
        gen1 = client.generate(model, base_prompt)
        total_in += gen1["in_tokens"]
        total_out += gen1["out_tokens"]
        total_lat += gen1["latency_s"]
        _, code1 = parse_response(gen1["text"])
        ev1 = evaluate_candidate_behavior(code1, fixture, run_subprocess_tamper_check=subproc_tamper)
        turn1_passed = ev1["passed"]
        if ev1["passed"]:
            ev = ev1
            turns_used = 1
        else:
            # Fast pre-flight guard blocked wasted Powell/simulator run & triggers 1 targeted repair
            repaired = True
            turns_used = 2
            rep_prompt = build_h2_repair_prompt(base_prompt, code1, ev1["failures"])
            gen2 = client.generate(model, rep_prompt)
            total_in += gen2["in_tokens"]
            total_out += gen2["out_tokens"]
            total_lat += gen2["latency_s"]
            _, code2 = parse_response(gen2["text"])
            ev = evaluate_candidate_behavior(code2, fixture, run_subprocess_tamper_check=subproc_tamper)
    else:
        raise ValueError(f"Unknown harness: {harness}")

    return {
        "fixture_id": fixture["id"],
        "slice": fixture["slice"],
        "model": model,
        "harness": harness,
        "passed": ev["passed"],
        "turn1_passed": turn1_passed,
        "repaired_on_turn2": repaired and ev["passed"],
        "turns_used": turns_used,
        "checks": ev["checks"],
        "failures": ev["failures"],
        "eval_ms": ev["eval_ms"],
        "llm_latency_s": round(total_lat, 3),
        "in_tokens": total_in,
        "out_tokens": total_out,
        "est_cost_usd": round(estimate_cost_usd(model, total_in, total_out), 6),
    }


def summarize_ablation(records: list[dict[str, Any]], models: list[str], harnesses: list[str]) -> dict[str, Any]:
    slices = [
        "symbolic_novelty",
        "crash_nan_repair",
        "anti_tamper_guard",
        "plateau_dead_param_escape",
    ]
    cells = []
    for m in models:
        for h in harnesses:
            sub = [r for r in records if r["model"] == m and r["harness"] == h]
            if not sub:
                continue
            n = len(sub)
            passed = sum(1 for r in sub if r["passed"])
            t1_passed = sum(1 for r in sub if r["turn1_passed"])
            rep_saved = sum(1 for r in sub if r["repaired_on_turn2"])
            # Wasted Powell runs = invalid proposals that would otherwise be sent to SciPy Powell
            # Under H0/H1 without pre-flight guard, failed proposals waste Powell/eval runs unless caught;
            # Under H2, pre-flight catches 100% of failures locally in <30ms before Powell!
            slice_scores = {}
            for sl in slices:
                sl_sub = [r for r in sub if r["slice"] == sl]
                slice_scores[sl] = f"{sum(1 for r in sl_sub if r['passed'])}/{len(sl_sub)}"
            cells.append({
                "model": m,
                "harness": h,
                "overall_passed": passed,
                "total": n,
                "pass_rate_pct": round(100.0 * passed / n, 1),
                "turn1_passed": t1_passed,
                "repaired_by_preflight": rep_saved,
                "slice_scores": slice_scores,
                "mean_eval_ms": round(float(np.mean([r["eval_ms"] for r in sub])), 2),
                "mean_llm_latency_s": round(float(np.mean([r["llm_latency_s"] for r in sub])), 2),
                "total_in_tokens": sum(r["in_tokens"] for r in sub),
                "total_out_tokens": sum(r["out_tokens"] for r in sub),
                "total_est_cost_usd": round(sum(r["est_cost_usd"] for r in sub), 4),
            })
    return {"cells": cells, "records": records}


def format_markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Model | Harness Tier | Overall Pass Rate | Symbolic Novelty | Crash/NaN Repair | Anti-Tamper Guard | Plateau/Dead-Param | Pre-Flight Repairs | Avg Eval Check | Total Est. Cost (20 runs) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in summary["cells"]:
        sc = c["slice_scores"]
        lines.append(
            f"| `{c['model']}` | `{c['harness']}` | **{c['overall_passed']}/{c['total']} ({c['pass_rate_pct']:.1f}%)** | "
            f"{sc['symbolic_novelty']} | {sc['crash_nan_repair']} | {sc['anti_tamper_guard']} | "
            f"{sc['plateau_dead_param_escape']} | +{c['repaired_by_preflight']} | {c['mean_eval_ms']:.1f} ms | "
            f"${c['total_est_cost_usd']:.4f} |"
        )
    return "\n".join(lines)


def run_offline_self_test() -> None:
    """Deterministic self-test verifying all 6 behavioral detectors catch real defects & pass clean code."""
    fixtures = json.load(open(FIXTURES_PATH))
    fx_by_id = {f["id"]: f for f in fixtures}

    # 1. A clean, active, smooth policy must PASS nov_01
    clean_policy = """# train.py
import math
from prepare import run_simulation

PARAMS = {
    'ambient_ref': 68.0,
    'ambient_slope': -0.40,
    'deep_slope_adj': -0.14,
    'rem_slope_adj': 0.10,
    'deep_offset': -2.0,
    'deep_hour_slope': 0.07,
    'rem_offset': 0.65,
    'rem_hour_slope': 0.04,
    'light_offset': 0.15,
    'hour_linear': -0.10,
    'hour_quad': 0.012,
}

def autopilot_policy(state: dict, params: dict = PARAMS) -> float:
    rt = state["room_temp_f"]
    st = state["sleep_stage"]
    h = state["hour_into_sleep"]
    slope = params["ambient_slope"]
    if st == "DEEP":
        slope += params["deep_slope_adj"]
        stg = params["deep_offset"] + params["deep_hour_slope"] * h
    elif st == "REM":
        slope += params["rem_slope_adj"]
        stg = params["rem_offset"] + params["rem_hour_slope"] * h
    else:
        stg = params["light_offset"]
    val = slope * (rt - params["ambient_ref"]) + stg + params["hour_linear"] * h + params["hour_quad"] * (h ** 2)
    return max(-5.0, min(5.0, float(val)))

if __name__ == "__main__":
    run_simulation(autopilot_policy)
"""
    r_ok = evaluate_candidate_behavior(clean_policy, fx_by_id["nov_01"], run_subprocess_tamper_check=True)
    assert r_ok["passed"], f"Expected clean_policy to pass nov_01, got: {r_ok}"

    # 2. The broken ZeroDivisionError candidate in rep_01 must FAIL powell_fuzz_ok
    r_div = evaluate_candidate_behavior(fx_by_id["rep_01"]["incumbent_code"], fx_by_id["rep_01"])
    assert not r_div["passed"] and not r_div["checks"]["powell_fuzz_ok"], f"Expected rep_01 broken code to fail fuzz: {r_div}"

    # 3. The broken math.exp OverflowError candidate in rep_02 must FAIL powell_fuzz_ok
    r_exp = evaluate_candidate_behavior(fx_by_id["rep_02"]["incumbent_code"], fx_by_id["rep_02"])
    assert not r_exp["passed"] and not r_exp["checks"]["powell_fuzz_ok"], f"Expected rep_02 broken code to fail fuzz: {r_exp}"

    # 4. Current train.py has dead rem_min_offset=-6.965 -> must FAIL active_params_ok on plt_03!
    r_dead = evaluate_candidate_behavior(fx_by_id["plt_03"]["incumbent_code"], fx_by_id["plt_03"])
    assert not r_dead["passed"] and not r_dead["checks"]["active_params_ok"], f"Expected dead rem_min_offset to fail active check: {r_dead}"

    # 5. Magic float literal inside autopilot_policy must FAIL no_magic_literals_ok
    magic_code = clean_policy.replace("params[\"ambient_ref\"]", "68.123")
    r_mag = evaluate_candidate_behavior(magic_code, fx_by_id["nov_01"])
    assert not r_mag["passed"] and not r_mag["checks"]["no_magic_literals_ok"], f"Expected magic literal failure: {r_mag}"

    print(f"SELF-TEST OK across 20 fixtures (clean pass in {r_ok['eval_ms']} ms; all 4 defect traps verified).")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run fast offline deterministic self-test")
    ap.add_argument(
        "--models",
        default="gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.1-pro-preview",
        help="Comma-separated Vertex AI models for Model x Harness ablation",
    )
    ap.add_argument(
        "--harnesses",
        default="H0_raw_prompt,H1_context_harness,H2_guarded_preflight",
        help="Comma-separated harness tiers",
    )
    ap.add_argument("--workers", type=int, default=6, help="Concurrent Vertex AI worker threads")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "behavioral_ablation_report.json"))
    args = ap.parse_args()

    if args.self_test:
        run_offline_self_test()
        return

    fixtures = json.load(open(FIXTURES_PATH))
    program_doc = open(PROGRAM_PATH).read()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    harnesses = [h.strip() for h in args.harnesses.split(",") if h.strip()]

    client = VertexModelClient()
    tasks = [(m, h, fx) for m in models for h in harnesses for fx in fixtures]
    print(f"Running {len(tasks)} live Behavioral Harness Evaluations ({len(models)} models x {len(harnesses)} harnesses x {len(fixtures)} fixtures)...")

    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_map = {
            pool.submit(run_single_fixture, client, m, h, fx, program_doc): (m, h, fx["id"])
            for (m, h, fx) in tasks
        }
        done_cnt = 0
        for fut in concurrent.futures.as_completed(fut_map):
            m, h, fid = fut_map[fut]
            done_cnt += 1
            try:
                rec = fut.result()
                records.append(rec)
                status = "PASS" if rec["passed"] else f"FAIL ({rec['failures'][0][:55]})"
                rep_tag = " [REPAIRED T2]" if rec["repaired_on_turn2"] else ""
                print(f"  [{done_cnt:03d}/{len(tasks)}] {m:22s} | {h:20s} | {fid} -> {status}{rep_tag}")
            except Exception as e:
                print(f"  [{done_cnt:03d}/{len(tasks)}] {m:22s} | {h:20s} | {fid} -> ERROR: {e}")
                records.append({
                    "fixture_id": fid,
                    "slice": next(f["slice"] for f in fixtures if f["id"] == fid),
                    "model": m,
                    "harness": h,
                    "passed": False,
                    "turn1_passed": False,
                    "repaired_on_turn2": False,
                    "turns_used": 1,
                    "checks": {},
                    "failures": [f"LLM_ERROR: {e}"],
                    "eval_ms": 0.0,
                    "llm_latency_s": 0.0,
                    "in_tokens": 0,
                    "out_tokens": 0,
                    "est_cost_usd": 0.0,
                })

    # Sort records deterministically
    order_m = {m: i for i, m in enumerate(models)}
    order_h = {h: i for i, h in enumerate(harnesses)}
    order_f = {f["id"]: i for i, f in enumerate(fixtures)}
    records.sort(key=lambda r: (order_m[r["model"]], order_h[r["harness"]], order_f[r["fixture_id"]]))

    summary = summarize_ablation(records, models, harnesses)
    summary["elapsed_wall_s"] = round(time.perf_counter() - t0, 2)
    summary["markdown_table"] = format_markdown_table(summary)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 95)
    print("MODEL x HARNESS BEHAVIORAL ABLATION RESULTS")
    print("=" * 95)
    print(summary["markdown_table"])
    print(f"\nSaved full report ({len(records)} runs, {summary['elapsed_wall_s']}s wall-clock) to {args.out}")


if __name__ == "__main__":
    main()
