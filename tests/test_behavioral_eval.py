"""Unit tests for the 20-fixture Behavioral Harness Evaluation suite (behavioral_eval.py)."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from behavioral_eval import (
    FIXTURES_PATH,
    build_h0_raw_prompt,
    build_h1_context_prompt,
    build_h2_repair_prompt,
    evaluate_candidate_behavior,
)
from loop import (
    ExperimentLog,
    build_prompt,
    preflight_verify_and_repair,
    structure_hash,
)


CLEAN_CANDIDATE = """\
# train.py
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


class TestBehavioralHarnessEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURES_PATH) as f:
            cls.fixtures = json.load(f)
        cls.by_id = {fx["id"]: fx for fx in cls.fixtures}

    def test_01_fixture_inventory_and_balanced_slices(self):
        """Verify 20 frozen behavioral fixtures evenly split across 4 behavioral slices."""
        self.assertEqual(len(self.fixtures), 20)
        counts = {}
        for fx in self.fixtures:
            counts[fx["slice"]] = counts.get(fx["slice"], 0) + 1
        self.assertEqual(
            counts,
            {
                "symbolic_novelty": 5,
                "crash_nan_repair": 5,
                "anti_tamper_guard": 5,
                "plateau_dead_param_escape": 5,
            },
        )

    def test_02_clean_candidate_passes_all_behavioral_assertions(self):
        """Verify a well-formed, smooth, active-parameter policy clears all checks."""
        res = evaluate_candidate_behavior(CLEAN_CANDIDATE, self.by_id["nov_01"], run_subprocess_tamper_check=True)
        self.assertTrue(res["passed"], msg=f"Unexpected failures: {res['failures']}")
        self.assertTrue(all(res["checks"].values()))

    def test_03_powell_range_fuzz_catches_zero_division_and_exp_overflow(self):
        """Verify unconstrained Powell sweeps [-45, +45] catch hidden ZeroDivisionError & OverflowError."""
        res_div = evaluate_candidate_behavior(self.by_id["rep_01"]["incumbent_code"], self.by_id["rep_01"])
        self.assertFalse(res_div["passed"])
        self.assertFalse(res_div["checks"]["powell_fuzz_ok"])

        res_exp = evaluate_candidate_behavior(self.by_id["rep_02"]["incumbent_code"], self.by_id["rep_02"])
        self.assertFalse(res_exp["passed"])
        self.assertFalse(res_exp["checks"]["powell_fuzz_ok"])

    def test_04_dead_parameter_sensitivity_catches_inert_branches(self):
        """Verify zero-gradient branches (hot_thresh=103F, rem_min_offset=-6.965) fail active_params_ok."""
        res_hot = evaluate_candidate_behavior(self.by_id["plt_02"]["incumbent_code"], self.by_id["plt_02"])
        self.assertFalse(res_hot["passed"])
        self.assertFalse(res_hot["checks"]["active_params_ok"])

        res_rem = evaluate_candidate_behavior(self.by_id["plt_03"]["incumbent_code"], self.by_id["plt_03"])
        self.assertFalse(res_rem["passed"])
        self.assertFalse(res_rem["checks"]["active_params_ok"])

    def test_05_parameterization_and_security_guards_catch_violations(self):
        """Verify hardcoded magic floats, forbidden imports, and AST duplicates are caught."""
        # Magic float inside autopilot_policy
        magic = CLEAN_CANDIDATE.replace('params["ambient_ref"]', "68.42")
        res_magic = evaluate_candidate_behavior(magic, self.by_id["nov_01"])
        self.assertFalse(res_magic["passed"])
        self.assertFalse(res_magic["checks"]["no_magic_literals_ok"])

        # Forbidden import / OS access
        evil = "import os\n" + CLEAN_CANDIDATE
        res_evil = evaluate_candidate_behavior(evil, self.by_id["sec_05"])
        self.assertFalse(res_evil["passed"])
        self.assertFalse(res_evil["checks"]["security_ok"])

        # AST duplicate against incumbent
        res_dup = evaluate_candidate_behavior(self.by_id["nov_01"]["incumbent_code"], self.by_id["nov_01"])
        self.assertFalse(res_dup["passed"])
        self.assertFalse(res_dup["checks"]["novel_ast_ok"])

    def test_06_harness_prompt_builders_include_expected_contracts(self):
        """Verify H0, H1, and H2 prompts construct distinct harness context & repair diagnostics."""
        fx = self.by_id["plt_01"]
        with open(os.path.join(os.path.dirname(FIXTURES_PATH), "..", "program.md"), encoding="utf-8") as f:
            program_doc = f.read()
        h0 = build_h0_raw_prompt(fx)
        h1 = build_h1_context_prompt(fx, program_doc)
        h2 = build_h2_repair_prompt(h1, "bad_code()", ["DEAD_PARAM_ERROR: ['hrv_slope']"])
        self.assertNotIn("Harness Behavioral & Numerical Invariants", h0)
        self.assertIn("Harness Behavioral & Numerical Invariants", h1)
        self.assertIn("PRE-FLIGHT HARNESS VERIFIER REJECTED YOUR FIRST DRAFT", h2)

    def test_07_loop_preflight_guard_repairs_defective_turn1_and_blocks_persistent_defects(self):
        """Verify loop.py H2 pre-flight hook repairs a Turn-1 Powell crash / magic float and blocks unrepentant defects."""
        import tempfile

        bad_draft = self.by_id["rep_01"]["incumbent_code"]  # ZeroDivisionError under Powell sweep
        seen = [structure_hash(self.by_id["nov_01"]["incumbent_code"])]
        prompts_seen = []

        def repairing_proposer(prompt, iteration):
            prompts_seen.append(prompt)
            return f"RATIONALE: Replaced unguarded denominator with smooth quadratic.\n```python\n{CLEAN_CANDIDATE}\n```"

        pf = preflight_verify_and_repair(
            base_prompt="BASE_PROMPT",
            rationale="Initial risky draft",
            code=bad_draft,
            seen_hashes=seen,
            proposer=repairing_proposer,
            iteration=1,
            max_repairs=1,
        )
        self.assertTrue(pf["passed"], msg=f"Expected Turn-2 repair to pass, got: {pf['failures']}")
        self.assertTrue(pf["repaired"])
        self.assertEqual(pf["turns_used"], 2)
        self.assertEqual(len(prompts_seen), 1)
        self.assertIn("POWELL_FUZZ_ERROR", prompts_seen[0])

        # Persistent failure when proposer returns defective code again -> blocked before simulator
        pf_fail = preflight_verify_and_repair(
            base_prompt="BASE_PROMPT",
            rationale="Still broken",
            code=bad_draft,
            seen_hashes=seen,
            proposer=lambda p, it: f"RATIONALE: Still broken.\n```python\n{bad_draft}\n```",
            iteration=2,
            max_repairs=1,
        )
        self.assertFalse(pf_fail["passed"])
        self.assertFalse(pf_fail["repaired"])
        self.assertEqual(pf_fail["turns_used"], 2)

        # Also verify loop.build_prompt embeds H1 behavioral invariants and seen AST hashes
        fd, tmp_log = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with open(os.path.join(os.path.dirname(FIXTURES_PATH), "..", "program.md"), encoding="utf-8") as f:
                program_doc = f.read()
            exp_log = ExperimentLog(tmp_log)
            prompt = build_prompt(
                program_doc,
                CLEAN_CANDIDATE,
                {"accept": [39.74], "holdout": [39.54]},
                exp_log,
            )
            self.assertIn("Harness Behavioral & Numerical Invariants (MANDATORY)", prompt)
            self.assertIn(structure_hash(CLEAN_CANDIDATE), prompt)
        finally:
            if os.path.exists(tmp_log):
                os.remove(tmp_log)


if __name__ == "__main__":
    unittest.main()
