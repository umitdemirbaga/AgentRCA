"""Synthetic checks of the notebook algorithms; no network or LLM required."""
import ast
import json
import re
import time
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


ROOT = Path(__file__).resolve().parents[1]


def load_definitions(notebook, names, namespace=None):
    """Execute only the named definitions from notebook code cells."""
    scope = {"np": np, "pd": pd, "re": re, "json": json,
             "jensenshannon": jensenshannon}
    scope.update(namespace or {})
    data = json.loads((ROOT / notebook).read_text(encoding="utf-8"))
    for cell in data["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             notebook, "exec"), scope)
            elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in names for t in node.targets
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             notebook, "exec"), scope)
    return scope


class MetricTests(unittest.TestCase):
    def test_rank_and_checkpoint_cutoff(self):
        scope = load_definitions(
            "01_Data_Preparation.ipynb",
            {"calculate_metric_anomaly_scores", "rank_root_cause_services"}
        )
        times = np.arange(-300, 61)
        data = pd.DataFrame({
            "time": times,
            "a_cpu": np.where(times < 0, 1.0, 3.0),
            "b_cpu": np.where(times < 30, 1.0, 100.0),
        })
        scores = scope["calculate_metric_anomaly_scores"](data, 0, 30)
        ranks = scope["rank_root_cause_services"](scores)
        self.assertEqual(ranks.iloc[0]["Service"], "a")
        self.assertAlmostEqual(ranks.iloc[0]["Service_Score"], 40.0)
        self.assertEqual(ranks.iloc[1]["Service_Score"], 0.0)

    def test_metric_policy_accepts_or_defers(self):
        scope = load_definitions(
            "02_Adaptive_RCA_Controller.ipynb", {"apply_metric_policy"},
            {"DECISION_HORIZONS": [30, 60, 120, 180]}
        )
        data = pd.DataFrame({
            "Case": ["c"] * 4,
            "Observation_Seconds": [30, 60, 120, 180],
            "Score_Margin": [.2, .8, .9, .9],
            "Computation_Time_ms": [1.] * 4,
        })
        policy = scope["apply_metric_policy"]
        self.assertEqual(policy(data, .8).iloc[0]["Observation_Seconds"], 60)
        self.assertEqual(policy(data, np.inf).iloc[0]["Observation_Seconds"], 180)
        self.assertEqual(policy(data, np.inf).iloc[0]["Metric_Evaluations"], 4)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.scope = load_definitions(
            "03_Multimodal_Evidence_Tools.ipynb",
            {"NORMALISATION_RULES", "ERROR_PATTERN", "UUID_PATTERN",
             "EMAIL_PATTERN", "IP_PATTERN", "IDENTIFIER_PATTERN",
             "normalise_log_message_basic", "normalise_log_message_identifiers",
             "prepare_log_data", "extract_log_evidence", "prepare_trace_data",
             "extract_trace_evidence", "MONITORING_PATTERN", "filter_application_traces"}
        )
        self.scope["normalise_log_message"] = self.scope["normalise_log_message_basic"]

    def test_log_divergence_and_missing_evidence(self):
        logs = pd.DataFrame({
            "timestamp": [-2, -1, 1, 2, 30],
            "container_name": ["frontendservice"] * 5,
            "message": ["normal", "normal", "error", "error", "normal"],
        })
        evidence = self.scope["extract_log_evidence"](
            self.scope["prepare_log_data"](logs), 0, 30, ["frontend", "missing"]
        ).set_index("Service")
        self.assertAlmostEqual(evidence.loc["frontend", "Log_JSD"], 1.)
        self.assertEqual(evidence.loc["frontend", "Post_Log_Count"], 2)
        self.assertAlmostEqual(evidence.loc["frontend", "Error_Proportion_Increase"], 1.)
        self.assertTrue(pd.isna(evidence.loc["missing", "Log_JSD"]))
        self.assertFalse(evidence.loc["missing", "Log_Available"])

    def test_identifier_normalisation_is_separate(self):
        message = 'user_id="12345678-1234-1234-1234-123456789abc"'
        masked = self.scope["normalise_log_message_identifiers"](message)
        self.assertEqual(masked, 'user_id="<ID>"')
        self.assertNotEqual(self.scope["normalise_log_message_basic"](message), masked)

    def test_completed_spans_only_and_monitoring_filter(self):
        spans = pd.DataFrame({
            "serviceName": ["frontendservice"] * 12,
            "operationName": ["app"] * 11 + ["grpc.health.v1.Health/Check"],
            "startTime": [-10_000_000] * 5 + [1_000_000] * 5 + [29_999_000, 1_000_000],
            "duration": [1_000] * 5 + [2_000] * 7,
            "statusCode": [0] * 12
        })
        prepared = self.scope["prepare_trace_data"](spans)
        filtered = self.scope["filter_application_traces"](prepared)
        self.assertEqual(len(filtered), 11)
        evidence = self.scope["extract_trace_evidence"](
            filtered, 0, 30, ["frontend"]
        ).iloc[0]
        self.assertEqual(evidence["Post_Span_Count"], 5)
        self.assertAlmostEqual(evidence["Trace_Latency_Score"], np.log(2.01 / 1.01))


class ControllerTests(unittest.TestCase):
    def test_trace_acceptance_and_deadline_fallback(self):
        horizons = [30, 60, 120, 180]
        metrics = {
            ("c", h): {"Predicted_Service": "a", "Score_Margin": .2,
                       "Root_Cause_Rank": 1}
            for h in horizons
        }
        top3 = {("c", h): {"a", "b", "c"} for h in horizons}
        availability = {
            ("c", h, "a"): {"Trace_Observed": 1, "Log_Observed": 1}
            for h in horizons
        }
        rankings = {
            ("Metrics + Traces", "c", h): {
                "Predicted_Service": "a", "Score_Margin": .8,
                "Root_Cause_Rank": 1
            }
            for h in horizons[:-1]
        }
        scope = load_definitions(
            "04_Multimodal_RCA_Evaluation.ipynb", {"run_agent_policy"},
            {"DECISION_HORIZONS": horizons, "metric_lookup": metrics,
             "metric_top3_lookup": top3, "availability_lookup": availability}
        )
        policy = scope["run_agent_policy"]
        accepted = policy(["c"], rankings, .9, .5, "Trace-assisted").iloc[0]
        self.assertEqual(accepted["Decision_Source"], "Metrics + Traces")
        self.assertEqual(accepted["Total_Tool_Calls"], 2)
        deadline = policy(["c"], {}, np.inf, .5, "Metrics-only").iloc[0]
        self.assertEqual(deadline["Decision_Time_s"], 180)
        self.assertEqual(deadline["Decision_Source"], "Metric deadline")
        self.assertEqual(deadline["Total_Tool_Calls"], 4)


class VerificationTests(unittest.TestCase):
    def test_response_validation(self):
        class MockSession:
            def post(self, *args, **kwargs):
                payload = {
                    "message": {"content": json.dumps(self.response)},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                    "load_duration": 0,
                }
                return SimpleNamespace(
                    raise_for_status=lambda: None, json=lambda: payload
                )

        session = MockSession()
        scope = load_definitions(
            "05_LLM_Agent_Verification.ipynb", {"run_llm_verification"},
            {
                "construct_verification_prompt": lambda _: (
                    "synthetic prompt",
                    {"current_prediction": "a",
                     "candidates": [{"service": "a"}, {"service": "b"}, {"service": "c"}]}
                ),
                "MODEL_NAME": "test", "SYSTEM_PROMPT": "test",
                "OLLAMA_URL": "http://localhost", "OLLAMA_OPTIONS": {},
                "ollama_session": session, "time": time,
                "requests": SimpleNamespace(RequestException=OSError),
            }
        )
        verify = scope["run_llm_verification"]
        # The retrieval verifier derives KEEP/SWITCH locally from the selection.
        for selection, action, expected in [
            ("a", "KEEP", "SUCCESS"),
            ("b", "SWITCH", "SUCCESS"),
            ("outside", "SWITCH", "INVALID_RESPONSE"),
            (None, "ABSTAIN", "SUCCESS"),
            (" B ", "SWITCH", "SUCCESS"),
        ]:
            with self.subTest(selection=selection):
                session.response = {"selected_service": selection,
                                    "reason": "Synthetic response"}
                result = verify("INC-001")
                self.assertEqual(result["Status"], expected)
                self.assertEqual(result["Action"], action)



class NotebookTests(unittest.TestCase):
    def test_clean_and_compilable_cells(self):
        notebooks = sorted(ROOT.glob("0[1-6]_*.ipynb"))
        self.assertEqual(len(notebooks), 6)
        for path in notebooks:
            data = json.loads(path.read_text(encoding="utf-8"))
            for cell in data["cells"]:
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    compile("".join(cell["source"]), path.name, "exec")


if __name__ == "__main__":
    unittest.main()
