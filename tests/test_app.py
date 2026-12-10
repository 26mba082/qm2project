"""End-to-end local tests for the Streamlit application (app.py)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

import app as vrp_app
from src.solver import solve_vrp_file
from src.vrp_io import parse_vrp_file, parse_vrp_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INSTANCES = ("Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp")


class TestStreamlitApp(unittest.TestCase):
    def test_app_initial_render_without_upload(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, msg=f"App raised exception: {at.exception}")
        self.assertTrue(any("Upload a compatible" in m.value for m in at.info))

    def test_app_invalid_upload_graceful_error(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.session_state["file_digest"] = "bad"
        at.session_state["uploaded_filename"] = "bad.vrp"
        at.session_state["parse_error"] = "Unsupported TYPE 'TSP'; expected 'CVRP'."
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Invalid" in e.value for e in at.error))

    def test_app_full_flow_on_all_three_instances(self) -> None:
        for fname in INSTANCES:
            path = PROJECT_ROOT / fname
            raw_bytes = path.read_bytes()
            instance = parse_vrp_text(raw_bytes.decode("utf-8"))
            expected_cli_res = solve_vrp_file(path)

            at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
            at.session_state["file_digest"] = hashlib.sha256(raw_bytes).hexdigest()
            at.session_state["uploaded_filename"] = fname
            at.session_state["instance"] = instance
            at.session_state["parse_error"] = None
            at.run()
            self.assertFalse(at.exception, msg=f"{fname} initial render error: {at.exception}")

            # Click "Run Benchmark Optimisation"
            bench_btn = [b for b in at.button if b.label == "Run Benchmark Optimisation"][0]
            bench_btn.click().run()
            self.assertFalse(at.exception, msg=f"{fname} benchmark click error: {at.exception}")

            bench_res = at.session_state["benchmark_result"]
            self.assertIsNotNone(bench_res)
            self.assertTrue(bench_res.is_feasible)
            self.assertEqual(bench_res.total_distance, expected_cli_res.total_distance)
            self.assertEqual(bench_res.num_vehicles, expected_cli_res.num_vehicles)

            # Click "Run Operational Scenario" with modified capacity (+20%)
            scen_cap = int(round(instance.capacity * 1.2))
            cap_input = [n for n in at.number_input if n.label == "Scenario Vehicle Capacity"][0]
            cap_input.set_value(scen_cap)
            scen_btn = [b for b in at.button if b.label == "Run Operational Scenario"][0]
            scen_btn.click().run()
            self.assertFalse(at.exception, msg=f"{fname} scenario click error: {at.exception}")

            scen_res = at.session_state["scenario_result"]
            self.assertIsNotNone(scen_res)
            self.assertTrue(scen_res.is_feasible)
            self.assertEqual(at.session_state["instance"].capacity, instance.capacity)

            # Verify map, dataframe, and summary report helpers
            df = vrp_app._build_vehicle_dataframe(instance, bench_res)
            self.assertEqual(len(df), bench_res.num_vehicles)
            fig = vrp_app._build_route_map(
                instance, bench_res, selected_vehicles=[1], show_labels=True, title="Test"
            )
            self.assertGreater(len(fig.data), bench_res.num_vehicles)
            report = vrp_app._build_summary_report(fname, instance, bench_res, "Benchmark", df)
            self.assertIn(fname, report)
            self.assertIn(str(bench_res.total_distance), report)

    def test_app_infeasible_scenario_displays_error(self) -> None:
        path = PROJECT_ROOT / "Instance_1.vrp"
        raw_bytes = path.read_bytes()
        instance = parse_vrp_text(raw_bytes.decode("utf-8"))

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.session_state["file_digest"] = hashlib.sha256(raw_bytes).hexdigest()
        at.session_state["uploaded_filename"] = "Instance_1.vrp"
        at.session_state["instance"] = instance
        at.session_state["parse_error"] = None
        at.run()

        cap_input = [n for n in at.number_input if n.label == "Scenario Vehicle Capacity"][0]
        cap_input.set_value(1)
        scen_btn = [b for b in at.button if b.label == "Run Operational Scenario"][0]
        scen_btn.click().run()

        self.assertFalse(at.exception)
        scen_res = at.session_state["scenario_result"]
        self.assertIsNotNone(scen_res)
        self.assertFalse(scen_res.is_feasible)
        self.assertTrue(any("Scenario is infeasible" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
