"""Unit tests for the integrated CVRP solver and CLI entry point."""

from __future__ import annotations

import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from src.solver import (
    DEFAULT_SEED,
    DEFAULT_TIME_LIMIT_SECONDS,
    main,
    solve_instance,
    solve_vrp_file,
    solve_vrp_text,
)
from src.vrp_io import CVRPInstance, parse_vrp_file, validate_routes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestSolverIntegration(unittest.TestCase):
    def test_defaults_and_reproducibility(self) -> None:
        self.assertEqual(DEFAULT_TIME_LIMIT_SECONDS, 30.0)
        self.assertEqual(DEFAULT_SEED, 42)
        path = PROJECT_ROOT / "Instance_1.vrp"
        r1 = solve_vrp_file(path)
        r2 = solve_vrp_file(path)
        self.assertTrue(r1.success)
        self.assertTrue(r1.is_feasible)
        self.assertEqual(r1.routes, r2.routes)
        self.assertEqual(r1.total_distance, r2.total_distance)
        self.assertLess(r1.elapsed_seconds, 30.0)
        self.assertIsNotNone(r1.best_found_seconds)
        self.assertLessEqual(r1.best_found_seconds, r1.elapsed_seconds)

    def test_infeasible_instance_never_reported_successful(self) -> None:
        infeasible = CVRPInstance(
            name="infeasible_cap",
            dimension=2,
            edge_weight_type="EUC_2D",
            capacity=10,
            depot_id=1,
            coords={1: (0, 0), 2: (5, 5)},
            demands={1: 0, 2: 20},
            customers=[2],
        )
        res = solve_instance(infeasible)
        self.assertFalse(res.success)
        self.assertFalse(res.is_feasible)
        self.assertIsNone(res.total_distance)
        self.assertEqual(res.routes, [])
        self.assertTrue(len(res.errors) > 0)

    def test_non_positive_time_limit_rejected(self) -> None:
        inst = parse_vrp_file(PROJECT_ROOT / "Instance_1.vrp")
        res = solve_instance(inst, time_limit_seconds=0.0)
        self.assertFalse(res.success)
        self.assertFalse(res.is_feasible)

    def test_solve_vrp_text_in_memory(self) -> None:
        text = (PROJECT_ROOT / "Instance_2.vrp").read_text(encoding="utf-8")
        res = solve_vrp_text(text)
        inst = parse_vrp_file(PROJECT_ROOT / "Instance_2.vrp")
        val = validate_routes(inst, res.routes)
        self.assertTrue(res.success)
        self.assertTrue(val.is_feasible)
        self.assertEqual(res.total_distance, val.total_distance)
        self.assertEqual(sum(res.route_loads), sum(inst.demands.values()))
        self.assertEqual(sum(res.route_distances), res.total_distance)

    def test_cli_json_output(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            exit_code = main([str(PROJECT_ROOT / "Instance_1.vrp"), "--json"])
        self.assertEqual(exit_code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["success"])
        self.assertTrue(payload["is_feasible"])
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["time_limit_seconds"], 30.0)
        self.assertIn("routes", payload)


if __name__ == "__main__":
    unittest.main()
