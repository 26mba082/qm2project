"""Systematic compliance, validation, and CLI-vs-API equivalence tests."""

from __future__ import annotations

import dataclasses
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from src.solver import main, solve_instance, solve_vrp_file
from src.vrp_io import parse_vrp_file, parse_vrp_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INSTANCES = ("Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp")


class TestBenchmarkCompliance(unittest.TestCase):
    def test_all_instances_constraints_and_integer_euc2d(self) -> None:
        for fname in INSTANCES:
            path = PROJECT_ROOT / fname
            inst = parse_vrp_file(path)
            res = solve_vrp_file(path)

            self.assertTrue(res.success, msg=f"{fname} failed: {res.errors}")
            self.assertTrue(res.is_feasible, msg=f"{fname} infeasible: {res.errors}")
            self.assertLess(res.elapsed_seconds, 30.0)
            self.assertIsInstance(res.total_distance, int)

            # Customer coverage exactly once + depot start/end + capacity
            seen_customers: list[int] = []
            recomputed_total = 0
            for r in res.routes:
                self.assertGreaterEqual(len(r), 3)
                self.assertEqual(r[0], inst.depot_id)
                self.assertEqual(r[-1], inst.depot_id)
                load = 0
                r_dist = 0
                for idx, nid in enumerate(r):
                    if 0 < idx < len(r) - 1:
                        self.assertNotEqual(nid, inst.depot_id)
                        seen_customers.append(nid)
                        load += inst.demands[nid]
                    if idx > 0:
                        x1, y1 = inst.coords[r[idx - 1]]
                        x2, y2 = inst.coords[nid]
                        r_dist += int(math.floor(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) + 0.5))
                self.assertLessEqual(load, inst.capacity)
                recomputed_total += r_dist

            self.assertEqual(len(seen_customers), len(inst.customers))
            self.assertEqual(set(seen_customers), set(inst.customers))
            self.assertEqual(recomputed_total, res.total_distance)

    def test_malformed_inputs_raise_value_error(self) -> None:
        malformed_cases = [
            # Missing DIMENSION / CAPACITY
            "NAME: x\nTYPE: CVRP\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n1 0 0\nEOF\n",
            # Duplicate node ID in NODE_COORD_SECTION
            (
                "NAME: dup\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\n"
                "NODE_COORD_SECTION\n1 0 0\n1 1 1\nDEMAND_SECTION\n1 0\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n"
            ),
            # Negative demand
            (
                "NAME: neg\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\n"
                "NODE_COORD_SECTION\n1 0 0\n2 1 1\nDEMAND_SECTION\n1 0\n2 -3\nDEPOT_SECTION\n1\n-1\nEOF\n"
            ),
            # Non-zero depot demand
            (
                "NAME: depdem\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\n"
                "NODE_COORD_SECTION\n1 0 0\n2 1 1\nDEMAND_SECTION\n1 2\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n"
            ),
            # Missing depot
            (
                "NAME: nodep\nTYPE: CVRP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: EUC_2D\nCAPACITY: 10\n"
                "NODE_COORD_SECTION\n1 0 0\n2 1 1\nDEMAND_SECTION\n1 0\n2 5\nDEPOT_SECTION\n-1\nEOF\n"
            ),
        ]
        for payload in malformed_cases:
            with self.assertRaises(ValueError):
                parse_vrp_text(payload)

    def test_reproducibility_and_no_caching(self) -> None:
        inst = parse_vrp_file(PROJECT_ROOT / "Instance_1.vrp")
        r1 = solve_instance(inst, time_limit_seconds=30.0, seed=42)
        r2 = solve_instance(inst, time_limit_seconds=30.0, seed=42)
        self.assertEqual(r1.routes, r2.routes)
        self.assertEqual(r1.total_distance, r2.total_distance)

        # Perturb one customer's coordinates in memory; must produce a different distance
        # (proving fresh computation from input data with no cached solution).
        perturbed_coords = dict(inst.coords)
        first_cust = inst.customers[0]
        x, y = perturbed_coords[first_cust]
        perturbed_coords[first_cust] = (x + 5000.0, y + 5000.0)
        perturbed_inst = dataclasses.replace(inst, coords=perturbed_coords)
        r_perturbed = solve_instance(perturbed_inst, time_limit_seconds=30.0, seed=42)
        self.assertTrue(r_perturbed.is_feasible)
        self.assertGreater(r_perturbed.total_distance, r1.total_distance)

    def test_cli_and_api_equivalence(self) -> None:
        for fname in INSTANCES:
            path = PROJECT_ROOT / fname
            api_res = solve_vrp_file(path)

            buf = io.StringIO()
            with patch("sys.stdout", buf):
                exit_code = main([str(path), "--json"])
            self.assertEqual(exit_code, 0)
            cli_payload = json.loads(buf.getvalue())

            self.assertEqual(cli_payload["success"], api_res.success)
            self.assertEqual(cli_payload["is_feasible"], api_res.is_feasible)
            self.assertEqual(cli_payload["total_distance"], api_res.total_distance)
            self.assertEqual(cli_payload["num_vehicles"], api_res.num_vehicles)
            self.assertEqual(cli_payload["routes"], api_res.routes)
            self.assertEqual(cli_payload["route_loads"], api_res.route_loads)
            self.assertEqual(cli_payload["route_distances"], api_res.route_distances)


if __name__ == "__main__":
    unittest.main()
