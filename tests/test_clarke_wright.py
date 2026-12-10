"""Unit tests and instance verification for VRP parsing, validation, and Clarke-Wright Savings."""

from __future__ import annotations

from pathlib import Path
import unittest

from src.heuristics import clarke_wright_savings
from src.vrp_io import (
    CVRPInstance,
    euc_2d_distance,
    parse_vrp_file,
    parse_vrp_text,
    validate_routes,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestEuc2DDistance(unittest.TestCase):
    def test_rounding_half_up(self) -> None:
        # sqrt(0^2 + 1^2) = 1.0 -> 1
        self.assertEqual(euc_2d_distance((0, 0), (0, 1)), 1)
        # sqrt(1^2 + 1^2) = 1.4142 -> 1
        self.assertEqual(euc_2d_distance((0, 0), (1, 1)), 1)
        # sqrt(1^2 + 2^2) = 2.236 -> 2
        self.assertEqual(euc_2d_distance((0, 0), (1, 2)), 2)
        # sqrt(2^2 + 2^2) = 2.828 -> 3
        self.assertEqual(euc_2d_distance((0, 0), (2, 2)), 3)
        # Exact .5 boundary: sqrt(3^2 + 4^2) = 5.0; test (0,0) to (0.5, 0) -> floor(0.5+0.5)=1
        self.assertEqual(euc_2d_distance((0.0, 0.0), (0.5, 0.0)), 1)
        self.assertEqual(euc_2d_distance((0.0, 0.0), (0.49, 0.0)), 0)


class TestClarkeWrightUnit(unittest.TestCase):
    def test_small_instance_non_standard_ids(self) -> None:
        # Depot ID 99 at (0,0); customers 10:(10,0), 20:(11,0), 30:(0,10)
        # Capacity 10: 10 (dem 4) and 20 (dem 5) can merge (total 9 <= 10),
        # saving = 10 + 11 - 1 = 20. 30 (dem 6) cannot merge with {10,20} (15 > 10).
        instance = CVRPInstance(
            name="small_test",
            dimension=4,
            edge_weight_type="EUC_2D",
            capacity=10,
            depot_id=99,
            coords={99: (0, 0), 10: (10, 0), 20: (11, 0), 30: (0, 10)},
            demands={99: 0, 10: 4, 20: 5, 30: 6},
            customers=[10, 20, 30],
        )
        res = clarke_wright_savings(instance)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertEqual(res.total_distance, val.total_distance)
        # Route 1: 99->10->20->99 = 10 + 1 + 11 = 22
        # Route 2: 99->30->99 = 10 + 10 = 20
        # Total = 42
        self.assertEqual(res.total_distance, 42)
        self.assertEqual(res.num_vehicles, 2)

    def test_customer_demand_equals_capacity(self) -> None:
        instance = CVRPInstance(
            name="exact_cap",
            dimension=3,
            edge_weight_type="EUC_2D",
            capacity=10,
            depot_id=1,
            coords={1: (0, 0), 2: (3, 4), 3: (6, 8)},
            demands={1: 0, 2: 10, 3: 5},
            customers=[2, 3],
        )
        res = clarke_wright_savings(instance)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertEqual(res.num_vehicles, 2)

    def test_customer_demand_exceeds_capacity_raises(self) -> None:
        instance = CVRPInstance(
            name="over_cap",
            dimension=2,
            edge_weight_type="EUC_2D",
            capacity=10,
            depot_id=1,
            coords={1: (0, 0), 2: (3, 4)},
            demands={1: 0, 2: 11},
            customers=[2],
        )
        with self.assertRaises(ValueError):
            clarke_wright_savings(instance)

    def test_zero_customers(self) -> None:
        instance = CVRPInstance(
            name="depot_only",
            dimension=1,
            edge_weight_type="EUC_2D",
            capacity=10,
            depot_id=1,
            coords={1: (0, 0)},
            demands={1: 0},
            customers=[],
        )
        res = clarke_wright_savings(instance)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertEqual(res.total_distance, 0)
        self.assertEqual(res.num_vehicles, 0)

    def test_invalid_vrp_inputs(self) -> None:
        with self.assertRaises(ValueError):
            parse_vrp_text("")
        with self.assertRaises(ValueError):
            parse_vrp_text("NAME: bad\nTYPE: TSP\nEDGE_WEIGHT_TYPE: EUC_2D\nDIMENSION: 1\nCAPACITY: 10\n")
        with self.assertRaises(ValueError):
            parse_vrp_text("NAME: bad\nTYPE: CVRP\nEDGE_WEIGHT_TYPE: GEO\nDIMENSION: 1\nCAPACITY: 10\n")


class TestSuppliedInstances(unittest.TestCase):
    def test_supplied_instances_clarke_wright(self) -> None:
        for fname in ("Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp"):
            path = PROJECT_ROOT / fname
            instance = parse_vrp_file(path)
            res = clarke_wright_savings(instance)
            val = validate_routes(instance, res.routes)
            self.assertTrue(val.is_feasible, msg=f"{fname} infeasible: {val.errors}")
            self.assertEqual(res.total_distance, val.total_distance)
            self.assertEqual(res.num_vehicles, val.num_vehicles)
            self.assertLess(res.elapsed_seconds, 30.0)


if __name__ == "__main__":
    unittest.main()
