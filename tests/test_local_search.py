"""Unit tests and instance verification for custom local-search operators."""

from __future__ import annotations

from pathlib import Path
import time
import unittest

from src.heuristics import clarke_wright_savings
from src.local_search import local_search, relocate, swap, two_opt
from src.vrp_io import CVRPInstance, compute_distance_matrix, parse_vrp_file, validate_routes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestLocalSearchOperators(unittest.TestCase):
    def test_two_opt_uncrosses_route(self) -> None:
        # Depot 1:(0,0), customers forming a figure-8 crossing:
        # 2:(0,10), 3:(10,10), 4:(10,0) -> route [1, 2, 4, 3, 1] crosses!
        # Uncrossing to [1, 2, 3, 4, 1] reduces distance from 10+14+10+14=48 to 10+10+10+10=40.
        instance = CVRPInstance(
            name="two_opt_test",
            dimension=4,
            edge_weight_type="EUC_2D",
            capacity=100,
            depot_id=1,
            coords={1: (0, 0), 2: (0, 10), 3: (10, 10), 4: (10, 0)},
            demands={1: 0, 2: 10, 3: 10, 4: 10},
            customers=[2, 3, 4],
        )
        initial = [[1, 2, 4, 3, 1]]
        res = two_opt(instance, initial)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertEqual(res.initial_distance, 48)
        self.assertEqual(res.total_distance, 40)
        self.assertEqual(val.total_distance, 40)
        self.assertGreater(res.improvements_accepted, 0)

    def test_relocate_moves_customer_and_respects_capacity(self) -> None:
        # Depot 1:(0,0)
        # Route A: 1 -> 2(10,0) -> 3(0,10) -> 1 (2:(10,0), 3:(0,10))
        # Route B: 1 -> 4(11,0) -> 1
        # Moving 2 near 4 reduces distance; capacity 16 allows 4(dem 6) + 2(dem 5) = 11 <= 16,
        # while 3(dem 11) cannot move to Route B (6+11=17 > 16).
        instance = CVRPInstance(
            name="relocate_test",
            dimension=4,
            edge_weight_type="EUC_2D",
            capacity=16,
            depot_id=1,
            coords={1: (0, 0), 2: (10, 0), 3: (0, 10), 4: (11, 0)},
            demands={1: 0, 2: 5, 3: 11, 4: 6},
            customers=[2, 3, 4],
        )
        initial = [[1, 2, 3, 1], [1, 4, 1]]
        res = relocate(instance, initial)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertLess(res.total_distance, res.initial_distance)
        self.assertEqual(res.total_distance, val.total_distance)

    def test_swap_exchanges_customers_across_routes(self) -> None:
        # Depot 1:(0,0)
        # Route A: [1, 2:(10,0), 4:(0,10), 1] (loads: 6+6=12, cap=12)
        # Route B: [1, 3:(0,11), 5:(11,0), 1] (loads: 6+6=12, cap=12)
        # Swapping 4:(0,10) and 5:(11,0) groups (10,0)-(11,0) and (0,10)-(0,11),
        # strictly reducing distance while keeping both route loads at 12 <= 12.
        instance = CVRPInstance(
            name="swap_test",
            dimension=5,
            edge_weight_type="EUC_2D",
            capacity=12,
            depot_id=1,
            coords={
                1: (0, 0),
                2: (10, 0),
                3: (0, 11),
                4: (0, 10),
                5: (11, 0),
            },
            demands={1: 0, 2: 6, 3: 6, 4: 6, 5: 6},
            customers=[2, 3, 4, 5],
        )
        initial = [[1, 2, 4, 1], [1, 3, 5, 1]]
        res = swap(instance, initial)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertLess(res.total_distance, res.initial_distance)
        self.assertEqual(res.total_distance, val.total_distance)

    def test_expired_deadline_returns_best_feasible_initial(self) -> None:
        instance = parse_vrp_file(PROJECT_ROOT / "Instance_1.vrp")
        cw = clarke_wright_savings(instance)
        # Deadline already in the past: must immediately return best feasible (initial)
        expired_deadline = time.monotonic() - 1.0
        res = local_search(instance, cw.routes, deadline=expired_deadline)
        val = validate_routes(instance, res.routes)
        self.assertTrue(val.is_feasible, msg=val.errors)
        self.assertEqual(res.total_distance, cw.total_distance)

    def test_supplied_instances_local_search_within_30s(self) -> None:
        for fname in ("Instance_1.vrp", "Instance_2.vrp", "Instance_3.vrp"):
            instance = parse_vrp_file(PROJECT_ROOT / fname)
            t0 = time.monotonic()
            deadline = t0 + 30.0
            node_ids, id_to_idx, dist_matrix = compute_distance_matrix(instance)
            cw = clarke_wright_savings(
                instance, id_to_idx=id_to_idx, dist_matrix=dist_matrix, deadline=deadline
            )
            ls = local_search(
                instance,
                cw.routes,
                id_to_idx=id_to_idx,
                node_ids=node_ids,
                dist_matrix=dist_matrix,
                deadline=deadline,
                start_time=t0,
            )
            val = validate_routes(instance, ls.routes)
            self.assertTrue(val.is_feasible, msg=f"{fname} infeasible: {val.errors}")
            self.assertEqual(ls.total_distance, val.total_distance)
            self.assertLessEqual(ls.total_distance, cw.total_distance)
            self.assertLess(ls.elapsed_seconds, 30.0)


if __name__ == "__main__":
    unittest.main()
