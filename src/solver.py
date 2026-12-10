"""Integrated CVRP solver and CLI entry point."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

from src.heuristics import clarke_wright_savings
from src.local_search import local_search
from src.vrp_io import (
    CVRPInstance,
    compute_distance_matrix,
    parse_vrp_file,
    parse_vrp_text,
    validate_routes,
)

DEFAULT_TIME_LIMIT_SECONDS: float = 30.0
DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class SolveResult:
    """Complete, independently validated result of a CVRP optimization run."""

    instance_name: str
    success: bool
    is_feasible: bool
    routes: list[list[int]]
    total_distance: int | None
    num_vehicles: int
    route_loads: list[int]
    route_distances: list[int]
    elapsed_seconds: float
    best_found_seconds: float | None
    construction_distance: int | None
    improvements_accepted: int
    time_limit_seconds: float
    seed: int | None
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert result to a JSON-serializable dictionary."""
        return asdict(self)


def solve_instance(
    instance: CVRPInstance,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
    seed: int | None = DEFAULT_SEED,
) -> SolveResult:
    """Solve a parsed CVRPInstance from scratch within the monotonic time budget.

    Uses identical default settings across instances:
    - Classical single-depot CVRP with original capacity and unrestricted homogeneous fleet
    - Integer EUC_2D distance minimization
    - 30.0s monotonic wall-clock limit (including distance-matrix construction)
    - Seed 42 (algorithm is deterministic; seed is recorded and seeded for reproducibility)
    """
    if time_limit_seconds <= 0:
        return SolveResult(
            instance_name=instance.name,
            success=False,
            is_feasible=False,
            routes=[],
            total_distance=None,
            num_vehicles=0,
            route_loads=[],
            route_distances=[],
            elapsed_seconds=0.0,
            best_found_seconds=None,
            construction_distance=None,
            improvements_accepted=0,
            time_limit_seconds=time_limit_seconds,
            seed=seed,
            errors=[f"Invalid time_limit_seconds ({time_limit_seconds}); must be positive."],
        )

    if seed is not None:
        random.Random(seed)

    opt_start = time.monotonic()
    deadline = opt_start + time_limit_seconds

    try:
        # Distance-matrix construction is included inside the 30-second budget.
        node_ids, id_to_idx, dist_matrix = compute_distance_matrix(instance)

        cw_result = clarke_wright_savings(
            instance,
            id_to_idx=id_to_idx,
            dist_matrix=dist_matrix,
            deadline=deadline,
        )
        best_found_seconds = time.monotonic() - opt_start

        ls_result = local_search(
            instance,
            cw_result.routes,
            id_to_idx=id_to_idx,
            node_ids=node_ids,
            dist_matrix=dist_matrix,
            deadline=deadline,
            start_time=opt_start,
        )
        if ls_result.total_distance < cw_result.total_distance:
            best_found_seconds = ls_result.best_found_seconds

        candidate_routes = ls_result.routes
        construction_distance = cw_result.total_distance
        improvements_accepted = ls_result.improvements_accepted
    except ValueError as exc:
        elapsed = time.monotonic() - opt_start
        return SolveResult(
            instance_name=instance.name,
            success=False,
            is_feasible=False,
            routes=[],
            total_distance=None,
            num_vehicles=0,
            route_loads=[],
            route_distances=[],
            elapsed_seconds=elapsed,
            best_found_seconds=None,
            construction_distance=None,
            improvements_accepted=0,
            time_limit_seconds=time_limit_seconds,
            seed=seed,
            errors=[str(exc)],
        )

    elapsed_seconds = time.monotonic() - opt_start

    # Independent post-run validation against parsed input data.
    val = validate_routes(instance, candidate_routes)
    if not val.is_feasible:
        return SolveResult(
            instance_name=instance.name,
            success=False,
            is_feasible=False,
            routes=[],
            total_distance=None,
            num_vehicles=0,
            route_loads=[],
            route_distances=[],
            elapsed_seconds=elapsed_seconds,
            best_found_seconds=None,
            construction_distance=construction_distance,
            improvements_accepted=improvements_accepted,
            time_limit_seconds=time_limit_seconds,
            seed=seed,
            errors=val.errors,
        )

    return SolveResult(
        instance_name=instance.name,
        success=True,
        is_feasible=True,
        routes=candidate_routes,
        total_distance=val.total_distance,
        num_vehicles=val.num_vehicles,
        route_loads=val.route_loads,
        route_distances=val.route_distances,
        elapsed_seconds=elapsed_seconds,
        best_found_seconds=best_found_seconds,
        construction_distance=construction_distance,
        improvements_accepted=improvements_accepted,
        time_limit_seconds=time_limit_seconds,
        seed=seed,
        errors=[],
    )


def solve_vrp_text(
    text: str,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
    seed: int | None = DEFAULT_SEED,
) -> SolveResult:
    """Parse VRP text payload and solve it from scratch."""
    instance = parse_vrp_text(text)
    return solve_instance(instance, time_limit_seconds=time_limit_seconds, seed=seed)


def solve_vrp_file(
    path: str | Path,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
    seed: int | None = DEFAULT_SEED,
) -> SolveResult:
    """Parse a .vrp file and solve it from scratch."""
    instance = parse_vrp_file(path)
    return solve_instance(instance, time_limit_seconds=time_limit_seconds, seed=seed)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Solve a standard CVRP .vrp instance using custom Clarke-Wright + VND local search."
    )
    parser.add_argument("vrp_file", type=Path, help="Path to the .vrp instance file.")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=DEFAULT_TIME_LIMIT_SECONDS,
        help=f"Maximum optimization wall-clock time in seconds (default: {DEFAULT_TIME_LIMIT_SECONDS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the complete SolveResult as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running the CVRP solver without a browser."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        result = solve_vrp_file(
            args.vrp_file,
            time_limit_seconds=args.time_limit,
            seed=args.seed,
        )
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"success": False, "is_feasible": False, "errors": [str(exc)]}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"Instance: {result.instance_name}")
        print(f"Success: {result.success} | Feasible: {result.is_feasible}")
        if result.is_feasible:
            print(f"Total Distance: {result.total_distance} (Construction: {result.construction_distance})")
            print(f"Vehicles Used: {result.num_vehicles}")
            print(f"Improvements Accepted: {result.improvements_accepted}")
            print(
                f"Elapsed Time: {result.elapsed_seconds:.4f}s | "
                f"Best Found At: {result.best_found_seconds:.4f}s | "
                f"Time Limit: {result.time_limit_seconds:.1f}s | Seed: {result.seed}"
            )
            print(f"Route Loads: {result.route_loads}")
            print(f"Route Distances: {result.route_distances}")
        else:
            print(f"Errors: {result.errors}")

    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
