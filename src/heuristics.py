"""Custom CVRP construction heuristics (separated from local search)."""

from __future__ import annotations

from dataclasses import dataclass
import time

from src.vrp_io import CVRPInstance, compute_distance_matrix


@dataclass(frozen=True)
class ConstructionResult:
    """Output of a CVRP route construction heuristic."""

    routes: list[list[int]]
    total_distance: int
    num_vehicles: int
    elapsed_seconds: float
    best_found_seconds: float


def _validate_instance_for_construction(instance: CVRPInstance) -> None:
    """Validate instance data before constructing routes."""
    if instance.capacity <= 0:
        raise ValueError(f"Vehicle capacity must be positive, got {instance.capacity}.")
    if instance.depot_id not in instance.coords:
        raise ValueError(f"Depot ID {instance.depot_id} missing from coordinates.")

    seen: set[int] = set()
    for cid in instance.customers:
        if cid == instance.depot_id:
            raise ValueError("Depot ID must not appear in customer list.")
        if cid in seen:
            raise ValueError(f"Duplicate customer ID {cid} in customer list.")
        seen.add(cid)
        if cid not in instance.coords:
            raise ValueError(f"Customer {cid} missing from coordinates.")
        if cid not in instance.demands:
            raise ValueError(f"Customer {cid} missing from demands.")
        demand = instance.demands[cid]
        if demand < 0:
            raise ValueError(f"Customer {cid} has negative demand {demand}.")
        if demand > instance.capacity:
            raise ValueError(
                f"Customer {cid} demand ({demand}) exceeds vehicle capacity ({instance.capacity})."
            )


def _merge_routes(
    routes: list[list[int] | None],
    route_loads: list[int],
    route_of: list[int],
    r_i: int,
    r_j: int,
    u: int,
    v: int,
) -> None:
    """Merge route r_i and route r_j at compatible endpoints u and v."""
    ri = routes[r_i]
    rj = routes[r_j]
    assert ri is not None and rj is not None

    # Orient ri so u is at its tail and rj so v is at its head.
    if ri[0] == u and ri[-1] != u:
        ri.reverse()
    if rj[-1] == v and rj[0] != v:
        rj.reverse()

    # Merge the shorter list into the longer list when possible,
    # while preserving the combined sequence [... -> u, v -> ...].
    if len(ri) >= len(rj):
        ri.extend(rj)
        for node in rj:
            route_of[node] = r_i
        route_loads[r_i] += route_loads[r_j]
        routes[r_j] = None
        route_loads[r_j] = 0
    else:
        combined = ri + rj
        for node in ri:
            route_of[node] = r_j
        routes[r_j] = combined
        route_loads[r_j] += route_loads[r_i]
        routes[r_i] = None
        route_loads[r_i] = 0


def clarke_wright_savings(
    instance: CVRPInstance,
    id_to_idx: dict[int, int] | None = None,
    dist_matrix: list[list[int]] | None = None,
    deadline: float | None = None,
) -> ConstructionResult:
    """Construct feasible CVRP routes using the parallel Clarke-Wright Savings heuristic.

    Args:
        instance: Parsed CVRPInstance.
        id_to_idx: Optional precomputed node-ID-to-matrix-index mapping.
        dist_matrix: Optional precomputed symmetric EUC_2D integer distance matrix.
        deadline: Optional monotonic timestamp limit; if reached, stops merging early
            and returns the current feasible routes.

    Returns:
        ConstructionResult with complete routes [depot, ..., depot] and integer distance.
    """
    _validate_instance_for_construction(instance)
    start_time = time.monotonic()

    if not instance.customers:
        elapsed = time.monotonic() - start_time
        return ConstructionResult(
            routes=[],
            total_distance=0,
            num_vehicles=0,
            elapsed_seconds=elapsed,
            best_found_seconds=elapsed,
        )

    if id_to_idx is None or dist_matrix is None:
        _, id_to_idx, dist_matrix = compute_distance_matrix(instance)

    depot_idx = id_to_idx[instance.depot_id]
    depot_row = dist_matrix[depot_idx]
    capacity = instance.capacity

    # Map customers to dense 0..k-1 indices for fast array lookups during merging.
    cust_ids = list(instance.customers)
    k = len(cust_ids)
    cust_matrix_idx = [id_to_idx[cid] for cid in cust_ids]

    # Step 1: Begin with one route per customer: depot -> customer -> depot.
    routes: list[list[int] | None] = [[c_idx] for c_idx in range(k)]
    route_loads = [instance.demands[cid] for cid in cust_ids]
    route_of = list(range(k))

    # Step 2: Calculate Clarke-Wright savings S(i, j) = d(depot, i) + d(depot, j) - d(i, j).
    savings: list[tuple[int, int, int]] = []
    for i in range(k):
        mi = cust_matrix_idx[i]
        d_dep_i = depot_row[mi]
        row_mi = dist_matrix[mi]
        for j in range(i + 1, k):
            if deadline is not None and (j & 4095) == 0 and time.monotonic() >= deadline:
                break
            mj = cust_matrix_idx[j]
            s = d_dep_i + depot_row[mj] - row_mi[mj]
            if s > 0:
                savings.append((s, i, j))
        if deadline is not None and time.monotonic() >= deadline:
            break

    # Step 3: Sort savings in descending order.
    savings.sort(key=lambda item: item[0], reverse=True)

    # Steps 4-7: Merge routes when endpoints are compatible and capacity allows.
    for step_idx, (_, i, j) in enumerate(savings):
        if deadline is not None and (step_idx & 1023) == 0 and time.monotonic() >= deadline:
            break

        r_i = route_of[i]
        r_j = route_of[j]
        if r_i == r_j:
            continue

        if route_loads[r_i] + route_loads[r_j] > capacity:
            continue

        ri = routes[r_i]
        rj = routes[r_j]
        if ri is None or rj is None:
            continue

        i_is_end = ri[0] == i or ri[-1] == i
        j_is_end = rj[0] == j or rj[-1] == j
        if not (i_is_end and j_is_end):
            continue

        _merge_routes(routes, route_loads, route_of, r_i, r_j, i, j)

    # Convert dense customer indices back to node IDs and wrap with depot at both ends.
    depot_id = instance.depot_id
    final_routes: list[list[int]] = []
    total_distance = 0

    for r in routes:
        if r is None:
            continue
        node_route = [depot_id]
        prev_m = depot_idx
        for c_idx in r:
            m = cust_matrix_idx[c_idx]
            total_distance += dist_matrix[prev_m][m]
            prev_m = m
            node_route.append(cust_ids[c_idx])
        total_distance += dist_matrix[prev_m][depot_idx]
        node_route.append(depot_id)
        final_routes.append(node_route)

    elapsed = time.monotonic() - start_time
    return ConstructionResult(
        routes=final_routes,
        total_distance=total_distance,
        num_vehicles=len(final_routes),
        elapsed_seconds=elapsed,
        best_found_seconds=elapsed,
    )
