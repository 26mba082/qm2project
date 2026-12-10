"""Custom CVRP local-search improvement operators (2-opt, Relocate, Swap)."""

from __future__ import annotations

from dataclasses import dataclass
import time

from src.vrp_io import CVRPInstance, compute_distance_matrix


@dataclass(frozen=True)
class LocalSearchResult:
    """Output of local-search improvement over an initial feasible solution."""

    routes: list[list[int]]
    initial_distance: int
    total_distance: int
    num_vehicles: int
    elapsed_seconds: float
    best_found_seconds: float
    improvements_accepted: int


def _to_internal_state(
    instance: CVRPInstance,
    initial_routes: list[list[int]],
    id_to_idx: dict[int, int],
    dist_matrix: list[list[int]],
) -> tuple[list[list[int]], list[int], list[int], int]:
    """Convert node-ID routes into dense-index routes, loads, node demands, and distance."""
    node_demands = [0] * len(id_to_idx)
    for nid, dem in instance.demands.items():
        node_demands[id_to_idx[nid]] = dem

    depot_idx = id_to_idx[instance.depot_id]
    routes: list[list[int]] = []
    route_loads: list[int] = []
    total_distance = 0

    for route in initial_routes:
        if len(route) < 3:
            raise ValueError(
                f"Initial route {route} is invalid; expected [depot, ..., depot]."
            )
        if route[0] != instance.depot_id or route[-1] != instance.depot_id:
            raise ValueError(
                f"Initial route {route} does not start and end at depot {instance.depot_id}."
            )
        idx_route = [id_to_idx[nid] for nid in route]
        load = 0
        for pos in range(1, len(idx_route) - 1):
            node = idx_route[pos]
            if node == depot_idx:
                raise ValueError(f"Initial route {route} visits depot mid-route.")
            load += node_demands[node]
        if load > instance.capacity:
            raise ValueError(
                f"Initial route load ({load}) exceeds capacity ({instance.capacity})."
            )
        for pos in range(len(idx_route) - 1):
            total_distance += dist_matrix[idx_route[pos]][idx_route[pos + 1]]
        routes.append(idx_route)
        route_loads.append(load)

    return routes, route_loads, node_demands, total_distance


def _to_node_routes(routes: list[list[int]], node_ids: list[int]) -> list[list[int]]:
    """Convert dense-index routes back to original node IDs."""
    return [[node_ids[idx] for idx in route] for route in routes]


def _two_opt_pass(
    routes: list[list[int]],
    dist_matrix: list[list[int]],
    deadline: float | None,
) -> tuple[int, int, bool]:
    """Run one first-improvement intra-route 2-opt pass across all routes."""
    total_delta = 0
    moves = 0
    improved = False

    for r in routes:
        length = len(r)
        if length < 4:
            continue
        route_improved = True
        while route_improved:
            route_improved = False
            if deadline is not None and time.monotonic() >= deadline:
                return total_delta, moves, improved
            for i in range(1, length - 2):
                a_prev = r[i - 1]
                a = r[i]
                d_a_prev_a = dist_matrix[a_prev][a]
                row_a_prev = dist_matrix[a_prev]
                row_a = dist_matrix[a]
                for j in range(i + 1, length - 1):
                    b = r[j]
                    b_next = r[j + 1]
                    delta = (row_a_prev[b] + row_a[b_next]) - (
                        d_a_prev_a + dist_matrix[b][b_next]
                    )
                    if delta < 0:
                        r[i : j + 1] = reversed(r[i : j + 1])
                        total_delta += delta
                        moves += 1
                        improved = True
                        route_improved = True
                        break
                if route_improved:
                    break
    return total_delta, moves, improved


def _relocate_pass(
    routes: list[list[int]],
    route_loads: list[int],
    node_demands: list[int],
    capacity: int,
    dist_matrix: list[list[int]],
    deadline: float | None,
) -> tuple[int, int, bool]:
    """Run one first-improvement relocate pass (intra-route and inter-route)."""
    total_delta = 0
    moves = 0
    improved = False

    r_a_idx = 0
    while r_a_idx < len(routes):
        if deadline is not None and time.monotonic() >= deadline:
            return total_delta, moves, improved

        r_a = routes[r_a_idx]
        pos_a = 1
        while pos_a < len(r_a) - 1:
            if deadline is not None and (pos_a & 15) == 0 and time.monotonic() >= deadline:
                return total_delta, moves, improved

            u = r_a[pos_a]
            dem_u = node_demands[u]
            prev_a = r_a[pos_a - 1]
            next_a = r_a[pos_a + 1]
            delta_remove = (
                dist_matrix[prev_a][next_a]
                - dist_matrix[prev_a][u]
                - dist_matrix[u][next_a]
            )
            row_u = dist_matrix[u]

            moved = False
            for r_b_idx, r_b in enumerate(routes):
                if r_b_idx != r_a_idx and route_loads[r_b_idx] + dem_u > capacity:
                    continue
                len_b = len(r_b)
                for pos_b in range(1, len_b):
                    if r_b_idx == r_a_idx and (pos_b == pos_a or pos_b == pos_a + 1):
                        continue
                    prev_b = r_b[pos_b - 1]
                    curr_b = r_b[pos_b]
                    delta_insert = (
                        row_u[prev_b] + row_u[curr_b] - dist_matrix[prev_b][curr_b]
                    )
                    delta = delta_remove + delta_insert
                    if delta < 0:
                        r_a.pop(pos_a)
                        if r_b_idx == r_a_idx:
                            insert_pos = pos_b - 1 if pos_b > pos_a else pos_b
                            r_b.insert(insert_pos, u)
                        else:
                            r_b.insert(pos_b, u)
                            route_loads[r_a_idx] -= dem_u
                            route_loads[r_b_idx] += dem_u
                            if len(r_a) == 2:
                                routes.pop(r_a_idx)
                                route_loads.pop(r_a_idx)
                                if r_b_idx > r_a_idx:
                                    r_b_idx -= 1
                                r_a_idx -= 1
                        total_delta += delta
                        moves += 1
                        improved = True
                        moved = True
                        break
                if moved:
                    break

            if moved:
                if r_a_idx < 0 or r_a_idx >= len(routes):
                    break
                r_a = routes[r_a_idx]
                if len(r_a) <= 2:
                    break
                # Re-check from pos_a (or stay bounded) since route changed.
                if pos_a >= len(r_a) - 1:
                    break
            else:
                pos_a += 1

        r_a_idx += 1

    return total_delta, moves, improved


def _swap_pass(
    routes: list[list[int]],
    route_loads: list[int],
    node_demands: list[int],
    capacity: int,
    dist_matrix: list[list[int]],
    deadline: float | None,
) -> tuple[int, int, bool]:
    """Run one first-improvement swap pass (intra-route and inter-route)."""
    total_delta = 0
    moves = 0
    improved = False
    num_routes = len(routes)

    for r_a_idx in range(num_routes):
        r_a = routes[r_a_idx]
        len_a = len(r_a)
        for pos_a in range(1, len_a - 1):
            if deadline is not None and (pos_a & 15) == 0 and time.monotonic() >= deadline:
                return total_delta, moves, improved

            u = r_a[pos_a]
            dem_u = node_demands[u]
            prev_a = r_a[pos_a - 1]
            next_a = r_a[pos_a + 1]
            old_a = dist_matrix[prev_a][u] + dist_matrix[u][next_a]

            for r_b_idx in range(r_a_idx, num_routes):
                r_b = routes[r_b_idx]
                len_b = len(r_b)
                start_b = pos_a + 1 if r_b_idx == r_a_idx else 1

                for pos_b in range(start_b, len_b - 1):
                    v = r_b[pos_b]
                    dem_v = node_demands[v]

                    if r_a_idx == r_b_idx:
                        if pos_b == pos_a + 1:
                            next_b = r_b[pos_b + 1]
                            delta = (
                                dist_matrix[prev_a][v] + dist_matrix[u][next_b]
                            ) - (dist_matrix[prev_a][u] + dist_matrix[v][next_b])
                        else:
                            prev_b = r_b[pos_b - 1]
                            next_b = r_b[pos_b + 1]
                            old_b = dist_matrix[prev_b][v] + dist_matrix[v][next_b]
                            new_a = dist_matrix[prev_a][v] + dist_matrix[v][next_a]
                            new_b = dist_matrix[prev_b][u] + dist_matrix[u][next_b]
                            delta = (new_a + new_b) - (old_a + old_b)
                    else:
                        if (
                            route_loads[r_a_idx] - dem_u + dem_v > capacity
                            or route_loads[r_b_idx] - dem_v + dem_u > capacity
                        ):
                            continue
                        prev_b = r_b[pos_b - 1]
                        next_b = r_b[pos_b + 1]
                        old_b = dist_matrix[prev_b][v] + dist_matrix[v][next_b]
                        new_a = dist_matrix[prev_a][v] + dist_matrix[v][next_a]
                        new_b = dist_matrix[prev_b][u] + dist_matrix[u][next_b]
                        delta = (new_a + new_b) - (old_a + old_b)

                    if delta < 0:
                        r_a[pos_a], r_b[pos_b] = v, u
                        if r_a_idx != r_b_idx:
                            route_loads[r_a_idx] += dem_v - dem_u
                            route_loads[r_b_idx] += dem_u - dem_v
                        total_delta += delta
                        moves += 1
                        improved = True
                        # Refresh cached values for (r_a_idx, pos_a) after swap.
                        u = r_a[pos_a]
                        dem_u = node_demands[u]
                        old_a = dist_matrix[prev_a][u] + dist_matrix[u][next_a]

    return total_delta, moves, improved


def _run_single_operator(
    instance: CVRPInstance,
    initial_routes: list[list[int]],
    operator_name: str,
    id_to_idx: dict[int, int] | None = None,
    node_ids: list[int] | None = None,
    dist_matrix: list[list[int]] | None = None,
    deadline: float | None = None,
) -> LocalSearchResult:
    """Apply a single local-search operator repeatedly until local optimum or deadline."""
    start_time = time.monotonic()
    if id_to_idx is None or node_ids is None or dist_matrix is None:
        node_ids, id_to_idx, dist_matrix = compute_distance_matrix(instance)

    routes, route_loads, node_demands, initial_distance = _to_internal_state(
        instance, initial_routes, id_to_idx, dist_matrix
    )
    current_distance = initial_distance
    best_routes = [r[:] for r in routes]
    best_distance = current_distance
    best_found_seconds = time.monotonic() - start_time
    total_moves = 0

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if operator_name == "2-opt":
            delta, moves, improved = _two_opt_pass(routes, dist_matrix, deadline)
        elif operator_name == "relocate":
            delta, moves, improved = _relocate_pass(
                routes, route_loads, node_demands, instance.capacity, dist_matrix, deadline
            )
        elif operator_name == "swap":
            delta, moves, improved = _swap_pass(
                routes, route_loads, node_demands, instance.capacity, dist_matrix, deadline
            )
        else:
            raise ValueError(f"Unknown operator: {operator_name!r}")

        current_distance += delta
        total_moves += moves
        if current_distance < best_distance:
            best_distance = current_distance
            best_routes = [r[:] for r in routes]
            best_found_seconds = time.monotonic() - start_time
        if not improved:
            break

    elapsed = time.monotonic() - start_time
    return LocalSearchResult(
        routes=_to_node_routes(best_routes, node_ids),
        initial_distance=initial_distance,
        total_distance=best_distance,
        num_vehicles=len(best_routes),
        elapsed_seconds=elapsed,
        best_found_seconds=best_found_seconds,
        improvements_accepted=total_moves,
    )


def two_opt(
    instance: CVRPInstance,
    initial_routes: list[list[int]],
    deadline: float | None = None,
) -> LocalSearchResult:
    """Improve routes using intra-route 2-opt."""
    return _run_single_operator(instance, initial_routes, "2-opt", deadline=deadline)


def relocate(
    instance: CVRPInstance,
    initial_routes: list[list[int]],
    deadline: float | None = None,
) -> LocalSearchResult:
    """Improve routes using intra- and inter-route Relocate."""
    return _run_single_operator(instance, initial_routes, "relocate", deadline=deadline)


def swap(
    instance: CVRPInstance,
    initial_routes: list[list[int]],
    deadline: float | None = None,
) -> LocalSearchResult:
    """Improve routes using intra- and inter-route Swap."""
    return _run_single_operator(instance, initial_routes, "swap", deadline=deadline)


def local_search(
    instance: CVRPInstance,
    initial_routes: list[list[int]],
    id_to_idx: dict[int, int] | None = None,
    node_ids: list[int] | None = None,
    dist_matrix: list[list[int]] | None = None,
    deadline: float | None = None,
    start_time: float | None = None,
) -> LocalSearchResult:
    """Run controlled VND local search (2-opt -> Relocate -> Swap) until optimum or deadline."""
    t0 = start_time if start_time is not None else time.monotonic()
    if id_to_idx is None or node_ids is None or dist_matrix is None:
        node_ids, id_to_idx, dist_matrix = compute_distance_matrix(instance)

    routes, route_loads, node_demands, initial_distance = _to_internal_state(
        instance, initial_routes, id_to_idx, dist_matrix
    )
    current_distance = initial_distance
    best_routes = [r[:] for r in routes]
    best_distance = current_distance
    best_found_seconds = time.monotonic() - t0
    total_moves = 0

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            break

        # 1. Intra-route 2-opt
        delta, moves, improved_2opt = _two_opt_pass(routes, dist_matrix, deadline)
        current_distance += delta
        total_moves += moves
        if current_distance < best_distance:
            best_distance = current_distance
            best_routes = [r[:] for r in routes]
            best_found_seconds = time.monotonic() - t0

        if deadline is not None and time.monotonic() >= deadline:
            break

        # 2. Relocate (intra + inter)
        delta, moves, improved_reloc = _relocate_pass(
            routes, route_loads, node_demands, instance.capacity, dist_matrix, deadline
        )
        current_distance += delta
        total_moves += moves
        if current_distance < best_distance:
            best_distance = current_distance
            best_routes = [r[:] for r in routes]
            best_found_seconds = time.monotonic() - t0

        if deadline is not None and time.monotonic() >= deadline:
            break

        # 3. Swap (intra + inter)
        delta, moves, improved_swap = _swap_pass(
            routes, route_loads, node_demands, instance.capacity, dist_matrix, deadline
        )
        current_distance += delta
        total_moves += moves
        if current_distance < best_distance:
            best_distance = current_distance
            best_routes = [r[:] for r in routes]
            best_found_seconds = time.monotonic() - t0

        if not (improved_2opt or improved_reloc or improved_swap):
            break

    elapsed = time.monotonic() - t0
    return LocalSearchResult(
        routes=_to_node_routes(best_routes, node_ids),
        initial_distance=initial_distance,
        total_distance=best_distance,
        num_vehicles=len(best_routes),
        elapsed_seconds=elapsed,
        best_found_seconds=best_found_seconds,
        improvements_accepted=total_moves,
    )
