"""Standard CVRP (.vrp) parsing, EUC_2D distance calculation, and independent route validation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class CVRPInstance:
    """Parsed single-depot CVRP instance."""

    name: str
    dimension: int
    edge_weight_type: str
    capacity: int
    depot_id: int
    coords: dict[int, tuple[float, float]]
    demands: dict[int, int]
    customers: list[int]


@dataclass(frozen=True)
class ValidationResult:
    """Result of independent post-run CVRP route validation."""

    is_feasible: bool
    total_distance: int
    num_vehicles: int
    route_loads: list[int]
    route_distances: list[int]
    errors: list[str]


def euc_2d_distance(p1: tuple[float, float], p2: tuple[float, float]) -> int:
    """Compute TSPLIB EUC_2D integer distance: floor(sqrt((dx)^2 + (dy)^2) + 0.5)."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return int(math.floor(math.sqrt(dx * dx + dy * dy) + 0.5))


def compute_distance_matrix(
    instance: CVRPInstance,
) -> tuple[list[int], dict[int, int], list[list[int]]]:
    """Build dense node index mapping and symmetric EUC_2D integer distance matrix."""
    node_ids = [instance.depot_id, *instance.customers]
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    n = len(node_ids)
    coords_list = [instance.coords[nid] for nid in node_ids]
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        pi = coords_list[i]
        row_i = matrix[i]
        for j in range(i + 1, n):
            d = euc_2d_distance(pi, coords_list[j])
            row_i[j] = d
            matrix[j][i] = d
    return node_ids, id_to_idx, matrix


def parse_vrp_text(text: str) -> CVRPInstance:
    """Parse a standard CVRP .vrp text payload into a CVRPInstance."""
    if not text or not text.strip():
        raise ValueError("Input VRP content is empty.")

    header: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    depots: list[int] = []
    section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper == "NODE_COORD_SECTION":
            section = "COORD"
            continue
        if upper == "DEMAND_SECTION":
            section = "DEMAND"
            continue
        if upper == "DEPOT_SECTION":
            section = "DEPOT"
            continue
        if upper == "EOF":
            break

        if section is None:
            if ":" not in line:
                raise ValueError(f"Malformed header line: {line!r}")
            key, val = line.split(":", 1)
            header[key.strip().upper()] = val.strip()
        elif section == "COORD":
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"Malformed NODE_COORD_SECTION line: {line!r}")
            nid = int(parts[0])
            if nid in coords:
                raise ValueError(f"Duplicate node ID in NODE_COORD_SECTION: {nid}")
            coords[nid] = (float(parts[1]), float(parts[2]))
        elif section == "DEMAND":
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Malformed DEMAND_SECTION line: {line!r}")
            nid = int(parts[0])
            if nid in demands:
                raise ValueError(f"Duplicate node ID in DEMAND_SECTION: {nid}")
            demands[nid] = int(parts[1])
        elif section == "DEPOT":
            val = int(line.split()[0])
            if val == -1:
                section = "DONE"
                continue
            depots.append(val)

    vrp_type = header.get("TYPE", "").upper()
    if vrp_type != "CVRP":
        raise ValueError(f"Unsupported TYPE {vrp_type!r}; expected 'CVRP'.")

    edge_weight_type = header.get("EDGE_WEIGHT_TYPE", "").upper()
    if edge_weight_type != "EUC_2D":
        raise ValueError(
            f"Unsupported EDGE_WEIGHT_TYPE {edge_weight_type!r}; expected 'EUC_2D'."
        )

    if "DIMENSION" not in header or "CAPACITY" not in header:
        raise ValueError("Missing required DIMENSION or CAPACITY header field.")

    dimension = int(header["DIMENSION"])
    capacity = int(header["CAPACITY"])
    if dimension < 1:
        raise ValueError(f"Invalid DIMENSION: {dimension}")
    if capacity <= 0:
        raise ValueError(f"Invalid CAPACITY: {capacity}")

    if len(coords) != dimension:
        raise ValueError(
            f"NODE_COORD_SECTION count ({len(coords)}) does not match DIMENSION ({dimension})."
        )
    if len(demands) != dimension:
        raise ValueError(
            f"DEMAND_SECTION count ({len(demands)}) does not match DIMENSION ({dimension})."
        )
    if set(coords.keys()) != set(demands.keys()):
        raise ValueError("Node IDs in NODE_COORD_SECTION and DEMAND_SECTION do not match.")

    if len(depots) != 1:
        raise ValueError(f"Expected exactly 1 depot in DEPOT_SECTION, found {len(depots)}.")

    depot_id = depots[0]
    if depot_id not in coords:
        raise ValueError(f"Depot ID {depot_id} not found in NODE_COORD_SECTION.")
    if demands[depot_id] != 0:
        raise ValueError(f"Depot {depot_id} must have demand 0, found {demands[depot_id]}.")

    for nid, dem in demands.items():
        if dem < 0:
            raise ValueError(f"Negative demand ({dem}) for node {nid} is invalid.")

    customers = [nid for nid in coords if nid != depot_id]
    name = header.get("NAME", "Unnamed_CVRP")

    return CVRPInstance(
        name=name,
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        capacity=capacity,
        depot_id=depot_id,
        coords=coords,
        demands=demands,
        customers=customers,
    )


def parse_vrp_file(path: str | Path) -> CVRPInstance:
    """Read and parse a .vrp file from disk."""
    content = Path(path).read_text(encoding="utf-8")
    return parse_vrp_text(content)


def validate_routes(instance: CVRPInstance, routes: list[list[int]]) -> ValidationResult:
    """Independently validate CVRP routes against the parsed instance."""
    errors: list[str] = []
    visited: list[int] = []
    route_loads: list[int] = []
    route_distances: list[int] = []
    expected_customers = set(instance.customers)

    for r_idx, route in enumerate(routes):
        if len(route) < 3:
            errors.append(
                f"Route {r_idx} has length {len(route)}; nonempty route must have depot at both ends and at least one customer."
            )
            continue
        if route[0] != instance.depot_id or route[-1] != instance.depot_id:
            errors.append(
                f"Route {r_idx} does not start and end at depot {instance.depot_id}."
            )

        load = 0
        dist = 0
        for pos, nid in enumerate(route):
            if nid not in instance.coords:
                errors.append(f"Route {r_idx} contains unknown node ID {nid}.")
                continue
            if 0 < pos < len(route) - 1:
                if nid == instance.depot_id:
                    errors.append(f"Route {r_idx} visits depot {instance.depot_id} mid-route.")
                else:
                    visited.append(nid)
                    load += instance.demands[nid]
            if pos > 0 and route[pos - 1] in instance.coords:
                dist += euc_2d_distance(
                    instance.coords[route[pos - 1]], instance.coords[nid]
                )

        if load > instance.capacity:
            errors.append(
                f"Route {r_idx} load ({load}) exceeds capacity ({instance.capacity})."
            )
        route_loads.append(load)
        route_distances.append(dist)

    visited_set = set(visited)
    if len(visited) != len(visited_set):
        errors.append(
            f"Duplicate customer visits detected ({len(visited)} visits for {len(visited_set)} unique customers)."
        )
    missing = expected_customers - visited_set
    if missing:
        errors.append(f"Missing {len(missing)} customer(s) from routes (e.g. {sorted(missing)[:5]}).")
    extra = visited_set - expected_customers
    if extra:
        errors.append(f"Unexpected non-customer node(s) visited: {sorted(extra)[:5]}.")

    total_distance = sum(route_distances)
    return ValidationResult(
        is_feasible=len(errors) == 0,
        total_distance=total_distance,
        num_vehicles=len(routes),
        route_loads=route_loads,
        route_distances=route_distances,
        errors=errors,
    )
