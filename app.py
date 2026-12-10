"""Interactive Streamlit Decision-Support System for the Capacitated Vehicle Routing Problem."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.solver import (
    DEFAULT_SEED,
    DEFAULT_TIME_LIMIT_SECONDS,
    SolveResult,
    solve_instance,
)
from src.vrp_io import CVRPInstance, parse_vrp_text

st.set_page_config(
    page_title="CVRP Decision-Support System",
    page_icon="🚚",
    layout="wide",
)

ROUTE_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363",
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "file_digest": None,
        "uploaded_filename": None,
        "instance": None,
        "parse_error": None,
        "benchmark_result": None,
        "scenario_instance": None,
        "scenario_result": None,
        "scenario_meta": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _build_vehicle_dataframe(instance: CVRPInstance, result: SolveResult) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cap = instance.capacity
    for idx, (route, load, dist) in enumerate(
        zip(result.routes, result.route_loads, result.route_distances), start=1
    ):
        util_pct = (100.0 * load / cap) if cap > 0 else 0.0
        rows.append(
            {
                "Vehicle ID": idx,
                "Ordered Visit Sequence": " -> ".join(str(n) for n in route),
                "Customers Served": max(0, len(route) - 2),
                "Route Distance": dist,
                "Total Load": load,
                "Vehicle Capacity": cap,
                "Capacity Utilisation (%)": round(util_pct, 2),
            }
        )
    return pd.DataFrame(rows)


def _build_route_map(
    instance: CVRPInstance,
    result: SolveResult,
    selected_vehicles: list[int],
    show_labels: bool,
    title: str,
) -> go.Figure:
    fig = go.Figure()

    # Map customer -> (vehicle_id, visit_order) for hover details
    cust_info: dict[int, tuple[int, int]] = {}
    for v_id, route in enumerate(result.routes, start=1):
        for seq_pos, nid in enumerate(route[1:-1], start=1):
            cust_info[nid] = (v_id, seq_pos)

    selected_set = set(selected_vehicles)
    show_all = len(selected_set) == 0

    for v_id, route in enumerate(result.routes, start=1):
        is_selected = show_all or (v_id in selected_set)
        color = ROUTE_PALETTE[(v_id - 1) % len(ROUTE_PALETTE)]
        xs = [instance.coords[nid][0] for nid in route]
        ys = [instance.coords[nid][1] for nid in route]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=f"Vehicle {v_id} (dist={result.route_distances[v_id - 1]})",
                line=dict(
                    color=color,
                    width=3.0 if (not show_all and is_selected) else 1.5,
                ),
                opacity=0.95 if is_selected else 0.12,
                hoverinfo="name",
                showlegend=is_selected,
            )
        )

    # Customer scatter points
    cust_xs = [instance.coords[cid][0] for cid in instance.customers]
    cust_ys = [instance.coords[cid][1] for cid in instance.customers]
    cust_colors: list[str] = []
    cust_opacities: list[float] = []
    cust_texts: list[str] = []
    cust_labels: list[str] = []

    for cid in instance.customers:
        v_id, seq_pos = cust_info.get(cid, (0, 0))
        is_selected = show_all or (v_id in selected_set)
        color = ROUTE_PALETTE[(v_id - 1) % len(ROUTE_PALETTE)] if v_id > 0 else "#444444"
        cust_colors.append(color)
        cust_opacities.append(0.95 if is_selected else 0.20)
        cust_texts.append(
            f"Customer ID: {cid}<br>"
            f"Coords: ({instance.coords[cid][0]:.0f}, {instance.coords[cid][1]:.0f})<br>"
            f"Demand: {instance.demands[cid]}<br>"
            f"Vehicle: {v_id}<br>"
            f"Visit Seq: #{seq_pos}"
        )
        cust_labels.append(f"{cid} (#{seq_pos})" if is_selected else "")

    fig.add_trace(
        go.Scatter(
            x=cust_xs,
            y=cust_ys,
            mode="markers+text" if show_labels else "markers",
            name="Customers",
            marker=dict(
                size=7,
                color=cust_colors,
                opacity=cust_opacities,
                line=dict(width=0.5, color="#ffffff"),
            ),
            text=cust_labels if show_labels else None,
            textposition="top center",
            textfont=dict(size=9),
            hovertext=cust_texts,
            hoverinfo="text",
        )
    )

    # Depot marker
    dep_x, dep_y = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dep_x],
            y=[dep_y],
            mode="markers+text",
            name=f"Depot (ID {instance.depot_id})",
            marker=dict(
                symbol="star",
                size=16,
                color="#000000",
                line=dict(width=1.5, color="#ffd700"),
            ),
            text=[f"Depot {instance.depot_id}"],
            textposition="bottom center",
            hovertext=[f"Depot ID: {instance.depot_id}<br>Coords: ({dep_x:.0f}, {dep_y:.0f})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=600,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
    )
    return fig


def _build_summary_report(
    filename: str,
    instance: CVRPInstance,
    result: SolveResult,
    mode_label: str,
    vehicle_df: pd.DataFrame,
) -> str:
    lines = [
        f"CVRP Decision-Support System - {mode_label} Summary Report",
        "=" * 64,
        f"Input Filename: {filename}",
        f"Instance Name: {instance.name}",
        f"Nodes (Dimension): {instance.dimension}",
        f"Customers: {len(instance.customers)}",
        f"Depot ID: {instance.depot_id}",
        f"Vehicle Capacity: {instance.capacity}",
        f"Edge-Weight Type: {instance.edge_weight_type} (integer rounded per edge)",
        "",
        "Solver Settings",
        "-" * 32,
        "Method: Custom Clarke-Wright Savings + VND Local Search (2-opt, Relocate, Swap)",
        f"Time Limit (s): {result.time_limit_seconds}",
        f"Random Seed: {result.seed}",
        "",
        "Optimization Outcome",
        "-" * 32,
        f"Success: {result.success}",
        f"Feasible: {result.is_feasible}",
        f"Total Distance: {result.total_distance}",
        f"Construction Distance: {result.construction_distance}",
        f"Vehicles Used: {result.num_vehicles}",
        f"Improvements Accepted: {result.improvements_accepted}",
        f"Elapsed Time (s): {result.elapsed_seconds:.4f}",
        f"Best Feasible Found At (s): {result.best_found_seconds:.4f}"
        if result.best_found_seconds is not None
        else "Best Feasible Found At (s): N/A",
    ]
    if result.errors:
        lines.append(f"Errors: {result.errors}")
    if not vehicle_df.empty:
        avg_util = vehicle_df["Capacity Utilisation (%)"].mean()
        lines.extend(
            [
                f"Average Capacity Utilisation (%): {avg_util:.2f}",
                "",
                "Vehicle-Wise Breakdown",
                "-" * 32,
                vehicle_df.to_string(index=False),
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    _init_session_state()

    st.title("Vehicle Routing Decision-Support System (CVRP)")
    st.caption(
        "Interactive Operations Research tool for single-depot Capacitated Vehicle Routing "
        "using custom Clarke-Wright Savings construction and VND local search (2-opt, Relocate, Swap)."
    )

    # ------------------------------------------------------------------
    # 1. HOME / DASHBOARD
    # ------------------------------------------------------------------
    st.header("1. Home / Dashboard")
    uploaded_file = st.file_uploader(
        "Upload a standard CVRP (.vrp) file",
        type=["vrp"],
        help="Files are parsed strictly in memory and isolated per session.",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest != st.session_state["file_digest"]:
            st.session_state["file_digest"] = digest
            st.session_state["uploaded_filename"] = uploaded_file.name
            st.session_state["benchmark_result"] = None
            st.session_state["scenario_instance"] = None
            st.session_state["scenario_result"] = None
            st.session_state["scenario_meta"] = None
            try:
                text = raw_bytes.decode("utf-8")
                st.session_state["instance"] = parse_vrp_text(text)
                st.session_state["parse_error"] = None
            except (UnicodeDecodeError, ValueError) as exc:
                st.session_state["instance"] = None
                st.session_state["parse_error"] = str(exc)

    if st.session_state["parse_error"]:
        st.error(f"Invalid `.vrp` upload: {st.session_state['parse_error']}")
        return

    instance: CVRPInstance | None = st.session_state["instance"]
    if instance is None:
        st.info("Upload a compatible `.vrp` file above to inspect the instance and run optimization.")
        return

    filename: str = st.session_state["uploaded_filename"] or "uploaded.vrp"
    total_demand = sum(instance.demands[cid] for cid in instance.customers)
    min_vehicles = math.ceil(total_demand / instance.capacity) if instance.customers else 0

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Nodes (Dimension)", instance.dimension)
    col2.metric("Customers", len(instance.customers))
    col3.metric("Depot ID", instance.depot_id)
    col4.metric("Vehicle Capacity", instance.capacity)
    col5.metric("Total Demand", total_demand)

    st.caption(
        f"**File:** `{filename}` | **Instance Name:** `{instance.name}` | "
        f"**Edge-Weight Type:** `{instance.edge_weight_type}` | "
        f"**Min Theoretical Vehicles:** `{min_vehicles}`"
    )

    # ------------------------------------------------------------------
    # 2. OPTIMISATION (BENCHMARK MODE)
    # ------------------------------------------------------------------
    st.divider()
    st.header("2. Optimisation (Default Benchmark Mode)")
    st.caption(
        f"Benchmark defaults: Original capacity ({instance.capacity}), unrestricted homogeneous fleet, "
        f"integer EUC_2D distance, {DEFAULT_TIME_LIMIT_SECONDS:.0f}s monotonic limit, seed {DEFAULT_SEED}."
    )

    if st.button("Run Benchmark Optimisation", type="primary"):
        progress_bar = st.progress(10, text="Building EUC_2D distance matrix and constructing initial routes...")
        result = solve_instance(
            instance,
            time_limit_seconds=DEFAULT_TIME_LIMIT_SECONDS,
            seed=DEFAULT_SEED,
        )
        progress_bar.progress(100, text=f"Finished in {result.elapsed_seconds:.4f}s")
        st.session_state["benchmark_result"] = result

    bench_res: SolveResult | None = st.session_state["benchmark_result"]
    if bench_res is not None:
        if not bench_res.is_feasible:
            st.error(f"Benchmark run did not produce a feasible solution: {bench_res.errors}")
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Total Distance", f"{bench_res.total_distance:,}")
            m2.metric("Vehicles Used", bench_res.num_vehicles)
            m3.metric("Computational Time", f"{bench_res.elapsed_seconds:.4f}s")
            m4.metric("Feasibility Status", "Feasible" if bench_res.is_feasible else "Infeasible")
            m5.metric(
                "Best Found At",
                f"{bench_res.best_found_seconds:.4f}s"
                if bench_res.best_found_seconds is not None
                else "N/A",
            )
            st.caption(
                f"Initial Clarke-Wright distance: `{bench_res.construction_distance}` | "
                f"Local-search moves accepted: `{bench_res.improvements_accepted}`"
            )

            # ----------------------------------------------------------
            # 3. INTERACTIVE ROUTE MAP
            # ----------------------------------------------------------
            st.divider()
            st.header("3. Interactive Route Map")
            vehicle_options = list(range(1, bench_res.num_vehicles + 1))
            map_col1, map_col2 = st.columns([3, 1])
            with map_col1:
                selected_vehicles = st.multiselect(
                    "Highlight / Filter Vehicles (leave empty to show all)",
                    options=vehicle_options,
                    default=[],
                    format_func=lambda v: f"Vehicle {v}",
                )
            with map_col2:
                show_labels = st.checkbox("Show customer ID & sequence labels", value=False)

            fig = _build_route_map(
                instance,
                bench_res,
                selected_vehicles=selected_vehicles,
                show_labels=show_labels,
                title=f"Benchmark Routes — {instance.name} (Coordinates from .vrp)",
            )
            st.plotly_chart(fig, width="stretch")

            # ----------------------------------------------------------
            # 4. VEHICLE-WISE ANALYSIS
            # ----------------------------------------------------------
            st.divider()
            st.header("4. Vehicle-Wise Analysis")
            bench_df = _build_vehicle_dataframe(instance, bench_res)
            st.dataframe(bench_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # 5. OPERATIONAL SCENARIOS
    # ----------------------------------------------------------
    st.divider()
    st.header("5. Operational Scenarios")
    st.caption(
        "Explore alternative operating conditions independently. "
        "Scenario runs never modify or overwrite the original benchmark results."
    )

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        scen_capacity = st.number_input(
            "Scenario Vehicle Capacity",
            min_value=1,
            value=int(instance.capacity),
            step=10,
        )
    with sc2:
        demand_scale = st.slider(
            "Customer Demand Multiplier",
            min_value=0.50,
            max_value=2.00,
            value=1.00,
            step=0.05,
        )
    with sc3:
        scen_time_limit = st.slider(
            "Scenario Time Limit (s)",
            min_value=1.0,
            max_value=30.0,
            value=30.0,
            step=1.0,
        )

    if st.button("Run Operational Scenario"):
        scaled_demands = {instance.depot_id: 0}
        for cid in instance.customers:
            orig_d = instance.demands[cid]
            scaled_demands[cid] = 0 if orig_d == 0 else max(1, int(round(orig_d * demand_scale)))

        scen_inst = dataclasses.replace(
            instance,
            name=f"{instance.name} (Scenario)",
            capacity=int(scen_capacity),
            demands=scaled_demands,
        )
        with st.spinner("Running scenario optimization..."):
            scen_res = solve_instance(
                scen_inst,
                time_limit_seconds=float(scen_time_limit),
                seed=DEFAULT_SEED,
            )
        st.session_state["scenario_instance"] = scen_inst
        st.session_state["scenario_result"] = scen_res
        st.session_state["scenario_meta"] = {
            "capacity": int(scen_capacity),
            "demand_scale": float(demand_scale),
            "time_limit": float(scen_time_limit),
        }

    scen_inst: CVRPInstance | None = st.session_state["scenario_instance"]
    scen_res: SolveResult | None = st.session_state["scenario_result"]
    if scen_inst is not None and scen_res is not None:
        if not scen_res.is_feasible:
            st.error(f"Scenario is infeasible: {scen_res.errors}")
        else:
            sm1, sm2, sm3, sm4, sm5 = st.columns(5)
            sm1.metric("Scenario Distance", f"{scen_res.total_distance:,}")
            sm2.metric("Scenario Vehicles", scen_res.num_vehicles)
            sm3.metric("Scenario Time", f"{scen_res.elapsed_seconds:.4f}s")
            sm4.metric("Feasibility Status", "Feasible")
            sm5.metric(
                "Best Found At",
                f"{scen_res.best_found_seconds:.4f}s"
                if scen_res.best_found_seconds is not None
                else "N/A",
            )
            scen_df = _build_vehicle_dataframe(scen_inst, scen_res)
            with st.expander("View Scenario Vehicle-Wise Breakdown"):
                st.dataframe(scen_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # 6. COMPARISON
    # ------------------------------------------------------------------
    st.divider()
    st.header("6. Comparison (Benchmark vs Operational Scenario)")
    if bench_res is not None and bench_res.is_feasible and scen_res is not None and scen_res.is_feasible and scen_inst is not None:
        bench_df = _build_vehicle_dataframe(instance, bench_res)
        scen_df = _build_vehicle_dataframe(scen_inst, scen_res)
        bench_avg_util = float(bench_df["Capacity Utilisation (%)"].mean())
        scen_avg_util = float(scen_df["Capacity Utilisation (%)"].mean())

        dist_diff = scen_res.total_distance - bench_res.total_distance
        pct_change = (100.0 * dist_diff / bench_res.total_distance) if bench_res.total_distance else 0.0
        veh_diff = scen_res.num_vehicles - bench_res.num_vehicles
        util_diff = scen_avg_util - bench_avg_util

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Distance Difference",
            f"{dist_diff:+,}",
            delta=f"{pct_change:+.2f}%",
            delta_color="inverse",
        )
        c2.metric("Vehicles Used (Scenario vs Bench)", f"{scen_res.num_vehicles} vs {bench_res.num_vehicles}", delta=f"{veh_diff:+d}")
        c3.metric("Avg Capacity Utilisation", f"{scen_avg_util:.2f}% vs {bench_avg_util:.2f}%", delta=f"{util_diff:+.2f}%")
        direction = "Improvement" if dist_diff < 0 else ("Deterioration" if dist_diff > 0 else "No Change")
        c4.metric("Distance Outcome", direction)

        comp_df = pd.DataFrame(
            [
                {
                    "Plan": "Benchmark (Original)",
                    "Capacity": instance.capacity,
                    "Total Distance": bench_res.total_distance,
                    "Vehicles Used": bench_res.num_vehicles,
                    "Avg Utilisation (%)": round(bench_avg_util, 2),
                    "Feasible": bench_res.is_feasible,
                },
                {
                    "Plan": "Operational Scenario",
                    "Capacity": scen_inst.capacity,
                    "Total Distance": scen_res.total_distance,
                    "Vehicles Used": scen_res.num_vehicles,
                    "Avg Utilisation (%)": round(scen_avg_util, 2),
                    "Feasible": scen_res.is_feasible,
                },
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)
    else:
        st.info("Run both Benchmark Optimisation and a feasible Operational Scenario to compare routing plans.")

    # ------------------------------------------------------------------
    # 7. DOWNLOADS
    # ------------------------------------------------------------------
    st.divider()
    st.header("7. Downloads")
    if bench_res is not None and bench_res.is_feasible:
        bench_df = _build_vehicle_dataframe(instance, bench_res)
        csv_bytes = bench_df.to_csv(index=False).encode("utf-8")
        report_text = _build_summary_report(filename, instance, bench_res, "Benchmark", bench_df)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="Download Benchmark Routes (CSV)",
                data=csv_bytes,
                file_name=f"{instance.name}_benchmark_routes.csv",
                mime="text/csv",
            )
        with dl2:
            st.download_button(
                label="Download Benchmark Summary Report (TXT)",
                data=report_text.encode("utf-8"),
                file_name=f"{instance.name}_benchmark_report.txt",
                mime="text/plain",
            )

        if scen_res is not None and scen_res.is_feasible and scen_inst is not None:
            scen_df = _build_vehicle_dataframe(scen_inst, scen_res)
            sdl1, sdl2 = st.columns(2)
            with sdl1:
                st.download_button(
                    label="Download Scenario Routes (CSV)",
                    data=scen_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{instance.name}_scenario_routes.csv",
                    mime="text/csv",
                )
            with sdl2:
                scen_report = _build_summary_report(filename, scen_inst, scen_res, "Operational Scenario", scen_df)
                st.download_button(
                    label="Download Scenario Summary Report (TXT)",
                    data=scen_report.encode("utf-8"),
                    file_name=f"{instance.name}_scenario_report.txt",
                    mime="text/plain",
                )
    else:
        st.info("Run Benchmark Optimisation to enable CSV and summary report downloads.")


if __name__ == "__main__":
    main()
