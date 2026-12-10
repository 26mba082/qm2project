# Vehicle Routing Decision-Support System (CVRP)

An interactive Operations Research decision-support application and reproducible CLI solver for the classical single-depot **Capacitated Vehicle Routing Problem (CVRP)**. Built with custom heuristics and local-search operators in pure Python and deployed via Streamlit.

---

## 1. Project Overview

Logistics operators serving geographically distributed customers from a central depot must design vehicle routes that minimize total travel distance without exceeding vehicle carrying capacity. This project provides:

- A **reproducible CVRP solver** (`src/solver.py`) combining a custom parallel Clarke-Wright Savings construction heuristic with custom Variable Neighborhood Descent (VND) local-search operators (`2-opt`, `Relocate`, `Swap`).
- An **independent post-run route validator** (`src/vrp_io.py`) that verifies customer coverage, depot start/end constraints, route loads, and exact integer `EUC_2D` distances.
- An **interactive Streamlit web application** (`app.py`) for uploading `.vrp` files in memory, running benchmark optimization, inspecting interactive 2D route maps, analyzing vehicle-wise utilization, testing operational scenarios, comparing plans, and downloading CSV/TXT reports.

---

## 2. Problem Definition

The solver addresses the classical single-depot **CVRP**:

- **Nodes:** A single designated depot and $n$ customers, each with known 2D coordinates $(x_i, y_i)$ and non-negative integer demand $q_i$ (depot demand $q_{\text{depot}} = 0$).
- **Fleet:** Unrestricted number of homogeneous vehicles, each with capacity $Q$.
- **Distance Metric (`EUC_2D`):** Each edge $(i, j)$ uses TSPLIB-style integer-rounded Euclidean distance:
  $$d(i, j) = \left\lfloor \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0.5 \right\rfloor$$
  Total distance is the sum of integer edge distances across all routes, including both depot legs.
- **Constraints:**
  - Every customer is visited **exactly once** (no split deliveries or omitted customers).
  - Every nonempty route starts and ends at the designated depot.
  - Total demand on each route does not exceed $Q$.
  - No time windows or extra constraints in the default benchmark mode.

---

## 3. Algorithm Methodology

No external routing solvers or optimization libraries (such as OR-Tools, PyVRP, Gurobi, or CPLEX) are used. All routing logic is custom-implemented:

1. **Construction (`src/heuristics.py` — Parallel Clarke-Wright Savings):**
   - Initializes one singleton route `[depot, c, depot]` per customer.
   - Computes savings $S(i, j) = d(\text{depot}, i) + d(\text{depot}, j) - d(i, j)$ for all customer pairs with $S(i, j) > 0$.
   - Sorts savings in descending order and merges routes when $i$ and $j$ are compatible route endpoints and combined load $\le Q$.
2. **Local Search (`src/local_search.py` — First-Improvement VND):**
   - Applies three custom operators with $O(1)$ delta-distance evaluation in a cyclic Variable Neighborhood Descent loop:
     - **2-opt:** Intra-route segment reversal.
     - **Relocate:** Intra- and inter-route single-customer move (with empty-route cleanup).
     - **Swap:** Intra- and inter-route customer exchange.
   - Tracks the best feasible solution throughout search and enforces a monotonic wall-clock deadline (`30.0s` default).

---

## 4. System Architecture

```text
├── app.py                  # Interactive Streamlit UI (7 sections, in-memory session state)
├── requirements.txt        # Minimal runtime dependencies (streamlit, plotly, pandas)
├── src/
│   ├── __init__.py
│   ├── vrp_io.py           # .vrp parser, EUC_2D distance matrix, independent validator
│   ├── heuristics.py       # Custom Clarke-Wright Savings construction heuristic
│   ├── local_search.py     # Custom 2-opt, Relocate, Swap, and VND loop
│   └── solver.py           # Integrated solver API (solve_instance, solve_vrp_file) & CLI
└── tests/
    ├── test_clarke_wright.py
    ├── test_local_search.py
    ├── test_solver.py
    ├── test_benchmark_compliance.py
    └── test_app.py
```

Both `app.py` and the CLI (`python -m src.solver`) call the exact same `src.solver.solve_instance` function. Uploaded `.vrp` files are decoded in memory and isolated per user via `st.session_state`.

---

## 5. Installation Instructions

1. Clone the repository and enter the project directory:
   ```bash
   git clone <your-public-repo-url>
   cd <repo-folder>
   ```
2. Create and activate a Python virtual environment (Python 3.11+ recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 6. Local Execution Instructions

### Run the Streamlit Web Application
```bash
.venv/bin/streamlit run app.py
```
Upload any compatible standard CVRP `.vrp` file (`TYPE: CVRP`, `EDGE_WEIGHT_TYPE: EUC_2D`) directly in the browser.

### Run the Reproducible CLI Solver (No Browser)
```bash
.venv/bin/python -m src.solver path/to/instance.vrp
```
Optional flags:
- `--time-limit 30.0` (monotonic wall-clock limit in seconds)
- `--seed 42` (random seed)
- `--json` (emit complete `SolveResult` as JSON)

### Run the Automated Test Suite
```bash
.venv/bin/python -m unittest discover -s tests -v
```
*(Note: Tests that reference `Instance_1.vrp`–`Instance_3.vrp` require those local `.vrp` files; unit tests on synthetic instances run without them.)*

---

## 7. Benchmark Methodology

- **Fresh Start:** Every run starts from raw input data with no cached solutions or warm starts.
- **Time Budget:** A `30.0`-second monotonic wall-clock limit covers distance-matrix construction, heuristic construction, and local-search improvement.
- **Defaults:** Original capacity, unrestricted homogeneous fleet, integer `EUC_2D` distance, `30.0s` limit, and `seed=42`.
- **Independent Validation:** Every solution is validated post-run by `validate_routes` against parsed coordinates, demands, capacity, and depot ID before being marked feasible.

---

## 8. Application Features

1. **Home / Dashboard:** In-memory `.vrp` upload, input validation, and instance summary metrics (nodes, customers, depot ID, capacity, total demand).
2. **Optimisation (Benchmark Mode):** One-click benchmark run displaying total distance, vehicles used, elapsed time, feasibility status, and time best feasible solution was found.
3. **Interactive Route Map:** Plotly 2D coordinate plot with depot marker, color-coded routes, hover customer/sequence details, vehicle filter/highlight selector, and optional sequence labels.
4. **Vehicle-Wise Analysis:** Tabular breakdown of Vehicle ID, ordered visit sequence, customers served, route distance, total load, capacity, and capacity utilization (%).
5. **Operational Scenarios:** Independent what-if exploration (vehicle capacity override, demand multiplier, time limit) without altering benchmark results.
6. **Comparison:** Side-by-side comparison of benchmark vs. scenario distance (absolute difference and % change), vehicles used, and average capacity utilization.
7. **Downloads:** Export benchmark and scenario routes as CSV and structured summary reports as TXT.

---

## 9. Deployment Instructions (GitHub & Streamlit Community Cloud)

1. Verify `.gitignore` excludes `.venv/`, `__pycache__/`, `NOTE.md`, `.env`, `.streamlit/secrets.toml`, and any local `.vrp` datasets or instructor documents.
2. Push the repository to a **public GitHub repository**:
   ```bash
   git add .
   git status
   git commit -m "Prepare CVRP Decision-Support System for deployment"
   git remote add origin <your-public-github-repo-url>
   git push -u origin main
   ```
3. In **Streamlit Community Cloud** (`share.streamlit.io`):
   - Click **New app**, select your public GitHub repository and branch (`main`), and set **Main file path** to `app.py`.
   - Click **Deploy**. No secrets, external APIs, or local instance files are required.

---

## 10. Limitations

- **Supported Format:** Accepts standard single-depot `CVRP` `.vrp` files with `EDGE_WEIGHT_TYPE: EUC_2D` and integer demands; other TSPLIB weight types (e.g., `EXACT_2D`, `GEO`, `EXPLICIT`) are rejected.
- **Search Strategy:** The deterministic Clarke-Wright + first-improvement VND solver stops at the first local optimum (typically in `< 0.2s` for ~400 customers) and does not perform randomized perturbation restarts across the remainder of the 30-second budget.
- **Operational Constraints:** Default benchmark mode models classical single-depot CVRP without time windows, heterogeneous fleets, or split deliveries.
