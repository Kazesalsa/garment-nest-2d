# IT Hackathon 2026 — 2D Irregular Garment Nesting Solver (C++20)

Zero-dependency native **C++20** vector nesting solver engineered for the **IT Hackathon 2026 (HCMIU / PPJ Group)** 2D irregular marker-making problem.

## Architecture (5 Core Files)

| File | Responsibility |
| :--- | :--- |
| `src/json_io.hpp` | Zero-dependency JSON parser & `%.10f` serializer (polygons + circles, dynamic `L`/`W`, `-0.0` sanitized). |
| `src/geom.hpp` | Shewchuk (1997) adaptive exact `orient2d`, exact segment distance, Hormann–Agathos winding-number PIP, Rotating Calipers OBB, exact analytical feasible rotation intervals $\Theta_{\text{valid}}$, Multi-PoI + Spine surrogate disks, conservative outer polygon simplification (`P_orig ⊆ P_outer`), and Umeyama (1991) 2D complex Procrustes alignment. |
| `src/checker.hpp` | Independent exact vector Checker (`official()` and `strict_solver()` modes) enforcing $g \ge 1\text{ mm}$, continuous rotation with zero reflection/scaling, fabric bounds $[0,L]\times[0,W]$, and set completeness. |
| `src/cde.hpp` | Dual-mode Collision Detection Engine supporting **Flat** $[0,L]\times[0,W]$ and **Periodic Cylindrical** $\mathbb{S}^1_{\Delta x}\times[0,W]$ topologies with exact periodic cell wrapping, 8-edge AABB block pruning, Sparrow decaying disk severity, and SE(2) repulsive contact normals (`~1.25M` feasibility queries/sec). |
| `src/solver.cpp` | 3-phase Anytime solver: (1A) 180° Self-Pairing + Multi-Ordering Strip-Efficiency BLF with exact contact Y-levels & corridor backfill, (1B) Multi-Start Periodic Cylindrical Tiling + exact Min-Overhang Seam Cut, (2) 3-way seeded Flat Shrinking-Strip with Windowed GLS + SE(2) Gap-Normal + Cached ACD + Online ALNS (4 adaptive operators), and (3) Final serialize–reparse–verify gate. |

## Build & Run

```bash
# Build solver and independent checker (GCC/C++20, -O3 -march=native)
make all

# Run unit tests (29 Milestone-A tests + 21 CDE Flat/Periodic tests)
make test

# Solve a single problem JSON (default anytime cap: 112s)
./build/solver input.json output.json --time 112 --verbose

# Verify any output independently
./build/check_cli input.json output.json

# Render visual SVG diagnostic
python3 tools/render_svg.py input.json output.json preview.svg

# Run synthetic stress tests or real dataset benchmarks
python3 tools/bench.py --suite stress --time 10 --workers 4
python3 tools/bench.py --suite smoke --time 25 --workers 4
python3 tools/bench.py --suite stratified50 --time 30 --workers 4
```
