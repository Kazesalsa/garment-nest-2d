# IT Hackathon 2026 — SymMix-BarrierSparrow 2D Garment Co-Nesting Engine V7 (C++20)

Zero-dependency native **C++20** multi-threaded vector nesting engine and interactive CAD Co-Nesting Visualizer built for **IT Hackathon 2026 (HCMIU / PPJ Group)**.

## Architecture (8 Core Files)

| File | Responsibility |
| :--- | :--- |
| `src/json_io.hpp` | Zero-dependency JSON parser & `%.10f` serializer (polygons + circles, dynamic `L`/`W`, `-0.0` sanitized, optional fabric defect `obstacles` & extensible `ConstraintProfile`). |
| `src/geom.hpp` | Shewchuk (1997) adaptive exact `orient2d`, exact segment distance, Hormann–Agathos winding-number PIP, Rotating Calipers OBB, exact analytical feasible rotation intervals $\Theta_{\text{valid}}$, adaptive area-coverage Multi-PoI surrogate disks, conservative outer polygon simplification (`P_orig ⊆ P_outer`), and Umeyama (1991) 2D complex Procrustes alignment. |
| `src/checker.hpp` | Independent exact vector Checker (`official()` and `strict_solver()` modes) enforcing $g \ge 1\text{ mm}$, continuous rotation with zero reflection/scaling, fabric bounds $[0,L]\times[0,W]$, optional defect-zone clearance, set completeness, and exact **Min-Gap Risk Inspector** witness coordinates `(pt_a, pt_b)`. |
| `src/cde.hpp` | Tri-mode Collision Detection Engine supporting **Flat** $[0,L]\times[0,W]$ (with optional static fabric defect obstacles), **Frieze-Group $p1$** (translation $\mathbb{S}^1_{\Delta x}\times[0,W]$), and **Frieze-Group $p2$** ($180^\circ$ alternating half-turn pure $SO(2)$, $\det=+1$, zero mirroring!), with 32-byte aligned `float` SoA SIMD surrogate poles, `upper_bound` early-abort loss evaluation, and 8-edge AABB block pruning (`1.51M is_feasible/s`). |
| `src/barrier_vbd.hpp` | Zero-dependency **2D Rigid Barrier-VBD** simultaneous multi-body $SE(2)$ compaction: Shifted $C^2$ IPC Barrier ($d_{\min,\text{pair}} = g_{\text{eff}}$, $d_{\min,\text{wall}} = 0.01\text{ mm}$), closed-form `3×3` SPD Cholesky Newton per body, ASC Breathe-and-Shear ($\pm y$), and Triangle-Inequality + exact `CDE::is_feasible` zero-violation guarantee. |
| `src/geobandit.hpp` | Pure-C++20 **GeoBandit-LNS (`d-LinTS`)**: Discounted Contextual Linear Thompson Sampling ($d=10$, $K=4$, $\gamma=0.94$, `< 10 µs`/decision) with guaranteed SPD precision floor selecting online among 4 failure-aware destroy/repair arms. |
| `src/meta_router.hpp` | 18-feature scale/translation-invariant geometric extractor + offline-trained zero-dependency **2-layer MLP Meta-Router** (`< 50 µs` CPU inference, trained strictly disjoint from the 50-file evaluation set, with safe OOD fallback). |
| `src/solver.cpp` | Multi-threaded (`std::thread`) **SymMix-BarrierSparrow** Anytime Engine: **Frieze-Group $p2$ + $p1$ Periodic Tiling** with Vertical Split-Axis Shift & 20% Dedicated Compression Phase, **Exact Seam-Aware Multi-Tile Transition DP** (with Free $180^\circ$ Twins + T-Shape $-90^\circ$ End-Block), **True Jagua-Sparrow** Two-Stage 5-Axis ACD + Exact GLS + Large-Swap PoI Teleport, **2D Rigid Barrier-VBD**, **GeoBandit-LNS** (including `24×8` Void-Pocket Blocker Destroy), **Core-Skeleton + Void-Filler** decomposition, plus `--mode baseline|p2|periodic|flat|auto` and **Phase 3** independent serialize–reparse–verify gate. |

## Build & Run

```bash
# Build V7 multi-threaded solver and independent checker (GCC/C++20, -O3 -march=native -pthread)
make all

# Run unit tests (29 Milestone-A + 31 CDE / Frieze-p2 / Barrier-VBD / GeoBandit-LNS = 60/60 PASS)
make test

# Solve a single problem JSON (4 threads, full V7 SymMix-BarrierSparrow + ML Meta-Router)
./build/solver input.json output.json --time 112 --threads 4 --verbose

# Solve with fabric defect zones (Human-in-the-Loop Co-Nesting)
./build/solver input.json output.json --time 15 --threads 4 --obstacles defects.json --verbose

# Textbook 4-angle discrete BLF baseline (for ablation comparison)
./build/solver input.json out_base.json --mode baseline --time 15

# Verify any output independently (also emits exact min_gap witness pair)
./build/check_cli input.json output.json

# Run benchmarks & ablation harness
python3 tools/bench.py --suite stress --time 10 --threads 4 --workers 2
python3 tools/bench.py --suite smoke --time 30 --threads 4 --workers 1
python3 tools/bench.py --suite stratified50 --time 15 --threads 4 --workers 2 --csv build/strat50_v7_15s.csv
python3 tools/bench.py --suite ood --time 20 --threads 4 --workers 2 --csv build/ood_v7_20s.csv

# Train / re-validate offline ML Meta-Router (leak-free, excludes stratified50)
python3 tools/train_meta_router.py --samples 60 --time 5 --workers 4

# Launch Interactive Co-Nesting Web Visualizer (Defect Drawing + Min-Gap Inspector + Anytime Chart)
python3 web/server.py
```
