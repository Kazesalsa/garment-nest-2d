#!/usr/bin/env python3
"""
Stratified benchmark & ablation harness for the C++20 IT Hackathon 2026 Nesting Solver.
Independently validates EVERY generated layout with ./build/check_cli!
"""
import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

TRAIN_DIR = Path(
    "/home/tan_tai/.gemini/antigravity/brain/bffc2874-5e15-4b1b-a43f-7f8fc37eaa49/scratch/ITHackathon/train"
)
WORKSPACE = Path("/home/tan_tai/Documents/antigravity/excited-hertz")
SOLVER_BIN = WORKSPACE / "build" / "solver"
CHECKER_BIN = WORKSPACE / "build" / "check_cli"

EXTREME_IDS = [
    "set_000000",  # Reference / web demo file
    "set_000902",  # Deepest U-shape (solidity 0.4173)
    "set_000793",  # Largest concave pocket (14,259 mm^2)
    "set_000828",  # Largest single piece
    "set_000015",  # Max piece complexity (16 types / 40 instances per set)
    "set_000376",  # Smallest set area (n ~ 43, huge piece count)
    "set_000563",  # Largest set area (n ~ 6)
    "set_000458",  # Thinnest needle piece (aspect 28.12)
]


def polygon_area_perim(verts):
    n = len(verts)
    area2 = 0.0
    perim = 0.0
    for i in range(n):
        x0, y0 = verts[i]
        x1, y1 = verts[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
        perim += math.hypot(x1 - x0, y1 - y0)
    return 0.5 * abs(area2), perim


def compute_bounds(json_path: Path):
    with open(json_path, "r") as f:
        data = json.load(f)
    L = float(data["L"] if "L" in data else data["sheet"]["length"])
    W = float(data["W"] if "W" in data else data["sheet"]["width"])
    a_set = 0.0
    a_inf = 0.0
    n_inst = 0
    for p in data["pieces"]:
        q = int(p["quantity"])
        n_inst += q
        if "radius" in p:
            r = float(p["radius"])
            a = math.pi * r * r
            ai = math.pi * (r + 0.5) ** 2
        else:
            a, per = polygon_area_perim(p["vertices"])
            ai = a + 0.5 * per + math.pi * 0.25
        a_set += q * a
        a_inf += q * ai
    n_naive = int(math.floor((L * W) / a_set)) if a_set > 0 else 0
    n_tight = int(math.floor(((L + 1.0) * (W + 1.0)) / a_inf)) if a_inf > 0 else 0
    return L, W, a_set, n_inst, n_naive, n_tight


def select_files(suite: str):
    if suite == "stress":
        return sorted((WORKSPACE / "tests" / "stress_cases").glob("stress_*.json"))
    if suite == "ood":
        return sorted((WORKSPACE / "tests" / "ood_esicup").glob("*.json"))
    if suite == "smoke":
        return [TRAIN_DIR / f"{sid}.json" for sid in EXTREME_IDS]
    if suite == "stratified50":
        # Compute n_tight across all 1000 files to stratify evenly!
        strata = {"small(<=10)": [], "med(11-20)": [], "large(21-30)": [], "huge(>=31)": []}
        extreme_set = set(EXTREME_IDS)
        selected = [TRAIN_DIR / f"{sid}.json" for sid in EXTREME_IDS]
        for idx in range(1000):
            sid = f"set_{idx:06d}"
            if sid in extreme_set:
                continue
            p = TRAIN_DIR / f"{sid}.json"
            _, _, _, _, _, nt = compute_bounds(p)
            if nt <= 10:
                strata["small(<=10)"].append(p)
            elif nt <= 20:
                strata["med(11-20)"].append(p)
            elif nt <= 30:
                strata["large(21-30)"].append(p)
            else:
                strata["huge(>=31)"].append(p)
        # Pick 10..11 evenly spaced from each stratum -> 42 + 8 = 50 files
        quotas = {"small(<=10)": 10, "med(11-20)": 11, "large(21-30)": 11, "huge(>=31)": 10}
        for k, q in quotas.items():
            lst = strata[k]
            if not lst:
                continue
            step = max(1, len(lst) // q)
            picked = lst[::step][:q]
            selected.extend(picked)
        return selected[:50]
    raise ValueError(f"Unknown suite: {suite}")


def parse_checker_line(line: str):
    out = {"valid": False, "n": 0, "WA": 0.0, "util": 0.0, "min_gap": -1.0, "max_fit_err": 0.0, "errors": -1}
    m = re.search(
        r"valid=(\w+)\s+n=(\d+)\s+A_set=([\d.]+)\s+WA=([\d.]+)\s+util=([\d.]+)%\s+max_fit_err=([\deE.+-]+)\s+min_gap=([\d.eE+-]+)\s+errors=(\d+)",
        line,
    )
    if m:
        out["valid"] = m.group(1) == "true"
        out["n"] = int(m.group(2))
        out["WA"] = float(m.group(4))
        out["util"] = float(m.group(5))
        out["max_fit_err"] = float(m.group(6))
        out["min_gap"] = float(m.group(7))
        out["errors"] = int(m.group(8))
    return out


def run_one(args):
    json_path, out_dir, time_limit, mode, ablation, seed, solver_threads, no_ml = args
    name = json_path.stem
    suffix = f"{mode}" + (f"_{ablation}" if ablation else "") + f"_t{solver_threads}" + ("_noml" if no_ml else "")
    out_path = out_dir / f"{name}_{suffix}.json"
    L, W, a_set, n_inst, n_naive, n_tight = compute_bounds(json_path)

    cmd = [
        str(SOLVER_BIN),
        str(json_path),
        str(out_path),
        "--time",
        str(time_limit),
        "--mode",
        mode,
        "--seed",
        str(seed),
        "--threads",
        str(solver_threads),
        "--verbose",
    ]
    if ablation:
        cmd.extend(["--ablation", ablation])
    if no_ml:
        cmd.append("--no-ml")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    src = "unknown"
    for line in proc.stderr.splitlines():
        if line.startswith("[DONE]"):
            ms = re.search(r"src=(\S+)", line)
            if ms:
                src = ms.group(1)
            elif "Impossible" in line:
                src = "impossible_n0"

    chk = subprocess.run(
        [str(CHECKER_BIN), str(json_path), str(out_path)],
        capture_output=True,
        text=True,
    )
    parsed = parse_checker_line(chk.stdout.strip())
    return {
        "file": name,
        "mode": ablation if ablation else mode,
        "n_inst": n_inst,
        "n_naive": n_naive,
        "n_tight": n_tight,
        "valid": parsed["valid"],
        "errors": parsed["errors"],
        "n": parsed["n"],
        "gap_to_tight": n_tight - parsed["n"],
        "util_pct": parsed["util"],
        "WA": parsed["WA"],
        "min_gap": parsed["min_gap"],
        "max_fit_err": parsed["max_fit_err"],
        "src": src,
        "time_s": round(elapsed, 3),
        "rc": proc.returncode,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="smoke", choices=["stress", "ood", "smoke", "stratified50"])
    ap.add_argument("--time", type=float, default=15.0)
    ap.add_argument("--mode", default="auto", choices=["auto", "flat", "periodic", "p2", "baseline"])
    ap.add_argument("--ablation", default="", choices=["", "A0", "A1", "A2", "A3", "A4"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    out_dir = WORKSPACE / "build" / "bench_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = select_files(args.suite)

    print(
        f"=== BENCHMARK suite={args.suite} ({len(files)} files) mode={args.mode} "
        f"ablation={args.ablation or 'full'} time={args.time}s workers={args.workers} "
        f"threads={args.threads} ml={not args.no_ml} ==="
    )
    tasks = [(p, out_dir, args.time, args.mode, args.ablation, args.seed, args.threads, args.no_ml) for p in files]

    results = []
    if args.workers <= 1:
        for t in tasks:
            r = run_one(t)
            results.append(r)
            print(
                f"  {r['file']:26s} valid={int(r['valid'])} n={r['n']:2d}/{r['n_tight']:2d} "
                f"(gap={r['gap_to_tight']:+2d}) util={r['util_pct']:6.2f}% "
                f"min_g={r['min_gap']:.4f} t={r['time_s']:5.2f}s src={r['src']}",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_one, tasks):
                results.append(r)
                print(
                    f"  {r['file']:26s} valid={int(r['valid'])} n={r['n']:2d}/{r['n_tight']:2d} "
                    f"(gap={r['gap_to_tight']:+2d}) util={r['util_pct']:6.2f}% "
                    f"min_g={r['min_gap']:.4f} t={r['time_s']:5.2f}s src={r['src']}",
                    flush=True,
                )

    n_valid = sum(1 for r in results if r["valid"] and r["errors"] == 0)
    non_imp = [r for r in results if r["src"] != "impossible_n0"]
    utils = [r["util_pct"] for r in non_imp]
    gaps = [r["gap_to_tight"] for r in non_imp]
    times = [r["time_s"] for r in results]

    print("\n=== SUMMARY ===")
    print(f"Valid: {n_valid}/{len(results)} ({100.0 * n_valid / len(results):.1f}%)")
    if utils:
        print(
            f"Util %: mean={statistics.mean(utils):.2f}%  median={statistics.median(utils):.2f}%  "
            f"min={min(utils):.2f}%  max={max(utils):.2f}%"
        )
        print(
            f"Gap (n_tight - n): mean={statistics.mean(gaps):.2f}  median={statistics.median(gaps):.2f}  "
            f"min={min(gaps)}  max={max(gaps)}"
        )
    print(f"Runtime (s): mean={statistics.mean(times):.2f}  max={max(times):.2f}")

    src_counts = {}
    for r in results:
        src_counts[r["src"]] = src_counts.get(r["src"], 0) + 1
    print(f"Winning sources: {src_counts}")

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print(f"Saved CSV -> {csv_path}")


if __name__ == "__main__":
    main()
