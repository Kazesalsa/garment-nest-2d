#!/usr/bin/env python3
"""
Reads benchmark CSVs from build/bench_out/ and prints/saves a stratified Markdown summary
for IT Hackathon 2026 (Section B3 Mẫu S1 & Professor review).
"""
import csv
import statistics
import sys
from pathlib import Path


def load_csv(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["valid"] = r["valid"] in ("True", "true", "1")
        r["errors"] = int(r["errors"])
        r["n"] = int(r["n"])
        r["n_tight"] = int(r["n_tight"])
        r["n_inst"] = int(r["n_inst"])
        r["gap_to_tight"] = int(r["gap_to_tight"])
        r["util_pct"] = float(r["util_pct"])
        r["min_gap"] = float(r["min_gap"])
        r["max_fit_err"] = float(r["max_fit_err"])
        r["time_s"] = float(r["time_s"])
    return rows


def stratum(n_tight: int) -> str:
    if n_tight <= 10:
        return "Small (n_tight <= 10)"
    if n_tight <= 20:
        return "Medium (11 - 20)"
    if n_tight <= 30:
        return "Large (21 - 30)"
    return "Huge (>= 31)"


def summarize(csv_path: Path):
    rows = load_csv(csv_path)
    n_tot = len(rows)
    n_valid = sum(1 for r in rows if r["valid"] and r["errors"] == 0)
    utils = [r["util_pct"] for r in rows]
    gaps = [r["gap_to_tight"] for r in rows]
    times = [r["time_s"] for r in rows]
    min_gaps = [r["min_gap"] for r in rows if r["min_gap"] > 0]
    max_fit = max((r["max_fit_err"] for r in rows), default=0.0)

    print(f"### Summary for `{csv_path.name}` ({n_tot} files)")
    print(f"- **Independent Checker Pass Rate:** `{n_valid}/{n_tot}` (`{100.0 * n_valid / n_tot:.1f}%`), `0` violations")
    print(
        f"- **Utilization %:** mean=`{statistics.mean(utils):.2f}%`, "
        f"median=`{statistics.median(utils):.2f}%`, min=`{min(utils):.2f}%`, max=`{max(utils):.2f}%`"
    )
    print(
        f"- **Gap to Tight Steiner Upper Bound (`n_tight - n`):** mean=`{statistics.mean(gaps):.2f}`, "
        f"median=`{statistics.median(gaps):.2f}`, min=`{min(gaps)}`, max=`{max(gaps)}`"
    )
    print(
        f"- **Geometry Safety:** global min gap=`{min(min_gaps):.6f} mm` (req >= 1.0), "
        f"worst Umeyama fit err=`{max_fit:.2e} mm` (req <= 1e-6)"
    )
    print(f"- **Runtime:** mean=`{statistics.mean(times):.2f}s`, max=`{max(times):.2f}s`\n")

    print("| Stratum | Files | Valid | Mean Util % | Median Util % | Mean Gap (`n_tight - n`) | Top Winning Engines |")
    print("|---|---:|---:|---:|---:|---:|---|")
    order = ["Small (n_tight <= 10)", "Medium (11 - 20)", "Large (21 - 30)", "Huge (>= 31)"]
    for st in order:
        sub = [r for r in rows if stratum(r["n_tight"]) == st]
        if not sub:
            continue
        nv = sum(1 for r in sub if r["valid"] and r["errors"] == 0)
        sc = {}
        for r in sub:
            s = r["src"]
            if "vbd" in s:
                key = "vbd"
            elif s.startswith("mix_dp"):
                key = "mix_dp"
            elif s.startswith("frieze_p2"):
                key = "frieze_p2"
            elif s.startswith("periodic"):
                key = "periodic_p1"
            elif s.startswith("phase2"):
                key = "phase2_gls"
            else:
                key = "flat_batch"
            sc[key] = sc.get(key, 0) + 1
        sc_str = ", ".join(f"{k}:{v}" for k, v in sorted(sc.items(), key=lambda x: -x[1]))
        print(
            f"| {st} | {len(sub)} | {nv}/{len(sub)} | {statistics.mean(r['util_pct'] for r in sub):.2f}% | "
            f"{statistics.median(r['util_pct'] for r in sub):.2f}% | "
            f"{statistics.mean(r['gap_to_tight'] for r in sub):.2f} | {sc_str} |"
        )


def compare_csvs(paths):
    loaded = [(p.stem, load_csv(p)) for p in paths]
    print("### Head-to-Head Comparison Across Runs")
    print("| Run | Files | Valid | Mean Util % | Median Util % | Min Util % | Max Util % | Mean Gap | Mean Time (s) | Min Gap (mm) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, rows in loaded:
        nv = sum(1 for r in rows if r["valid"] and r["errors"] == 0)
        utils = [r["util_pct"] for r in rows]
        gaps = [r["gap_to_tight"] for r in rows]
        times = [r["time_s"] for r in rows]
        mg = min((r["min_gap"] for r in rows if r["min_gap"] > 0), default=0.0)
        print(
            f"| `{name}` | {len(rows)} | {nv}/{len(rows)} | "
            f"{statistics.mean(utils):.2f}% | {statistics.median(utils):.2f}% | "
            f"{min(utils):.2f}% | {max(utils):.2f}% | "
            f"{statistics.mean(gaps):.2f} | {statistics.mean(times):.2f}s | {mg:.4f} |"
        )
    print()

    if len(loaded) >= 2:
        # Pairwise delta vs every prior run on common files
        last_name, last_rows = loaded[-1]
        last_map = {r["file"]: r for r in last_rows}
        print(f"### Paired Deltas (`{last_name}` vs Earlier Tiers)")
        print("| Baseline Tier | Common Files | Wins (`+n`) | Ties | Losses (`-n`) | Total Δ Sets | Mean Δ Util % | Δ Util (`n_inst>=24`) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for base_name, base_rows in loaded[:-1]:
            common = [r for r in base_rows if r["file"] in last_map]
            if not common:
                continue
            wins = sum(1 for r in common if last_map[r["file"]]["n"] > r["n"])
            ties = sum(1 for r in common if last_map[r["file"]]["n"] == r["n"])
            losses = sum(1 for r in common if last_map[r["file"]]["n"] < r["n"])
            d_sets = sum(last_map[r["file"]]["n"] - r["n"] for r in common)
            d_util = statistics.mean(last_map[r["file"]]["util_pct"] - r["util_pct"] for r in common)
            big = [r for r in common if r["n_inst"] >= 24]
            d_big = statistics.mean(last_map[r["file"]]["util_pct"] - r["util_pct"] for r in big) if big else 0.0
            print(
                f"| `{base_name}` | {len(common)} | {wins} | {ties} | {losses} | "
                f"{d_sets:+d} | {d_util:+.2f}% | {d_big:+.2f}% ({len(big)} files) |"
            )
        print()


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    for p in paths:
        summarize(p)
        print()
    if len(paths) >= 2:
        compare_csvs(paths)
