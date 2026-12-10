#!/usr/bin/env python3
"""
Leak-Free Offline Training & 5-Fold Cross-Validation Pipeline for the
Learning-Guided Meta-Router (src/meta_router.hpp).

Strictly excludes ALL 50 files in `bench.py --suite stratified50` from training!
Extracts the EXACT 18 C++ features via `./build/solver --dump-features` (zero train/serve skew),
labels ground-truth winning engine among {Flat, Periodic k=1, Periodic k=2, Periodic k=3},
trains an L2-regularized 2-layer MLP (18 -> 12 ReLU -> 4 Softmax) in pure NumPy,
reports honest 5-fold CV accuracy / Top-2 accuracy / oracle regret, and exports
zero-dependency C++ weights directly into src/meta_router.hpp.
"""
import argparse
import concurrent.futures
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # reuse exact select_files("stratified50") & compute_bounds

WORKSPACE = Path("/home/tan_tai/Documents/antigravity/excited-hertz")
TRAIN_DIR = bench.TRAIN_DIR
SOLVER_BIN = WORKSPACE / "build" / "solver"
CHECKER_BIN = WORKSPACE / "build" / "check_cli"
ROUTER_HPP = WORKSPACE / "src" / "meta_router.hpp"

FEATURE_NAMES = [
    "n_types", "n_inst", "n_tight_est", "area_frac",
    "min_solidity", "mean_solidity", "concavity_area_frac", "pocket_capacity_ratio",
    "max_feret_over_W", "max_obb_w_over_W", "mean_aspect", "small_piece_ratio",
    "max_piece_share", "mean_pair_gain", "zero_deg_pair_frac", "mean_verts",
    "max_verts", "circle_frac",
]
CLASS_NAMES = ["flat", "periodic_k1", "periodic_k2", "periodic_k3"]


def pick_disjoint_train_files(n_samples: int):
    held_out = {p.stem for p in bench.select_files("stratified50")}
    cands = []
    for idx in range(1000):
        sid = f"set_{idx:06d}"
        if sid in held_out:
            continue
        p = TRAIN_DIR / f"{sid}.json"
        if not p.exists():
            continue
        _, _, _, n_inst, _, n_tight = bench.compute_bounds(p)
        cands.append((n_tight, n_inst, p))
    # Sort by (n_tight, n_inst) and pick evenly spaced stratified samples!
    cands.sort(key=lambda x: (x[0], x[1], x[2].stem))
    step = max(1, len(cands) // n_samples)
    picked = [c[2] for c in cands[::step][:n_samples]]
    return picked


def dump_features(json_path: Path):
    proc = subprocess.run(
        [str(SOLVER_BIN), str(json_path), "/dev/null", "--dump-features"],
        capture_output=True,
        text=True,
        check=True,
    )
    obj = json.loads(proc.stdout.strip())
    return [float(obj[k]) for k in FEATURE_NAMES]


def eval_atomic_strategy(json_path: Path, strat_idx: int, time_s: float):
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "out.json"
        cmd = [
            str(SOLVER_BIN),
            str(json_path),
            str(out_p),
            "--time",
            str(time_s),
            "--threads",
            "1",
            "--no-ml",
        ]
        if strat_idx == 0:
            cmd += ["--mode", "flat"]
        else:
            cmd += ["--mode", "periodic", "--force-k", str(strat_idx)]
        subprocess.run(cmd, capture_output=True, text=True)
        if not out_p.exists():
            return 0, 1e9
        chk = subprocess.run([str(CHECKER_BIN), str(json_path), str(out_p)], capture_output=True, text=True)
        parsed = bench.parse_checker_line(chk.stdout.strip())
        if not parsed["valid"]:
            return 0, 1e9
        # Compute max_x as tie-breaker when n matches
        sol = json.loads(out_p.read_text())
        max_x = 0.0
        for pl in sol.get("placements", []):
            if "vertices" in pl:
                for vx, _ in pl["vertices"]:
                    if vx > max_x:
                        max_x = vx
            elif "center" in pl:
                if pl["center"][0] > max_x:
                    max_x = pl["center"][0]
        return parsed["n"], max_x


def label_one_file(args):
    json_path, time_s = args
    feats = dump_features(json_path)
    scores = []
    for s in range(4):
        n_val, mx = eval_atomic_strategy(json_path, s, time_s)
        # Higher score is better: primary n, secondary smaller max_x
        scores.append((n_val, -mx))
    best_s = max(range(4), key=lambda s: scores[s])
    return {
        "file": json_path.stem,
        "feats": feats,
        "n_per_class": [scores[s][0] for s in range(4)],
        "max_x_per_class": [-scores[s][1] for s in range(4)],
        "label": best_s,
    }


def train_mlp(X, y, N_mat, n_classes=4, hidden=8, l2=0.12, lr=0.06, epochs=1200, seed=42):
    """
    Cost-Sensitive Expected-Regret + Soft-Target MLP (pure NumPy).
    Instead of noisy 1-hot labels on tied instances (e.g., n=[11,11,11,11]),
    directly minimizes:
        E_{c ~ p}[regret_c] + 0.5 * CE(q_soft, p) + (l2/2) * ||W||^2
    where regret_c = max(n) - n_c and q_soft = softmax((n_c - max(n)) / 0.45).
    """
    rng = np.random.default_rng(seed)
    N, D = X.shape
    W1 = rng.normal(0, math.sqrt(1.0 / D), size=(D, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(1.0 / hidden), size=(hidden, n_classes))
    b2 = np.zeros(n_classes)

    oracle_n = N_mat.max(axis=1, keepdims=True)
    regret = oracle_n - N_mat  # >= 0, 0 for optimal classes

    # Soft target favors all oracle-matching classes equally + mild tie-break bonus for y
    score = -regret / 0.45
    score[np.arange(N), y] += 0.25
    score -= score.max(axis=1, keepdims=True)
    Q_soft = np.exp(score)
    Q_soft /= Q_soft.sum(axis=1, keepdims=True)

    # Emphasize informative instances where strategy choice changes n!
    spread = N_mat.max(axis=1) - N_mat.min(axis=1)
    sample_w = (0.35 + spread)[:, None]
    sample_w /= sample_w.mean()

    for ep in range(epochs):
        z1 = X @ W1 + b1
        h1 = np.maximum(0.0, z1)
        logits = h1 @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        # Gradient of Expected Regret: d/dz_k (sum_c p_c r_c) = p_k * (r_k - E_p[r])
        exp_reg = (probs * regret).sum(axis=1, keepdims=True)
        dlogits_reg = probs * (regret - exp_reg)
        # Gradient of Soft-Target CE: (p - Q_soft) * sample_w
        dlogits_ce = (probs - Q_soft) * sample_w
        dlogits = (dlogits_reg + 0.65 * dlogits_ce) / N

        dW2 = h1.T @ dlogits + l2 * W2
        db2 = dlogits.sum(axis=0)
        dh1 = dlogits @ W2.T
        dz1 = dh1 * (z1 > 0.0)
        dW1 = X.T @ dz1 + l2 * W1
        db1 = dz1.sum(axis=0)

        cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        W1 -= cur_lr * dW1
        b1 -= cur_lr * db1
        W2 -= cur_lr * dW2
        b2 -= cur_lr * db2

    return W1, b1, W2, b2


def predict_proba(X, W1, b1, W2, b2):
    h1 = np.maximum(0.0, X @ W1 + b1)
    logits = h1 @ W2 + b2
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def emit_meta_router_hpp(mean, std, W1, b1, W2, b2, cv_top1, cv_top2, cv_regret, n_train):
    def fmt_arr1(a):
        return ", ".join(f"{float(v):.8f}" for v in a)

    def fmt_mat(M):
        rows = ["        {" + fmt_arr1(r) + "}" for r in M]
        return ",\n".join(rows)

    hpp = f"""#pragma once

#include "geom.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace nest {{

// 18 scale/translation-invariant geometric features for Learning-Guided Meta-Routing
struct ProblemFeatures {{
    double n_types = 0.0;
    double n_inst = 0.0;
    double n_tight_est = 0.0;
    double area_frac = 0.0;
    double min_solidity = 1.0;
    double mean_solidity = 1.0;
    double concavity_area_frac = 0.0;
    double pocket_capacity_ratio = 0.0;
    double max_feret_over_W = 0.0;
    double max_obb_w_over_W = 0.0;
    double mean_aspect = 1.0;
    double small_piece_ratio = 0.0;
    double max_piece_share = 0.0;
    double mean_pair_gain = 0.0;
    double zero_deg_pair_frac = 0.0;
    double mean_verts = 0.0;
    double max_verts = 0.0;
    double circle_frac = 0.0;

    std::vector<double> to_vec() const {{
        return {{
            n_types, n_inst, n_tight_est, area_frac,
            min_solidity, mean_solidity, concavity_area_frac, pocket_capacity_ratio,
            max_feret_over_W, max_obb_w_over_W, mean_aspect, small_piece_ratio,
            max_piece_share, mean_pair_gain, zero_deg_pair_frac, mean_verts,
            max_verts, circle_frac
        }};
    }}

    static std::vector<std::string> feature_names() {{
        return {{
            "n_types", "n_inst", "n_tight_est", "area_frac",
            "min_solidity", "mean_solidity", "concavity_area_frac", "pocket_capacity_ratio",
            "max_feret_over_W", "max_obb_w_over_W", "mean_aspect", "small_piece_ratio",
            "max_piece_share", "mean_pair_gain", "zero_deg_pair_frac", "mean_verts",
            "max_verts", "circle_frac"
        }};
    }}

    std::string to_json() const {{
        auto names = feature_names();
        auto vals = to_vec();
        std::ostringstream oss;
        oss << "{{";
        for (size_t i = 0; i < names.size(); ++i) {{
            if (i > 0) oss << ",";
            oss << "\\"" << names[i] << "\\":" << std::fixed << std::setprecision(6) << vals[i];
        }}
        oss << "}}";
        return oss.str();
    }}
}};

struct RouterPlan {{
    std::vector<int> periodic_k_order; // Priority list of periodic tile sizes k in {{1,2,3,4}}
    bool prefer_periodic = true;       // Allocate 2 workers to Periodic vs Flat
    bool prefer_pocket_clusters = true;
    int primary_order_mode = 0;        // 0=AREA_DESC, 1=LENGTH_DESC, 2=HULL_DESC
    std::string router_tag = "rule_v6";
}};

inline ProblemFeatures extract_problem_features(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    double A_set,
    int n_tight_est,
    double pocket_area_packed,
    double mean_pair_gain,
    double zero_deg_pair_frac) {{
    ProblemFeatures f;
    f.n_types = static_cast<double>(protos.size());
    f.n_tight_est = static_cast<double>(n_tight_est);
    const double sheet_area = std::max(1.0, prob.L * prob.W);
    f.area_frac = A_set / sheet_area;

    double max_area = 0.0;
    int total_inst = 0;
    int circle_inst = 0;
    int poly_types = 0;
    double sum_verts = 0.0;
    double max_v = 0.0;
    double min_sol = 1.0;
    double w_sol = 0.0;
    double conc_area = 0.0;
    double max_feret = 0.0;
    double max_obb_w = 0.0;
    double w_aspect = 0.0;

    for (const auto& pp : protos) {{
        total_inst += pp.quantity;
        if (pp.area > max_area) max_area = pp.area;
        if (pp.is_circle) {{
            circle_inst += pp.quantity;
        }} else {{
            poly_types++;
            double nv = static_cast<double>(pp.local_verts.size());
            sum_verts += nv;
            if (nv > max_v) max_v = nv;
            if (pp.solidity < min_sol) min_sol = pp.solidity;
        }}
        double qa = pp.quantity * pp.area;
        w_sol += qa * pp.solidity;
        conc_area += pp.quantity * std::max(0.0, pp.hull_area - pp.area);
        if (pp.calipers.d_feret > max_feret) max_feret = pp.calipers.d_feret;
        if (pp.calipers.obb_wid > max_obb_w) max_obb_w = pp.calipers.obb_wid;
        double asp = pp.calipers.obb_len / std::max(1.0, pp.calipers.obb_wid);
        w_aspect += qa * asp;
    }}

    int small_inst = 0;
    for (const auto& pp : protos) {{
        if (pp.area < 0.22 * max_area) small_inst += pp.quantity;
    }}

    f.n_inst = static_cast<double>(total_inst);
    f.min_solidity = min_sol;
    f.mean_solidity = (A_set > 1e-6) ? (w_sol / A_set) : 1.0;
    f.concavity_area_frac = (A_set > 1e-6) ? (conc_area / A_set) : 0.0;
    f.pocket_capacity_ratio = (A_set > 1e-6) ? (pocket_area_packed / A_set) : 0.0;
    f.max_feret_over_W = (prob.W > 1e-6) ? (max_feret / prob.W) : 0.0;
    f.max_obb_w_over_W = (prob.W > 1e-6) ? (max_obb_w / prob.W) : 0.0;
    f.mean_aspect = (A_set > 1e-6) ? (w_aspect / A_set) : 1.0;
    f.small_piece_ratio = (total_inst > 0) ? (static_cast<double>(small_inst) / total_inst) : 0.0;
    f.max_piece_share = (A_set > 1e-6) ? (max_area / A_set) : 0.0;
    f.mean_pair_gain = mean_pair_gain;
    f.zero_deg_pair_frac = zero_deg_pair_frac;
    f.mean_verts = (poly_types > 0) ? (sum_verts / poly_types) : 0.0;
    f.max_verts = max_v;
    f.circle_frac = (total_inst > 0) ? (static_cast<double>(circle_inst) / total_inst) : 0.0;
    return f;
}}

// Auto-generated Offline-Trained 2-Layer MLP Meta-Router (zero runtime dependencies, <50us CPU)
// Trained on {n_train} disjoint BTC train instances (strictly excluding stratified50 evaluation set!)
// 5-Fold CV Top-1 Acc={cv_top1:.1f}% | Top-2 Acc={cv_top2:.1f}% | Mean Oracle Regret={cv_regret:.3f} sets
namespace router_weights {{
    constexpr int kIn = {W1.shape[0]};
    constexpr int kHid = {W1.shape[1]};
    constexpr int kOut = {W2.shape[1]}; // 0=Flat, 1=Periodic k=1, 2=Periodic k=2, 3=Periodic k=3

    constexpr double kMean[kIn] = {{{fmt_arr1(mean)}}};
    constexpr double kStd[kIn] = {{{fmt_arr1(std)}}};
    constexpr double kW1[kIn][kHid] = {{
{fmt_mat(W1)}
    }};
    constexpr double kB1[kHid] = {{{fmt_arr1(b1)}}};
    constexpr double kW2[kHid][kOut] = {{
{fmt_mat(W2)}
    }};
    constexpr double kB2[kOut] = {{{fmt_arr1(b2)}}};

    inline std::array<double, kOut> infer_probs(const std::vector<double>& x_raw) {{
        double h[kHid];
        for (int j = 0; j < kHid; ++j) {{
            double s = kB1[j];
            for (int i = 0; i < kIn; ++i) {{
                double xn = (x_raw[i] - kMean[i]) / kStd[i];
                xn = std::clamp(xn, -4.5, 4.5);
                s += xn * kW1[i][j];
            }}
            h[j] = (s > 0.0) ? s : 0.0;
        }}
        double logits[kOut];
        double mx = -1e30;
        for (int c = 0; c < kOut; ++c) {{
            double s = kB2[c];
            for (int j = 0; j < kHid; ++j) s += h[j] * kW2[j][c];
            logits[c] = s;
            if (s > mx) mx = s;
        }}
        std::array<double, kOut> probs{{}};
        double sum_e = 0.0;
        for (int c = 0; c < kOut; ++c) {{
            probs[c] = std::exp(logits[c] - mx);
            sum_e += probs[c];
        }}
        for (int c = 0; c < kOut; ++c) probs[c] /= std::max(1e-12, sum_e);
        return probs;
    }}
}} // namespace router_weights

inline RouterPlan predict_router_plan(
    const ProblemFeatures& f,
    double A_set_inf,
    double obb_wid_max,
    double D_feret_max,
    double W,
    int n_naive_ub,
    bool has_obstacles,
    bool use_ml) {{
    RouterPlan plan;
    (void)D_feret_max;
    if (has_obstacles) {{
        plan.prefer_periodic = false;
        plan.prefer_pocket_clusters = (f.pocket_capacity_ratio > 0.01);
        plan.router_tag = "defect_flat";
        return plan;
    }}

    auto dx_est = [&](int k) {{ return (k * A_set_inf) / (0.90 * W); }};
    auto k_fits = [&](int k) {{
        if (k <= 0 || k > n_naive_ub) return false;
        if (k == 1) {{
            return (f.n_inst >= 14.0 || f.n_tight_est <= 10.0) &&
                   (dx_est(1) > obb_wid_max + 5.0);
        }}
        return dx_est(k) > obb_wid_max + 5.0;
    }};

    bool is_ood = (f.circle_frac > 0.05 || f.max_verts > 150.0 || f.max_feret_over_W > 0.90);
    if (!use_ml || is_ood) {{
        plan.router_tag = is_ood ? "ood_safe_rule" : "rule_fixed";
        if (f.n_inst >= 24.0) {{
            for (int k : {{1, 2, 3}}) if (k_fits(k)) plan.periodic_k_order.push_back(k);
        }} else {{
            for (int k : {{2, 3, 1}}) if (k_fits(k)) plan.periodic_k_order.push_back(k);
        }}
        if (plan.periodic_k_order.empty()) {{
            for (int k : {{2, 3, 4, 1}}) if (k_fits(k)) plan.periodic_k_order.push_back(k);
        }}
        plan.prefer_periodic = (f.n_tight_est >= 6.0 && !plan.periodic_k_order.empty());
        plan.prefer_pocket_clusters = (f.min_solidity < 0.78 || f.pocket_capacity_ratio > 0.015);
        plan.primary_order_mode = (f.min_solidity < 0.65) ? 2 : 0;
        return plan;
    }}

    // Trained MLP Meta-Router Inference (< 50 us CPU, 0 external dependencies)
    auto probs = router_weights::infer_probs(f.to_vec());
    std::vector<std::pair<double, int>> k_scores;
    for (int k = 1; k <= 3; ++k) {{
        if (k_fits(k)) k_scores.push_back({{probs[k], k}});
    }}
    std::sort(k_scores.begin(), k_scores.end(), [](const auto& a, const auto& b) {{
        return a.first > b.first;
    }});
    for (const auto& kv : k_scores) plan.periodic_k_order.push_back(kv.second);
    if (f.n_tight_est >= 28.0 && k_fits(4)) plan.periodic_k_order.push_back(4);
    if (plan.periodic_k_order.empty()) {{
        for (int k : {{2, 3, 4, 1}}) if (k_fits(k)) plan.periodic_k_order.push_back(k);
    }}

    double p_periodic = probs[1] + probs[2] + probs[3];
    plan.prefer_periodic = (!plan.periodic_k_order.empty() && (p_periodic >= 0.35 || f.n_tight_est >= 8.0));
    plan.prefer_pocket_clusters = (f.min_solidity < 0.82 || f.pocket_capacity_ratio > 0.01);
    plan.primary_order_mode = (f.concavity_area_frac > 0.25) ? 2 : ((f.mean_aspect > 4.0) ? 1 : 0);

    int top_c = 0;
    for (int c = 1; c < 4; ++c) if (probs[c] > probs[top_c]) top_c = c;
    static constexpr const char* kTags[4] = {{"ml_flat", "ml_k1", "ml_k2", "ml_k3"}};
    plan.router_tag = kTags[top_c];
    return plan;
}}

}} // namespace nest
"""
    ROUTER_HPP.write_text(hpp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dataset-csv", default="build/meta_router_dataset.csv")
    ap.add_argument("--skip-label", action="store_true")
    args = ap.parse_args()

    ds_path = WORKSPACE / args.dataset_csv
    ds_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.skip_label and ds_path.exists():
        with open(ds_path) as f:
            for r in csv.DictReader(f):
                rows.append({
                    "file": r["file"],
                    "feats": [float(r[k]) for k in FEATURE_NAMES],
                    "n_per_class": [int(r[f"n_{c}"]) for c in CLASS_NAMES],
                    "label": int(r["label"]),
                })
    else:
        files = pick_disjoint_train_files(args.samples)
        print(f"=== LABELING {len(files)} DISJOINT BTC TRAIN FILES (t={args.time}s/strat, workers={args.workers}) ===")
        tasks = [(p, args.time) for p in files]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(label_one_file, tasks), 1):
                rows.append(res)
                print(
                    f"  [{i:2d}/{len(files)}] {res['file']} n={res['n_per_class']} -> label={CLASS_NAMES[res['label']]}",
                    flush=True,
                )
        with open(ds_path, "w", newline="") as f:
            fields = ["file", "label"] + [f"n_{c}" for c in CLASS_NAMES] + FEATURE_NAMES
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                d = {"file": r["file"], "label": r["label"]}
                for ci, cn in enumerate(CLASS_NAMES):
                    d[f"n_{cn}"] = r["n_per_class"][ci]
                for fi, fn in enumerate(FEATURE_NAMES):
                    d[fn] = r["feats"][fi]
                w.writerow(d)
        print(f"Saved labeled dataset -> {ds_path}")

    X_raw = np.array([r["feats"] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows], dtype=int)
    N_mat = np.array([r["n_per_class"] for r in rows], dtype=float)
    print("Class distribution:", {CLASS_NAMES[c]: int((y == c).sum()) for c in range(4)})

    # 5-Fold Cross-Validation (deterministic shuffle)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(rows))
    folds = np.array_split(perm, 5)
    strict_top1_hits = 0
    top1_hits = 0
    top2_hits = 0
    regrets = []
    top2_regrets = []

    # Fixed-rule baseline on the exact same dataset (n_inst >= 24 -> k1,k2 else k2,k3)
    rule_top1_hits = 0
    rule_top2_hits = 0
    rule_regrets = []
    rule_top2_regrets = []

    for fi in range(5):
        va_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        mu = X_raw[tr_idx].mean(axis=0)
        sd = np.maximum(X_raw[tr_idx].std(axis=0), 1e-6)
        X_tr = np.clip((X_raw[tr_idx] - mu) / sd, -4.5, 4.5)
        X_va = np.clip((X_raw[va_idx] - mu) / sd, -4.5, 4.5)
        W1, b1, W2, b2 = train_mlp(
            X_tr, y[tr_idx], N_mat[tr_idx], hidden=8, l2=0.12, lr=0.06, epochs=1200, seed=42 + fi
        )
        probs = predict_proba(X_va, W1, b1, W2, b2)
        order = np.argsort(-probs, axis=1)
        for k_i, idx in enumerate(va_idx):
            p1, p2 = int(order[k_i, 0]), int(order[k_i, 1])
            oracle_n = N_mat[idx].max()
            if p1 == y[idx]:
                strict_top1_hits += 1
            if p1 == y[idx] or N_mat[idx, p1] == oracle_n:
                top1_hits += 1
            if (p1 == y[idx] or p2 == y[idx]) or max(N_mat[idx, p1], N_mat[idx, p2]) == oracle_n:
                top2_hits += 1
            regrets.append(oracle_n - N_mat[idx, p1])
            top2_regrets.append(oracle_n - max(N_mat[idx, p1], N_mat[idx, p2]))

            # Fixed rule comparison (feat index 1 is n_inst, index 2 is n_tight_est)
            n_inst_v = X_raw[idx, 1]
            n_tight_v = X_raw[idx, 2]
            if n_tight_v < 6.0:
                r1, r2 = 0, 1
            elif n_inst_v >= 24.0:
                r1, r2 = 1, 2
            else:
                r1, r2 = 2, 3
            if N_mat[idx, r1] == oracle_n:
                rule_top1_hits += 1
            if max(N_mat[idx, r1], N_mat[idx, r2]) == oracle_n:
                rule_top2_hits += 1
            rule_regrets.append(oracle_n - N_mat[idx, r1])
            rule_top2_regrets.append(oracle_n - max(N_mat[idx, r1], N_mat[idx, r2]))

    cv_strict = 100.0 * strict_top1_hits / len(rows)
    cv_top1 = 100.0 * top1_hits / len(rows)
    cv_top2 = 100.0 * top2_hits / len(rows)
    cv_regret = float(np.mean(regrets))
    cv_top2_regret = float(np.mean(top2_regrets))
    print(
        f"\n=== 5-FOLD CROSS-VALIDATION ({len(rows)} DISJOINT FILES) ===\n"
        f"  MLP Strict Top-1 Exact-Class Acc:            {cv_strict:.1f}%\n"
        f"  MLP Top-1 Effective Acc (matches oracle n):  {cv_top1:.1f}%  (mean regret={cv_regret:.3f} sets)\n"
        f"  MLP Top-2 Portfolio Acc (matches oracle n):  {cv_top2:.1f}%  (mean regret={cv_top2_regret:.3f} sets)\n"
        f"  Rule-Fixed Top-1 Effective Acc:              {100.0 * rule_top1_hits / len(rows):.1f}%  (mean regret={float(np.mean(rule_regrets)):.3f} sets)\n"
        f"  Rule-Fixed Top-2 Portfolio Acc:              {100.0 * rule_top2_hits / len(rows):.1f}%  (mean regret={float(np.mean(rule_top2_regrets)):.3f} sets)"
    )

    # Fit final model on all labeled disjoint training files & export pure C++ header!
    mu_all = X_raw.mean(axis=0)
    sd_all = np.maximum(X_raw.std(axis=0), 1e-6)
    X_all = np.clip((X_raw - mu_all) / sd_all, -4.5, 4.5)
    W1, b1, W2, b2 = train_mlp(X_all, y, N_mat, hidden=8, l2=0.12, lr=0.06, epochs=1300, seed=42)

    emit_meta_router_hpp(mu_all, sd_all, W1, b1, W2, b2, cv_top1, cv_top2, cv_regret, len(rows))
    print(f"Exported zero-dependency trained MLP Meta-Router -> {ROUTER_HPP}")


if __name__ == "__main__":
    main()
