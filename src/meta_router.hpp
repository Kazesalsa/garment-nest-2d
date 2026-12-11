#pragma once

#include "geom.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace nest {

// 18 scale/translation-invariant geometric features for Learning-Guided Meta-Routing
struct ProblemFeatures {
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

    std::vector<double> to_vec() const {
        return {
            n_types, n_inst, n_tight_est, area_frac,
            min_solidity, mean_solidity, concavity_area_frac, pocket_capacity_ratio,
            max_feret_over_W, max_obb_w_over_W, mean_aspect, small_piece_ratio,
            max_piece_share, mean_pair_gain, zero_deg_pair_frac, mean_verts,
            max_verts, circle_frac
        };
    }

    static std::vector<std::string> feature_names() {
        return {
            "n_types", "n_inst", "n_tight_est", "area_frac",
            "min_solidity", "mean_solidity", "concavity_area_frac", "pocket_capacity_ratio",
            "max_feret_over_W", "max_obb_w_over_W", "mean_aspect", "small_piece_ratio",
            "max_piece_share", "mean_pair_gain", "zero_deg_pair_frac", "mean_verts",
            "max_verts", "circle_frac"
        };
    }

    std::string to_json() const {
        auto names = feature_names();
        auto vals = to_vec();
        std::ostringstream oss;
        oss << "{";
        for (size_t i = 0; i < names.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << names[i] << "\":" << std::fixed << std::setprecision(6) << vals[i];
        }
        oss << "}";
        return oss.str();
    }
};

struct RouterPlan {
    std::vector<int> periodic_k_order; // Priority list of periodic tile sizes k in {1,2,3,4}
    int p2_primary_k = 1;              // Optimal Frieze-p2 half-period kit count (cascades to p1(2*k))
    double lambda_tension = 1.0;       // Period tension invariant Lambda = D_feret_max / dx_ideal(1)
    bool prefer_periodic = true;       // Allocate workers to Periodic / Frieze Cascade
    bool allow_defect_bridge = false;  // Enable periodic crystal + Defect-Bridge when obstacles are localized
    bool prefer_pocket_clusters = true;
    int primary_order_mode = 0;        // 0=AREA_DESC, 1=LENGTH_DESC, 2=HULL_DESC
    std::string router_tag = "crystal_v8";
};

inline ProblemFeatures extract_problem_features(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    double A_set,
    int n_tight_est,
    double pocket_area_packed,
    double mean_pair_gain,
    double zero_deg_pair_frac) {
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

    for (const auto& pp : protos) {
        total_inst += pp.quantity;
        if (pp.area > max_area) max_area = pp.area;
        if (pp.is_circle) {
            circle_inst += pp.quantity;
        } else {
            poly_types++;
            double nv = static_cast<double>(pp.local_verts.size());
            sum_verts += nv;
            if (nv > max_v) max_v = nv;
            if (pp.solidity < min_sol) min_sol = pp.solidity;
        }
        double qa = pp.quantity * pp.area;
        w_sol += qa * pp.solidity;
        conc_area += pp.quantity * std::max(0.0, pp.hull_area - pp.area);
        if (pp.calipers.d_feret > max_feret) max_feret = pp.calipers.d_feret;
        if (pp.calipers.obb_wid > max_obb_w) max_obb_w = pp.calipers.obb_wid;
        double asp = pp.calipers.obb_len / std::max(1.0, pp.calipers.obb_wid);
        w_aspect += qa * asp;
    }

    int small_inst = 0;
    for (const auto& pp : protos) {
        if (pp.area < 0.22 * max_area) small_inst += pp.quantity;
    }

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
}

// Auto-generated Offline-Trained 2-Layer MLP Meta-Router (zero runtime dependencies, <50us CPU)
// Trained on 60 disjoint BTC train instances (strictly excluding stratified50 evaluation set!)
// 5-Fold CV Top-1 Acc=73.3% | Top-2 Acc=83.3% | Mean Oracle Regret=0.267 sets
namespace router_weights {
    constexpr int kIn = 18;
    constexpr int kHid = 8;
    constexpr int kOut = 4; // 0=Flat, 1=Periodic k=1, 2=Periodic k=2, 3=Periodic k=3

    constexpr double kMean[kIn] = {11.56666667, 24.95000000, 20.88333333, 0.05325747, 0.72987625, 0.88973957, 0.13452738, 0.00299883, 0.30717433, 0.12448465, 3.05669743, 0.52921773, 0.13425357, 0.11215713, 0.04804472, 40.71580447, 84.26666667, 0.00000000};
    constexpr double kStd[kIn] = {3.26785693, 7.09089792, 7.84238838, 0.02220391, 0.19745915, 0.01899856, 0.03771953, 0.00690969, 0.03022836, 0.01721719, 0.60793647, 0.15317985, 0.04681457, 0.01624281, 0.08431894, 8.94607078, 8.54959388, 0.00000100};
    constexpr double kW1[kIn][kHid] = {
        {0.06537056, -0.20141089, -0.02738534, 0.08971425, -0.05802021, -0.07163947, 0.04008899, -0.03340024},
        {0.08459719, -0.29763252, 0.16332577, 0.09378813, -0.06620762, -0.04678218, 0.03335840, -0.02569454},
        {0.02244747, 0.06472310, 0.28464690, -0.03131931, 0.03337514, 0.09670006, -0.02033192, 0.07698884},
        {-0.04128779, 0.02938748, -0.19071076, -0.03268696, 0.00570428, -0.04643748, -0.00268261, -0.04776669},
        {0.05107724, 0.12620870, 0.04159379, -0.18792051, 0.04736863, 0.00938964, -0.07002511, 0.09996178},
        {0.15378993, 0.03367098, -0.00098915, -0.00601886, -0.04739147, -0.03421197, 0.01627925, 0.11386441},
        {-0.11915299, -0.09672018, 0.08291995, 0.05048386, 0.00550013, 0.02237315, 0.00178864, -0.10356341},
        {-0.06218205, -0.07499438, 0.09362348, -0.01146631, -0.01793556, 0.01559148, 0.00042457, -0.02322395},
        {-0.06800714, 0.23372117, -0.21442619, -0.09446388, 0.07063791, -0.00932089, -0.01480782, 0.01291048},
        {-0.04733934, 0.07445807, -0.11672053, -0.12462146, -0.02756027, -0.03382596, -0.04557885, 0.04311507},
        {0.06182434, -0.09722366, 0.28020460, -0.01947393, -0.13803175, 0.00193325, -0.03116535, 0.09812134},
        {0.15243474, -0.28990594, 0.39597301, 0.07562755, -0.10380311, -0.03028239, 0.01484096, 0.09366174},
        {-0.00114646, 0.13271547, 0.16778194, -0.08756160, 0.02476951, 0.08098555, -0.03293513, 0.11914207},
        {-0.08080275, 0.11109987, 0.15613064, -0.09135990, 0.15793616, 0.07949543, -0.04583163, -0.00513771},
        {-0.04366137, -0.12261420, 0.01438893, 0.18517913, -0.05395640, -0.01903222, 0.06354723, -0.07437231},
        {-0.08019158, 0.14800426, -0.29044643, 0.10844846, 0.03245953, -0.00985244, 0.04907841, -0.04936658},
        {-0.00983155, -0.01453515, -0.35088186, 0.12967332, -0.15418919, -0.04564673, 0.05110084, 0.02720326},
        {0.00067460, 0.00180342, 0.00429641, 0.00626983, 0.00089169, -0.00212921, -0.00458758, 0.00057604}
    };
    constexpr double kB1[kHid] = {0.30876288, 0.45374551, 0.29328480, 0.45593946, 0.06472665, 0.07097559, 0.10619607, 0.09056759};
    constexpr double kW2[kHid][kOut] = {
        {-0.23252681, 0.08795838, -0.08443587, 0.22260985},
        {0.54418398, -0.22674734, -0.06751534, -0.24982853},
        {-0.56438970, -0.25671884, 0.42491831, 0.39474800},
        {-0.17190127, 0.36916934, -0.06234180, -0.13676995},
        {0.13061527, -0.10995799, 0.18214341, -0.20403769},
        {0.05338875, -0.15444163, 0.10962854, -0.00453444},
        {-0.04111166, 0.13691717, -0.06337346, -0.03374283},
        {0.00510498, -0.11359150, -0.13767643, 0.23717109}
    };
    constexpr double kB2[kOut] = {-0.31654954, 0.58929104, 0.02878004, -0.30152153};

    inline std::array<double, kOut> infer_probs(const std::vector<double>& x_raw) {
        double h[kHid];
        for (int j = 0; j < kHid; ++j) {
            double s = kB1[j];
            for (int i = 0; i < kIn; ++i) {
                double xn = (x_raw[i] - kMean[i]) / kStd[i];
                xn = std::clamp(xn, -4.5, 4.5);
                s += xn * kW1[i][j];
            }
            h[j] = (s > 0.0) ? s : 0.0;
        }
        double logits[kOut];
        double mx = -1e30;
        for (int c = 0; c < kOut; ++c) {
            double s = kB2[c];
            for (int j = 0; j < kHid; ++j) s += h[j] * kW2[j][c];
            logits[c] = s;
            if (s > mx) mx = s;
        }
        std::array<double, kOut> probs{};
        double sum_e = 0.0;
        for (int c = 0; c < kOut; ++c) {
            probs[c] = std::exp(logits[c] - mx);
            sum_e += probs[c];
        }
        for (int c = 0; c < kOut; ++c) probs[c] /= std::max(1e-12, sum_e);
        return probs;
    }
} // namespace router_weights

inline RouterPlan predict_router_plan(
    const ProblemFeatures& f,
    double A_set_inf,
    double obb_wid_max,
    double D_feret_max,
    double W,
    int n_naive_ub,
    bool has_obstacles,
    bool use_ml) {
    RouterPlan plan;

    auto dx_est = [&](int k) { return std::max(1.0, (k * A_set_inf) / (0.88 * std::max(1.0, W))); };
    plan.lambda_tension = D_feret_max / dx_est(1);
    plan.p2_primary_k = (f.n_inst <= 6.0 && n_naive_ub >= 6) ? 2 : 1;

    // Multi-period winding supports horizontal span up to 6*dx in p1 (and 12*dx in p2)
    auto k_fits = [&](int k) {
        if (k <= 0 || k > n_naive_ub) return false;
        if (k == 1 && f.n_inst < 10.0 && f.n_tight_est > 14.0 && plan.lambda_tension < 1.35) {
            // Very few pieces without high tension prefer k >= 2 in p1 (p2 already covers k=1!)
            return false;
        }
        return (6.0 * dx_est(k) > obb_wid_max + 2.0);
    };

    if (has_obstacles) {
        plan.prefer_periodic = false;
        plan.prefer_pocket_clusters = (f.min_solidity < 0.82 || f.pocket_capacity_ratio > 0.01);
        for (int k : {1, 2}) {
            if (k <= n_naive_ub && 6.0 * dx_est(k) > obb_wid_max + 2.0) {
                plan.periodic_k_order.push_back(k);
            }
        }
        plan.allow_defect_bridge = (f.n_tight_est >= 8.0 && !plan.periodic_k_order.empty());
        plan.router_tag = plan.allow_defect_bridge ? "defect_bridge" : "defect_flat";
        return plan;
    }

    bool is_ood = (f.circle_frac > 0.05 || f.max_verts > 150.0 || f.max_feret_over_W > 0.90 || plan.lambda_tension > 2.15);
    if (!use_ml || is_ood) {
        plan.router_tag = (plan.lambda_tension > 2.15) ? "frieze_shingle" : (is_ood ? "ood_crystal" : "crystal_rule");
        if (plan.lambda_tension > 2.15) {
            // High tension (long pieces vs single-kit pitch, e.g. GARDEYN4, 5): prioritize k=2, 3, 1 multi-period shingling!
            for (int k : {2, 3, 1, 4}) if (k <= n_naive_ub && 6.0 * dx_est(k) > obb_wid_max + 2.0) plan.periodic_k_order.push_back(k);
        } else if (f.n_inst >= 24.0) {
            for (int k : {1, 2, 3}) if (k_fits(k)) plan.periodic_k_order.push_back(k);
        } else {
            for (int k : {2, 3, 1}) if (k_fits(k)) plan.periodic_k_order.push_back(k);
        }
        if (plan.periodic_k_order.empty()) {
            for (int k : {2, 3, 4, 1}) if (k <= n_naive_ub) plan.periodic_k_order.push_back(k);
        }
        plan.prefer_periodic = (f.n_tight_est >= 5.0 && !plan.periodic_k_order.empty());
        plan.prefer_pocket_clusters = (f.min_solidity < 0.78 || f.pocket_capacity_ratio > 0.015);
        plan.primary_order_mode = (f.min_solidity < 0.65) ? 2 : 0;
        return plan;
    }

    // Crystal-Regime + Learned Expected-Regret Router (< 50 us CPU, 0 external dependencies)
    auto probs = router_weights::infer_probs(f.to_vec());
    std::vector<std::pair<double, int>> k_scores;
    for (int k = 1; k <= 3; ++k) {
        if (k_fits(k)) k_scores.push_back({probs[k], k});
    }
    std::sort(k_scores.begin(), k_scores.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (const auto& kv : k_scores) plan.periodic_k_order.push_back(kv.second);
    if (f.n_tight_est >= 28.0 && k_fits(4)) plan.periodic_k_order.push_back(4);
    if (plan.periodic_k_order.empty()) {
        for (int k : {2, 3, 4, 1}) if (k <= n_naive_ub) plan.periodic_k_order.push_back(k);
    }

    double p_periodic = probs[1] + probs[2] + probs[3];
    plan.prefer_periodic = (!plan.periodic_k_order.empty() && (p_periodic >= 0.35 || f.n_tight_est >= 8.0));
    plan.prefer_pocket_clusters = (f.min_solidity < 0.82 || f.pocket_capacity_ratio > 0.01);
    plan.primary_order_mode = (f.concavity_area_frac > 0.25) ? 2 : ((f.mean_aspect > 4.0) ? 1 : 0);

    int top_c = 0;
    for (int c = 1; c < 4; ++c) if (probs[c] > probs[top_c]) top_c = c;
    static constexpr const char* kTags[4] = {"crystal_flat", "crystal_k1", "crystal_k2", "crystal_k3"};
    plan.router_tag = kTags[top_c];
    return plan;
}

} // namespace nest
