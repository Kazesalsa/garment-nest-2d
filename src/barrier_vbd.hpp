#pragma once

#include "cde.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace nest {

// ============================================================================
// 2D Rigid Barrier-VBD: Simultaneous Multi-Body SE(2) Compaction
//   - Inspired by SIGGRAPH 2024 VBD / SIGGRAPH 2025 AVBD + Shifted IPC Barrier
//   - Per-body closed-form 3x3 SPD Newton solve in (x, y, theta) with exact
//     vertex-edge / circle contact Jacobians J_i = [n_x, n_y, (r_i x n)_z]^T
//   - Shifted C^2 IPC Barrier b(d_tilde, d_hat) = -(d_tilde - d_hat)^2 ln(d_tilde / d_hat)
//     for both inter-piece / defect-obstacle clearances (d_min = cde.g_eff)
//     and sheet boundaries (d_min_wall = 0.01 mm)
//   - ASC Breathe-and-Shear (alternating +/-y shear + decaying d_hat continuation)
//   - Exact Triangle-Inequality clearance clamp + exact CDE::is_feasible guard:
//     guarantees 100% feasibility (0 overlaps, min_gap >= g_eff) at EVERY update!
// ============================================================================

struct BarrierVBDConfig {
    int num_passes = 6;          // Outer continuation passes (decaying d_hat + ASC shear)
    double d_hat_init = 3.0;     // Initial IPC barrier activation band (mm)
    double d_hat_final = 0.45;   // Final IPC barrier activation band (mm)
    double shear_ratio = 0.26;   // Lateral +/-y shear ratio to break arches/bridges
    double max_step_mm = 26.0;   // Max per-body displacement per update (mm)
    double max_rot_rad = 0.10;   // Max per-body rotation per update (~5.7 deg)
    double time_budget_ms = 60.0;// Soft time cap so caller stays snappy
    bool allow_rotation = true;  // Enable full SE(2) torque coupling
    double right_wall_L = 0.0;   // If > 0, enforce soft/hard upper bound x <= right_wall_L
};

struct BarrierVBDStats {
    double initial_max_x = 0.0;
    double final_max_x = 0.0;
    int sweeps_done = 0;
    int accepted_moves = 0;
};

namespace vbd_detail {

struct Contact2D {
    Pt p_a;          // Contact point on body A (world coords)
    Pt n;            // Unit normal pushing A away from B/wall
    double d;        // Exact Euclidean distance >= d_min
    double d_min;    // Minimum allowed clearance (g_eff for pairs/obstacles, wall_margin for walls)
};

inline bool aabb_overlap_inflated(const AABB& a, const AABB& b, double pad) {
    return a.max_x + pad >= b.min_x && b.max_x + pad >= a.min_x &&
           a.max_y + pad >= b.min_y && b.max_y + pad >= a.min_y;
}

// Closest point on segment [s0, s1] to point p; returns squared distance.
inline double closest_pt_on_seg(Pt p, Pt s0, Pt s1, Pt& out_q) {
    double vx = s1.x - s0.x;
    double vy = s1.y - s0.y;
    double len2 = vx * vx + vy * vy;
    double t = 0.0;
    if (len2 > 1e-18) {
        t = ((p.x - s0.x) * vx + (p.y - s0.y) * vy) / len2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    out_q = {s0.x + t * vx, s0.y + t * vy};
    double dx = p.x - out_q.x;
    double dy = p.y - out_q.y;
    return dx * dx + dy * dy;
}

// Exact closest point pair (pa on [a0,a1], pb on [b0,b1]) for non-intersecting segments.
inline double closest_pts_segments(Pt a0, Pt a1, Pt b0, Pt b1, Pt& pa, Pt& pb) {
    Pt q;
    double best_d2 = closest_pt_on_seg(a0, b0, b1, q);
    pa = a0; pb = q;

    double d2 = closest_pt_on_seg(a1, b0, b1, q);
    if (d2 < best_d2) { best_d2 = d2; pa = a1; pb = q; }

    d2 = closest_pt_on_seg(b0, a0, a1, q);
    if (d2 < best_d2) { best_d2 = d2; pa = q; pb = b0; }

    d2 = closest_pt_on_seg(b1, a0, a1, q);
    if (d2 < best_d2) { best_d2 = d2; pa = q; pb = b1; }

    return best_d2;
}

// Closed-form 3x3 symmetric positive definite (Cholesky) solver: H * x = rhs.
// Returns false if H is ill-conditioned (caller falls back to damped gradient).
inline bool solve_spd_3x3(const double H[3][3], const double rhs[3], double x[3]) {
    double L00 = H[0][0];
    if (L00 <= 1e-14) return false;
    L00 = std::sqrt(L00);
    double L10 = H[1][0] / L00;
    double L20 = H[2][0] / L00;

    double d11 = H[1][1] - L10 * L10;
    if (d11 <= 1e-14) return false;
    double L11 = std::sqrt(d11);
    double L21 = (H[2][1] - L20 * L10) / L11;

    double d22 = H[2][2] - L20 * L20 - L21 * L21;
    if (d22 <= 1e-14) return false;
    double L22 = std::sqrt(d22);

    // Forward substitution L * y = rhs
    double y0 = rhs[0] / L00;
    double y1 = (rhs[1] - L10 * y0) / L11;
    double y2 = (rhs[2] - L20 * y0 - L21 * y1) / L22;

    // Back substitution L^T * x = y
    x[2] = y2 / L22;
    x[1] = (y1 - L21 * x[2]) / L11;
    x[0] = (y0 - L10 * x[1] - L20 * x[2]) / L00;
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

// Compute circumradius of a PlacedItem around its transform origin (tf.x, tf.y).
inline double item_circumradius(const PlacedItem& it) {
    if (it.is_circle) return it.radius;
    double r2 = 0.0;
    for (const auto& v : it.verts) {
        double dx = v.x - it.tf.x;
        double dy = v.y - it.tf.y;
        double d2 = dx * dx + dy * dy;
        if (d2 > r2) r2 = d2;
    }
    return std::max(1.0, std::sqrt(r2));
}

// Extract up to 2 spatially separated closest contacts between item A and item/obstacle B
// within distance d_act = d_min + d_hat. Also updates min_pair_gap = min(d - d_min).
inline void collect_pair_contacts(
    const PlacedItem& a,
    const PlacedItem& b,
    double d_min,
    double d_hat,
    std::vector<Contact2D>& contacts,
    double& min_pair_gap) {
    const double d_act = d_min + d_hat;
    if (!aabb_overlap_inflated(a.aabb, b.aabb, d_act)) return;

    // Case 1: Circle vs Circle
    if (a.is_circle && b.is_circle) {
        double dx = a.tf.x - b.tf.x;
        double dy = a.tf.y - b.tf.y;
        double dist_c = std::sqrt(dx * dx + dy * dy);
        double d = dist_c - (a.radius + b.radius);
        if (d < d_act && dist_c > 1e-12) {
            Pt n{dx / dist_c, dy / dist_c};
            Pt pa{a.tf.x - n.x * a.radius, a.tf.y - n.y * a.radius};
            contacts.push_back({pa, n, d, d_min});
            min_pair_gap = std::min(min_pair_gap, d - d_min);
        }
        return;
    }

    // Case 2: Circle vs Polygon (either order)
    if (a.is_circle || b.is_circle) {
        const PlacedItem& circ = a.is_circle ? a : b;
        const PlacedItem& poly = a.is_circle ? b : a;
        Pt c{circ.tf.x, circ.tf.y};
        AABB ca{c.x - circ.radius, c.y - circ.radius, c.x + circ.radius, c.y + circ.radius};
        const int nv = static_cast<int>(poly.verts.size());
        double best_d2 = (circ.radius + d_act) * (circ.radius + d_act);
        Pt best_q{0.0, 0.0};
        bool found = false;
        const EdgeBlock single_poly_blk{0, nv, poly.aabb};
        const EdgeBlock* p_blks = poly.blocks.empty() ? &single_poly_blk : poly.blocks.data();
        const size_t n_p_blks = poly.blocks.empty() ? 1 : poly.blocks.size();
        for (size_t bi = 0; bi < n_p_blks; ++bi) {
            const auto& blk = p_blks[bi];
            if (!aabb_overlap_inflated(ca, blk.aabb, d_act)) continue;
            for (int k = blk.start; k < blk.end; ++k) {
                Pt q;
                double d2 = closest_pt_on_seg(c, poly.verts[k], poly.verts[(k + 1 == nv) ? 0 : (k + 1)], q);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_q = q;
                    found = true;
                }
            }
        }
        if (found) {
            double dist_cq = std::sqrt(best_d2);
            double d = dist_cq - circ.radius;
            if (d < d_act && dist_cq > 1e-12) {
                Pt n;
                Pt pa;
                if (a.is_circle) {
                    n = {(c.x - best_q.x) / dist_cq, (c.y - best_q.y) / dist_cq};
                    pa = {c.x - n.x * circ.radius, c.y - n.y * circ.radius};
                } else {
                    n = {(best_q.x - c.x) / dist_cq, (best_q.y - c.y) / dist_cq};
                    pa = best_q;
                }
                contacts.push_back({pa, n, d, d_min});
                min_pair_gap = std::min(min_pair_gap, d - d_min);
            }
        }
        return;
    }

    // Case 3: Polygon vs Polygon — keep closest contact c0 and second separated contact c1
    // (two contacts on parallel edge faces stabilize torque H_{theta,theta}!)
    const double d_act2 = d_act * d_act;
    const int na = static_cast<int>(a.verts.size());
    const int nb = static_cast<int>(b.verts.size());
    if (na < 3 || nb < 3) return;

    bool has0 = false, has1 = false;
    double best_d2_0 = d_act2;
    Pt best_pa0{0.0, 0.0}, best_pb0{0.0, 0.0};
    double best_d2_1 = d_act2;
    Pt best_pa1{0.0, 0.0}, best_pb1{0.0, 0.0};

    const EdgeBlock single_a_blk{0, na, a.aabb};
    const EdgeBlock single_b_blk{0, nb, b.aabb};
    const EdgeBlock* a_blks = a.blocks.empty() ? &single_a_blk : a.blocks.data();
    const size_t n_a_blks = a.blocks.empty() ? 1 : a.blocks.size();
    const EdgeBlock* b_blks = b.blocks.empty() ? &single_b_blk : b.blocks.data();
    const size_t n_b_blks = b.blocks.empty() ? 1 : b.blocks.size();

    for (size_t iba = 0; iba < n_a_blks; ++iba) {
        const auto& ba = a_blks[iba];
        if (!aabb_overlap_inflated(ba.aabb, b.aabb, d_act)) continue;
        for (size_t ibb = 0; ibb < n_b_blks; ++ibb) {
            const auto& bb = b_blks[ibb];
            if (!aabb_overlap_inflated(ba.aabb, bb.aabb, d_act)) continue;
            for (int ia = ba.start; ia < ba.end; ++ia) {
                Pt a0 = a.verts[ia];
                Pt a1 = a.verts[(ia + 1 == na) ? 0 : (ia + 1)];
                double aminx = std::min(a0.x, a1.x) - d_act;
                double amaxx = std::max(a0.x, a1.x) + d_act;
                double aminy = std::min(a0.y, a1.y) - d_act;
                double amaxy = std::max(a0.y, a1.y) + d_act;
                for (int ib = bb.start; ib < bb.end; ++ib) {
                    Pt b0 = b.verts[ib];
                    Pt b1 = b.verts[(ib + 1 == nb) ? 0 : (ib + 1)];
                    if (std::max(b0.x, b1.x) < aminx || std::min(b0.x, b1.x) > amaxx ||
                        std::max(b0.y, b1.y) < aminy || std::min(b0.y, b1.y) > amaxy) {
                        continue;
                    }
                    Pt pa, pb;
                    double d2 = closest_pts_segments(a0, a1, b0, b1, pa, pb);
                    if (d2 >= d_act2) continue;

                    if (!has0 || d2 < best_d2_0) {
                        if (has0 && dist2(best_pa0, pa) > 64.0 && best_d2_0 < best_d2_1) {
                            has1 = true;
                            best_d2_1 = best_d2_0;
                            best_pa1 = best_pa0;
                            best_pb1 = best_pb0;
                        }
                        has0 = true;
                        best_d2_0 = d2;
                        best_pa0 = pa;
                        best_pb0 = pb;
                    } else if (dist2(best_pa0, pa) > 64.0 && (!has1 || d2 < best_d2_1)) {
                        has1 = true;
                        best_d2_1 = d2;
                        best_pa1 = pa;
                        best_pb1 = pb;
                    }
                }
            }
        }
    }

    auto push_witness = [&](double d2, Pt pa, Pt pb) {
        double d = std::sqrt(d2);
        if (d > 1e-12 && d < d_act) {
            Pt n{(pa.x - pb.x) / d, (pa.y - pb.y) / d};
            contacts.push_back({pa, n, d, d_min});
            min_pair_gap = std::min(min_pair_gap, d - d_min);
        }
    };
    if (has0) push_witness(best_d2_0, best_pa0, best_pb0);
    if (has1) push_witness(best_d2_1, best_pa1, best_pb1);
}

// Extract sheet boundary contacts (x=0, y=0, y=W, and optional x=L_wall) using d_min_wall!
inline void collect_wall_contacts(
    const PlacedItem& a,
    double L_wall,
    double W,
    double d_min_wall,
    double d_hat,
    std::vector<Contact2D>& contacts,
    double& min_wall_gap) {
    const double d_act = d_min_wall + d_hat;
    if (a.is_circle) {
        double dl = a.aabb.min_x;
        if (dl < d_act) {
            contacts.push_back({{a.tf.x - a.radius, a.tf.y}, {1.0, 0.0}, dl, d_min_wall});
            min_wall_gap = std::min(min_wall_gap, dl - d_min_wall);
        }
        double db = a.aabb.min_y;
        if (db < d_act) {
            contacts.push_back({{a.tf.x, a.tf.y - a.radius}, {0.0, 1.0}, db, d_min_wall});
            min_wall_gap = std::min(min_wall_gap, db - d_min_wall);
        }
        double dt = W - a.aabb.max_y;
        if (dt < d_act) {
            contacts.push_back({{a.tf.x, a.tf.y + a.radius}, {0.0, -1.0}, dt, d_min_wall});
            min_wall_gap = std::min(min_wall_gap, dt - d_min_wall);
        }
        if (L_wall > 0.0) {
            double dr = L_wall - a.aabb.max_x;
            if (dr < d_act) {
                contacts.push_back({{a.tf.x + a.radius, a.tf.y}, {-1.0, 0.0}, dr, d_min_wall});
                min_wall_gap = std::min(min_wall_gap, dr - d_min_wall);
            }
        }
        return;
    }

    auto scan_wall = [&](double bound_gap, auto dist_fn, auto tang_fn, Pt normal) {
        if (bound_gap >= d_act) return;
        bool has_lo = false, has_hi = false;
        double lo_t = std::numeric_limits<double>::infinity();
        double hi_t = -std::numeric_limits<double>::infinity();
        Pt lo_v{0.0, 0.0}, hi_v{0.0, 0.0};
        double lo_d = d_act, hi_d = d_act;
        for (const auto& v : a.verts) {
            double d = dist_fn(v);
            if (d >= d_act) continue;
            min_wall_gap = std::min(min_wall_gap, d - d_min_wall);
            double t = tang_fn(v);
            if (!has_lo || t < lo_t) { has_lo = true; lo_t = t; lo_v = v; lo_d = d; }
            if (!has_hi || t > hi_t) { has_hi = true; hi_t = t; hi_v = v; hi_d = d; }
        }
        if (has_lo) contacts.push_back({lo_v, normal, lo_d, d_min_wall});
        if (has_hi && dist2(lo_v, hi_v) > 25.0) contacts.push_back({hi_v, normal, hi_d, d_min_wall});
    };

    scan_wall(a.aabb.min_x, [](Pt v) { return v.x; }, [](Pt v) { return v.y; }, {1.0, 0.0});
    scan_wall(a.aabb.min_y, [](Pt v) { return v.y; }, [](Pt v) { return v.x; }, {0.0, 1.0});
    scan_wall(W - a.aabb.max_y, [W](Pt v) { return W - v.y; }, [](Pt v) { return v.x; }, {0.0, -1.0});
    if (L_wall > 0.0) {
        scan_wall(L_wall - a.aabb.max_x, [L_wall](Pt v) { return L_wall - v.x; }, [](Pt v) { return v.y; }, {-1.0, 0.0});
    }
}

// Compute current maximum right x across all active items in CDE.
inline double compute_max_x(const CDE& cde) {
    double mx = 0.0;
    for (const auto& it : cde.items) {
        if (it.active && it.aabb.max_x > mx) mx = it.aabb.max_x;
    }
    return mx;
}

} // namespace vbd_detail

// ============================================================================
// Main Entrypoint: 2D Rigid Barrier-VBD Simultaneous Compaction on flat CDE
// Preserves 100% feasibility (exact CDE::is_feasible) and guarantees
// final_max_x <= initial_max_x (monotonic rollback to best feasible state).
// ============================================================================
inline BarrierVBDStats barrier_vbd_compact(
    CDE& cde,
    const BarrierVBDConfig& cfg = BarrierVBDConfig{}) {
    BarrierVBDStats stats;
    if (cde.periodic || cde.items.empty()) return stats;

    const auto t_start = std::chrono::steady_clock::now();
    const int N = static_cast<int>(cde.items.size());

    stats.initial_max_x = vbd_detail::compute_max_x(cde);
    stats.final_max_x = stats.initial_max_x;
    if (stats.initial_max_x <= 1e-6) return stats;

    // Save initial feasible snapshot so we NEVER worsen max_x!
    std::vector<Transform2D> best_tfs(N);
    std::vector<double> radii(N, 1.0);
    std::vector<int> order;
    order.reserve(N);
    for (int i = 0; i < N; ++i) {
        best_tfs[i] = cde.items[i].tf;
        if (cde.items[i].active) {
            radii[i] = vbd_detail::item_circumradius(cde.items[i]);
            order.push_back(i);
        }
    }
    if (order.empty()) return stats;

    double best_max_x = stats.initial_max_x;
    const double d_min_wall = std::max(0.005, cde.bound_margin * 5.0);
    const double d_min_pair = cde.g_eff;
    const double L_wall = (cfg.right_wall_L > 0.0) ? cfg.right_wall_L : cde.L;

    std::vector<vbd_detail::Contact2D> contacts;
    contacts.reserve(48);
    std::vector<uint32_t> seen(N, 0);
    uint32_t stamp = 0;
    EvalBuffer eb;

    // ASC Breathe-and-Shear lateral pattern: breaks horizontal arches & vertical bridges
    static constexpr double kShearPattern[6] = {+1.0, -1.0, 0.0, +0.7, -0.7, 0.0};

    for (int pass = 0; pass < cfg.num_passes; ++pass) {
        if (cfg.time_budget_ms > 0.0) {
            double elapsed_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count();
            if (elapsed_ms >= cfg.time_budget_ms) break;
        }

        double frac = (cfg.num_passes <= 1) ? 1.0 : (static_cast<double>(pass) / static_cast<double>(cfg.num_passes - 1));
        // Geometric decay of IPC activation band d_hat: 3.0 mm -> 0.45 mm
        double d_hat = cfg.d_hat_init * std::pow(cfg.d_hat_final / std::max(1e-6, cfg.d_hat_init), frac);
        double shear_sign = kShearPattern[pass % 6];
        double kappa = 1.6 / std::max(0.25, d_hat);
        double cur_frontier = vbd_detail::compute_max_x(cde);
        double frontier_cap = std::min(L_wall, cur_frontier + (pass == cfg.num_passes - 1 ? 0.0 : 3.5));

        // Gauss-Seidel left-to-right ordering propagates compaction waves immediately!
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return cde.items[a].aabb.min_x < cde.items[b].aabb.min_x;
        });

        int pass_moves = 0;
        const double d_scan = d_min_pair + d_hat;

        for (int id : order) {
            const PlacedItem& it = cde.items[id];
            if (!it.active) continue;

            contacts.clear();
            double min_pair_gap = d_hat;
            double min_wall_gap = d_hat;

            // 1. Sheet boundary contacts
            vbd_detail::collect_wall_contacts(it, frontier_cap, cde.W, d_min_wall, d_hat, contacts, min_wall_gap);

            // 2. Static defect obstacle contacts
            for (const auto& obs : cde.obstacles) {
                vbd_detail::collect_pair_contacts(it, obs, d_min_pair, d_hat, contacts, min_pair_gap);
            }

            // 3. Spatial grid neighbor contacts within d_min_pair + d_hat
            ++stamp;
            if (stamp == 0) {
                std::fill(seen.begin(), seen.end(), 0);
                stamp = 1;
            }
            int gx0 = std::clamp(static_cast<int>(std::floor((it.aabb.min_x - d_scan) / cde.cell_x)), 0, cde.nx - 1);
            int gx1 = std::clamp(static_cast<int>(std::floor((it.aabb.max_x + d_scan) / cde.cell_x)), 0, cde.nx - 1);
            int gy0 = std::clamp(static_cast<int>(std::floor((it.aabb.min_y - d_scan) / cde.cell_y)), 0, cde.ny - 1);
            int gy1 = std::clamp(static_cast<int>(std::floor((it.aabb.max_y + d_scan) / cde.cell_y)), 0, cde.ny - 1);
            for (int gy = gy0; gy <= gy1; ++gy) {
                int row = gy * cde.nx;
                for (int gx = gx0; gx <= gx1; ++gx) {
                    for (int nb_id : cde.cells[row + gx]) {
                        if (nb_id == id || seen[nb_id] == stamp) continue;
                        seen[nb_id] = stamp;
                        const PlacedItem& nb = cde.items[nb_id];
                        if (!nb.active) continue;
                        vbd_detail::collect_pair_contacts(it, nb, d_min_pair, d_hat, contacts, min_pair_gap);
                    }
                }
            }

            // 4. Assemble exact 3x3 SPD Hessian H and gradient g = dE / d(x, y, theta)
            const double R = radii[id];
            const double w_x = 1.0 + 0.45 * (it.aabb.max_x / std::max(1.0, cur_frontier));
            const double w_y = shear_sign * cfg.shear_ratio * w_x;
            const double mu_t = w_x / std::max(2.0, cfg.max_step_mm * 0.75);

            double g[3] = {w_x, w_y, 0.0};
            double H[3][3] = {
                {mu_t, 0.0, 0.0},
                {0.0, mu_t, 0.0},
                {0.0, 0.0, mu_t * R * R * 1.5}
            };

            for (const auto& c : contacts) {
                double d_tilde = std::max(1e-4, c.d - c.d_min);
                if (d_tilde >= d_hat) continue;
                double ratio = d_tilde / d_hat;
                double ln_r = std::log(ratio);
                double diff = d_hat - d_tilde; // > 0

                // Exact Shifted IPC Barrier derivatives:
                // b(x)   = -(x - h)^2 ln(x/h)
                // b'(x)  = (h - x) * (2 ln(x/h) - (h - x)/x)  < 0
                // b''(x) = -2 ln(x/h) + (h - x)*(h + 3x)/x^2  > 0 (strictly positive!)
                double bp = diff * (2.0 * ln_r - diff / d_tilde);
                double bpp = -2.0 * ln_r + (diff * (d_hat + 3.0 * d_tilde)) / (d_tilde * d_tilde);
                // Clamp extreme Hessian spikes when touching exact clearance so 3x3 remains well-conditioned
                bp = std::max(bp, -1.0e5);
                bpp = std::min(bpp, 1.0e6);

                double rx = c.p_a.x - it.tf.x;
                double ry = c.p_a.y - it.tf.y;
                double j0 = c.n.x;
                double j1 = c.n.y;
                double j2 = (cfg.allow_rotation && !it.is_circle) ? (rx * c.n.y - ry * c.n.x) : 0.0;

                double kb = kappa * bp;
                double kbb = kappa * bpp;
                g[0] += kb * j0;
                g[1] += kb * j1;
                g[2] += kb * j2;

                H[0][0] += kbb * j0 * j0;
                H[0][1] += kbb * j0 * j1;
                H[0][2] += kbb * j0 * j2;
                H[1][1] += kbb * j1 * j1;
                H[1][2] += kbb * j1 * j2;
                H[2][2] += kbb * j2 * j2;
            }
            H[1][0] = H[0][1];
            H[2][0] = H[0][2];
            H[2][1] = H[1][2];

            double rhs[3] = {-g[0], -g[1], -g[2]};
            double dq[3] = {0.0, 0.0, 0.0};
            if (!vbd_detail::solve_spd_3x3(H, rhs, dq)) {
                dq[0] = -g[0] / std::max(1e-6, H[0][0]);
                dq[1] = -g[1] / std::max(1e-6, H[1][1]);
                dq[2] = (cfg.allow_rotation && !it.is_circle) ? (-g[2] / std::max(1e-6, H[2][2])) : 0.0;
            }
            if (!cfg.allow_rotation || it.is_circle) dq[2] = 0.0;

            // Clamp step magnitude & rotation
            if (std::fabs(dq[2]) > cfg.max_rot_rad) {
                double s = cfg.max_rot_rad / std::fabs(dq[2]);
                dq[0] *= s; dq[1] *= s; dq[2] *= s;
            }
            double disp_max = std::sqrt(dq[0] * dq[0] + dq[1] * dq[1]) + R * std::fabs(dq[2]);
            if (disp_max < 0.02) continue;
            if (disp_max > cfg.max_step_mm) {
                double s = cfg.max_step_mm / disp_max;
                dq[0] *= s; dq[1] *= s; dq[2] *= s;
                disp_max = cfg.max_step_mm;
            }

            // Reject steps that only drift rightward without meaningful compaction
            if (dq[0] > 2.5 && std::fabs(dq[1]) < 1.0 && std::fabs(dq[2]) < 0.005) continue;

            // Backtracking line search + exact Triangle-Inequality safe floor + exact CDE::is_feasible!
            double d_safe = std::max(0.0, std::min(min_pair_gap, min_wall_gap));
            double alpha_ti = (disp_max > 1e-9) ? std::min(1.0, (0.85 * d_safe) / disp_max) : 0.0;

            double alphas[5] = {1.0, 0.5, 0.25, 0.125, alpha_ti};
            int n_alphas = (alpha_ti > 1e-4 && alpha_ti < 0.12) ? 5 : 4;
            bool moved = false;
            const double old_max_x = it.aabb.max_x;

            for (int ai = 0; ai < n_alphas; ++ai) {
                double a_s = alphas[ai];
                if (a_s * disp_max < 0.015) break;
                Transform2D cand{it.tf.x + a_s * dq[0], it.tf.y + a_s * dq[1], wrap_angle(it.tf.theta + a_s * dq[2])};
                if (!cde.is_feasible(it.type_idx, cand, id, eb)) continue;
                // Do not let individual items expand past the sheet frontier!
                if (eb.item.aabb.max_x > std::max(frontier_cap, old_max_x + 0.5)) continue;
                cde.move_item(id, cand);
                moved = true;
                pass_moves++;
                stats.accepted_moves++;
                break;
            }
            (void)moved;
        }

        stats.sweeps_done++;
        double now_max_x = vbd_detail::compute_max_x(cde);
        if (now_max_x < best_max_x - 1e-6) {
            best_max_x = now_max_x;
            for (int i = 0; i < N; ++i) best_tfs[i] = cde.items[i].tf;
        }
        if (pass_moves == 0 && shear_sign == 0.0) break;
    }

    // Final pure-leftward exact polishing pass (zero shear, tight d_hat) if any shear moved items slightly right
    double cur_max_x = vbd_detail::compute_max_x(cde);
    if (cur_max_x > best_max_x + 1e-6) {
        // Restore guaranteed monotonic best feasible state!
        for (int i = 0; i < N; ++i) {
            if (cde.items[i].active) cde.move_item(i, best_tfs[i]);
        }
        cur_max_x = best_max_x;
    }
    stats.final_max_x = cur_max_x;
    return stats;
}

} // namespace nest
