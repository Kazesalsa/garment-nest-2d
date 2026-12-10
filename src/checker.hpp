#pragma once

#include "geom.hpp"
#include "json_io.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace nest {

struct CheckOptions {
    double gap = 1.0;        // Official cutting kerf g = 1 mm
    double eps_fit = 1e-6;   // Official rigid fit tolerance = 1e-6 mm
    double eps_bound = 1e-6; // Official fabric boundary tolerance = 1e-6 mm
    double eps_gap = 1e-6;   // Official gap tolerance: dist >= gap - eps_gap
    int max_errors = 50;     // Stop collecting verbose error strings after limit

    static CheckOptions official() { return {}; }

    // Stricter internal margin for solver self-verification before writing JSON
    static CheckOptions strict_solver() {
        CheckOptions opt;
        opt.gap = 1.0;
        opt.eps_fit = 1e-7;
        opt.eps_bound = -1e-5; // Require >= 1e-5 mm inside [0, L] x [0, W]
        opt.eps_gap = -1e-4;   // Require dist >= 1.0001 mm
        return opt;
    }
};

struct CheckResult {
    bool valid = false;
    int n = 0;
    double A_set = 0.0;
    double WA = 0.0;
    double utilization = 0.0;
    double min_gap_observed = std::numeric_limits<double>::infinity();
    int min_gap_idx_a = -1;
    int min_gap_idx_b = -1;
    Pt min_gap_pt_a{0.0, 0.0};
    Pt min_gap_pt_b{0.0, 0.0};
    double max_fit_err = 0.0;
    std::vector<std::string> errors;
};

namespace checker_detail {

struct FittedItem {
    int orig_index = 0;
    int set_id = 0;
    int type_idx = -1;
    bool is_circle = false;
    double radius = 0.0;
    Pt center{0.0, 0.0};
    Pt poi{0.0, 0.0};
    std::vector<Pt> verts;
    AABB aabb;
};

inline double circle_polygon_dist(
    Pt c, double r, const std::vector<Pt>& poly,
    Pt* out_pc = nullptr, Pt* out_pp = nullptr) {
    if (point_in_polygon(c, poly) != 0) {
        if (out_pc) *out_pc = c;
        if (out_pp) *out_pp = c;
        return 0.0;
    }
    double best_d2 = std::numeric_limits<double>::infinity();
    Pt best_q = poly.empty() ? c : poly[0];
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1 == n) ? 0 : (i + 1);
        Pt q;
        double d2 = point_segment_dist2(c, poly[i], poly[j], &q);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_q = q;
        }
    }
    double cd = std::sqrt(best_d2);
    double d = cd - r;
    if (out_pp) *out_pp = best_q;
    if (out_pc) {
        if (cd > 1e-12) {
            double frac = std::min(1.0, r / cd);
            *out_pc = {c.x + (best_q.x - c.x) * frac, c.y + (best_q.y - c.y) * frac};
        } else {
            *out_pc = c;
        }
    }
    return (d > 0.0) ? d : 0.0;
}

inline double polygon_polygon_dist(
    const std::vector<Pt>& A, Pt poiA,
    const std::vector<Pt>& B, Pt poiB,
    double stop_if_below,
    Pt* out_pa = nullptr, Pt* out_pb = nullptr) {
    const size_t na = A.size();
    const size_t nb = B.size();
    const double stop2 = (stop_if_below > 0.0) ? (stop_if_below * stop_if_below) : 0.0;

    // 1. Check all edge pairs (fast per-edge AABB prefilter + exact segment_segment_dist2)
    double best_d2 = std::numeric_limits<double>::infinity();
    Pt best_pa = poiA, best_pb = poiB;
    for (size_t i = 0; i < na; ++i) {
        Pt a0 = A[i];
        Pt a1 = A[(i + 1 == na) ? 0 : (i + 1)];
        double ax0 = std::min(a0.x, a1.x), ax1 = std::max(a0.x, a1.x);
        double ay0 = std::min(a0.y, a1.y), ay1 = std::max(a0.y, a1.y);

        for (size_t j = 0; j < nb; ++j) {
            Pt b0 = B[j];
            Pt b1 = B[(j + 1 == nb) ? 0 : (j + 1)];
            // Fast lower bound from edge AABBs
            double dx = 0.0;
            if (ax1 < std::min(b0.x, b1.x)) dx = std::min(b0.x, b1.x) - ax1;
            else if (std::max(b0.x, b1.x) < ax0) dx = ax0 - std::max(b0.x, b1.x);

            double dy = 0.0;
            if (ay1 < std::min(b0.y, b1.y)) dy = std::min(b0.y, b1.y) - ay1;
            else if (std::max(b0.y, b1.y) < ay0) dy = ay0 - std::max(b0.y, b1.y);

            if (dx * dx + dy * dy >= best_d2) continue;

            Pt pa, pb;
            double d2 = segment_segment_dist2(a0, a1, b0, b1, &pa, &pb);
            if (d2 == 0.0) {
                if (out_pa) *out_pa = pa;
                if (out_pb) *out_pb = pb;
                return 0.0;
            }
            if (d2 < best_d2) {
                best_d2 = d2;
                best_pa = pa;
                best_pb = pb;
            }
        }
    }

    // 2. If edges do not intersect, check complete inclusion using deepest interior PoI (E4)
    if (point_in_polygon(poiA, B) != 0) {
        if (out_pa) *out_pa = poiA;
        if (out_pb) *out_pb = poiA;
        return 0.0;
    }
    if (point_in_polygon(poiB, A) != 0) {
        if (out_pa) *out_pa = poiB;
        if (out_pb) *out_pb = poiB;
        return 0.0;
    }

    (void)stop2;
    if (out_pa) *out_pa = best_pa;
    if (out_pb) *out_pb = best_pb;
    return std::sqrt(best_d2);
}

inline double exact_item_pair_dist(
    const FittedItem& a, const FittedItem& b, double gap_thresh,
    Pt* out_pa = nullptr, Pt* out_pb = nullptr) {
    if (a.is_circle && b.is_circle) {
        double cd = dist(a.center, b.center);
        double d = cd - (a.radius + b.radius);
        if (out_pa && out_pb) {
            if (cd > 1e-12) {
                double ux = (b.center.x - a.center.x) / cd;
                double uy = (b.center.y - a.center.y) / cd;
                *out_pa = {a.center.x + ux * a.radius, a.center.y + uy * a.radius};
                *out_pb = {b.center.x - ux * b.radius, b.center.y - uy * b.radius};
            } else {
                *out_pa = a.center;
                *out_pb = b.center;
            }
        }
        return (d > 0.0) ? d : 0.0;
    }
    if (a.is_circle && !b.is_circle) {
        return circle_polygon_dist(a.center, a.radius, b.verts, out_pa, out_pb);
    }
    if (!a.is_circle && b.is_circle) {
        return circle_polygon_dist(b.center, b.radius, a.verts, out_pb, out_pa);
    }
    return polygon_polygon_dist(a.verts, a.poi, b.verts, b.poi, gap_thresh, out_pa, out_pb);
}

} // namespace checker_detail

inline CheckResult verify_solution(
    const ProblemInput& prob,
    const SolutionOutput& sol,
    const CheckOptions& opt = CheckOptions::official()) {
    CheckResult res;
    const double sheet_area = prob.L * prob.W;
    res.WA = sheet_area;

    auto add_err = [&](const std::string& msg) {
        if (static_cast<int>(res.errors.size()) < opt.max_errors) {
            res.errors.push_back(msg);
        }
    };

    // Map piece_id -> index and compute A_set + original PoIs for exact inclusion tests
    std::unordered_map<std::string, int> id_to_idx;
    std::vector<Pt> orig_pois(prob.pieces.size(), {0.0, 0.0});
    double A_set = 0.0;
    for (size_t i = 0; i < prob.pieces.size(); ++i) {
        const auto& ps = prob.pieces[i];
        id_to_idx[ps.id] = static_cast<int>(i);
        if (ps.is_circle) {
            A_set += static_cast<double>(ps.quantity) * (kPi * ps.radius * ps.radius);
        } else {
            A_set += static_cast<double>(ps.quantity) * polygon_area(ps.vertices);
            Disk d0 = compute_single_poi(ps.vertices, {}, 0.25);
            orig_pois[i] = d0.c;
        }
    }
    res.A_set = A_set;

    // Empty placements list is valid with n = 0, WA = L * W
    if (sol.placements.empty()) {
        res.valid = true;
        res.n = 0;
        res.WA = sheet_area;
        res.utilization = 0.0;
        return res;
    }

    // 1. Validate piece types, rigid transforms (Umeyama 2D), fabric bounds, and set counts
    std::vector<checker_detail::FittedItem> items;
    items.reserve(sol.placements.size());
    std::map<int, std::vector<int>> set_counts;
    const size_t num_types = prob.pieces.size();
    bool any_error = false;

    for (size_t idx = 0; idx < sol.placements.size(); ++idx) {
        const auto& pl = sol.placements[idx];
        auto it = id_to_idx.find(pl.piece_id);
        if (it == id_to_idx.end()) {
            any_error = true;
            add_err("Placement #" + std::to_string(idx) + ": unknown piece_id '" + pl.piece_id + "'");
            continue;
        }
        int tid = it->second;
        const auto& spec = prob.pieces[tid];

        auto& cnts = set_counts[pl.set_id];
        if (cnts.empty()) cnts.assign(num_types, 0);
        cnts[tid]++;

        checker_detail::FittedItem fi;
        fi.orig_index = static_cast<int>(idx);
        fi.set_id = pl.set_id;
        fi.type_idx = tid;
        fi.is_circle = spec.is_circle;

        if (spec.is_circle) {
            if (!pl.is_circle) {
                any_error = true;
                add_err("Placement #" + std::to_string(idx) + " (" + pl.piece_id + "): expected circle 'center'");
                continue;
            }
            fi.radius = spec.radius;
            fi.center = pl.center;
            fi.poi = pl.center;
            fi.aabb = {fi.center.x - fi.radius, fi.center.y - fi.radius,
                       fi.center.x + fi.radius, fi.center.y + fi.radius};
        } else {
            if (pl.is_circle) {
                any_error = true;
                add_err("Placement #" + std::to_string(idx) + " (" + pl.piece_id + "): expected polygon 'vertices'");
                continue;
            }
            if (pl.vertices.size() != spec.vertices.size()) {
                any_error = true;
                add_err("Placement #" + std::to_string(idx) + " (" + pl.piece_id + "): vertex count mismatch (" +
                        std::to_string(pl.vertices.size()) + " vs " + std::to_string(spec.vertices.size()) + ")");
                continue;
            }
            RigidFitResult fit = fit_rigid_2d(spec.vertices, pl.vertices);
            if (!fit.ok) {
                any_error = true;
                add_err("Placement #" + std::to_string(idx) + " (" + pl.piece_id + "): degenerate rigid fit");
                continue;
            }
            if (fit.max_err > res.max_fit_err) res.max_fit_err = fit.max_err;
            if (fit.max_err > opt.eps_fit) {
                any_error = true;
                std::ostringstream oss;
                oss << "Placement #" << idx << " (" << pl.piece_id << ", set " << pl.set_id
                    << "): rigid fit error " << std::scientific << fit.max_err
                    << " > eps " << opt.eps_fit << " (flipped/scaled/deformed?)";
                add_err(oss.str());
            }
            fi.verts = std::move(fit.fitted);
            double c = std::cos(fit.theta), s = std::sin(fit.theta);
            Pt op = orig_pois[tid];
            fi.poi = {fit.translation.x + c * op.x - s * op.y,
                      fit.translation.y + s * op.x + c * op.y};
            fi.aabb = polygon_aabb(fi.verts);
        }

        // Fabric bounds check on exact fitted geometry: [-eps_bound, L + eps_bound] x [-eps_bound, W + eps_bound]
        if (fi.aabb.min_x < -opt.eps_bound || fi.aabb.max_x > prob.L + opt.eps_bound ||
            fi.aabb.min_y < -opt.eps_bound || fi.aabb.max_y > prob.W + opt.eps_bound) {
            any_error = true;
            std::ostringstream oss;
            oss << "Placement #" << idx << " (" << pl.piece_id << ", set " << pl.set_id
                << "): out of fabric bounds [" << std::fixed << std::setprecision(6)
                << fi.aabb.min_x << ", " << fi.aabb.max_x << "] x ["
                << fi.aabb.min_y << ", " << fi.aabb.max_y << "]";
            add_err(oss.str());
        }

        items.push_back(std::move(fi));
    }

    // 2. Validate set completeness
    for (const auto& [sid, cnts] : set_counts) {
        for (size_t t = 0; t < num_types; ++t) {
            if (cnts[t] != prob.pieces[t].quantity) {
                any_error = true;
                add_err("Set " + std::to_string(sid) + ": piece '" + prob.pieces[t].id +
                        "' count " + std::to_string(cnts[t]) + " != required " +
                        std::to_string(prob.pieces[t].quantity));
            }
        }
    }

    // 3. Pairwise exact clearance check >= gap - eps_gap via Spatial Hash Grid
    const double req_gap = opt.gap - opt.eps_gap;
    const double cell_sz = 200.0;
    const double half_pad = 0.5 * std::max(opt.gap, req_gap) + 1.0;

    auto cell_key = [](int cx, int cy) -> int64_t {
        return (static_cast<int64_t>(cx) << 32) ^ static_cast<uint32_t>(cy);
    };

    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(items.size() * 4 + 16);
    for (int i = 0; i < static_cast<int>(items.size()); ++i) {
        const AABB b = items[i].aabb.inflated(half_pad);
        int x0 = static_cast<int>(std::floor(b.min_x / cell_sz));
        int x1 = static_cast<int>(std::floor(b.max_x / cell_sz));
        int y0 = static_cast<int>(std::floor(b.min_y / cell_sz));
        int y1 = static_cast<int>(std::floor(b.max_y / cell_sz));
        for (int cx = x0; cx <= x1; ++cx) {
            for (int cy = y0; cy <= y1; ++cy) {
                grid[cell_key(cx, cy)].push_back(i);
            }
        }
    }

    std::vector<uint32_t> seen(items.size(), 0);
    uint32_t stamp = 0;
    for (int i = 0; i < static_cast<int>(items.size()); ++i) {
        ++stamp;
        const AABB b = items[i].aabb.inflated(half_pad);
        int x0 = static_cast<int>(std::floor(b.min_x / cell_sz));
        int x1 = static_cast<int>(std::floor(b.max_x / cell_sz));
        int y0 = static_cast<int>(std::floor(b.min_y / cell_sz));
        int y1 = static_cast<int>(std::floor(b.max_y / cell_sz));

        for (int cx = x0; cx <= x1; ++cx) {
            for (int cy = y0; cy <= y1; ++cy) {
                auto git = grid.find(cell_key(cx, cy));
                if (git == grid.end()) continue;
                for (int j : git->second) {
                    if (j <= i || seen[j] == stamp) continue;
                    seen[j] = stamp;

                    if (!items[i].aabb.overlaps_margin(items[j].aabb, req_gap + 1e-6)) {
                        continue;
                    }
                    Pt wpa{0.0, 0.0}, wpb{0.0, 0.0};
                    double d = checker_detail::exact_item_pair_dist(items[i], items[j], req_gap, &wpa, &wpb);
                    if (d < res.min_gap_observed) {
                        res.min_gap_observed = d;
                        res.min_gap_idx_a = items[i].orig_index;
                        res.min_gap_idx_b = items[j].orig_index;
                        res.min_gap_pt_a = wpa;
                        res.min_gap_pt_b = wpb;
                    }
                    if (d < req_gap) {
                        any_error = true;
                        std::ostringstream oss;
                        oss << "Gap violation between placement #" << items[i].orig_index
                            << " (set " << items[i].set_id << ", " << prob.pieces[items[i].type_idx].id << ")"
                            << " and #" << items[j].orig_index
                            << " (set " << items[j].set_id << ", " << prob.pieces[items[j].type_idx].id << ")"
                            << ": dist=" << std::fixed << std::setprecision(7) << d
                            << " < " << req_gap;
                        add_err(oss.str());
                    }
                }
            }
        }
    }

    // 4. Optional fabric defect zone clearance check (only active if prob.obstacles is non-empty)
    if (!prob.obstacles.empty()) {
        for (size_t oi = 0; oi < prob.obstacles.size(); ++oi) {
            const auto& ob = prob.obstacles[oi];
            if (ob.vertices.size() < 3) continue;
            checker_detail::FittedItem obs_fi;
            obs_fi.is_circle = false;
            obs_fi.verts = ob.vertices;
            if (polygon_signed_area(obs_fi.verts) < 0.0) {
                std::reverse(obs_fi.verts.begin(), obs_fi.verts.end());
            }
            obs_fi.poi = compute_single_poi(obs_fi.verts, {}, 0.5).c;
            obs_fi.aabb = polygon_aabb(obs_fi.verts);
            for (const auto& it : items) {
                if (!it.aabb.overlaps_margin(obs_fi.aabb, req_gap + 1e-6)) continue;
                double d = checker_detail::exact_item_pair_dist(it, obs_fi, req_gap);
                if (d < req_gap) {
                    any_error = true;
                    std::ostringstream oss;
                    oss << "Defect zone violation between placement #" << it.orig_index
                        << " and obstacle '" << ob.id << "': dist=" << std::fixed << std::setprecision(7) << d;
                    add_err(oss.str());
                }
            }
        }
    }

    if (!any_error) {
        res.valid = true;
        res.n = static_cast<int>(set_counts.size());
        res.WA = sheet_area - static_cast<double>(res.n) * A_set;
        res.utilization = (sheet_area > 0.0) ? ((static_cast<double>(res.n) * A_set) / sheet_area) : 0.0;
    } else {
        res.valid = false;
        res.n = 0;
        res.WA = sheet_area;
        res.utilization = 0.0;
    }
    return res;
}

} // namespace nest
