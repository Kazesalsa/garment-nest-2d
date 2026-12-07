#include "cde.hpp"
#include "checker.hpp"
#include "geom.hpp"
#include "json_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace nest;

namespace {

using Clock = std::chrono::steady_clock;

struct Timer {
    Clock::time_point start;
    double limit_sec;

    explicit Timer(double limit_s) : start(Clock::now()), limit_sec(limit_s) {}

    double elapsed() const {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }

    double remaining() const {
        return std::max(0.0, limit_sec - elapsed());
    }

    bool past_reserve(double reserve_sec = 0.0) const {
        double eff_reserve = std::min(reserve_sec, 0.20 * limit_sec);
        return elapsed() >= (limit_sec - eff_reserve);
    }

    bool past_deadline(double deadline_sec) const {
        return elapsed() >= std::min(deadline_sec, limit_sec - std::min(2.0, 0.15 * limit_sec));
    }
};

struct SolverConfig {
    double time_limit = 112.0;
    uint64_t seed = 42;
    std::string mode = "auto"; // "auto", "flat", "periodic"
    bool verbose = false;
};

struct ItemSpecTF {
    int type_idx = 0;
    Transform2D tf;
};

struct BestSolution {
    int n = 0;
    double max_x = std::numeric_limits<double>::infinity();
    std::vector<ItemSpecTF> items;
    SolutionOutput sol;
    CheckResult check;
    std::string source = "none";
};

struct BestPeriodicTile {
    bool valid = false;
    int k_sets = 0;
    double dx = std::numeric_limits<double>::infinity();
    double tile_util = 0.0;
    std::vector<ItemSpecTF> items;
};

// Fast xorshift64* RNG
struct FastRNG {
    uint64_t s;
    explicit FastRNG(uint64_t seed = 42) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }

    double u01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) {
        return lo + (hi - lo) * u01();
    }

    int randint(int n) {
        return (n <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }

    double normal() {
        double u1 = std::max(1e-12, u01());
        double u2 = u01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }
};

// ============================================================================
// Exact Export & Independent Strict Verification (handles G4 set_id assignment)
// ============================================================================
SolutionOutput build_solution_output(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<ItemSpecTF>& placed,
    int n_sets) {
    SolutionOutput sol;
    if (n_sets <= 0) return sol;

    const size_t T = prob.pieces.size();
    std::vector<std::vector<Transform2D>> by_type(T);
    for (const auto& it : placed) {
        if (it.type_idx >= 0 && static_cast<size_t>(it.type_idx) < T) {
            by_type[it.type_idx].push_back(it.tf);
        }
    }

    for (size_t t = 0; t < T; ++t) {
        if (static_cast<int>(by_type[t].size()) < n_sets * prob.pieces[t].quantity) {
            return {};
        }
    }

    for (size_t t = 0; t < T; ++t) {
        std::sort(by_type[t].begin(), by_type[t].end(),
                  [](const Transform2D& a, const Transform2D& b) {
                      return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
                  });
    }

    sol.placements.reserve(placed.size());
    for (int sid = 1; sid <= n_sets; ++sid) {
        for (size_t t = 0; t < T; ++t) {
            int q = prob.pieces[t].quantity;
            const auto& pp = protos[t];
            for (int k = 0; k < q; ++k) {
                const Transform2D& tf = by_type[t][(sid - 1) * q + k];
                PlacementOut pl;
                pl.set_id = sid;
                pl.piece_id = pp.id;
                pl.is_circle = pp.is_circle;
                if (pp.is_circle) {
                    pl.center = {tf.x, tf.y};
                } else {
                    const double cs = std::cos(tf.theta);
                    const double sn = std::sin(tf.theta);
                    pl.vertices.resize(pp.local_verts.size());
                    for (size_t v = 0; v < pp.local_verts.size(); ++v) {
                        pl.vertices[v] = {
                            tf.x + cs * pp.local_verts[v].x - sn * pp.local_verts[v].y,
                            tf.y + sn * pp.local_verts[v].x + cs * pp.local_verts[v].y
                        };
                    }
                }
                sol.placements.push_back(std::move(pl));
            }
        }
    }
    return sol;
}

bool try_accept_solution(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<ItemSpecTF>& placed,
    int n_sets,
    double max_x,
    const std::string& src,
    BestSolution& best,
    bool verbose) {
    if (n_sets < best.n) return false;
    if (n_sets == best.n && max_x >= best.max_x - 1e-2) return false;
    if (n_sets == 0) return false;

    SolutionOutput sol = build_solution_output(prob, protos, placed, n_sets);
    if (sol.placements.empty()) return false;

    CheckResult cr = verify_solution(prob, sol, CheckOptions::strict_solver());
    if (!cr.valid) {
        CheckResult cr_off = verify_solution(prob, sol, CheckOptions::official());
        if (!cr_off.valid || cr_off.min_gap_observed < 1.00005) {
            if (verbose) {
                std::cerr << "[WARN] Rejected candidate (" << src << ", n=" << n_sets
                          << "): " << (cr_off.errors.empty() ? "gap too tight" : cr_off.errors[0]) << "\n";
            }
            return false;
        }
        cr = cr_off;
    }

    best.n = cr.n;
    best.max_x = max_x;
    best.items = placed;
    best.sol = std::move(sol);
    best.check = std::move(cr);
    best.source = src;
    if (verbose) {
        std::cerr << "[BEST] n=" << best.n << " util=" << std::fixed << std::setprecision(2)
                  << (best.check.utilization * 100.0) << "% max_x=" << std::setprecision(1)
                  << best.max_x << " min_gap=" << std::setprecision(4) << best.check.min_gap_observed
                  << " src=" << src << "\n";
    }
    return true;
}

AABB rotated_local_aabb(const PieceProto& pp, double theta, bool use_outer) {
    if (pp.is_circle) {
        return {-pp.radius, -pp.radius, pp.radius, pp.radius};
    }
    const auto& src = (use_outer && !pp.outer_verts.empty()) ? pp.outer_verts : pp.local_verts;
    double cs = std::cos(theta);
    double sn = std::sin(theta);
    AABB b;
    for (const auto& p : src) {
        b.expand(Pt{cs * p.x - sn * p.y, sn * p.x + cs * p.y});
    }
    return b;
}

// ============================================================================
// Fast 0-Collision Left-Gravity Compaction Sweep (squeezes slack leftward in <25ms!)
// ============================================================================
double compact_left_feasible(CDE& cde, int passes = 2) {
    if (cde.periodic) return cde.L;
    EvalBuffer buf;
    const int N = static_cast<int>(cde.items.size());
    std::vector<int> order;
    order.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (cde.items[i].active) order.push_back(i);
    }

    auto try_push_left = [&](int id, Transform2D tf, double max_shift) -> Transform2D {
        int tid = cde.items[id].type_idx;
        double lo = 0.0;
        double step = std::min(max_shift, 12.0);
        while (lo + step <= max_shift) {
            Transform2D cand{tf.x - (lo + step), tf.y, tf.theta};
            if (cde.is_feasible(tid, cand, id, buf)) {
                lo += step;
                step = std::min(step * 2.0, max_shift - lo);
                if (step < 1e-3) break;
            } else {
                break;
            }
        }
        double hi = std::min(max_shift, lo + step);
        if (hi > lo + 0.05) {
            for (int k = 0; k < 7; ++k) {
                double mid = 0.5 * (lo + hi);
                Transform2D cand{tf.x - mid, tf.y, tf.theta};
                if (cde.is_feasible(tid, cand, id, buf)) lo = mid;
                else hi = mid;
            }
        }
        tf.x -= lo;
        return tf;
    };

    for (int p = 0; p < passes; ++p) {
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return cde.items[a].aabb.min_x < cde.items[b].aabb.min_x;
        });
        double total_shift = 0.0;
        for (int id : order) {
            Transform2D orig = cde.items[id].tf;
            double max_shift = std::max(0.0, cde.items[id].aabb.min_x - cde.bound_margin);
            if (max_shift < 0.05) continue;
            Transform2D best_tf = try_push_left(id, orig, max_shift);

            if (orig.x - best_tf.x < 1.0) {
                int tid = cde.items[id].type_idx;
                for (double dy : {-8.0, 8.0, -24.0, 24.0}) {
                    Transform2D nudged{orig.x, orig.y + dy, orig.theta};
                    if (cde.is_feasible(tid, nudged, id, buf)) {
                        Transform2D pushed = try_push_left(id, nudged, max_shift);
                        if (pushed.x < best_tf.x - 0.5) {
                            best_tf = pushed;
                            break;
                        }
                    }
                }
            }
            if (best_tf.x < orig.x - 0.02 || std::fabs(best_tf.y - orig.y) > 0.02) {
                total_shift += (orig.x - best_tf.x);
                cde.move_item(id, best_tf);
            }
        }
        if (total_shift < 2.0) break;
    }

    double mx = 0.0;
    for (const auto& it : cde.items) {
        if (it.active && it.aabb.max_x > mx) mx = it.aabb.max_x;
    }
    return mx;
}

// ============================================================================
// 180-Degree Self-Pairing Precomputer (Soft Double-Lattice Pairs)
// ============================================================================
struct PairProto {
    bool valid = false;
    int type_idx = -1;
    double base_theta = 0.0;
    Pt rel_b{0.0, 0.0};
    double density_gain = 0.0;
    double pair_w = 0.0;
    double pair_h = 0.0;
    std::vector<double> pair_angles;
    std::vector<double> strip_eff_angles; // Sorted descending by exact 1D strip efficiency eta_W(dth)!
};

PairProto precompute_180_pair(
    const PieceProto& pp, double L, double W, double g_eff) {
    PairProto res;
    res.type_idx = pp.type_idx;
    if (pp.is_circle || pp.valid_angles.empty()) return res;
    double single_density = (pp.calipers.obb_area > 1e-6) ? (pp.area / pp.calipers.obb_area) : 1.0;
    if (pp.area < 1500.0 || single_density > 0.96) return res;

    double th0 = wrap_angle(pp.calipers.obb_angle);
    double th1 = wrap_angle(th0 + kPi);
    if (!angle_in_intervals(th0, pp.valid_angles) || !angle_in_intervals(th1, pp.valid_angles)) {
        return res;
    }

    PlacedItem itemA, itemB;
    build_item_geometry(pp, {0.0, 0.0, th0}, true, itemA);
    AABB boxA = itemA.aabb;
    double wa = boxA.width();
    double ha = boxA.height();

    auto test_offset = [&](double dx, double dy, double& out_area, AABB& out_box) -> bool {
        build_item_geometry(pp, {dx, dy, th1}, true, itemB);
        auto ci = evaluate_pair_collision(itemA, itemB, 0.0, g_eff, false);
        if (ci.collided) return false;
        out_box = boxA;
        out_box.expand(itemB.aabb);
        out_area = out_box.width() * out_box.height();
        return true;
    };

    struct Cand { double area, dx, dy; };
    std::vector<Cand> cands;
    cands.reserve(512);

    const int NX = 21, NY = 21;
    for (int ix = 0; ix < NX; ++ix) {
        double dx = -1.1 * wa + (2.2 * wa) * (static_cast<double>(ix) / (NX - 1));
        for (int iy = 0; iy < NY; ++iy) {
            double dy = -1.1 * ha + (2.2 * ha) * (static_cast<double>(iy) / (NY - 1));
            double area = 0.0; AABB bx;
            if (test_offset(dx, dy, area, bx)) cands.push_back({area, dx, dy});
        }
    }
    for (double sgn : {-1.0, 1.0}) {
        double area = 0.0; AABB bx;
        if (test_offset(sgn * (wa + g_eff + 2.0), 0.0, area, bx)) cands.push_back({area, sgn * (wa + g_eff + 2.0), 0.0});
        if (test_offset(0.0, sgn * (ha + g_eff + 2.0), area, bx)) cands.push_back({area, 0.0, sgn * (ha + g_eff + 2.0)});
    }
    if (cands.empty()) return res;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.area < b.area; });
    int top_k = std::min<int>(10, static_cast<int>(cands.size()));

    double best_area = std::numeric_limits<double>::infinity();
    Pt best_rel{0.0, 0.0};
    AABB best_box;

    for (int c = 0; c < top_k; ++c) {
        double dx = cands[c].dx, dy = cands[c].dy;
        double cur_area = cands[c].area;
        AABB cur_box;
        test_offset(dx, dy, cur_area, cur_box);

        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 12; ++it) {
            double mid = 0.5 * (lo + hi);
            double a2; AABB b2;
            if (test_offset(dx * mid, dy * mid, a2, b2)) {
                hi = mid; cur_area = a2; cur_box = b2;
            } else {
                lo = mid;
            }
        }
        dx *= hi; dy *= hi;

        for (double step : {30.0, 10.0, 3.0, 1.0, 0.25}) {
            bool improved = true;
            for (int iter = 0; iter < 12 && improved; ++iter) {
                improved = false;
                static constexpr double dirs[8][2] = {
                    {1, 0}, {-1, 0}, {0, 1}, {0, -1},
                    {0.7071, 0.7071}, {0.7071, -0.7071}, {-0.7071, 0.7071}, {-0.7071, -0.7071}
                };
                for (int d = 0; d < 8; ++d) {
                    double nx = dx + dirs[d][0] * step;
                    double ny = dy + dirs[d][1] * step;
                    double a2; AABB b2;
                    if (test_offset(nx, ny, a2, b2) && a2 < cur_area - 1e-3) {
                        dx = nx; dy = ny; cur_area = a2; cur_box = b2;
                        improved = true;
                    }
                }
            }
        }
        if (cur_area < best_area) {
            best_area = cur_area;
            best_rel = {dx, dy};
            best_box = cur_box;
        }
    }

    double pair_density = (2.0 * pp.area) / std::max(best_area, 1e-6);
    double gain = pair_density - single_density;
    if (gain < 0.025) return res;

    struct AngEff { double dth; double eta; };
    std::vector<AngEff> effs;

    for (int k = 0; k < 4; ++k) {
        double dth = k * 0.5 * kPi;
        double ta = wrap_angle(th0 + dth);
        double tb = wrap_angle(th1 + dth);
        if (!angle_in_intervals(ta, pp.valid_angles) || !angle_in_intervals(tb, pp.valid_angles)) continue;
        double cs = std::cos(dth), sn = std::sin(dth);
        Pt rb{cs * best_rel.x - sn * best_rel.y, sn * best_rel.x + cs * best_rel.y};
        AABB ba = rotated_local_aabb(pp, ta, true);
        AABB bb = rotated_local_aabb(pp, tb, true);
        bb.min_x += rb.x; bb.max_x += rb.x;
        bb.min_y += rb.y; bb.max_y += rb.y;
        ba.expand(bb);
        if (ba.width() <= L - 1e-3 && ba.height() <= W - 1e-3) {
            res.pair_angles.push_back(dth);
            // Exact 1D strip utilization across fabric width W!
            int rows = std::max(1, static_cast<int>(std::floor((W + g_eff) / (ba.height() + g_eff))));
            double eta = static_cast<double>(rows) / (ba.width() + g_eff);
            effs.push_back({dth, eta});
        }
    }
    if (res.pair_angles.empty()) return res;

    std::sort(effs.begin(), effs.end(), [](const AngEff& a, const AngEff& b) {
        return a.eta > b.eta;
    });
    for (const auto& e : effs) res.strip_eff_angles.push_back(e.dth);

    res.valid = true;
    res.base_theta = th0;
    res.rel_b = best_rel;
    res.density_gain = gain;
    res.pair_w = best_box.width();
    res.pair_h = best_box.height();
    return res;
}

// ============================================================================
// Strategy A V3: Constructive BLF with Exact Contact Y-Levels,
// Strip-Efficiency Orientations, 180-Pairs & Horizontal Corridor Backfill!
// ============================================================================
enum class OrderMode { AREA_DESC = 0, LENGTH_DESC = 1, HULL_DESC = 2 };

std::vector<int> make_type_order(const std::vector<PieceProto>& protos, OrderMode mode) {
    std::vector<int> ord(protos.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (mode == OrderMode::LENGTH_DESC) return protos[a].calipers.obb_len > protos[b].calipers.obb_len;
        if (mode == OrderMode::HULL_DESC) return protos[a].hull_area > protos[b].hull_area;
        return protos[a].area > protos[b].area;
    });
    return ord;
}

// Collect deduplicated horizontal contact Y levels from placed items (bottom/top edges of corridors!)
void collect_contact_y_edges(const CDE& cde, std::vector<double>& y_top_edges, std::vector<double>& y_bot_edges) {
    y_top_edges.clear();
    y_bot_edges.clear();
    y_top_edges.push_back(cde.bound_margin);
    y_bot_edges.push_back(cde.W - cde.bound_margin);
    for (const auto& it : cde.items) {
        if (!it.active) continue;
        double yt = it.aabb.max_y + cde.g_eff + 0.05;
        double yb = it.aabb.min_y - cde.g_eff - 0.05;
        if (yt < cde.W - 10.0) y_top_edges.push_back(yt);
        if (yb > 10.0) y_bot_edges.push_back(yb);
    }
    auto dedup = [](std::vector<double>& v, double tol) {
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (double x : v) {
            if (w == 0 || x - v[w - 1] >= tol) v[w++] = x;
        }
        v.resize(w);
    };
    dedup(y_top_edges, 10.0);
    dedup(y_bot_edges, 10.0);
}

std::vector<Pt> build_pocket_candidates(const CDE& cde) {
    std::vector<Pt> pts;
    for (const auto& it : cde.items) {
        if (!it.active || it.is_circle) continue;
        const auto& pp = cde.protos[it.type_idx];
        if (pp.solidity >= 0.85) continue;
        double cx = 0.5 * (it.aabb.min_x + it.aabb.max_x);
        double cy = 0.5 * (it.aabb.min_y + it.aabb.max_y);
        double wx = 0.28 * it.aabb.width();
        double wy = 0.28 * it.aabb.height();
        Pt probes[5] = {{cx, cy}, {cx - wx, cy}, {cx + wx, cy}, {cx, cy - wy}, {cx, cy + wy}};
        for (const Pt& p : probes) {
            if (p.x > 5.0 && p.x < cde.L - 5.0 && p.y > 5.0 && p.y < cde.W - 5.0) {
                if (point_in_polygon(p, it.verts) == 0) pts.push_back(p);
            }
        }
    }
    return pts;
}

Transform2D refine_bl_single(
    const CDE& cde, int type_idx, Transform2D tf, bool gravity_top, EvalBuffer& buf) {
    auto push_axis = [&](double dx, double dy, double max_dist, int iters) {
        double lo = 0.0;
        double step = std::min(max_dist, 16.0);
        while (lo + step <= max_dist) {
            Transform2D cand{tf.x + dx * (lo + step), tf.y + dy * (lo + step), tf.theta};
            if (cde.is_feasible(type_idx, cand, -1, buf)) {
                lo += step;
                step = std::min(step * 2.0, max_dist - lo);
                if (step < 1e-3) break;
            } else {
                break;
            }
        }
        double hi = std::min(max_dist, lo + step);
        if (hi > lo + 1e-3) {
            for (int k = 0; k < iters; ++k) {
                double mid = 0.5 * (lo + hi);
                Transform2D cand{tf.x + dx * mid, tf.y + dy * mid, tf.theta};
                if (cde.is_feasible(type_idx, cand, -1, buf)) lo = mid;
                else hi = mid;
            }
        }
        tf.x += dx * lo;
        tf.y += dy * lo;
    };

    double ydir = gravity_top ? 1.0 : -1.0;
    push_axis(-1.0, 0.0, 220.0, 8);
    push_axis(0.0, ydir, 120.0, 7);
    push_axis(-1.0, 0.0, 80.0, 7);
    for (double dy_try : {6.0, -6.0, 18.0, -18.0}) {
        Transform2D nudged{tf.x, tf.y + dy_try, tf.theta};
        if (cde.is_feasible(type_idx, nudged, -1, buf)) {
            Transform2D saved = tf;
            tf = nudged;
            push_axis(-1.0, 0.0, 60.0, 6);
            if (tf.x >= saved.x - 0.5) tf = saved;
            else break;
        }
    }
    return tf;
}

bool is_pair_feasible(
    const CDE& cde, const PairProto& pair, double ax, double ay, double dtheta,
    EvalBuffer& buf, Transform2D& out_a, Transform2D& out_b) {
    double ta = wrap_angle(pair.base_theta + dtheta);
    double tb = wrap_angle(pair.base_theta + kPi + dtheta);
    double cs = std::cos(dtheta), sn = std::sin(dtheta);
    Pt rb{cs * pair.rel_b.x - sn * pair.rel_b.y, sn * pair.rel_b.x + cs * pair.rel_b.y};
    out_a = {ax, ay, ta};
    out_b = {ax + rb.x, ay + rb.y, tb};
    if (!cde.is_feasible(pair.type_idx, out_a, -1, buf)) return false;
    if (!cde.is_feasible(pair.type_idx, out_b, -1, buf)) return false;
    return true;
}

void refine_bl_pair(
    const CDE& cde, const PairProto& pair, double& ax, double& ay, double dtheta,
    bool gravity_top, EvalBuffer& buf, Transform2D& out_a, Transform2D& out_b) {
    auto push_axis = [&](double dx, double dy, double max_dist, int iters) {
        double lo = 0.0;
        double step = std::min(max_dist, 16.0);
        Transform2D ta, tb;
        while (lo + step <= max_dist) {
            if (is_pair_feasible(cde, pair, ax + dx * (lo + step), ay + dy * (lo + step), dtheta, buf, ta, tb)) {
                lo += step;
                step = std::min(step * 2.0, max_dist - lo);
                if (step < 1e-3) break;
            } else {
                break;
            }
        }
        double hi = std::min(max_dist, lo + step);
        if (hi > lo + 1e-3) {
            for (int k = 0; k < iters; ++k) {
                double mid = 0.5 * (lo + hi);
                if (is_pair_feasible(cde, pair, ax + dx * mid, ay + dy * mid, dtheta, buf, ta, tb)) lo = mid;
                else hi = mid;
            }
        }
        ax += dx * lo;
        ay += dy * lo;
    };

    double ydir = gravity_top ? 1.0 : -1.0;
    push_axis(-1.0, 0.0, 220.0, 8);
    push_axis(0.0, ydir, 120.0, 7);
    push_axis(-1.0, 0.0, 80.0, 7);
    is_pair_feasible(cde, pair, ax, ay, dtheta, buf, out_a, out_b);
}

bool find_bl_single(
    const CDE& cde,
    int type_idx,
    double x_hint_start,
    bool gravity_top,
    bool prefer_strip_eff,
    const std::vector<Pt>* pocket_pts,
    const std::vector<double>* y_top_edges,
    const std::vector<double>* y_bot_edges,
    EvalBuffer& buf,
    Transform2D& best_tf,
    double& best_max_x) {
    const auto& pp = cde.protos[type_idx];
    if (pp.smart_angles.empty()) return false;

    bool found = false;
    best_max_x = cde.L + 1.0;
    double best_score = std::numeric_limits<double>::infinity();
    const double m = cde.bound_margin + 1e-4;

    // Build orientation list (optionally restricted/sorted by 1D strip height efficiency!)
    struct AngItem { double th; AABB loc; double eta; };
    std::vector<AngItem> angs;
    int num_ang = std::min<int>(6, static_cast<int>(pp.smart_angles.size()));
    for (int ai = 0; ai < num_ang; ++ai) {
        double th = pp.smart_angles[ai];
        AABB loc = rotated_local_aabb(pp, th, cde.use_outer);
        if (loc.height() > cde.W - 2.0 * m || loc.width() > cde.L - 2.0 * m) continue;
        int rows = std::max(1, static_cast<int>(std::floor((cde.W + cde.g_eff) / (loc.height() + cde.g_eff))));
        double eta = static_cast<double>(rows) / (loc.width() + cde.g_eff);
        angs.push_back({th, loc, eta});
    }
    if (angs.empty()) return false;
    if (prefer_strip_eff && angs.size() > 2) {
        std::sort(angs.begin(), angs.end(), [](const AngItem& a, const AngItem& b) {
            return a.eta > b.eta;
        });
    }

    // 1. Pocket-first probing for small pieces
    if (pocket_pts && !pocket_pts->empty() && pp.area < 28000.0) {
        int max_a = std::min<int>(4, static_cast<int>(angs.size()));
        for (const Pt& p : *pocket_pts) {
            if (p.x >= best_max_x) continue;
            for (int ai = 0; ai < max_a; ++ai) {
                Transform2D cand{p.x, p.y, angs[ai].th};
                if (cde.is_feasible(type_idx, cand, -1, buf)) {
                    Transform2D ref = refine_bl_single(cde, type_idx, cand, gravity_top, buf);
                    double mx = ref.x + angs[ai].loc.max_x;
                    double sc = mx + 0.001 * (gravity_top ? (cde.W - ref.y) : ref.y);
                    if (sc < best_score) {
                        best_score = sc; best_max_x = mx; best_tf = ref; found = true;
                    }
                    break;
                }
            }
        }
    }

    // 2. Orientation & Strip Scan with Exact Contact Y-Levels!
    std::vector<double> y_cands;
    y_cands.reserve(64);
    double max_eta = 0.0;
    for (const auto& a : angs) max_eta = std::max(max_eta, a.eta);

    for (const auto& ai : angs) {
        double th = ai.th;
        const AABB& loc = ai.loc;
        double w = loc.width(), h = loc.height();

        double xmin = -loc.min_x + m;
        double xmax_limit = cde.L - loc.max_x - m;
        double ymin = -loc.min_y + m;
        double ymax = cde.W - loc.max_y - m;
        if (ymin > ymax) continue;

        // Build candidate Y list: uniform grid + exact contact edges of placed corridors!
        y_cands.clear();
        double dy = std::clamp(0.30 * h, 14.0, 52.0);
        int ny_steps = std::max(1, static_cast<int>(std::ceil((ymax - ymin) / dy)));
        for (int iy = 0; iy <= ny_steps; ++iy) {
            double frac = (ny_steps == 0) ? 0.5 : (static_cast<double>(iy) / ny_steps);
            y_cands.push_back(gravity_top ? (ymax - frac * (ymax - ymin)) : (ymin + frac * (ymax - ymin)));
        }
        if (y_top_edges) {
            for (double yt : *y_top_edges) {
                double yc = yt - loc.min_y;
                if (yc >= ymin && yc <= ymax) y_cands.push_back(yc);
            }
        }
        if (y_bot_edges) {
            for (double yb : *y_bot_edges) {
                double yc = yb - loc.max_y;
                if (yc >= ymin && yc <= ymax) y_cands.push_back(yc);
            }
        }
        // Deduplicate within 6mm
        std::sort(y_cands.begin(), y_cands.end());
        size_t kw = 0;
        for (double yv : y_cands) {
            if (kw == 0 || yv - y_cands[kw - 1] >= 6.0) y_cands[kw++] = yv;
        }
        y_cands.resize(kw);
        if (gravity_top) std::reverse(y_cands.begin(), y_cands.end());

        // Strip-efficiency penalty so preferred height-optimal orientation wins ties & slight overhang!
        double eff_penalty = 0.0;
        if (prefer_strip_eff && max_eta > 1e-9 && ai.eta < 0.96 * max_eta) {
            eff_penalty = 0.45 * w;
        }

        double dx = std::clamp(0.32 * w, 16.0, 70.0);
        double x0 = std::max(xmin, x_hint_start - loc.min_x);
        if (x0 > xmax_limit) x0 = xmin;

        for (double y : y_cands) {
            double cur_xmax = std::min(xmax_limit, best_score - eff_penalty - loc.max_x - 0.1);
            if (cur_xmax < xmin) break;

            double x = std::min(x0, cur_xmax);
            bool row_hit = false;
            for (; x <= cur_xmax + 1e-6; x += dx) {
                if (x > cur_xmax) x = cur_xmax;
                Transform2D cand{x, y, th};
                if (cde.is_feasible(type_idx, cand, -1, buf)) {
                    Transform2D ref = refine_bl_single(cde, type_idx, cand, gravity_top, buf);
                    double mx = ref.x + loc.max_x;
                    double sc = mx + eff_penalty + 0.001 * (gravity_top ? (cde.W - ref.y) : ref.y);
                    if (sc < best_score) {
                        best_score = sc; best_max_x = mx; best_tf = ref; found = true;
                    }
                    row_hit = true;
                    break;
                }
                if (x >= cur_xmax - 1e-6) break;
            }
            if (!row_hit && x0 > xmin + dx && !found) {
                for (double xb = xmin; xb < x0; xb += dx * 1.5) {
                    if (xb > cur_xmax) break;
                    Transform2D cand{xb, y, th};
                    if (cde.is_feasible(type_idx, cand, -1, buf)) {
                        Transform2D ref = refine_bl_single(cde, type_idx, cand, gravity_top, buf);
                        double mx = ref.x + loc.max_x;
                        double sc = mx + eff_penalty + 0.001 * (gravity_top ? (cde.W - ref.y) : ref.y);
                        if (sc < best_score) {
                            best_score = sc; best_max_x = mx; best_tf = ref; found = true;
                        }
                        break;
                    }
                }
            }
        }
    }
    return found;
}

bool find_bl_pair(
    const CDE& cde,
    const PairProto& pair,
    double x_hint_start,
    bool gravity_top,
    bool prefer_strip_eff,
    const std::vector<double>* y_top_edges,
    const std::vector<double>* y_bot_edges,
    EvalBuffer& buf,
    Transform2D& best_a,
    Transform2D& best_b,
    double& best_max_x) {
    if (!pair.valid) return false;
    const auto& pp = cde.protos[pair.type_idx];
    bool found = false;
    best_max_x = cde.L + 1.0;
    double best_score = std::numeric_limits<double>::infinity();
    const double m = cde.bound_margin + 1e-4;

    const auto& ang_list = prefer_strip_eff ? pair.strip_eff_angles : pair.pair_angles;
    // In strip_eff mode, prioritize top-2 orientations (same orientation and its 180-deg twin!)
    size_t max_ang = (prefer_strip_eff && ang_list.size() > 2) ? 2 : ang_list.size();

    std::vector<double> y_cands;
    y_cands.reserve(64);

    for (size_t idx = 0; idx < max_ang; ++idx) {
        double dth = ang_list[idx];
        double ta = wrap_angle(pair.base_theta + dth);
        double tb = wrap_angle(pair.base_theta + kPi + dth);
        double cs = std::cos(dth), sn = std::sin(dth);
        Pt rb{cs * pair.rel_b.x - sn * pair.rel_b.y, sn * pair.rel_b.x + cs * pair.rel_b.y};

        AABB loc = rotated_local_aabb(pp, ta, cde.use_outer);
        AABB locb = rotated_local_aabb(pp, tb, cde.use_outer);
        locb.min_x += rb.x; locb.max_x += rb.x;
        locb.min_y += rb.y; locb.max_y += rb.y;
        loc.expand(locb);

        double w = loc.width(), h = loc.height();
        if (h > cde.W - 2.0 * m || w > cde.L - 2.0 * m) continue;

        double xmin = -loc.min_x + m;
        double xmax_limit = cde.L - loc.max_x - m;
        double ymin = -loc.min_y + m;
        double ymax = cde.W - loc.max_y - m;
        if (ymin > ymax) continue;

        y_cands.clear();
        double dy = std::clamp(0.28 * h, 18.0, 58.0);
        int ny_steps = std::max(1, static_cast<int>(std::ceil((ymax - ymin) / dy)));
        for (int iy = 0; iy <= ny_steps; ++iy) {
            double frac = (ny_steps == 0) ? 0.5 : (static_cast<double>(iy) / ny_steps);
            y_cands.push_back(gravity_top ? (ymax - frac * (ymax - ymin)) : (ymin + frac * (ymax - ymin)));
        }
        if (y_top_edges) {
            for (double yt : *y_top_edges) {
                double yc = yt - loc.min_y;
                if (yc >= ymin && yc <= ymax) y_cands.push_back(yc);
            }
        }
        if (y_bot_edges) {
            for (double yb : *y_bot_edges) {
                double yc = yb - loc.max_y;
                if (yc >= ymin && yc <= ymax) y_cands.push_back(yc);
            }
        }
        std::sort(y_cands.begin(), y_cands.end());
        size_t kw = 0;
        for (double yv : y_cands) {
            if (kw == 0 || yv - y_cands[kw - 1] >= 8.0) y_cands[kw++] = yv;
        }
        y_cands.resize(kw);
        if (gravity_top) std::reverse(y_cands.begin(), y_cands.end());

        double dx = std::clamp(0.30 * w, 20.0, 75.0);
        double x0 = std::max(xmin, x_hint_start - loc.min_x);
        if (x0 > xmax_limit) x0 = xmin;

        for (double y : y_cands) {
            double cur_xmax = std::min(xmax_limit, best_max_x - loc.max_x - 0.1);
            if (cur_xmax < xmin) break;

            double x = std::min(x0, cur_xmax);
            Transform2D ca, cb;
            for (; x <= cur_xmax + 1e-6; x += dx) {
                if (x > cur_xmax) x = cur_xmax;
                if (is_pair_feasible(cde, pair, x, y, dth, buf, ca, cb)) {
                    double rx = x, ry = y;
                    refine_bl_pair(cde, pair, rx, ry, dth, gravity_top, buf, ca, cb);
                    double mx = rx + loc.max_x;
                    double sc = mx + 0.001 * (gravity_top ? (cde.W - ry) : ry);
                    if (sc < best_score) {
                        best_score = sc; best_max_x = mx; best_a = ca; best_b = cb; found = true;
                    }
                    break;
                }
                if (x >= cur_xmax - 1e-6) break;
            }
        }
    }
    return found;
}

bool run_constructive_batch(
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    double L_limit,
    double W,
    int n_target,
    int batch_size,
    bool use_pairs,
    bool alt_gravity,
    bool prefer_strip_eff,
    bool use_outer,
    OrderMode order_mode,
    const Timer& timer,
    std::vector<ItemSpecTF>& out_items,
    double& out_max_x) {
    out_items.clear();
    out_max_x = 0.0;
    if (n_target <= 0) return true;

    CDE cde;
    cde.init(protos, L_limit, W, false, use_outer, kDefaultGapEff);
    EvalBuffer buf;

    const int T = static_cast<int>(protos.size());
    std::vector<int> type_order = make_type_order(protos, order_mode);
    double max_area = 0.0;
    for (const auto& pp : protos) max_area = std::max(max_area, pp.area);

    std::vector<double> type_hint_x(T, 0.0);
    std::vector<double> y_top, y_bot;
    int placed_count = 0;

    for (int done_sets = 0; done_sets < n_target; ) {
        if (timer.past_reserve(2.0)) return false;
        int cur_batch = std::min(batch_size, n_target - done_sets);
        std::vector<Pt> pockets;
        bool pockets_built = false;

        for (int tid : type_order) {
            if (timer.past_reserve(2.0)) return false;
            int rem = cur_batch * protos[tid].quantity;
            bool is_small = (protos[tid].area < 0.22 * max_area);
            bool is_medium_narrow = (!is_small && protos[tid].calipers.obb_wid < 180.0);
            if (is_small && !pockets_built) {
                pockets = build_pocket_candidates(cde);
                pockets_built = true;
            }
            // Refresh exact contact Y edges once per piece type (catches horizontal corridors!)
            collect_contact_y_edges(cde, y_top, y_bot);

            // Corridor Backfill: for medium/narrow types (like green strips in set_000000!),
            // check if singles fit inside earlier horizontal corridors BEFORE placing pairs on the far right!
            if (use_pairs && pairs[tid].valid && is_medium_narrow && out_max_x > 800.0) {
                while (rem > 0) {
                    Transform2D tf;
                    double smx = 0.0;
                    if (find_bl_single(cde, tid, 0.0, false, false, &pockets, &y_top, &y_bot, buf, tf, smx) &&
                        smx < out_max_x - 20.0) {
                        cde.add_item(tid, tf);
                        rem--;
                        placed_count++;
                    } else {
                        break;
                    }
                }
            }

            if (use_pairs && pairs[tid].valid) {
                while (rem >= 2) {
                    bool gtop = alt_gravity ? ((placed_count & 1) != 0) : false;
                    Transform2D ta, tb;
                    double mx = 0.0;
                    double hint = std::max(0.0, type_hint_x[tid] - 250.0);
                    if (!find_bl_pair(cde, pairs[tid], hint, gtop, prefer_strip_eff, &y_top, &y_bot, buf, ta, tb, mx)) {
                        if (!(hint > 1.0 && find_bl_pair(cde, pairs[tid], 0.0, gtop, prefer_strip_eff, &y_top, &y_bot, buf, ta, tb, mx))) {
                            break;
                        }
                    }
                    int ida = cde.add_item(tid, ta);
                    int idb = cde.add_item(tid, tb);
                    double pmax = std::max(cde.items[ida].aabb.max_x, cde.items[idb].aabb.max_x);
                    if (pmax > out_max_x) out_max_x = pmax;
                    type_hint_x[tid] = std::min(cde.items[ida].aabb.min_x, cde.items[idb].aabb.min_x);
                    rem -= 2;
                    placed_count++;
                }
            }

            while (rem > 0) {
                bool gtop = alt_gravity ? ((placed_count & 1) != 0) : false;
                Transform2D tf;
                double mx = 0.0;
                double hint = is_small ? 0.0 : std::max(0.0, type_hint_x[tid] - 300.0);
                bool ok = find_bl_single(cde, tid, hint, gtop, prefer_strip_eff && !is_small,
                                         is_small ? &pockets : nullptr, &y_top, &y_bot, buf, tf, mx);
                if (!ok && hint > 1.0) {
                    ok = find_bl_single(cde, tid, 0.0, gtop, false,
                                        is_small ? &pockets : nullptr, &y_top, &y_bot, buf, tf, mx);
                }
                if (!ok) return false;
                int id = cde.add_item(tid, tf);
                if (cde.items[id].aabb.max_x > out_max_x) out_max_x = cde.items[id].aabb.max_x;
                if (!is_small) type_hint_x[tid] = cde.items[id].aabb.min_x;
                rem--;
                placed_count++;
            }
        }
        done_sets += cur_batch;
    }

    out_max_x = compact_left_feasible(cde, 2);

    out_items.reserve(cde.items.size());
    for (const auto& it : cde.items) {
        if (it.active) out_items.push_back({it.type_idx, it.tf});
    }
    return true;
}

int greedy_append_sets(
    CDE& cde,
    const std::vector<PairProto>& pairs,
    int max_extra,
    const Timer& timer,
    double& out_max_x) {
    EvalBuffer buf;
    std::vector<int> type_order = make_type_order(cde.protos, OrderMode::AREA_DESC);
    double max_area = cde.protos[type_order[0]].area;
    std::vector<double> y_top, y_bot;

    int added_sets = 0;
    for (int s = 0; s < max_extra; ++s) {
        if (timer.past_reserve(2.0)) break;
        std::vector<int> added_ids;
        bool set_ok = true;
        std::vector<Pt> pockets = build_pocket_candidates(cde);
        collect_contact_y_edges(cde, y_top, y_bot);

        for (int tid : type_order) {
            if (timer.past_reserve(2.0)) { set_ok = false; break; }
            int rem = cde.protos[tid].quantity;
            bool is_small = (cde.protos[tid].area < 0.22 * max_area);
            if (pairs[tid].valid) {
                while (rem >= 2) {
                    Transform2D ta, tb; double mx = 0.0;
                    if (!find_bl_pair(cde, pairs[tid], 0.0, false, false, &y_top, &y_bot, buf, ta, tb, mx)) break;
                    added_ids.push_back(cde.add_item(tid, ta));
                    added_ids.push_back(cde.add_item(tid, tb));
                    rem -= 2;
                }
            }
            while (rem > 0) {
                Transform2D tf; double mx = 0.0;
                if (!find_bl_single(cde, tid, 0.0, (rem & 1) != 0, false,
                                    is_small ? &pockets : nullptr, &y_top, &y_bot, buf, tf, mx)) {
                    set_ok = false; break;
                }
                added_ids.push_back(cde.add_item(tid, tf));
                rem--;
            }
            if (!set_ok) break;
        }
        if (set_ok) {
            added_sets++;
        } else {
            for (int id : added_ids) cde.remove_item(id);
            break;
        }
    }

    out_max_x = 0.0;
    for (const auto& it : cde.items) {
        if (it.active && it.aabb.max_x > out_max_x) out_max_x = it.aabb.max_x;
    }
    return added_sets;
}

// ============================================================================
// Core Separation Engine V3: Uncapped Sparrow GLS + Top-2 Refine + Cached ACD
// + SE(2) Gap-Normal + Blocking-Neighbor Slack Nudge + Online ALNS
// ============================================================================
struct SeparationEngine {
    CDE& cde;
    FastRNG& rng;
    int N = 0;

    std::vector<std::vector<CDE::NeighborHit>> adj;
    std::vector<double> item_u_loss;
    std::vector<double> pair_weights;
    double total_u_loss = 0.0;
    int colliding_edges = 0;

    EvalBuffer buf;
    std::vector<CDE::NeighborHit> tmp_hits;
    double op_weight[4] = {1.0, 1.0, 1.0, 1.0};

    SeparationEngine(CDE& cde_, FastRNG& rng_) : cde(cde_), rng(rng_) {
        rebuild_graph(true);
    }

    void rebuild_graph(bool reset_weights) {
        N = static_cast<int>(cde.items.size());
        adj.assign(N, {});
        item_u_loss.assign(N, 0.0);
        if (reset_weights || static_cast<int>(pair_weights.size()) != N * N) {
            pair_weights.assign(static_cast<size_t>(N) * N, 1.0);
        }
        total_u_loss = 0.0;
        colliding_edges = 0;

        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active) continue;
            cde.query_collisions(cde.items[i].type_idx, cde.items[i].tf, i, buf, tmp_hits);
            for (const auto& h : tmp_hits) {
                adj[i].push_back(h);
                item_u_loss[i] += h.info.severity;
                if (i < h.other_id) {
                    total_u_loss += h.info.severity;
                    colliding_edges++;
                }
            }
        }
    }

    void commit_move(int i, Transform2D new_tf) {
        for (const auto& h : adj[i]) {
            int j = h.other_id;
            auto& aj = adj[j];
            for (size_t k = 0; k < aj.size(); ++k) {
                if (aj[k].other_id == i) {
                    item_u_loss[j] = std::max(0.0, item_u_loss[j] - aj[k].info.severity);
                    aj[k] = aj.back();
                    aj.pop_back();
                    break;
                }
            }
            total_u_loss = std::max(0.0, total_u_loss - h.info.severity);
            colliding_edges = std::max(0, colliding_edges - 1);
        }
        adj[i].clear();
        item_u_loss[i] = 0.0;

        cde.move_item(i, new_tf);

        cde.query_collisions(cde.items[i].type_idx, cde.items[i].tf, i, buf, tmp_hits);
        for (const auto& h : tmp_hits) {
            int j = h.other_id;
            adj[i].push_back(h);
            item_u_loss[i] += h.info.severity;
            CDE::NeighborHit rev = h;
            rev.other_id = i;
            rev.info.push_dir = {-h.info.push_dir.x, -h.info.push_dir.y};
            adj[j].push_back(rev);
            item_u_loss[j] += h.info.severity;
            total_u_loss += h.info.severity;
            colliding_edges++;
        }
    }

    double current_weighted_loss(int i) const {
        double wl = 0.0;
        const size_t row = static_cast<size_t>(i) * N;
        for (const auto& h : adj[i]) {
            wl += pair_weights[row + h.other_id] * h.info.severity;
        }
        return wl;
    }

    double project_valid_angle(int type_idx, double th) const {
        const auto& pp = cde.protos[type_idx];
        if (pp.is_circle) return 0.0;
        th = wrap_angle(th);
        if (angle_in_intervals(th, pp.valid_angles)) return th;
        double best_a = pp.smart_angles.empty() ? th : pp.smart_angles[0];
        double best_d = 1e9;
        for (const auto& iv : pp.valid_angles) {
            for (double cand : {iv.lo, iv.hi}) {
                double w = wrap_angle(cand);
                double d = std::fabs(th - w);
                d = std::min(d, kTwoPi - d);
                if (d < best_d) { best_d = d; best_a = w; }
            }
        }
        return best_a;
    }

    void compute_se2_push(
        int i, Transform2D tf, const std::vector<CDE::NeighborHit>& hits,
        Pt& out_dir, double& out_torque_sign) const {
        Pt net{0.0, 0.0};
        double torque = 0.0;
        const size_t row = static_cast<size_t>(i) * N;
        Pt center{tf.x, tf.y};
        for (const auto& h : hits) {
            if (!h.info.has_normal) continue;
            double w = pair_weights[row + h.other_id] * (h.info.severity + 1.0);
            net.x += w * h.info.push_dir.x;
            net.y += w * h.info.push_dir.y;
            Pt r = h.info.contact_a - center;
            torque += w * cross(r, h.info.push_dir);
        }
        double len = std::hypot(net.x, net.y);
        if (len > 1e-12) out_dir = {net.x / len, net.y / len};
        else out_dir = {0.0, 0.0};
        out_torque_sign = (torque > 1e-6) ? 1.0 : ((torque < -1e-6) ? -1.0 : 0.0);
    }

    bool nudge_neighbor_for_slack(int nb_id, Pt away_dir) {
        if (!adj[nb_id].empty()) return false;
        const auto& it = cde.items[nb_id];
        const int tid = it.type_idx;
        Transform2D orig = it.tf;
        Pt dirs[3] = {away_dir, {-1.0, 0.0}, {away_dir.x, -away_dir.y}};
        for (const Pt& d : dirs) {
            double len = std::hypot(d.x, d.y);
            if (len < 0.2) continue;
            Pt u{d.x / len, d.y / len};
            double lo = 0.0;
            for (double step : {60.0, 25.0, 10.0, 3.0}) {
                Transform2D cand{orig.x + u.x * (lo + step), orig.y + u.y * (lo + step), orig.theta};
                if (cde.is_feasible(tid, cand, nb_id, buf)) lo += step;
            }
            if (lo >= 2.5) {
                commit_move(nb_id, {orig.x + u.x * lo, orig.y + u.y * lo, orig.theta});
                return true;
            }
        }
        return false;
    }

    Transform2D refine_acd_se2(
        int i, Transform2D tf, double& cur_wloss, double& cur_uloss, int max_steps = 12) {
        const auto& pp = cde.protos[cde.items[i].type_idx];
        double step_xy = std::clamp(0.16 * pp.calipers.d_feret, 12.0, 65.0);
        double step_th = pp.is_circle ? 0.0 : 0.14;
        std::vector<CDE::NeighborHit> local_hits;
        bool hits_dirty = true;

        for (int it = 0; it < max_steps && cur_wloss > 0.0; ++it) {
            bool improved = false;

            if (hits_dirty) {
                cde.evaluate_move_loss(i, tf, buf, pair_weights, N, nullptr, &local_hits);
                hits_dirty = false;
            }

            if (!local_hits.empty()) {
                Pt dir;
                double tsign = 0.0;
                compute_se2_push(i, tf, local_hits, dir, tsign);
                if (std::hypot(dir.x, dir.y) > 0.5) {
                    for (double scale : {1.0, 0.35, 2.2}) {
                        Transform2D cand = tf;
                        cand.x += dir.x * step_xy * scale;
                        cand.y += dir.y * step_xy * scale;
                        if (!pp.is_circle && tsign != 0.0) {
                            cand.theta = project_valid_angle(pp.type_idx, cand.theta + tsign * step_th * 0.5 * scale);
                        }
                        if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                        double ul = 0.0;
                        double wl = cde.evaluate_move_loss(i, cand, buf, pair_weights, N, &ul);
                        if (wl < cur_wloss - 1e-9 || (wl == cur_wloss && ul < cur_uloss - 1e-9)) {
                            tf = cand; cur_wloss = wl; cur_uloss = ul;
                            improved = true; hits_dirty = true;
                            if (cur_wloss == 0.0) return tf;
                            break;
                        }
                    }
                }
            }

            static constexpr double cdirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (int d = 0; d < 4; ++d) {
                Transform2D cand = tf;
                cand.x += cdirs[d][0] * step_xy;
                cand.y += cdirs[d][1] * step_xy;
                if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                double ul = 0.0;
                double wl = cde.evaluate_move_loss(i, cand, buf, pair_weights, N, &ul);
                if (wl < cur_wloss - 1e-9 || (wl == cur_wloss && ul < cur_uloss - 1e-9)) {
                    tf = cand; cur_wloss = wl; cur_uloss = ul;
                    improved = true; hits_dirty = true;
                    if (cur_wloss == 0.0) return tf;
                }
            }

            if (!pp.is_circle && step_th > 1e-4) {
                for (double sgn : {1.0, -1.0}) {
                    Transform2D cand = tf;
                    cand.theta = project_valid_angle(pp.type_idx, cand.theta + sgn * step_th);
                    if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                    double ul = 0.0;
                    double wl = cde.evaluate_move_loss(i, cand, buf, pair_weights, N, &ul);
                    if (wl < cur_wloss - 1e-9 || (wl == cur_wloss && ul < cur_uloss - 1e-9)) {
                        tf = cand; cur_wloss = wl; cur_uloss = ul;
                        improved = true; hits_dirty = true;
                        if (cur_wloss == 0.0) return tf;
                    }
                }
            }

            if (!improved) {
                step_xy *= 0.45;
                step_th *= 0.45;
                if (step_xy < 0.08 && step_th < 0.0005) break;
            }
        }
        return tf;
    }

    // Track BOTH best local/SE(2) candidate AND best diverse candidate, refine BOTH with ACD!
    bool search_and_move_item(int i, double win_x0, double win_x1, int n_foc, int n_div) {
        const auto& it = cde.items[i];
        const auto& pp = cde.protos[it.type_idx];
        Transform2D orig_tf = it.tf;
        double orig_wl = current_weighted_loss(i);
        double orig_ul = item_u_loss[i];

        Transform2D loc_tf = orig_tf;
        double loc_wl = orig_wl;
        double loc_ul = orig_ul;

        auto try_loc = [&](Transform2D cand) {
            if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) return;
            double ul = 0.0;
            double wl = cde.evaluate_move_loss(i, cand, buf, pair_weights, N, &ul);
            if (wl < loc_wl - 1e-9 || (wl == loc_wl && ul < loc_ul - 1e-9)) {
                loc_wl = wl; loc_ul = ul; loc_tf = cand;
            }
        };

        // 1. SE(2) Gap-Normal kicks + 180/±90 flip escapes
        if (!adj[i].empty()) {
            Pt dir;
            double tsign = 0.0;
            compute_se2_push(i, orig_tf, adj[i], dir, tsign);
            if (std::hypot(dir.x, dir.y) > 0.5) {
                for (double dist_step : {2.0, 8.0, 22.0, 60.0, 140.0}) {
                    Transform2D c = orig_tf;
                    c.x += dir.x * dist_step;
                    c.y += dir.y * dist_step;
                    if (!pp.is_circle && tsign != 0.0) {
                        c.theta = project_valid_angle(pp.type_idx, c.theta + tsign * 0.08);
                    }
                    try_loc(c);
                    if (loc_wl == 0.0) break;
                }
            }
            if (loc_wl > 0.0 && !pp.is_circle) {
                for (double dth : {kPi, 0.5 * kPi, -0.5 * kPi}) {
                    Transform2D c = orig_tf;
                    c.theta = project_valid_angle(pp.type_idx, c.theta + dth);
                    try_loc(c);
                    if (loc_wl == 0.0) break;
                }
            }
        }

        // 2. Multi-scale Focused Local Sampling
        if (loc_wl > 0.0) {
            const double scales_xy[4] = {180.0, 55.0, 16.0, 3.5};
            const double scales_th[4] = {0.50, 0.16, 0.04, 0.008};
            for (int k = 0; k < n_foc; ++k) {
                int sc = k & 3;
                Transform2D c = orig_tf;
                c.x += rng.normal() * scales_xy[sc];
                c.y += rng.normal() * scales_xy[sc];
                if (!pp.is_circle) {
                    if ((k % 4) == 0 && !pp.smart_angles.empty()) {
                        c.theta = pp.smart_angles[rng.randint(static_cast<int>(pp.smart_angles.size()))];
                    } else {
                        c.theta = project_valid_angle(pp.type_idx, c.theta + rng.normal() * scales_th[sc]);
                    }
                }
                try_loc(c);
                if (loc_wl == 0.0) break;
            }
        }

        // 3. Separate Diverse Candidate Pool (so a promising distant pocket STILL gets ACD refinement!)
        Transform2D div_tf = orig_tf;
        double div_wl = std::numeric_limits<double>::infinity();
        double div_ul = std::numeric_limits<double>::infinity();

        if (loc_wl > 0.0) {
            for (int k = 0; k < n_div; ++k) {
                Transform2D c;
                if (cde.periodic) {
                    c.x = rng.uniform(0.0, cde.L);
                } else {
                    c.x = (rng.u01() < 0.65) ? rng.uniform(win_x0, win_x1) : rng.uniform(0.0, cde.L);
                }
                c.y = rng.uniform(0.0, cde.W);
                if (!pp.is_circle) {
                    if (rng.u01() < 0.72 && !pp.smart_angles.empty()) {
                        c.theta = pp.smart_angles[rng.randint(static_cast<int>(pp.smart_angles.size()))];
                    } else {
                        const auto& iv = pp.valid_angles[rng.randint(static_cast<int>(pp.valid_angles.size()))];
                        c.theta = wrap_angle(rng.uniform(iv.lo, iv.hi));
                    }
                }
                if (!cde.clamp_to_container(pp.type_idx, c, buf.item)) continue;
                double ul = 0.0;
                double wl = cde.evaluate_move_loss(i, c, buf, pair_weights, N, &ul);
                if (wl < div_wl - 1e-9 || (wl == div_wl && ul < div_ul - 1e-9)) {
                    div_wl = wl; div_ul = ul; div_tf = c;
                    if (div_wl == 0.0) break;
                }
            }
        }

        // 4. Lightweight Cached ACD + SE(2) polish (5 steps -> 3x more GLS strikes/sec!)
        if (loc_wl > 0.0 && loc_wl < std::numeric_limits<double>::infinity()) {
            loc_tf = refine_acd_se2(i, loc_tf, loc_wl, loc_ul, 5);
        }
        if (loc_wl > 0.0 && div_wl > 0.0 && div_wl < loc_wl * 1.15) {
            div_tf = refine_acd_se2(i, div_tf, div_wl, div_ul, 5);
        }

        Transform2D best_tf = loc_tf;
        double best_wl = loc_wl;
        double best_ul = loc_ul;
        if (div_wl < best_wl - 1e-9 || (div_wl == best_wl && div_ul < best_ul - 1e-9)) {
            best_tf = div_tf; best_wl = div_wl; best_ul = div_ul;
        }

        if (best_wl < orig_wl - 1e-9 || (best_wl == orig_wl && best_ul < orig_ul - 1e-9)) {
            commit_move(i, best_tf);
            return true;
        }
        return false;
    }

    int apply_alns_perturbation(double win_x0, double win_x1) {
        int worst_i = -1;
        double worst_l = -1.0;
        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active || adj[i].empty()) continue;
            double wl = current_weighted_loss(i);
            if (wl > worst_l) { worst_l = wl; worst_i = i; }
        }
        if (worst_i < 0) return -1;

        double sum_w = op_weight[0] + op_weight[1] + op_weight[2] + op_weight[3];
        double r = rng.uniform(0.0, sum_w);
        int op = 0;
        for (int k = 0; k < 4; ++k) {
            r -= op_weight[k];
            if (r <= 0.0) { op = k; break; }
        }

        std::vector<int> nbrs;
        if (op == 0) {
            int partner = -1;
            for (int tries = 0; tries < 24; ++tries) {
                int j = rng.randint(N);
                if (j != worst_i && cde.items[j].active) {
                    partner = j;
                    if (cde.items[j].type_idx != cde.items[worst_i].type_idx) break;
                }
            }
            if (partner >= 0) {
                Transform2D ti = cde.items[worst_i].tf;
                Transform2D tj = cde.items[partner].tf;
                Transform2D new_i{tj.x, tj.y, ti.theta};
                Transform2D new_j{ti.x, ti.y, tj.theta};
                if (cde.clamp_to_container(cde.items[worst_i].type_idx, new_i, buf.item) &&
                    cde.clamp_to_container(cde.items[partner].type_idx, new_j, buf.item)) {
                    commit_move(worst_i, new_i);
                    commit_move(partner, new_j);
                    search_and_move_item(worst_i, win_x0, win_x1, 14, 10);
                    search_and_move_item(partner, win_x0, win_x1, 14, 10);
                }
            }
        } else if (op == 1) {
            cde.query_neighbors_within_radius(worst_i, 200.0, buf, nbrs);
            std::vector<int> cluster;
            cluster.push_back(worst_i);
            for (int j : nbrs) {
                if (static_cast<int>(cluster.size()) >= 8) break;
                cluster.push_back(j);
            }
            std::sort(cluster.begin(), cluster.end(), [&](int a, int b) {
                return cde.protos[cde.items[a].type_idx].area > cde.protos[cde.items[b].type_idx].area;
            });
            for (int id : cluster) cde.remove_item(id);
            rebuild_graph(false);
            for (int id : cluster) {
                const auto& pp = cde.protos[cde.items[id].type_idx];
                Transform2D best_tf = cde.items[id].tf;
                cde.clamp_to_container(pp.type_idx, best_tf, buf.item);
                double best_wl = cde.evaluate_move_loss(id, best_tf, buf, pair_weights, N);
                double cx0 = std::max(0.0, best_tf.x - 450.0);
                double cx1 = std::min(cde.L, best_tf.x + 450.0);
                for (int k = 0; k < 40 && best_wl > 0.0; ++k) {
                    Transform2D cand;
                    cand.x = cde.periodic ? rng.uniform(0.0, cde.L) : rng.uniform(cx0, cx1);
                    cand.y = rng.uniform(0.0, cde.W);
                    cand.theta = pp.smart_angles.empty() ? 0.0 : pp.smart_angles[rng.randint(static_cast<int>(pp.smart_angles.size()))];
                    if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                    double wl = cde.evaluate_move_loss(id, cand, buf, pair_weights, N);
                    if (wl < best_wl) { best_wl = wl; best_tf = cand; }
                }
                double ul = best_wl;
                if (best_wl > 0.0) best_tf = refine_acd_se2(id, best_tf, best_wl, ul, 6);
                commit_move(id, best_tf);
            }
        } else if (op == 2) {
            cde.query_neighbors_within_radius(worst_i, 360.0, buf, nbrs);
            double max_a = 0.0;
            for (const auto& pp : cde.protos) max_a = std::max(max_a, pp.area);
            std::vector<int> smalls;
            for (int j : nbrs) {
                if (cde.protos[cde.items[j].type_idx].area < 0.28 * max_a && static_cast<int>(smalls.size()) < 16) {
                    smalls.push_back(j);
                }
            }
            if (!smalls.empty()) {
                for (int id : smalls) cde.remove_item(id);
                rebuild_graph(false);
                search_and_move_item(worst_i, win_x0, win_x1, 20, 14);
                for (int k = 0; k < 6; ++k) {
                    int ci = -1;
                    for (int idx = 0; idx < N; ++idx) {
                        if (cde.items[idx].active && !adj[idx].empty()) { ci = idx; break; }
                    }
                    if (ci < 0) break;
                    search_and_move_item(ci, win_x0, win_x1, 14, 10);
                }
                for (int id : smalls) {
                    const auto& pp = cde.protos[cde.items[id].type_idx];
                    Transform2D best_tf = cde.items[id].tf;
                    cde.clamp_to_container(pp.type_idx, best_tf, buf.item);
                    double best_wl = cde.evaluate_move_loss(id, best_tf, buf, pair_weights, N);
                    for (int k = 0; k < 44 && best_wl > 0.0; ++k) {
                        Transform2D cand;
                        cand.x = rng.uniform(0.0, cde.L);
                        cand.y = rng.uniform(0.0, cde.W);
                        cand.theta = pp.smart_angles.empty() ? 0.0 : pp.smart_angles[rng.randint(static_cast<int>(pp.smart_angles.size()))];
                        if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                        double wl = cde.evaluate_move_loss(id, cand, buf, pair_weights, N);
                        if (wl < best_wl) { best_wl = wl; best_tf = cand; }
                    }
                    double ul = best_wl;
                    if (best_wl > 0.0) best_tf = refine_acd_se2(id, best_tf, best_wl, ul, 6);
                    commit_move(id, best_tf);
                }
            }
        } else {
            // D4: Evict colliding cluster, pull remaining sheet leftward (if flat), reinsert across whole sheet!
            cde.query_neighbors_within_radius(worst_i, 240.0, buf, nbrs);
            std::vector<int> evict;
            evict.push_back(worst_i);
            for (int j : nbrs) {
                if (!adj[j].empty() && static_cast<int>(evict.size()) < 10) evict.push_back(j);
            }
            for (int j : nbrs) {
                if (adj[j].empty() && static_cast<int>(evict.size()) < 10) evict.push_back(j);
            }
            std::sort(evict.begin(), evict.end(), [&](int a, int b) {
                return cde.protos[cde.items[a].type_idx].area > cde.protos[cde.items[b].type_idx].area;
            });
            for (int id : evict) cde.remove_item(id);
            if (!cde.periodic && colliding_edges <= static_cast<int>(evict.size()) * 2) {
                compact_left_feasible(cde, 1);
            }
            rebuild_graph(false);
            for (int id : evict) {
                const auto& pp = cde.protos[cde.items[id].type_idx];
                Transform2D best_tf = cde.items[id].tf;
                cde.clamp_to_container(pp.type_idx, best_tf, buf.item);
                double best_wl = cde.evaluate_move_loss(id, best_tf, buf, pair_weights, N);
                for (int k = 0; k < 55 && best_wl > 0.0; ++k) {
                    Transform2D cand;
                    cand.x = rng.uniform(0.0, cde.L);
                    cand.y = rng.uniform(0.0, cde.W);
                    cand.theta = pp.smart_angles.empty() ? 0.0 : pp.smart_angles[rng.randint(static_cast<int>(pp.smart_angles.size()))];
                    if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                    double wl = cde.evaluate_move_loss(id, cand, buf, pair_weights, N);
                    if (wl < best_wl) { best_wl = wl; best_tf = cand; }
                }
                double ul = best_wl;
                if (best_wl > 0.0) best_tf = refine_acd_se2(id, best_tf, best_wl, ul, 6);
                commit_move(id, best_tf);
            }
        }
        return op;
    }

    // Time-driven & stall-driven Sparrow GLS Separation (NO artificial low max_strikes ceiling!)
    bool separate(double budget_sec, const Timer& global_timer, int stall_limit = 65) {
        if (colliding_edges == 0) return true;

        auto t_start = Clock::now();
        auto step_expired = [&]() {
            if (global_timer.past_reserve(2.0)) return true;
            double el = std::chrono::duration<double>(Clock::now() - t_start).count();
            return el >= budget_sec;
        };

        struct PoolState {
            double loss;
            std::vector<Transform2D> tfs;
        };
        std::vector<PoolState> pool;
        auto save_snapshot = [&](double loss) {
            std::vector<Transform2D> tfs(N);
            for (int i = 0; i < N; ++i) tfs[i] = cde.items[i].tf;
            pool.push_back({loss, std::move(tfs)});
            std::sort(pool.begin(), pool.end(), [](const PoolState& a, const PoolState& b) {
                return a.loss < b.loss;
            });
            if (pool.size() > 6) pool.resize(6);
        };

        double best_loss = total_u_loss;
        save_snapshot(best_loss);

        int strikes_since_alns = 0;
        int strikes_since_best = 0;
        double window_pad = 350.0;
        std::vector<int> active_list;
        std::vector<int> nbr_tmp;

        for (int strike = 0; strike < 4000; ++strike) {
            if (colliding_edges == 0) return true;
            if (step_expired() || strikes_since_best >= stall_limit) break;

            double min_cx = cde.L, max_cx = 0.0;
            active_list.clear();
            for (int i = 0; i < N; ++i) {
                if (cde.items[i].active && !adj[i].empty()) {
                    active_list.push_back(i);
                    min_cx = std::min(min_cx, cde.items[i].aabb.min_x);
                    max_cx = std::max(max_cx, cde.items[i].aabb.max_x);
                }
            }
            if (active_list.empty()) return true;

            double win_x0 = cde.periodic ? 0.0 : std::max(0.0, min_cx - window_pad);
            double win_x1 = cde.periodic ? cde.L : std::min(cde.L, max_cx + window_pad);

            // Nudge non-colliding blocking neighbors to open slack around jammed collisions!
            if ((strike & 1) == 1) {
                int seed_id = active_list[rng.randint(static_cast<int>(active_list.size()))];
                Pt seed_c{cde.items[seed_id].tf.x, cde.items[seed_id].tf.y};
                cde.query_neighbors_within_radius(seed_id, 160.0, buf, nbr_tmp);
                int nudged = 0;
                for (int nb : nbr_tmp) {
                    if (adj[nb].empty() && nudged < 6) {
                        Pt away{cde.items[nb].tf.x - seed_c.x, cde.items[nb].tf.y - seed_c.y};
                        if (nudge_neighbor_for_slack(nb, away)) nudged++;
                    }
                }
            }

            std::sort(active_list.begin(), active_list.end(), [&](int a, int b) {
                return current_weighted_loss(a) > current_weighted_loss(b);
            });

            int n_foc = (N <= 100) ? 20 : 14;
            int n_div = (N <= 100) ? 16 : 10;

            for (int id : active_list) {
                if (colliding_edges == 0) return true;
                if (step_expired()) break;
                if (adj[id].empty()) continue;
                search_and_move_item(id, win_x0, win_x1, n_foc, n_div);
            }

            if (colliding_edges == 0) return true;

            if (total_u_loss < best_loss * 0.995) {
                best_loss = total_u_loss;
                save_snapshot(best_loss);
                strikes_since_best = 0;
                strikes_since_alns = 0;
            } else {
                strikes_since_best++;
                strikes_since_alns++;
            }

            // Sparrow GLS Weight Update
            double max_sev = 0.0;
            for (int i = 0; i < N; ++i) {
                for (const auto& h : adj[i]) {
                    if (h.info.severity > max_sev) max_sev = h.info.severity;
                }
            }
            if (max_sev > 1e-12) {
                for (int i = 0; i < N; ++i) {
                    const size_t row = static_cast<size_t>(i) * N;
                    for (const auto& h : adj[i]) {
                        int j = h.other_id;
                        if (i < j) {
                            double mult = 1.2 + 0.8 * (h.info.severity / max_sev);
                            double nw = std::min(1e5, pair_weights[row + j] * mult);
                            pair_weights[row + j] = nw;
                            pair_weights[static_cast<size_t>(j) * N + i] = nw;
                        }
                    }
                }
            }
            if ((strike & 3) == 3) {
                for (double& w : pair_weights) {
                    if (w > 1.0) w = std::max(1.0, w * 0.95);
                }
            }

            if (strikes_since_alns >= 8) {
                window_pad = std::min(cde.L, window_pad * 1.8 + 300.0);
                double before_alns = total_u_loss;
                int op = apply_alns_perturbation(win_x0, win_x1);
                if (colliding_edges == 0) {
                    if (op >= 0) op_weight[op] = std::min(8.0, op_weight[op] * 1.4);
                    return true;
                }
                if (op >= 0) {
                    if (total_u_loss < before_alns * 0.95) op_weight[op] = std::min(8.0, op_weight[op] * 1.2);
                    else op_weight[op] = std::max(0.25, op_weight[op] * 0.90);
                }
                if (!pool.empty() && total_u_loss > 2.2 * best_loss) {
                    const auto& snap = pool[rng.randint(static_cast<int>(pool.size()))];
                    for (int i = 0; i < N; ++i) {
                        if (cde.items[i].active) cde.move_item(i, snap.tfs[i]);
                    }
                    rebuild_graph(false);
                }
                strikes_since_alns = 0;
            }
        }
        return (colliding_edges == 0);
    }
};

// ============================================================================
// Strategy B V3: Multi-Start Periodic Cylindrical Tiling + Exact Min-Overhang
// ============================================================================
struct UnrollResult {
    int n_total = 0;
    int M_copies = 0;
    double overhang = 0.0;
    double span = 0.0;
    double cut_s = 0.0;
    double max_x = 0.0;
    std::vector<ItemSpecTF> items;
};

UnrollResult unroll_periodic_items(
    const std::vector<PieceProto>& protos,
    const std::vector<ItemSpecTF>& tile_items,
    double dx,
    int k_sets,
    double L_sheet,
    int forced_M = 0) {
    UnrollResult res;
    if (dx <= 1e-6 || tile_items.empty()) return res;

    struct SpanItem { size_t idx; double a, w, min_x, max_x; };
    std::vector<SpanItem> spans;
    spans.reserve(tile_items.size());
    for (size_t i = 0; i < tile_items.size(); ++i) {
        AABB loc = rotated_local_aabb(protos[tile_items[i].type_idx], tile_items[i].tf.theta, false);
        double min_x = tile_items[i].tf.x + loc.min_x;
        double max_x = tile_items[i].tf.x + loc.max_x;
        double a = std::fmod(min_x, dx);
        if (a < 0.0) a += dx;
        if (a >= dx) a -= dx;
        spans.push_back({i, a, max_x - min_x, min_x, max_x});
    }

    double best_S = std::numeric_limits<double>::infinity();
    double best_s = 0.0;
    for (const auto& cand : spans) {
        double s = cand.a;
        double cur_S = 0.0;
        for (const auto& sp : spans) {
            double rel_a = sp.a - s;
            if (rel_a < -1e-12) rel_a += dx;
            if (rel_a < 0.0) rel_a = 0.0;
            double right = rel_a + sp.w;
            if (right > cur_S) cur_S = right;
        }
        if (cur_S < best_S) { best_S = cur_S; best_s = s; }
    }

    const double pad = 5e-5;
    int M = forced_M;
    if (M <= 0) {
        const double L_usable = L_sheet - 2.0 * pad;
        if (best_S > L_usable) return res;
        M = 1 + static_cast<int>(std::floor((L_usable - best_S) / dx));
    }
    if (M <= 0) return res;

    res.M_copies = M;
    res.n_total = M * k_sets;
    res.span = best_S;
    res.overhang = std::max(0.0, best_S - dx);
    res.cut_s = best_s;
    res.items.reserve(static_cast<size_t>(M) * spans.size());

    double max_x = 0.0;
    for (int m = 0; m < M; ++m) {
        double base_x = pad + m * dx;
        for (const auto& sp : spans) {
            const auto& src = tile_items[sp.idx];
            double rel_a = sp.a - best_s;
            if (rel_a < -1e-12) rel_a += dx;
            if (rel_a < 0.0) rel_a = 0.0;
            double shift_x = (base_x + rel_a) - sp.min_x;
            Transform2D tf = src.tf;
            tf.x += shift_x;
            res.items.push_back({src.type_idx, tf});
            double rx = sp.max_x + shift_x;
            if (rx > max_x) max_x = rx;
        }
    }
    res.max_x = max_x;
    return res;
}

void run_periodic_strategy(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    double A_set,
    int k_sets,
    double budget_sec,
    const Timer& global_timer,
    FastRNG& rng,
    BestSolution& best,
    BestPeriodicTile& best_tile,
    bool verbose) {
    Timer local_t(budget_sec);

    double min_dx_floor = 0.0;
    for (const auto& pp : protos) min_dx_floor += pp.quantity * pp.inflated_area;
    min_dx_floor = (k_sets * min_dx_floor) / prob.W;

    // Multi-start periodic runs (different initial seeds if time remains!)
    for (int run_idx = 0; run_idx < 3 && !local_t.past_reserve(0.5) && !global_timer.past_reserve(2.5); ++run_idx) {
        std::vector<ItemSpecTF> init_items;
        double init_max_x = std::numeric_limits<double>::infinity();
        OrderMode om = (run_idx == 0) ? OrderMode::AREA_DESC : ((run_idx == 1) ? OrderMode::HULL_DESC : OrderMode::LENGTH_DESC);
        bool up = (run_idx != 1);
        for (bool seff : {false, true}) {
            std::vector<ItemSpecTF> c_items;
            double c_mx = 0.0;
            if (run_constructive_batch(protos, pairs, prob.L, prob.W, k_sets, k_sets, up, true, seff, true, om,
                                       global_timer, c_items, c_mx)) {
                if (c_mx < init_max_x) {
                    init_max_x = c_mx;
                    init_items = std::move(c_items);
                }
            }
        }
        if (init_items.empty()) continue;

        double max_item_w = 0.0;
        for (const auto& it : init_items) {
            AABB loc = rotated_local_aabb(protos[it.type_idx], it.tf.theta, true);
            if (loc.width() > max_item_w) max_item_w = loc.width();
        }
        double dx_curr = std::max(init_max_x + kDefaultGapEff + 3.0, max_item_w + kDefaultGapEff + 6.0);

        CDE pcde;
        pcde.init(protos, dx_curr, prob.W, true, true, kDefaultGapEff);
        for (const auto& it : init_items) pcde.add_item(it.type_idx, it.tf);

        auto record_and_unroll = [&]() {
            bool prev_outer = pcde.use_outer;
            if (prev_outer) pcde.set_use_outer(false);

            EvalBuffer eb;
            bool tile_ok = true;
            for (int i = 0; i < static_cast<int>(pcde.items.size()); ++i) {
                if (!pcde.is_feasible(pcde.items[i].type_idx, pcde.items[i].tf, i, eb)) {
                    tile_ok = false; break;
                }
            }
            if (tile_ok) {
                std::vector<ItemSpecTF> tile_vec;
                tile_vec.reserve(pcde.items.size());
                for (const auto& it : pcde.items) if (it.active) tile_vec.push_back({it.type_idx, it.tf});

                double util = (k_sets * A_set) / (pcde.L * prob.W);
                if (!best_tile.valid || util > best_tile.tile_util + 1e-4) {
                    best_tile.valid = true;
                    best_tile.k_sets = k_sets;
                    best_tile.dx = pcde.L;
                    best_tile.tile_util = util;
                    best_tile.items = tile_vec;
                }

                UnrollResult ur = unroll_periodic_items(protos, tile_vec, pcde.L, k_sets, prob.L, 0);
                if (ur.n_total > 0) {
                    CDE flat_cde;
                    flat_cde.init(protos, prob.L, prob.W, false, false, kDefaultGapEff);
                    for (const auto& it : ur.items) flat_cde.add_item(it.type_idx, it.tf);
                    compact_left_feasible(flat_cde, 1);
                    double final_max_x = ur.max_x;
                    int extra = greedy_append_sets(flat_cde, pairs, 4, global_timer, final_max_x);
                    if (extra > 0) final_max_x = compact_left_feasible(flat_cde, 1);
                    std::vector<ItemSpecTF> full_items;
                    full_items.reserve(flat_cde.items.size());
                    for (const auto& it : flat_cde.items) {
                        if (it.active) full_items.push_back({it.type_idx, it.tf});
                    }
                    int n_cand = ur.n_total + extra;
                    std::string tag = "periodic_k" + std::to_string(k_sets) +
                                      (extra > 0 ? ("+tail" + std::to_string(extra)) : "");
                    try_accept_solution(prob, protos, full_items, n_cand, final_max_x, tag, best, verbose);
                }
            }
            if (prev_outer) pcde.set_use_outer(true);
        };

        record_and_unroll();

        double shrink_frac = 0.025;
        int consec_ok = 0;
        int backoffs = 0;

        while (!local_t.past_reserve(0.3) && !global_timer.past_reserve(2.5)) {
            if (dx_curr <= min_dx_floor * 1.003) break;
            if (pcde.use_outer && dx_curr < min_dx_floor * 1.15) pcde.set_use_outer(false);

            std::vector<Transform2D> saved_tfs(pcde.items.size());
            for (size_t i = 0; i < pcde.items.size(); ++i) saved_tfs[i] = pcde.items[i].tf;
            double saved_dx = dx_curr;

            double target_dx = std::max(min_dx_floor * 1.001, dx_curr * (1.0 - shrink_frac));
            double scale = target_dx / dx_curr;

            pcde.set_length(target_dx, true);
            bool all_inside = true;
            EvalBuffer eb;
            for (size_t i = 0; i < pcde.items.size(); ++i) {
                Transform2D tf = saved_tfs[i];
                tf.x *= scale;
                if (!pcde.clamp_to_container(pcde.items[i].type_idx, tf, eb.item)) {
                    const auto& pp = protos[pcde.items[i].type_idx];
                    bool fixed = false;
                    for (double ang : pp.smart_angles) {
                        Transform2D c{tf.x, tf.y, ang};
                        if (pcde.clamp_to_container(pp.type_idx, c, eb.item)) {
                            tf = c; fixed = true; break;
                        }
                    }
                    if (!fixed) { all_inside = false; break; }
                }
                pcde.move_item(static_cast<int>(i), tf);
            }

            bool ok = false;
            if (all_inside) {
                SeparationEngine sep(pcde, rng);
                double step_budget = std::clamp(local_t.remaining() * 0.30, 0.5, 2.8);
                ok = sep.separate(step_budget, global_timer, 55);
            }

            if (ok) {
                dx_curr = target_dx;
                backoffs = 0;
                consec_ok++;
                if (consec_ok >= 2) {
                    shrink_frac = std::min(0.020, shrink_frac * 1.25);
                    consec_ok = 0;
                }
                if (verbose) {
                    double tile_util = (k_sets * A_set) / (dx_curr * prob.W);
                    std::cerr << "  [CYL k=" << k_sets << " r=" << run_idx << "] dx=" << std::fixed
                              << std::setprecision(1) << dx_curr << " tile_util=" << std::setprecision(2)
                              << (tile_util * 100.0) << "% (t=" << global_timer.elapsed() << "s)\n";
                }
                record_and_unroll();
            } else {
                pcde.set_length(saved_dx, true);
                for (size_t i = 0; i < saved_tfs.size(); ++i) pcde.move_item(static_cast<int>(i), saved_tfs[i]);
                shrink_frac *= 0.5;
                consec_ok = 0;
                backoffs++;
                if (shrink_frac < 0.0012 || backoffs >= 5) {
                    if (pcde.use_outer) {
                        pcde.set_use_outer(false);
                        shrink_frac = 0.008;
                        backoffs = 0;
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Phase 2 V3: 3-Way Seed Race + Smooth Adaptive Shrinking + Uncapped GLS
// ============================================================================
bool try_push_plus_one(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const BestPeriodicTile& best_tile,
    BestSolution& best,
    const Timer& global_timer,
    FastRNG& rng,
    bool verbose,
    int attempt_idx) {
    const int n_try = best.n + 1;
    double L_ext = std::max(prob.L + 2800.0, best.max_x + 2800.0);

    std::vector<ItemSpecTF> best_seed;
    double best_L = std::numeric_limits<double>::infinity();
    std::string seed_tag = "append";

    // On attempt 0, race all 3 initializations; on subsequent attempts, diversify starting seed!
    bool try_init1 = (attempt_idx == 0 || attempt_idx % 3 == 0);
    bool try_init2 = true;
    bool try_init3 = (best_tile.valid && best_tile.k_sets > 0 && n_try >= best_tile.k_sets);

    if (try_init1 && best.n > 0) {
        CDE c1;
        c1.init(protos, L_ext, prob.W, false, true, kDefaultGapEff);
        for (const auto& it : best.items) c1.add_item(it.type_idx, it.tf);
        double mx = 0.0;
        if (greedy_append_sets(c1, pairs, 1, global_timer, mx) >= 1) {
            mx = compact_left_feasible(c1, 2);
            if (mx < best_L) {
                best_L = mx;
                seed_tag = "append";
                best_seed.clear();
                for (const auto& it : c1.items) if (it.active) best_seed.push_back({it.type_idx, it.tf});
            }
        }
    }

    if (try_init2 && !global_timer.past_reserve(2.2)) {
        std::vector<ItemSpecTF> c2;
        double mx2 = 0.0;
        OrderMode om = (attempt_idx % 3 == 0) ? OrderMode::AREA_DESC
                                              : ((attempt_idx % 3 == 1) ? OrderMode::HULL_DESC : OrderMode::LENGTH_DESC);
        bool use_p = (attempt_idx % 2 == 0);
        bool seff = (attempt_idx % 2 == 0);
        if (run_constructive_batch(protos, pairs, L_ext, prob.W, n_try, n_try, use_p, true, seff, true, om,
                                   global_timer, c2, mx2)) {
            if (mx2 < best_L) {
                best_L = mx2;
                seed_tag = "global_batch";
                best_seed = std::move(c2);
            }
        }
    }

    if (try_init3 && !global_timer.past_reserve(2.2)) {
        int M_full = n_try / best_tile.k_sets;
        int rem_sets = n_try - M_full * best_tile.k_sets;
        UnrollResult ur = unroll_periodic_items(protos, best_tile.items, best_tile.dx, best_tile.k_sets, L_ext, M_full);
        if (!ur.items.empty()) {
            CDE c3;
            c3.init(protos, std::max(L_ext, ur.max_x + 2500.0), prob.W, false, false, kDefaultGapEff);
            for (const auto& it : ur.items) c3.add_item(it.type_idx, it.tf);
            double mx3 = compact_left_feasible(c3, 1);
            bool ok3 = true;
            if (rem_sets > 0) {
                if (greedy_append_sets(c3, pairs, rem_sets, global_timer, mx3) < rem_sets) ok3 = false;
            }
            if (ok3) {
                mx3 = compact_left_feasible(c3, 2);
                if (mx3 < best_L) {
                    best_L = mx3;
                    seed_tag = "periodic_unroll";
                    best_seed.clear();
                    for (const auto& it : c3.items) if (it.active) best_seed.push_back({it.type_idx, it.tf});
                }
            }
        }
    }

    if (best_seed.empty()) return false;

    double L_curr = best_L + 0.1;
    if (verbose) {
        std::cerr << "[PHASE2 a=" << attempt_idx << "] Trying n=" << n_try << " seed=" << seed_tag
                  << " L_curr=" << std::fixed << std::setprecision(1) << L_curr
                  << " (excess=" << (L_curr - prob.L) << " mm)\n";
    }

    if (L_curr <= prob.L) {
        return try_accept_solution(prob, protos, best_seed, n_try, best_L, "phase2_" + seed_tag, best, verbose);
    }

    CDE cde;
    bool start_outer = (seed_tag != "periodic_unroll" && (L_curr - prob.L) > 40.0);
    cde.init(protos, std::max(prob.L + 10.0, L_curr + 50.0), prob.W, false, start_outer, kDefaultGapEff);
    for (const auto& it : best_seed) cde.add_item(it.type_idx, it.tf);
    const int N_items = static_cast<int>(cde.items.size());

    // Sparrow-style shrinking: clamp ONLY items protruding past L_target -> keeps collisions localized (5-15 items -> 300+ GLS strikes/sec!)
    double shrink_cap = (N_items <= 120 && (L_curr - prob.L) > 250.0)
                            ? std::clamp(0.015 * L_curr, 35.0, 90.0)
                            : std::clamp(0.006 * L_curr, 16.0, 42.0);
    int consec_ok = 0;
    int backoffs = 0;
    EvalBuffer eb;

    while (L_curr > prob.L + 1e-6 && !global_timer.past_reserve(2.2)) {
        double excess = L_curr - prob.L;
        if (cde.use_outer && excess <= 40.0) cde.set_use_outer(false);

        double step = std::min(excess, shrink_cap);
        if (excess <= 18.0) step = excess;
        double L_target = std::max(prob.L, L_curr - step);

        std::vector<Transform2D> saved_tfs(cde.items.size());
        std::vector<uint8_t> saved_active(cde.items.size(), 0);
        for (size_t i = 0; i < cde.items.size(); ++i) {
            saved_tfs[i] = cde.items[i].tf;
            saved_active[i] = cde.items[i].active ? 1 : 0;
        }

        // Pure right-boundary clamp OR Evict-Compact-ExactReinsert (ECE):
        // Deterministic full-sheet reinsertion finds empty corridors/left-edge voids that random sampling misses!
        bool use_gentle_scale = (N_items <= 110 && excess > 300.0 && backoffs == 0);
        double scale = L_target / std::max(1.0, L_curr);

        cde.set_length(L_target, false);
        bool all_ok = true;
        if (use_gentle_scale) {
            for (size_t i = 0; i < cde.items.size(); ++i) {
                if (!cde.items[i].active) continue;
                Transform2D tf = saved_tfs[i];
                tf.x *= scale;
                if (!cde.clamp_to_container(cde.items[i].type_idx, tf, eb.item)) {
                    all_ok = false; break;
                }
                cde.move_item(static_cast<int>(i), tf);
            }
        } else {
            // Collect protruding right-edge items
            std::vector<int> evicted;
            for (size_t i = 0; i < cde.items.size(); ++i) {
                if (cde.items[i].active && cde.items[i].aabb.max_x > L_target - cde.bound_margin) {
                    evicted.push_back(static_cast<int>(i));
                }
            }
            if (!evicted.empty() && evicted.size() <= 35) {
                // Evict protruding items, compact remaining 0-collision sheet leftward, then deterministically reinsert!
                for (int id : evicted) cde.remove_item(id);
                compact_left_feasible(cde, 1);

                std::sort(evicted.begin(), evicted.end(), [&](int a, int b) {
                    return protos[cde.items[a].type_idx].area > protos[cde.items[b].type_idx].area;
                });
                std::vector<Pt> pockets = build_pocket_candidates(cde);
                std::vector<double> y_top, y_bot;
                collect_contact_y_edges(cde, y_top, y_bot);

                for (int id : evicted) {
                    int tid = cde.items[id].type_idx;
                    Transform2D tf;
                    double mx = 0.0;
                    if (find_bl_single(cde, tid, 0.0, false, false, &pockets, &y_top, &y_bot, eb, tf, mx)) {
                        cde.move_item(id, tf);
                    } else {
                        // Clamp original transform strictly inside [0, L_target] for GLS separation
                        Transform2D clamped = saved_tfs[id];
                        if (!cde.clamp_to_container(tid, clamped, eb.item)) {
                            all_ok = false; break;
                        }
                        cde.move_item(id, clamped);
                    }
                }
            } else {
                for (int id : evicted) {
                    Transform2D tf = saved_tfs[id];
                    if (!cde.clamp_to_container(cde.items[id].type_idx, tf, eb.item)) {
                        all_ok = false; break;
                    }
                    cde.move_item(id, tf);
                }
            }
        }

        bool sep_ok = false;
        if (all_ok) {
            SeparationEngine sep(cde, rng);
            double step_budget = std::clamp(global_timer.remaining() * 0.25, 0.8, 4.5);
            int stall_lim = (N_items <= 200) ? 75 : 55;
            sep_ok = sep.separate(step_budget, global_timer, stall_lim);
        }

        if (sep_ok) {
            double mx = compact_left_feasible(cde, 1);
            L_curr = std::min(L_target, mx + 0.05);
            backoffs = 0;
            consec_ok++;
            if (consec_ok >= 2) {
                shrink_cap = std::min(95.0, shrink_cap * 1.40);
                consec_ok = 0;
            }
            if (verbose) {
                std::cerr << "  [P2 n=" << n_try << "] shrunk -> L_curr=" << std::fixed
                          << std::setprecision(1) << L_curr << " (rem=" << (L_curr - prob.L)
                          << " mm, t=" << global_timer.elapsed() << "s)\n";
            }
            if (L_curr <= prob.L + 1e-6) {
                if (cde.use_outer) {
                    cde.set_use_outer(false);
                    SeparationEngine fin(cde, rng);
                    if (fin.colliding_edges > 0) {
                        if (!fin.separate(std::min(3.5, global_timer.remaining() - 2.0), global_timer, 65)) {
                            L_curr = prob.L + 1.0;
                            continue;
                        }
                    }
                }
                std::vector<ItemSpecTF> out;
                double final_mx = 0.0;
                for (const auto& it : cde.items) {
                    if (it.active) {
                        out.push_back({it.type_idx, it.tf});
                        if (it.aabb.max_x > final_mx) final_mx = it.aabb.max_x;
                    }
                }
                if (try_accept_solution(prob, protos, out, n_try, final_mx, "phase2_gls", best, verbose)) {
                    return true;
                }
            }
        } else {
            cde.set_length(L_curr + 1.0, false);
            for (size_t i = 0; i < saved_tfs.size(); ++i) {
                if (saved_active[i]) cde.move_item(static_cast<int>(i), saved_tfs[i]);
            }
            shrink_cap = std::max(3.5, step * 0.45);
            consec_ok = 0;
            backoffs++;
            if (backoffs >= 4) {
                if (cde.use_outer) {
                    cde.set_use_outer(false);
                    shrink_cap = std::max(10.0, excess * 0.35);
                    backoffs = 0;
                } else {
                    break;
                }
            }
        }
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <input.json> <output.json> [--time SEC] [--seed U64] [--mode auto|flat|periodic] [--verbose]\n";
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];
    SolverConfig cfg;

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--time" && i + 1 < argc) cfg.time_limit = std::stod(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) cfg.seed = std::stoull(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) cfg.mode = argv[++i];
        else if (arg == "--verbose" || arg == "-v") cfg.verbose = true;
    }

    Timer timer(cfg.time_limit);
    FastRNG rng(cfg.seed);

    ProblemInput prob;
    try {
        prob = load_problem_file(input_path);
    } catch (const std::exception& e) {
        std::cerr << "Error loading input JSON: " << e.what() << "\n";
        return 2;
    }

    const size_t T = prob.pieces.size();
    std::vector<PieceProto> protos;
    protos.reserve(T);
    double A_set = 0.0;
    double A_set_inf = 0.0;
    double D_feret_max = 0.0;
    double obb_wid_max = 0.0;
    bool impossible = (T == 0 || prob.L <= 0.0 || prob.W <= 0.0);

    for (size_t i = 0; i < T; ++i) {
        protos.push_back(preprocess_piece(prob.pieces[i], static_cast<int>(i), prob.L, prob.W));
        const auto& pp = protos.back();
        if (pp.quantity > 0 && pp.valid_angles.empty()) impossible = true;
        A_set += pp.quantity * pp.area;
        A_set_inf += pp.quantity * pp.inflated_area;
        D_feret_max = std::max(D_feret_max, pp.calipers.d_feret);
        obb_wid_max = std::max(obb_wid_max, pp.calipers.obb_wid);
    }

    if (impossible || A_set <= 0.0) {
        SolutionOutput empty_sol;
        write_solution_file(output_path, empty_sol);
        if (cfg.verbose) {
            std::cerr << "[DONE] Impossible instance -> wrote valid empty solution (n=0) in "
                      << std::fixed << std::setprecision(3) << timer.elapsed() << "s\n";
        }
        return 0;
    }

    const int n_naive_ub = static_cast<int>(std::floor((prob.L * prob.W) / A_set));
    const int n_tight_est = static_cast<int>(std::floor(((prob.L + 1.0) * (prob.W + 1.0)) / A_set_inf));

    std::vector<PairProto> pairs(T);
    for (size_t i = 0; i < T; ++i) {
        pairs[i] = precompute_180_pair(protos[i], prob.L, prob.W, kDefaultGapEff);
    }

    if (cfg.verbose) {
        int np = 0;
        for (const auto& pr : pairs) if (pr.valid) ++np;
        std::cerr << "[INIT] L=" << prob.L << " W=" << prob.W << " types=" << T
                  << " A_set=" << std::fixed << std::setprecision(1) << A_set
                  << " n_naive=" << n_naive_ub << " n_tight=" << n_tight_est
                  << " 180-pairs=" << np << "/" << T
                  << " preproc=" << std::setprecision(3) << timer.elapsed() << "s\n";
    }

    BestSolution best;
    BestPeriodicTile best_tile;

    // ========================================================================
    // Phase 1A: Fast Constructive Portfolio with Strip-Eff & Corridor Backfill!
    // ========================================================================
    const double p1a_deadline = std::min(14.0, cfg.time_limit * 0.25);
    if (cfg.mode == "auto" || cfg.mode == "flat") {
        auto run_incremental_flat = [&](int batch_sz, bool use_pairs, bool alt_grav, bool seff, const std::string& tag) {
            CDE cde;
            cde.init(protos, prob.L, prob.W, false, true, kDefaultGapEff);
            EvalBuffer buf;
            std::vector<int> type_order = make_type_order(protos, OrderMode::AREA_DESC);
            double max_area = protos[type_order[0]].area;
            std::vector<double> y_top, y_bot;

            int total_sets = 0;
            while (total_sets < n_naive_ub && (total_sets == 0 || !timer.past_deadline(p1a_deadline))) {
                int step_sets = std::min(batch_sz, n_naive_ub - total_sets);
                std::vector<int> added_ids;
                bool ok = true;
                std::vector<Pt> pockets = build_pocket_candidates(cde);
                collect_contact_y_edges(cde, y_top, y_bot);
                int cnt = 0;
                for (int tid : type_order) {
                    int rem = step_sets * protos[tid].quantity;
                    bool is_small = (protos[tid].area < 0.22 * max_area);
                    if (use_pairs && pairs[tid].valid) {
                        while (rem >= 2) {
                            Transform2D ta, tb; double mx = 0.0;
                            bool gtop = alt_grav ? ((cnt & 1) != 0) : false;
                            if (!find_bl_pair(cde, pairs[tid], 0.0, gtop, seff, &y_top, &y_bot, buf, ta, tb, mx)) break;
                            added_ids.push_back(cde.add_item(tid, ta));
                            added_ids.push_back(cde.add_item(tid, tb));
                            rem -= 2; cnt++;
                        }
                    }
                    while (rem > 0) {
                        Transform2D tf; double mx = 0.0;
                        bool gtop = alt_grav ? ((cnt & 1) != 0) : false;
                        if (!find_bl_single(cde, tid, 0.0, gtop, seff && !is_small,
                                            is_small ? &pockets : nullptr, &y_top, &y_bot, buf, tf, mx)) {
                            ok = false; break;
                        }
                        added_ids.push_back(cde.add_item(tid, tf));
                        rem--; cnt++;
                    }
                    if (!ok) break;
                }
                if (ok) {
                    total_sets += step_sets;
                } else {
                    for (int id : added_ids) cde.remove_item(id);
                    if (batch_sz > 1) batch_sz = 1;
                    else break;
                }
            }
            if (total_sets > 0) {
                double max_x = compact_left_feasible(cde, 2);
                std::vector<ItemSpecTF> placed;
                for (const auto& it : cde.items) if (it.active) placed.push_back({it.type_idx, it.tf});
                try_accept_solution(prob, protos, placed, total_sets, max_x, tag, best, cfg.verbose);
            }
        };

        // Always establish a fast lower bound first!
        run_incremental_flat(2, true, true, true, "flat_2set_seff");

        struct BatchVariant {
            OrderMode om;
            bool pairs;
            bool alt_g;
            bool seff;
            const char* name;
        };
        static constexpr BatchVariant variants[] = {
            {OrderMode::AREA_DESC, true, true, true, "flat_global_seff_pair"},
            {OrderMode::AREA_DESC, true, true, false, "flat_global_area_pair"},
            {OrderMode::AREA_DESC, false, true, true, "flat_global_seff_free"},
            {OrderMode::HULL_DESC, true, false, true, "flat_global_hull_seff"},
            {OrderMode::LENGTH_DESC, true, true, false, "flat_global_len_pair"},
            {OrderMode::AREA_DESC, false, false, false, "flat_global_area_free"}
        };

        for (const auto& v : variants) {
            if (best.n >= n_naive_ub || timer.past_deadline(p1a_deadline)) break;
            int n_probe = std::max(1, best.n);
            while (n_probe <= n_naive_ub && !timer.past_deadline(p1a_deadline)) {
                std::vector<ItemSpecTF> cand_items;
                double cand_mx = 0.0;
                bool ok = run_constructive_batch(
                    protos, pairs, prob.L, prob.W, n_probe, n_probe, v.pairs, v.alt_g, v.seff, true, v.om,
                    timer, cand_items, cand_mx);
                if (!ok && n_probe == best.n + 1) {
                    ok = run_constructive_batch(
                        protos, pairs, prob.L, prob.W, n_probe, n_probe, v.pairs, v.alt_g, v.seff, false, v.om,
                        timer, cand_items, cand_mx);
                }
                if (ok) {
                    try_accept_solution(prob, protos, cand_items, n_probe, cand_mx, v.name, best, cfg.verbose);
                    n_probe++;
                } else {
                    break;
                }
            }
        }
    }

    // ========================================================================
    // Phase 1B: Multi-Start Periodic Cylindrical Tiling (n_tight_est >= 10)
    // ========================================================================
    bool do_periodic = (cfg.mode == "periodic") || (cfg.mode == "auto" && n_tight_est >= 10);
    if (do_periodic && best.n < n_naive_ub && !timer.past_reserve(2.5)) {
        std::vector<int> k_list;
        auto dx_est = [&](int k) { return (k * A_set_inf) / (0.90 * prob.W); };
        if (dx_est(2) > obb_wid_max + kDefaultGapEff + 4.0 && 2 <= n_naive_ub) {
            k_list.push_back(2);
        }
        int k_any = 2;
        while (k_any <= 4 && dx_est(k_any) <= D_feret_max + kDefaultGapEff + 4.0) ++k_any;
        if (k_any <= 4 && k_any <= n_naive_ub && (k_list.empty() || k_list.back() != k_any)) {
            k_list.push_back(k_any);
        }
        if (k_list.empty() && 2 <= n_naive_ub) k_list.push_back(2);

        double per_total_budget = (cfg.mode == "periodic")
                                      ? std::max(1.5, timer.remaining() - 2.0)
                                      : std::min(38.0, cfg.time_limit * 0.36);
        double each_budget = per_total_budget / static_cast<double>(k_list.size());

        for (int k : k_list) {
            if (best.n >= n_naive_ub || timer.past_reserve(2.5)) break;
            run_periodic_strategy(prob, protos, pairs, A_set, k, each_budget, timer, rng, best, best_tile, cfg.verbose);
        }
    }

    // ========================================================================
    // Phase 2: Flat Shrinking-Strip + Windowed GLS + Periodic-Seeded Overhang Squeeze
    // ========================================================================
    if (cfg.mode != "periodic" && best.n < n_naive_ub && !timer.past_reserve(2.2)) {
        if (best.n == 0) {
            std::vector<ItemSpecTF> cand;
            double mx = 0.0;
            if (run_constructive_batch(protos, pairs, prob.L, prob.W, 1, 1, false, false, false, false,
                                       OrderMode::AREA_DESC, timer, cand, mx)) {
                try_accept_solution(prob, protos, cand, 1, mx, "flat_n1_exact", best, cfg.verbose);
            }
        }

        int attempt = 0;
        while (best.n < n_naive_ub && !timer.past_reserve(2.2)) {
            bool gained = try_push_plus_one(prob, protos, pairs, best_tile, best, timer, rng, cfg.verbose, attempt);
            if (gained) {
                attempt = 0;
            } else {
                attempt++;
                rng.s ^= 0x517CC1B727220A95ULL;
                if (attempt >= 8) break;
            }
        }
    }

    // ========================================================================
    // Phase 3: Final Serialize -> Re-Parse -> Independent Official Verification!
    // ========================================================================
    std::string json_text = serialize_solution_json(best.sol);
    SolutionOutput reparsed = parse_solution_json(json_text);
    CheckResult final_cr = verify_solution(prob, reparsed, CheckOptions::official());
    if (!final_cr.valid) {
        std::cerr << "[FATAL] Final serialized solution failed official verification! Falling back to empty.\n";
        for (const auto& e : final_cr.errors) std::cerr << "  " << e << "\n";
        SolutionOutput empty_sol;
        write_solution_file(output_path, empty_sol);
        return 3;
    }

    write_solution_file(output_path, best.sol);

    if (cfg.verbose) {
        std::cerr << "[DONE] valid=1 n=" << final_cr.n
                  << " (tight_est=" << n_tight_est << ", naive_ub=" << n_naive_ub << ")"
                  << " WA=" << std::fixed << std::setprecision(2) << final_cr.WA
                  << " util=" << (final_cr.utilization * 100.0) << "%"
                  << " min_gap=" << std::setprecision(5) << final_cr.min_gap_observed
                  << " max_fit=" << std::scientific << final_cr.max_fit_err
                  << " src=" << best.source
                  << " time=" << std::fixed << std::setprecision(3) << timer.elapsed() << "s\n";
    }
    return 0;
}
