#include "barrier_vbd.hpp"
#include "cde.hpp"
#include "checker.hpp"
#include "geobandit.hpp"
#include "geom.hpp"
#include "json_io.hpp"
#include "meta_router.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace nest;

namespace {

using Clock = std::chrono::steady_clock;

// Late-stage safe exact gap (250x above official checker eps = 1e-6 mm, strictly > strict_solver 1.0001 mm)
constexpr double kTightGapEff = 1.00025;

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
    std::string mode = "auto"; // "auto", "flat", "periodic", "p2", "baseline"
    std::string ablation = ""; // Optional "A0", "A1", "A2", "A3", "A4"
    int threads = 0;           // 0 = auto min(4, hardware_concurrency)
    int force_k = 0;           // Optional forced periodic k for labeling/ablation
    bool use_ml = true;
    bool enable_multiperiod = true;
    bool enable_p2 = true;
    bool enable_cascade = true;
    bool enable_pocket_teleport = true;
    bool enable_mold_cap = true;
    bool dump_features = false;
    bool progress = false;
    bool verbose = false;
    std::string obstacles_path;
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
    bool is_p2 = false; // True = Frieze-Group p2 (180-deg half-turn SO(2)), False = Frieze p1 (translation)
    double dx = std::numeric_limits<double>::infinity();
    double tile_util = 0.0;
    double g_eff = kDefaultGapEff;
    std::vector<ItemSpecTF> items;
};

struct SharedState {
    std::mutex mtx;
    BestSolution best;
    std::atomic<int> best_n{0};
    std::atomic<uint64_t> pool_version{0};
    int n_tight_ub = 999999;
    BestPeriodicTile best_tile;
    std::vector<BestPeriodicTile> tiles_by_k; // Diverse pool: top 2 distinct tiles per (k_sets, is_p2)
    bool progress = false;
    const Timer* global_timer = nullptr;

    void record_tile(const BestPeriodicTile& tile) {
        if (!tile.valid) return;
        std::lock_guard<std::mutex> lk(mtx);
        if (!best_tile.valid || tile.tile_util > best_tile.tile_util + 1e-4) {
            best_tile = tile;
        }
        // Keep up to 2 diverse tiles (different dx by >= 1.2%) per (k_sets, is_p2) bucket
        int bucket_cnt = 0;
        int worst_idx = -1;
        for (size_t i = 0; i < tiles_by_k.size(); ++i) {
            auto& t = tiles_by_k[i];
            if (t.k_sets == tile.k_sets && t.is_p2 == tile.is_p2) {
                if (std::fabs(t.dx - tile.dx) <= 0.012 * std::max(1.0, t.dx)) {
                    if (tile.tile_util > t.tile_util + 1e-4) {
                        t = tile;
                        pool_version.fetch_add(1, std::memory_order_relaxed);
                    }
                    return;
                }
                bucket_cnt++;
                if (worst_idx < 0 || t.tile_util < tiles_by_k[worst_idx].tile_util) {
                    worst_idx = static_cast<int>(i);
                }
            }
        }
        if (bucket_cnt < 2) {
            tiles_by_k.push_back(tile);
            pool_version.fetch_add(1, std::memory_order_relaxed);
        } else if (worst_idx >= 0 && tile.tile_util > tiles_by_k[worst_idx].tile_util + 1e-4) {
            tiles_by_k[worst_idx] = tile;
            pool_version.fetch_add(1, std::memory_order_relaxed);
        }
    }

    BestPeriodicTile get_best_tile() {
        std::lock_guard<std::mutex> lk(mtx);
        return best_tile;
    }

    std::vector<BestPeriodicTile> get_all_tiles() {
        std::lock_guard<std::mutex> lk(mtx);
        return tiles_by_k;
    }

    BestSolution snapshot_best() {
        std::lock_guard<std::mutex> lk(mtx);
        return best;
    }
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
    SharedState& shared,
    bool verbose) {
    if (n_sets <= 0) return false;
    if (n_sets < shared.best_n.load(std::memory_order_relaxed)) return false;

    {
        std::lock_guard<std::mutex> lk(shared.mtx);
        if (n_sets < shared.best.n) return false;
        if (n_sets == shared.best.n && max_x >= shared.best.max_x - 1e-2) return false;
    }

    SolutionOutput sol = build_solution_output(prob, protos, placed, n_sets);
    if (sol.placements.empty()) return false;

    CheckResult cr = verify_solution(prob, sol, CheckOptions::strict_solver());
    if (!cr.valid) {
        CheckResult cr_off = verify_solution(prob, sol, CheckOptions::official());
        if (!cr_off.valid || cr_off.min_gap_observed < 1.00005) {
            if (verbose) {
                std::lock_guard<std::mutex> lk(shared.mtx);
                std::cerr << "[WARN] Rejected candidate (" << src << ", n=" << n_sets
                          << "): " << (cr_off.errors.empty() ? "gap too tight" : cr_off.errors[0]) << "\n";
            }
            return false;
        }
        cr = cr_off;
    }

    std::lock_guard<std::mutex> lk(shared.mtx);
    if (cr.n < shared.best.n) return false;
    if (cr.n == shared.best.n && max_x >= shared.best.max_x - 1e-2) return false;

    shared.best.n = cr.n;
    shared.best.max_x = max_x;
    shared.best.items = placed;
    shared.best.sol = std::move(sol);
    shared.best.check = std::move(cr);
    shared.best.source = src;
    shared.best_n.store(shared.best.n, std::memory_order_relaxed);

    if (shared.progress && shared.global_timer) {
        std::cerr << "PROGRESS {\"t\":" << std::fixed << std::setprecision(3) << shared.global_timer->elapsed()
                  << ",\"n\":" << shared.best.n
                  << ",\"util\":" << std::setprecision(2) << (shared.best.check.utilization * 100.0)
                  << ",\"src\":\"" << src << "\"}\n";
    }
    if (verbose) {
        double t_el = shared.global_timer ? shared.global_timer->elapsed() : 0.0;
        std::cerr << "[BEST t=" << std::fixed << std::setprecision(2) << t_el << "s] n=" << shared.best.n
                  << " util=" << std::setprecision(2) << (shared.best.check.utilization * 100.0)
                  << "% max_x=" << std::setprecision(1) << shared.best.max_x
                  << " min_gap=" << std::setprecision(4) << shared.best.check.min_gap_observed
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
double compact_left_feasible(CDE& cde, int passes = 2, const Timer* timer = nullptr) {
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

    int step_cnt = 0;
    for (int p = 0; p < passes; ++p) {
        if (timer && timer->past_reserve(0.35)) break;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return cde.items[a].aabb.min_x < cde.items[b].aabb.min_x;
        });
        double total_shift = 0.0;
        for (int id : order) {
            if (((++step_cnt) & 15) == 0 && timer && timer->past_reserve(0.35)) break;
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
// Dual 0-Deg Nested Self-Stacking + 180-Deg Self-Pairing Precomputer
// ============================================================================
struct PairProto {
    bool valid = false;
    bool is_zero_deg = false; // true = 0-deg parallel nested stacking; false = 180-deg reverse pairing
    int type_idx = -1;
    double base_theta = 0.0;
    double rel_dtheta = kPi;  // 0.0 or kPi
    Pt rel_b{0.0, 0.0};
    double density_gain = 0.0;
    double pair_w = 0.0;
    double pair_h = 0.0;
    std::vector<double> pair_angles;
    std::vector<double> strip_eff_angles; // Sorted descending by exact 1D strip efficiency eta_W(dth)!
};

PairProto precompute_best_pair(
    const PieceProto& pp, double L, double W, double g_eff) {
    PairProto res;
    res.type_idx = pp.type_idx;
    if (pp.is_circle || pp.valid_angles.empty()) return res;
    double single_density = (pp.calipers.obb_area > 1e-6) ? (pp.area / pp.calipers.obb_area) : 1.0;
    if (pp.area < 1500.0 || single_density > 0.96) return res;

    double th0 = wrap_angle(pp.calipers.obb_angle);
    if (!angle_in_intervals(th0, pp.valid_angles)) return res;

    PlacedItem itemA, itemB;
    build_item_geometry(pp, {0.0, 0.0, th0}, true, itemA);
    AABB boxA = itemA.aabb;
    double wa = boxA.width();
    double ha = boxA.height();

    double best_overall_area = std::numeric_limits<double>::infinity();
    double best_rel_dth = kPi;
    Pt best_rel{0.0, 0.0};
    AABB best_box;

    // Race BOTH 180-deg reverse self-pairing AND 0-deg parallel nested self-stacking!
    for (double rel_dth : {kPi, 0.0}) {
        double th1 = wrap_angle(th0 + rel_dth);
        if (!angle_in_intervals(th1, pp.valid_angles)) continue;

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

        const int NX = 19, NY = 19;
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
        if (cands.empty()) continue;

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.area < b.area; });
        int top_k = std::min<int>(8, static_cast<int>(cands.size()));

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

            for (double step : {24.0, 8.0, 2.5, 0.8, 0.2}) {
                bool improved = true;
                for (int iter = 0; iter < 10 && improved; ++iter) {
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
            if (cur_area < best_overall_area) {
                best_overall_area = cur_area;
                best_rel_dth = rel_dth;
                best_rel = {dx, dy};
                best_box = cur_box;
            }
        }
    }

    if (!std::isfinite(best_overall_area)) return res;
    double pair_density = (2.0 * pp.area) / std::max(best_overall_area, 1e-6);
    double gain = pair_density - single_density;
    if (gain < 0.025) return res;

    struct AngEff { double dth; double eta; };
    std::vector<AngEff> effs;

    double th1_best = wrap_angle(th0 + best_rel_dth);
    for (int k = 0; k < 4; ++k) {
        double dth = k * 0.5 * kPi;
        double ta = wrap_angle(th0 + dth);
        double tb = wrap_angle(th1_best + dth);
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
    res.is_zero_deg = (best_rel_dth == 0.0);
    res.base_theta = th0;
    res.rel_dtheta = best_rel_dth;
    res.rel_b = best_rel;
    res.density_gain = gain;
    res.pair_w = best_box.width();
    res.pair_h = best_box.height();
    return res;
}

// ============================================================================
// Cross-Type Concavity Pocket Pre-Packing (MetaPiece: Big Concave + Small Guest)
// Placed as rigid cluster in Phase 1, then released as free pieces in Phase 2!
// ============================================================================
struct PocketClusterProto {
    bool valid = false;
    int host_tid = -1;
    int guest_tid = -1;
    double host_base_theta = 0.0;
    double guest_base_theta = 0.0;
    Pt guest_rel_pos{0.0, 0.0}; // Guest center relative to host center at dtheta = 0
    double hull_gain = 0.0;
    std::vector<double> cluster_angles;
    std::vector<double> strip_eff_angles;
};

std::vector<PocketClusterProto> precompute_pocket_clusters(
    const std::vector<PieceProto>& protos, double L, double W, double g_eff,
    double& out_packed_guest_area) {
    out_packed_guest_area = 0.0;
    const int T = static_cast<int>(protos.size());
    std::vector<PocketClusterProto> all_cands;

    for (int hi = 0; hi < T; ++hi) {
        const auto& host = protos[hi];
        if (host.is_circle || host.valid_angles.empty()) continue;
        if (host.solidity >= 0.85 || host.hull_area < 8000.0) continue;
        double conc_area = std::max(0.0, host.hull_area - host.area);
        if (conc_area < 2000.0) continue;

        std::vector<double> host_thetas;
        double th0 = wrap_angle(host.calipers.obb_angle);
        if (angle_in_intervals(th0, host.valid_angles)) host_thetas.push_back(th0);
        if (!host.calipers.top_hull_edge_angles.empty()) {
            double th1 = wrap_angle(host.calipers.top_hull_edge_angles[0]);
            if (angle_in_intervals(th1, host.valid_angles)) {
                bool distinct_mod90 = host_thetas.empty() ||
                                      std::fabs(std::sin(2.0 * (th1 - host_thetas[0]))) > 0.12;
                if (distinct_mod90) host_thetas.push_back(th1);
            }
        }
        if (host_thetas.empty()) continue;

        for (double th_h : host_thetas) {
            PlacedItem itemH;
            build_item_geometry(host, {0.0, 0.0, th_h}, true, itemH);
            AABB boxH = itemH.aabb;
            double boxH_area = std::max(1.0, boxH.width() * boxH.height());

            std::vector<Pt> hullH;
            hullH.reserve(host.hull_verts.size());
            double ch = std::cos(th_h), sh = std::sin(th_h);
            for (const Pt& v : host.hull_verts) {
                hullH.push_back({ch * v.x - sh * v.y, sh * v.x + ch * v.y});
            }

            struct Probe { Pt p; double clearance; };
            std::vector<Probe> probes;
            for (const auto& anc : host.pocket_anchors) {
                Pt rp{ch * anc.pos.x - sh * anc.pos.y, sh * anc.pos.x + ch * anc.pos.y};
                probes.push_back({rp, anc.radius + 5.0});
            }
            const int GX = 13, GY = 13;
            for (int ix = 1; ix < GX; ++ix) {
                double x = boxH.min_x + (boxH.width() * ix) / GX;
                for (int iy = 1; iy < GY; ++iy) {
                    double y = boxH.min_y + (boxH.height() * iy) / GY;
                    Pt pt{x, y};
                    if (point_in_polygon(pt, hullH) != 0 && point_in_polygon(pt, itemH.verts) == 0) {
                        double min_d2 = std::numeric_limits<double>::infinity();
                        const size_t nv = itemH.verts.size();
                        for (size_t e = 0; e < nv; ++e) {
                            double d2 = point_segment_dist2(pt, itemH.verts[e], itemH.verts[(e + 1 == nv) ? 0 : (e + 1)]);
                            if (d2 < min_d2) min_d2 = d2;
                        }
                        probes.push_back({pt, std::sqrt(min_d2)});
                    }
                }
            }
            if (probes.empty()) continue;
            std::sort(probes.begin(), probes.end(), [](const Probe& a, const Probe& b) {
                return a.clearance > b.clearance;
            });
            if (probes.size() > 16) probes.resize(16);

            for (int gi = 0; gi < T; ++gi) {
                if (gi == hi) continue;
                const auto& guest = protos[gi];
                if (guest.quantity <= 0 || guest.valid_angles.empty()) continue;
                if (guest.area > 1.25 * conc_area) continue;

                PlacedItem itemG;
                double best_box_area = std::numeric_limits<double>::infinity();
                Pt best_pos{0.0, 0.0};
                double best_th_g = 0.0;
                bool found = false;

                std::vector<double> g_angles;
                auto add_g_ang = [&](double a) {
                    double w = wrap_angle(a);
                    if (!angle_in_intervals(w, guest.valid_angles)) return;
                    for (double ex : g_angles) {
                        double d = std::fabs(w - ex);
                        if (std::min(d, kTwoPi - d) < 1e-2) return;
                    }
                    g_angles.push_back(w);
                };
                if (guest.is_circle) {
                    g_angles.push_back(0.0);
                } else {
                    for (int ak = 0; ak < 8; ++ak) {
                        add_g_ang(guest.calipers.obb_angle + ak * (kPi * 0.25));
                    }
                    if (!host.pocket_anchors.empty()) {
                        double w_ang = host.pocket_anchors[0].inner_wall_angle;
                        for (int m = 0; m < 4; ++m) {
                            add_g_ang(th_h + w_ang - guest.calipers.obb_angle + m * (0.5 * kPi));
                            if (!guest.calipers.top_hull_edge_angles.empty()) {
                                add_g_ang(th_h + w_ang - guest.calipers.top_hull_edge_angles[0] + m * (0.5 * kPi));
                            }
                        }
                    }
                }

                for (const auto& pr : probes) {
                    for (double ang : g_angles) {
                        build_item_geometry(guest, {pr.p.x, pr.p.y, ang}, true, itemG);
                        auto ci = evaluate_pair_collision(itemH, itemG, 0.0, g_eff, false);
                        if (ci.collided) continue;
                        AABB comb = boxH;
                        comb.expand(itemG.aabb);
                        double ca = comb.width() * comb.height();
                        if (ca < best_box_area) {
                            best_box_area = ca;
                            best_pos = pr.p;
                            best_th_g = ang;
                            found = true;
                        }
                    }
                }
                if (!found) continue;

                // Local 8-dir polish pulling guest deep into the host pocket
                for (double step : {15.0, 5.0, 1.5, 0.4}) {
                    bool imp = true;
                    for (int it = 0; it < 8 && imp; ++it) {
                        imp = false;
                        static constexpr double dirs[8][2] = {
                            {1, 0}, {-1, 0}, {0, 1}, {0, -1},
                            {0.7071, 0.7071}, {0.7071, -0.7071}, {-0.7071, 0.7071}, {-0.7071, -0.7071}
                        };
                        for (int d = 0; d < 8; ++d) {
                            Pt np{best_pos.x + dirs[d][0] * step, best_pos.y + dirs[d][1] * step};
                            build_item_geometry(guest, {np.x, np.y, best_th_g}, true, itemG);
                            auto ci = evaluate_pair_collision(itemH, itemG, 0.0, g_eff, false);
                            if (ci.collided) continue;
                            AABB comb = boxH;
                            comb.expand(itemG.aabb);
                            double ca = comb.width() * comb.height();
                            if (ca < best_box_area - 1e-2) {
                                best_box_area = ca;
                                best_pos = np;
                                imp = true;
                            }
                        }
                    }
                }

                // Require guest to genuinely nest inside/tight to host OBB with clear density boost
                // (or near-zero AABB expansion free ride for small circles/trim inside large U-pockets!)
                double orig_dens = host.area / boxH_area;
                double comb_dens = (host.area + guest.area) / std::max(1.0, best_box_area);
                double gain = comb_dens - orig_dens;
                bool free_ride = (best_box_area <= boxH_area * 1.012 && gain >= 0.010);
                if (!free_ride && (gain < 0.035 || best_box_area > boxH_area * 1.16)) continue;

                PocketClusterProto cl;
                cl.host_tid = hi;
                cl.guest_tid = gi;
                cl.host_base_theta = th_h;
                cl.guest_base_theta = best_th_g;
                cl.guest_rel_pos = best_pos;
                cl.hull_gain = gain;

                struct AngEff { double dth; double eta; };
                std::vector<AngEff> effs;
                for (int k = 0; k < 4; ++k) {
                    double dth = k * 0.5 * kPi;
                    double ta = wrap_angle(th_h + dth);
                    double tb = guest.is_circle ? 0.0 : wrap_angle(best_th_g + dth);
                    if (!angle_in_intervals(ta, host.valid_angles)) continue;
                    if (!guest.is_circle && !angle_in_intervals(tb, guest.valid_angles)) continue;
                    double cs = std::cos(dth), sn = std::sin(dth);
                    Pt rb{cs * best_pos.x - sn * best_pos.y, sn * best_pos.x + cs * best_pos.y};
                    AABB ba = rotated_local_aabb(host, ta, true);
                    AABB bb = rotated_local_aabb(guest, tb, true);
                    bb.min_x += rb.x; bb.max_x += rb.x;
                    bb.min_y += rb.y; bb.max_y += rb.y;
                    ba.expand(bb);
                    if (ba.width() <= L - 1e-3 && ba.height() <= W - 1e-3) {
                        cl.cluster_angles.push_back(dth);
                        int rows = std::max(1, static_cast<int>(std::floor((W + g_eff) / (ba.height() + g_eff))));
                        double eta = static_cast<double>(rows) / (ba.width() + g_eff);
                        effs.push_back({dth, eta});
                    }
                }
                if (!cl.cluster_angles.empty()) {
                    std::sort(effs.begin(), effs.end(), [](const AngEff& a, const AngEff& b) {
                        return a.eta > b.eta;
                    });
                    for (const auto& e : effs) cl.strip_eff_angles.push_back(e.dth);
                    cl.valid = true;
                    all_cands.push_back(std::move(cl));
                }
            }
        }
    }

    // Greedy disjoint (host, guest) matching prioritized by density gain * guest area
    std::sort(all_cands.begin(), all_cands.end(), [&](const PocketClusterProto& a, const PocketClusterProto& b) {
        return (a.hull_gain * protos[a.guest_tid].area) > (b.hull_gain * protos[b.guest_tid].area);
    });
    std::vector<uint8_t> used_host(T, 0), used_guest(T, 0);
    std::vector<PocketClusterProto> chosen;
    for (const auto& c : all_cands) {
        if (used_host[c.host_tid] || used_guest[c.guest_tid] || used_host[c.guest_tid] || used_guest[c.host_tid]) {
            continue;
        }
        used_host[c.host_tid] = 1;
        used_guest[c.guest_tid] = 1;
        int matched_q = std::min(protos[c.host_tid].quantity, protos[c.guest_tid].quantity);
        out_packed_guest_area += matched_q * protos[c.guest_tid].area;
        chosen.push_back(c);
    }
    return chosen;
}

// ============================================================================
// Strategy A V6: Constructive BLF with Exact Contact Y-Levels,
// Strip-Efficiency Orientations, 0/180-Pairs, Pocket Clusters & Corridor Backfill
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
    for (const auto& ob : cde.obstacles) {
        double yt = ob.aabb.max_y + cde.g_eff + 0.05;
        double yb = ob.aabb.min_y - cde.g_eff - 0.05;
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
    auto collect_from_item = [&](const PlacedItem& it) {
        if (!it.active || it.is_circle || it.type_idx < 0 ||
            it.type_idx >= static_cast<int>(cde.protos.size())) {
            return;
        }
        const auto& pp = cde.protos[it.type_idx];
        for (const auto& anc : pp.pocket_anchors) {
            Pt wp = it.tf.apply(anc.pos);
            if (wp.x > 3.0 && wp.x < cde.L - 3.0 && wp.y > 3.0 && wp.y < cde.W - 3.0) {
                pts.push_back(wp);
            }
        }
        if (pp.pocket_anchors.empty() && pp.solidity < 0.85) {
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
    };
    for (const auto& it : cde.items) collect_from_item(it);
    for (const auto& ob : cde.obstacles) collect_from_item(ob);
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
    double tb = wrap_angle(pair.base_theta + pair.rel_dtheta + dtheta);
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

bool is_cluster_feasible(
    const CDE& cde, const PocketClusterProto& cl, double hx, double hy, double dtheta,
    EvalBuffer& buf, Transform2D& out_h, Transform2D& out_g) {
    const auto& guest_pp = cde.protos[cl.guest_tid];
    double ta = wrap_angle(cl.host_base_theta + dtheta);
    double tb = guest_pp.is_circle ? 0.0 : wrap_angle(cl.guest_base_theta + dtheta);
    double cs = std::cos(dtheta), sn = std::sin(dtheta);
    Pt rb{cs * cl.guest_rel_pos.x - sn * cl.guest_rel_pos.y,
          sn * cl.guest_rel_pos.x + cs * cl.guest_rel_pos.y};
    out_h = {hx, hy, ta};
    out_g = {hx + rb.x, hy + rb.y, tb};
    if (!cde.is_feasible(cl.host_tid, out_h, -1, buf)) return false;
    if (!cde.is_feasible(cl.guest_tid, out_g, -1, buf)) return false;
    return true;
}

void refine_bl_cluster(
    const CDE& cde, const PocketClusterProto& cl, double& hx, double& hy, double dtheta,
    bool gravity_top, EvalBuffer& buf, Transform2D& out_h, Transform2D& out_g) {
    auto push_axis = [&](double dx, double dy, double max_dist, int iters) {
        double lo = 0.0;
        double step = std::min(max_dist, 16.0);
        Transform2D th, tg;
        while (lo + step <= max_dist) {
            if (is_cluster_feasible(cde, cl, hx + dx * (lo + step), hy + dy * (lo + step), dtheta, buf, th, tg)) {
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
                if (is_cluster_feasible(cde, cl, hx + dx * mid, hy + dy * mid, dtheta, buf, th, tg)) lo = mid;
                else hi = mid;
            }
        }
        hx += dx * lo;
        hy += dy * lo;
    };
    double ydir = gravity_top ? 1.0 : -1.0;
    push_axis(-1.0, 0.0, 220.0, 8);
    push_axis(0.0, ydir, 120.0, 7);
    push_axis(-1.0, 0.0, 80.0, 7);
    is_cluster_feasible(cde, cl, hx, hy, dtheta, buf, out_h, out_g);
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
        std::sort(y_cands.begin(), y_cands.end());
        size_t kw = 0;
        for (double yv : y_cands) {
            if (kw == 0 || yv - y_cands[kw - 1] >= 6.0) y_cands[kw++] = yv;
        }
        y_cands.resize(kw);
        if (gravity_top) std::reverse(y_cands.begin(), y_cands.end());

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
    size_t max_ang = (prefer_strip_eff && ang_list.size() > 2) ? 2 : ang_list.size();

    std::vector<double> y_cands;
    y_cands.reserve(64);

    for (size_t idx = 0; idx < max_ang; ++idx) {
        double dth = ang_list[idx];
        double ta = wrap_angle(pair.base_theta + dth);
        double tb = wrap_angle(pair.base_theta + pair.rel_dtheta + dth);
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

bool find_bl_cluster(
    const CDE& cde,
    const PocketClusterProto& cl,
    double x_hint_start,
    bool gravity_top,
    bool prefer_strip_eff,
    const std::vector<double>* y_top_edges,
    const std::vector<double>* y_bot_edges,
    EvalBuffer& buf,
    Transform2D& best_h,
    Transform2D& best_g,
    double& best_max_x) {
    if (!cl.valid) return false;
    const auto& hp = cde.protos[cl.host_tid];
    const auto& gp = cde.protos[cl.guest_tid];
    bool found = false;
    best_max_x = cde.L + 1.0;
    double best_score = std::numeric_limits<double>::infinity();
    const double m = cde.bound_margin + 1e-4;

    const auto& ang_list = prefer_strip_eff ? cl.strip_eff_angles : cl.cluster_angles;
    size_t max_ang = (prefer_strip_eff && ang_list.size() > 2) ? 2 : ang_list.size();

    std::vector<double> y_cands;
    y_cands.reserve(64);

    for (size_t idx = 0; idx < max_ang; ++idx) {
        double dth = ang_list[idx];
        double ta = wrap_angle(cl.host_base_theta + dth);
        double tb = gp.is_circle ? 0.0 : wrap_angle(cl.guest_base_theta + dth);
        double cs = std::cos(dth), sn = std::sin(dth);
        Pt rb{cs * cl.guest_rel_pos.x - sn * cl.guest_rel_pos.y,
              sn * cl.guest_rel_pos.x + cs * cl.guest_rel_pos.y};

        AABB loc = rotated_local_aabb(hp, ta, cde.use_outer);
        AABB locb = rotated_local_aabb(gp, tb, cde.use_outer);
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
            Transform2D ch, cg;
            for (; x <= cur_xmax + 1e-6; x += dx) {
                if (x > cur_xmax) x = cur_xmax;
                if (is_cluster_feasible(cde, cl, x, y, dth, buf, ch, cg)) {
                    double rx = x, ry = y;
                    refine_bl_cluster(cde, cl, rx, ry, dth, gravity_top, buf, ch, cg);
                    double mx = rx + loc.max_x;
                    double sc = mx + 0.001 * (gravity_top ? (cde.W - ry) : ry);
                    if (sc < best_score) {
                        best_score = sc; best_max_x = mx; best_h = ch; best_g = cg; found = true;
                    }
                    break;
                }
                if (x >= cur_xmax - 1e-6) break;
            }
        }
    }
    return found;
}

// ============================================================================
// Textbook 4-Angle Discrete BLF Baseline (for clean Mẫu S1 Ablation Table!)
// 0 / 90 / 180 / 270 deg only, NO pairing, NO clusters, NO periodic, NO GLS!
// ============================================================================
void run_baseline_blf4(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    int n_naive_ub,
    const Timer& timer,
    SharedState& shared,
    bool verbose) {
    CDE cde;
    cde.init(protos, prob.L, prob.W, false, true, kDefaultGapEff);
    cde.set_obstacles_from_specs(prob.obstacles);
    EvalBuffer buf;
    std::vector<int> type_order = make_type_order(protos, OrderMode::AREA_DESC);
    static constexpr double base_angs[4] = {0.0, 0.5 * kPi, kPi, 1.5 * kPi};
    const double m = cde.bound_margin + 1e-4;

    int total_sets = 0;
    while (total_sets < n_naive_ub && !timer.past_reserve(1.5)) {
        std::vector<int> added_ids;
        bool ok = true;
        for (int tid : type_order) {
            if (timer.past_reserve(1.5)) { ok = false; break; }
            const auto& pp = protos[tid];
            for (int q = 0; q < pp.quantity; ++q) {
                bool placed = false;
                double best_x = cde.L + 1.0;
                Transform2D best_tf;
                int max_a = pp.is_circle ? 1 : 4;
                for (int ai = 0; ai < max_a; ++ai) {
                    double th = base_angs[ai];
                    if (!pp.is_circle && !angle_in_intervals(th, pp.valid_angles)) continue;
                    AABB loc = rotated_local_aabb(pp, th, true);
                    double w = loc.width(), h = loc.height();
                    if (h > cde.W - 2.0 * m || w > cde.L - 2.0 * m) continue;
                    double xmin = -loc.min_x + m, xmax = cde.L - loc.max_x - m;
                    double ymin = -loc.min_y + m, ymax = cde.W - loc.max_y - m;
                    double dy = std::clamp(0.35 * h, 18.0, 60.0);
                    double dx = std::clamp(0.35 * w, 18.0, 65.0);
                    for (double y = ymin; y <= ymax + 1e-6; y += dy) {
                        double yc = std::min(y, ymax);
                        double cur_xmax = std::min(xmax, best_x - loc.max_x - 0.1);
                        if (cur_xmax < xmin) break;
                        for (double x = xmin; x <= cur_xmax + 1e-6; x += dx) {
                            double xc = std::min(x, cur_xmax);
                            Transform2D cand{xc, yc, th};
                            if (cde.is_feasible(tid, cand, -1, buf)) {
                                Transform2D ref = refine_bl_single(cde, tid, cand, false, buf);
                                double mx = ref.x + loc.max_x;
                                if (mx < best_x) {
                                    best_x = mx;
                                    best_tf = ref;
                                    placed = true;
                                }
                                break;
                            }
                            if (xc >= cur_xmax - 1e-6) break;
                        }
                        if (yc >= ymax - 1e-6) break;
                    }
                }
                if (!placed) { ok = false; break; }
                added_ids.push_back(cde.add_item(tid, best_tf));
            }
            if (!ok) break;
        }
        if (ok) {
            total_sets++;
        } else {
            for (int id : added_ids) cde.remove_item(id);
            break;
        }
    }

    if (total_sets > 0) {
        double mx = 0.0;
        std::vector<ItemSpecTF> out;
        for (const auto& it : cde.items) {
            if (it.active) {
                out.push_back({it.type_idx, it.tf});
                mx = std::max(mx, it.aabb.max_x);
            }
        }
        try_accept_solution(prob, protos, out, total_sets, mx, "baseline_blf4", shared, verbose);
    }
}

bool run_constructive_batch(
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<PocketClusterProto>* clusters,
    const std::vector<ObstacleSpec>* obstacles,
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
    if (obstacles && !obstacles->empty()) cde.set_obstacles_from_specs(*obstacles);
    EvalBuffer buf;

    const int T = static_cast<int>(protos.size());
    std::vector<int> type_order = make_type_order(protos, order_mode);
    double max_area = 0.0;
    for (const auto& pp : protos) max_area = std::max(max_area, pp.area);

    // Map host_tid -> PocketClusterProto* if pocket clustering enabled
    std::vector<const PocketClusterProto*> host_cluster(T, nullptr);
    if (clusters) {
        for (const auto& cl : *clusters) {
            if (cl.valid && cl.host_tid >= 0 && cl.host_tid < T) host_cluster[cl.host_tid] = &cl;
        }
    }

    std::vector<double> type_hint_x(T, 0.0);
    std::vector<double> y_top, y_bot;
    int placed_count = 0;

    for (int done_sets = 0; done_sets < n_target; ) {
        if (timer.past_reserve(0.55)) return false;
        int cur_batch = std::min(batch_size, n_target - done_sets);
        std::vector<int> rem_qty(T, 0);
        for (int t = 0; t < T; ++t) rem_qty[t] = cur_batch * protos[t].quantity;

        std::vector<Pt> pockets;
        bool pockets_built = false;

        for (int tid : type_order) {
            if (timer.past_reserve(0.55)) return false;
            int& rem = rem_qty[tid];
            if (rem <= 0) continue;

            bool is_small = (protos[tid].area < 0.22 * max_area);
            bool is_medium_narrow = (!is_small && protos[tid].calipers.obb_wid < 180.0);
            if (is_small && !pockets_built) {
                pockets = build_pocket_candidates(cde);
                pockets_built = true;
            }
            collect_contact_y_edges(cde, y_top, y_bot);

            // 0. Cross-Type Concavity Pocket Cluster Pre-Placement (if host & guest both remain)
            if (host_cluster[tid] != nullptr) {
                const PocketClusterProto& cl = *host_cluster[tid];
                int& g_rem = rem_qty[cl.guest_tid];
                while (rem > 0 && g_rem > 0) {
                    bool gtop = alt_gravity ? ((placed_count & 1) != 0) : false;
                    Transform2D th, tg;
                    double mx = 0.0;
                    double hint = std::max(0.0, type_hint_x[tid] - 250.0);
                    if (!find_bl_cluster(cde, cl, hint, gtop, prefer_strip_eff, &y_top, &y_bot, buf, th, tg, mx)) {
                        if (!(hint > 1.0 && find_bl_cluster(cde, cl, 0.0, gtop, prefer_strip_eff, &y_top, &y_bot, buf, th, tg, mx))) {
                            break;
                        }
                    }
                    int idh = cde.add_item(cl.host_tid, th);
                    int idg = cde.add_item(cl.guest_tid, tg);
                    double cmax = std::max(cde.items[idh].aabb.max_x, cde.items[idg].aabb.max_x);
                    if (cmax > out_max_x) out_max_x = cmax;
                    type_hint_x[tid] = std::min(cde.items[idh].aabb.min_x, cde.items[idg].aabb.min_x);
                    rem--;
                    g_rem--;
                    placed_count++;
                }
            }

            // 1. Corridor Backfill for medium/narrow types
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

            // 2. Dual 0-Deg / 180-Deg Self-Pairing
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

            // 3. Single-piece BLF placement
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
        if (timer.past_reserve(0.55)) break;
        std::vector<int> added_ids;
        bool set_ok = true;
        std::vector<Pt> pockets = build_pocket_candidates(cde);
        collect_contact_y_edges(cde, y_top, y_bot);

        for (int tid : type_order) {
            if (timer.past_reserve(0.55)) { set_ok = false; break; }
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
// Core Separation Engine V6: Persistent Sparrow GLS + Two-Stage 3D Nelder-Mead
// (Surrogate + Exact SE(2)) + Domino Wave Displacement + Obstacle Awareness
// ============================================================================
struct SeparationEngine {
    CDE& cde;
    FastRNG& rng;
    int N = 0;

    std::vector<std::vector<CDE::NeighborHit>> adj;
    std::vector<double> item_u_loss;
    std::vector<double> item_obs_loss;
    std::vector<double> item_self_loss; // Frieze-Group p2 self-seam collision loss
    std::vector<double> pair_weights;
    double total_u_loss = 0.0;
    double total_obs_loss = 0.0;
    double total_self_loss = 0.0;
    int colliding_edges = 0;

    EvalBuffer buf;
    std::vector<CDE::NeighborHit> tmp_hits;
    GeoBanditLNS bandit;
    double area_cv_norm = 0.0;
    bool allow_pocket_teleport = true;
    std::vector<uint8_t> can_be_pocket_guest;
    std::vector<uint8_t> is_pocket_host_type;

    SeparationEngine(CDE& cde_, FastRNG& rng_, bool pocket_tp = true)
        : cde(cde_), rng(rng_), allow_pocket_teleport(pocket_tp) {
        // Precompute piece-area heterogeneity context feature in [0, 1] + pocket guest/host eligibility
        if (!cde.protos.empty()) {
            const size_t T = cde.protos.size();
            can_be_pocket_guest.assign(T, 0);
            is_pocket_host_type.assign(T, 0);
            double max_poc_area = 0.0;
            double max_poc_rad = 0.0;
            double sum_a = 0.0, sum_a2 = 0.0;
            int cnt = 0;
            for (size_t t = 0; t < T; ++t) {
                const auto& pp = cde.protos[t];
                if (!pp.pocket_anchors.empty()) {
                    is_pocket_host_type[t] = 1;
                    for (const auto& anc : pp.pocket_anchors) {
                        max_poc_area = std::max(max_poc_area, anc.area);
                        max_poc_rad = std::max(max_poc_rad, anc.radius);
                    }
                }
                for (int q = 0; q < pp.quantity; ++q) {
                    sum_a += pp.area;
                    sum_a2 += pp.area * pp.area;
                    cnt++;
                }
            }
            if (max_poc_area > 0.0) {
                for (size_t t = 0; t < T; ++t) {
                    const auto& pp = cde.protos[t];
                    if (pp.area <= 1.35 * max_poc_area &&
                        (!pp.is_circle || pp.radius <= max_poc_rad * 1.55)) {
                        can_be_pocket_guest[t] = 1;
                    }
                }
            }
            if (cnt > 1 && sum_a > 1e-9) {
                double mean_a = sum_a / cnt;
                double var_a = std::max(0.0, sum_a2 / cnt - mean_a * mean_a);
                double cv = std::sqrt(var_a) / mean_a;
                area_cv_norm = std::clamp(cv / 1.5, 0.0, 1.0);
            }
        }
        rebuild_graph(true);
    }

    bool is_zero_collision() const {
        return colliding_edges == 0 && total_obs_loss <= 1e-12 && total_self_loss <= 1e-12;
    }

    bool item_colliding(int i) const {
        return !adj[i].empty() || item_obs_loss[i] > 1e-12 || item_self_loss[i] > 1e-12;
    }

    void rebuild_graph(bool reset_weights) {
        N = static_cast<int>(cde.items.size());
        adj.assign(N, {});
        item_u_loss.assign(N, 0.0);
        item_obs_loss.assign(N, 0.0);
        item_self_loss.assign(N, 0.0);
        if (reset_weights || static_cast<int>(pair_weights.size()) != N * N) {
            pair_weights.assign(static_cast<size_t>(N) * N, 1.0);
        }
        total_u_loss = 0.0;
        total_obs_loss = 0.0;
        total_self_loss = 0.0;
        colliding_edges = 0;

        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active) continue;
            if (!cde.obstacles.empty() && !cde.periodic) {
                double ol = cde.query_obstacle_loss(cde.items[i], nullptr);
                item_obs_loss[i] = ol;
                total_obs_loss += ol;
                item_u_loss[i] += ol;
                total_u_loss += ol;
            }
            if (cde.periodic) {
                double sl = cde.query_periodic_self_loss(cde.items[i], buf.ht_item, nullptr);
                item_self_loss[i] = sl;
                total_self_loss += sl;
                item_u_loss[i] += sl;
                total_u_loss += sl;
            }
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

    // Persistent GLS across shrink steps: softly cool learned pair weights instead of wiping!
    void on_shrink_update(bool cool_weights = true) {
        if (cool_weights && static_cast<int>(pair_weights.size()) == static_cast<int>(cde.items.size()) * static_cast<int>(cde.items.size())) {
            for (double& w : pair_weights) {
                if (w > 1.0) w = 1.0 + 0.65 * (w - 1.0);
            }
        }
        rebuild_graph(false);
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
        if (item_obs_loss[i] > 0.0) {
            total_obs_loss = std::max(0.0, total_obs_loss - item_obs_loss[i]);
            total_u_loss = std::max(0.0, total_u_loss - item_obs_loss[i]);
            item_obs_loss[i] = 0.0;
        }
        if (item_self_loss[i] > 0.0) {
            total_self_loss = std::max(0.0, total_self_loss - item_self_loss[i]);
            total_u_loss = std::max(0.0, total_u_loss - item_self_loss[i]);
            item_self_loss[i] = 0.0;
        }
        item_u_loss[i] = 0.0;

        cde.move_item(i, new_tf);

        if (!cde.obstacles.empty() && !cde.periodic) {
            double ol = cde.query_obstacle_loss(cde.items[i], nullptr);
            item_obs_loss[i] = ol;
            total_obs_loss += ol;
            item_u_loss[i] += ol;
            total_u_loss += ol;
        }
        if (cde.periodic) {
            double sl = cde.query_periodic_self_loss(cde.items[i], buf.ht_item, nullptr);
            item_self_loss[i] = sl;
            total_self_loss += sl;
            item_u_loss[i] += sl;
            total_u_loss += sl;
        }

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
        double wl = 6.0 * item_obs_loss[i];
        const size_t row = static_cast<size_t>(i) * N;
        if (item_self_loss[i] > 0.0) {
            wl += std::max(2.5, pair_weights[row + i]) * item_self_loss[i];
        }
        for (const auto& h : adj[i]) {
            wl += pair_weights[row + h.other_id] * h.info.severity;
        }
        return wl;
    }

    double max_incident_weight(int i) const {
        double mw = (item_obs_loss[i] > 0.0) ? 6.0 : 0.0;
        const size_t row = static_cast<size_t>(i) * N;
        if (item_self_loss[i] > 0.0) {
            mw = std::max(mw, std::max(2.5, pair_weights[row + i]));
        }
        for (const auto& h : adj[i]) {
            if (pair_weights[row + h.other_id] > mw) mw = pair_weights[row + h.other_id];
        }
        return mw;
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

    // Nudge non-colliding neighbor linearly OR with tiny rotation to create local slack!
    bool nudge_neighbor_for_slack(int nb_id, Pt away_dir) {
        if (item_colliding(nb_id)) return false;
        const auto& it = cde.items[nb_id];
        const int tid = it.type_idx;
        const auto& pp = cde.protos[tid];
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
            if (lo >= 2.2) {
                commit_move(nb_id, {orig.x + u.x * lo, orig.y + u.y * lo, orig.theta});
                return true;
            }
            if (!pp.is_circle) {
                for (double dth : {0.045, -0.045}) {
                    double nt = project_valid_angle(tid, orig.theta + dth);
                    Transform2D cand{orig.x + u.x * 6.0, orig.y + u.y * 6.0, nt};
                    if (cde.is_feasible(tid, cand, nb_id, buf)) {
                        commit_move(nb_id, cand);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // ========================================================================
    // Two-Stage Bounded 5-Axis Adaptive Coordinate Descent (sparrow Sec. 7 / Loshchilov 2011)
    // Axes: Horizontal (±sx,0), Vertical (0,±sy), Diag1 (±sx,±sy), Diag2 (±sx,∓sy), Wiggle (±sr)
    // Passes tight upper_bound = cur_wloss into CDE for instant early-abort!
    // ========================================================================
    Transform2D run_acd_5axis(
        int i, Transform2D tf, double& cur_wl, double& cur_ul,
        double t_start, double t_limit, double r_start, double r_limit, int max_iters) {
        if (cur_wl <= 0.0) return tf;
        const auto& pp = cde.protos[cde.items[i].type_idx];
        const bool is_circ = pp.is_circle;
        double sx = t_start;
        double sy = t_start;
        double sr = is_circ ? 0.0 : r_start;

        auto pick_axis = [&]() -> int {
            if (is_circ) return rng.randint(4);
            int r = rng.randint(6); // 1/6 each for H,V,D1,D2; 2/6 for Wiggle (sparrow Sec. 7!)
            return (r < 4) ? r : 4;
        };

        int axis = pick_axis();
        for (int it = 0; it < max_iters && cur_wl > 0.0; ++it) {
            bool xy_done = (sx < t_limit && sy < t_limit);
            bool r_done = (is_circ || sr < r_limit);
            if (xy_done && r_done) break;
            if (axis < 4 && xy_done) axis = 4;
            else if (axis == 4 && r_done) axis = rng.randint(4);

            double dx = 0.0, dy = 0.0, dth = 0.0;
            if (axis == 0) dx = sx;
            else if (axis == 1) dy = sy;
            else if (axis == 2) { dx = sx; dy = sy; }
            else if (axis == 3) { dx = sx; dy = -sy; }
            else dth = sr;

            Transform2D best_c = tf;
            double best_wl = cur_wl;
            double best_ul = cur_ul;
            bool improved = false;

            for (double sgn : {1.0, -1.0}) {
                Transform2D c = tf;
                c.x += sgn * dx;
                c.y += sgn * dy;
                if (!is_circ && dth != 0.0) {
                    c.theta = project_valid_angle(pp.type_idx, c.theta + sgn * dth);
                }
                if (!cde.clamp_to_container(pp.type_idx, c, buf.item)) continue;
                double ul = 0.0;
                double wl = cde.evaluate_move_loss(i, c, buf, pair_weights, N, &ul, nullptr, best_wl + 1e-9);
                if (wl < best_wl - 1e-9 || (wl == best_wl && ul < best_ul - 1e-9)) {
                    best_wl = wl; best_ul = ul; best_c = c; improved = true;
                    if (best_wl == 0.0) break;
                }
            }

            if (improved) {
                tf = best_c;
                cur_wl = best_wl;
                cur_ul = best_ul;
                // Line-search persistence: keep same axis & expand step (CD_STEP_SUCCESS = 1.1)!
                if (axis == 0) sx *= 1.1;
                else if (axis == 1) sy *= 1.1;
                else if (axis == 2 || axis == 3) { sx *= 1.0488088; sy *= 1.0488088; }
                else sr = std::min(0.35, sr * 1.1);
            } else {
                // Shrink step (CD_STEP_FAIL = 0.5) & switch axis!
                if (axis == 0) sx *= 0.5;
                else if (axis == 1) sy *= 0.5;
                else if (axis == 2 || axis == 3) { sx *= 0.7071068; sy *= 0.7071068; }
                else sr *= 0.5;
                axis = pick_axis();
            }
        }
        return tf;
    }

    // Two-Stage Sparrow Search: Deduplicated Top-3 Uniform Sampling (with upper_bound early-abort)
    // -> Stage 1 Pre-ACD on Top-3 -> Stage 2 Fine-ACD on #1 Winner!
    bool search_and_move_item(
        int i, double win_x0, double win_x1, int n_foc, int n_div,
        bool deep_mode = false, bool allow_wave = false) {
        const auto& it = cde.items[i];
        const auto& pp = cde.protos[it.type_idx];
        const bool is_circ = pp.is_circle;
        const bool use_surr_filter = (!is_circ && pp.local_verts.size() >= 18 && pp.disks.size() > 0);
        const double min_dim = std::max(8.0, std::min(pp.calipers.obb_wid, pp.calipers.obb_len));
        const double dup_xy = 0.05 * min_dim;
        const double dup_th = 0.02; // ~1.15 deg

        Transform2D orig_tf = it.tf;
        double orig_wl = current_weighted_loss(i);
        double orig_ul = item_u_loss[i];

        struct SampleEntry {
            Transform2D tf;
            double wl = std::numeric_limits<double>::infinity();
            double ul = std::numeric_limits<double>::infinity();
        };
        SampleEntry topk[3];
        int topk_n = 0;

        auto insert_sample = [&](Transform2D tf, double wl, double ul) {
            if (!std::isfinite(wl)) return;
            // Deduplicate within (dup_xy, dup_th)
            for (int k = 0; k < topk_n; ++k) {
                double dx = std::fabs(tf.x - topk[k].tf.x);
                if (cde.periodic && cde.L > 1e-6) {
                    double per = cde.frieze_p2 ? (2.0 * cde.L) : cde.L;
                    dx = std::min(dx, std::fabs(per - dx));
                }
                double dy = std::fabs(tf.y - topk[k].tf.y);
                double dth = std::fabs(tf.theta - topk[k].tf.theta);
                dth = std::min(dth, kTwoPi - dth);
                if (dx < dup_xy && dy < dup_xy && (is_circ || dth < dup_th)) {
                    if (wl < topk[k].wl - 1e-9 || (wl == topk[k].wl && ul < topk[k].ul - 1e-9)) {
                        topk[k] = {tf, wl, ul};
                        // Re-sort small 3-element array
                        for (int a = k; a > 0 && (topk[a].wl < topk[a - 1].wl - 1e-9 ||
                                                  (topk[a].wl == topk[a - 1].wl && topk[a].ul < topk[a - 1].ul)); --a) {
                            std::swap(topk[a], topk[a - 1]);
                        }
                    }
                    return;
                }
            }
            if (topk_n < 3) {
                topk[topk_n++] = {tf, wl, ul};
            } else if (wl < topk[2].wl - 1e-9 || (wl == topk[2].wl && ul < topk[2].ul - 1e-9)) {
                topk[2] = {tf, wl, ul};
            } else {
                return;
            }
            for (int a = topk_n - 1; a > 0 && (topk[a].wl < topk[a - 1].wl - 1e-9 ||
                                               (topk[a].wl == topk[a - 1].wl && topk[a].ul < topk[a - 1].ul)); --a) {
                std::swap(topk[a], topk[a - 1]);
            }
        };

        auto cur_ub = [&]() -> double {
            return (topk_n >= 3) ? (topk[2].wl + 1e-8) : std::numeric_limits<double>::infinity();
        };

        // Seed #0: current pose
        insert_sample(orig_tf, orig_wl, orig_ul);

        auto eval_and_insert = [&](Transform2D cand) -> double {
            if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) return std::numeric_limits<double>::infinity();
            double ub = cur_ub();
            double ul = 0.0;
            double wl = cde.evaluate_move_loss(i, cand, buf, pair_weights, N, &ul, nullptr, ub);
            if (wl <= ub) insert_sample(cand, wl, ul);
            return wl;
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
                    if (!is_circ && tsign != 0.0) {
                        c.theta = project_valid_angle(pp.type_idx, c.theta + tsign * 0.08);
                    }
                    if (eval_and_insert(c) == 0.0) {
                        commit_move(i, topk[0].tf);
                        return true;
                    }
                }
            }
            if (!is_circ) {
                for (double dth : {kPi, 0.5 * kPi, -0.5 * kPi}) {
                    Transform2D c = orig_tf;
                    c.theta = project_valid_angle(pp.type_idx, c.theta + dth);
                    if (eval_and_insert(c) == 0.0) {
                        commit_move(i, topk[0].tf);
                        return true;
                    }
                }
            }
        }

        // 1b. Convex-Deficiency Pocket Teleportation (periodic p2/p1 + flat + ghost mold hosts!)
        // Teleports small polygons & circles across U-shape walls directly into rotated Hull(P)\P PoIs!
        if (allow_pocket_teleport && it.type_idx >= 0 &&
            static_cast<size_t>(it.type_idx) < can_be_pocket_guest.size() &&
            can_be_pocket_guest[it.type_idx]) {
            auto probe_host_pose = [&](int h_tid, Transform2D h_tf) -> bool {
                const auto& h_pp = cde.protos[h_tid];
                for (const auto& anc : h_pp.pocket_anchors) {
                    if (pp.area > 1.35 * anc.area) continue;
                    if (is_circ && pp.radius + 0.5 * cde.g_eff > anc.radius * 1.55) continue;
                    Pt wp = h_tf.apply(anc.pos);
                    if (!cde.periodic && (wp.x < win_x0 - 150.0 || wp.x > win_x1 + 150.0)) continue;
                    if (is_circ) {
                        const double jr = std::max(2.0, 0.25 * std::fabs(anc.radius - pp.radius));
                        Transform2D c0{wp.x, wp.y, 0.0};
                        if (eval_and_insert(c0) == 0.0) return true;
                        Transform2D c1{wp.x + rng.uniform(-jr, jr), wp.y + rng.uniform(-jr, jr), 0.0};
                        if (eval_and_insert(c1) == 0.0) return true;
                    } else {
                        const double guest_ref = !pp.calipers.top_hull_edge_angles.empty()
                                                     ? pp.calipers.top_hull_edge_angles[0]
                                                     : pp.calipers.obb_angle;
                        const double base_wall = h_tf.theta + anc.inner_wall_angle - guest_ref;
                        for (int m = 0; m < 4; ++m) {
                            double th = project_valid_angle(pp.type_idx, base_wall + m * (0.5 * kPi));
                            Transform2D c{wp.x, wp.y, th};
                            if (eval_and_insert(c) == 0.0) return true;
                        }
                        if (std::fabs(std::sin(2.0 * (anc.inner_wall_angle - anc.bridge_angle))) > 0.14) {
                            const double base_br = h_tf.theta + anc.bridge_angle - pp.calipers.obb_angle;
                            for (int m : {0, 2}) {
                                double th = project_valid_angle(pp.type_idx, base_br + m * (0.5 * kPi));
                                Transform2D c{wp.x, wp.y, th};
                                if (eval_and_insert(c) == 0.0) return true;
                            }
                        }
                        if (h_tid == it.type_idx) {
                            for (double dth : {0.0, kPi}) {
                                double th = project_valid_angle(pp.type_idx, h_tf.theta + dth);
                                Transform2D c{wp.x, wp.y, th};
                                if (eval_and_insert(c) == 0.0) return true;
                            }
                        }
                    }
                }
                return false;
            };

            const int start_h = (N > 0) ? rng.randint(N) : 0;
            int checked_hosts = 0;
            const int max_hosts = cde.periodic ? 12 : 10;
            for (int step = 0; step < N && checked_hosts < max_hosts; ++step) {
                int h = (start_h + step) % N;
                if (h == i || !cde.items[h].active) continue;
                int h_tid = cde.items[h].type_idx;
                if (h_tid < 0 || !is_pocket_host_type[h_tid]) continue;
                checked_hosts++;
                if (probe_host_pose(h_tid, cde.items[h].tf)) {
                    commit_move(i, topk[0].tf);
                    return true;
                }
                if (cde.frieze_p2 && h < static_cast<int>(cde.ht_items.size()) && cde.ht_items[h].active) {
                    if (probe_host_pose(h_tid, cde.ht_items[h].tf)) {
                        commit_move(i, topk[0].tf);
                        return true;
                    }
                }
            }
            // Also check frozen ghost mold obstacles (in Mold-Matched End-Cap mode!)
            int checked_obs = 0;
            for (const auto& ob : cde.obstacles) {
                if (checked_obs >= 6) break;
                if (!ob.active || ob.type_idx < 0 || !is_pocket_host_type[ob.type_idx]) continue;
                checked_obs++;
                if (probe_host_pose(ob.type_idx, ob.tf)) {
                    commit_move(i, topk[0].tf);
                    return true;
                }
            }
        }

        auto sample_angle = [&](bool prefer_smart) -> double {
            if (is_circ) return 0.0;
            if (prefer_smart && !pp.smart_angles.empty() && rng.u01() < 0.45) {
                return pp.smart_angles[rng.randint(static_cast<int>(pp.smart_angles.size()))];
            }
            // 16 uniform rotations (22.5 deg steps, sparrow Sec. 7) projected into valid intervals
            double a = (kTwoPi / 16.0) * rng.randint(16);
            return project_valid_angle(pp.type_idx, a);
        };

        // 2. Focused Uniform Sampling inside local expanded AABB (sparrow T_foc = 25)
        const double foc_rx = std::max(35.0, 0.70 * it.aabb.width());
        const double foc_ry = std::max(35.0, 0.70 * it.aabb.height());
        const int foc_tries = use_surr_filter ? (n_foc * 2) : n_foc;
        int foc_exact = n_foc;
        for (int k = 0; k < foc_tries && foc_exact > 0 && topk[0].wl > 0.0; ++k) {
            Transform2D c = orig_tf;
            c.x += rng.uniform(-foc_rx, foc_rx);
            c.y += rng.uniform(-foc_ry, foc_ry);
            if (!is_circ) {
                if ((k & 3) == 0) c.theta = sample_angle(true);
                else c.theta = project_valid_angle(pp.type_idx, orig_tf.theta + rng.uniform(-0.35, 0.35));
            }
            if (use_surr_filter && topk_n >= 3) {
                double ub_s = topk[2].wl * 1.15 + 1e-3;
                double sl = cde.evaluate_move_surrogate_loss(i, c, buf, pair_weights, N, ub_s);
                if (!std::isfinite(sl) || sl > ub_s) continue;
            }
            foc_exact--;
            if (eval_and_insert(c) == 0.0) {
                commit_move(i, topk[0].tf);
                return true;
            }
        }

        // 3. Container-Wide Uniform Sampling across 16 uniform rotations (sparrow T_div = 50)
        Transform2D best_div_tf = orig_tf;
        double best_div_wl = std::numeric_limits<double>::infinity();
        const int div_tries = use_surr_filter ? (n_div * 3) : n_div;
        int div_exact = n_div;
        for (int k = 0; k < div_tries && div_exact > 0 && topk[0].wl > 0.0; ++k) {
            Transform2D c;
            if (cde.periodic) {
                c.x = rng.uniform(0.0, cde.L);
            } else {
                c.x = (rng.u01() < 0.60) ? rng.uniform(win_x0, win_x1) : rng.uniform(0.0, cde.L);
            }
            c.y = rng.uniform(0.0, cde.W);
            c.theta = sample_angle(true);
            if (use_surr_filter && topk_n >= 3) {
                double ub_s = topk[2].wl * 1.12 + 1e-3;
                double sl = cde.evaluate_move_surrogate_loss(i, c, buf, pair_weights, N, ub_s);
                if (!std::isfinite(sl) || sl > ub_s) continue;
            }
            div_exact--;
            double wl = eval_and_insert(c);
            if (wl < best_div_wl) { best_div_wl = wl; best_div_tf = c; }
            if (topk[0].wl == 0.0) {
                commit_move(i, topk[0].tf);
                return true;
            }
        }

        // 4. Two-Stage 5-Axis Adaptive Coordinate Descent (sparrow Sec. 7!):
        // Stage 1: Pre-refine ALL <=3 distinct top candidates (0.22 -> 0.02 * min_dim, 5deg -> 1deg)
        int best_k = 0;
        const int s1_iters = deep_mode ? 20 : 14;
        for (int k = 0; k < topk_n; ++k) {
            topk[k].tf = run_acd_5axis(
                i, topk[k].tf, topk[k].wl, topk[k].ul,
                0.22 * min_dim, 0.02 * min_dim, 0.087, 0.0175, s1_iters);
            if (topk[k].wl < topk[best_k].wl - 1e-9 ||
                (topk[k].wl == topk[best_k].wl && topk[k].ul < topk[best_k].ul - 1e-9)) {
                best_k = k;
            }
            if (topk[best_k].wl == 0.0) break;
        }

        // Stage 2: Final high-precision ACD ONLY on #1 winner (0.015 -> 0.001 * min_dim, 0.5deg -> 0.05deg!)
        if (topk[best_k].wl > 0.0) {
            const int s2_iters = deep_mode ? 28 : 18;
            topk[best_k].tf = run_acd_5axis(
                i, topk[best_k].tf, topk[best_k].wl, topk[best_k].ul,
                0.015 * min_dim, std::min(0.22, 0.001 * min_dim), 0.009, 0.0009, s2_iters);
        }

        if (topk[best_k].wl < orig_wl - 1e-9 || (topk[best_k].wl == orig_wl && topk[best_k].ul < orig_ul - 1e-9)) {
            commit_move(i, topk[best_k].tf);
            return true;
        }

        // 5. Controlled Sparrow Domino-Wave Escape when stalled
        if (allow_wave && std::isfinite(best_div_wl) && best_div_wl < orig_wl * 1.12 &&
            max_incident_weight(i) > 3.5 && rng.u01() < 0.25) {
            if (cde.clamp_to_container(pp.type_idx, best_div_tf, buf.item)) {
                commit_move(i, best_div_tf);
                return true;
            }
        }
        return false;
    }

    // Sparrow Alg. 12: Large-Item Swap + PoI-Contained Small-Item Teleport!
    bool apply_large_swap_teleport() {
        double max_ha = 0.0;
        for (const auto& pp : cde.protos) max_ha = std::max(max_ha, pp.hull_area);
        std::vector<int> large_ids;
        std::vector<int> coll_large;
        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active) continue;
            if (cde.protos[cde.items[i].type_idx].hull_area >= 0.42 * max_ha) {
                large_ids.push_back(i);
                if (item_colliding(i)) coll_large.push_back(i);
            }
        }
        if (large_ids.size() < 2) return false;
        int a = !coll_large.empty() ? coll_large[rng.randint(static_cast<int>(coll_large.size()))]
                                    : large_ids[rng.randint(static_cast<int>(large_ids.size()))];
        int b = -1;
        for (int tries = 0; tries < 24; ++tries) {
            int cand = large_ids[rng.randint(static_cast<int>(large_ids.size()))];
            if (cand != a) {
                b = cand;
                if (cde.items[cand].type_idx != cde.items[a].type_idx) break;
            }
        }
        if (b < 0) return false;

        Transform2D old_a = cde.items[a].tf;
        Transform2D old_b = cde.items[b].tf;
        Transform2D new_a{old_b.x, old_b.y, old_a.theta};
        Transform2D new_b{old_a.x, old_a.y, old_b.theta};
        if (!cde.clamp_to_container(cde.items[a].type_idx, new_a, buf.item) ||
            !cde.clamp_to_container(cde.items[b].type_idx, new_b, buf.item)) {
            return false;
        }

        // Snapshot PoIs of all other items before moving a and b
        cde.move_item(a, new_a);
        cde.move_item(b, new_b);
        const PlacedItem& pa = cde.items[a];
        const PlacedItem& pb = cde.items[b];

        // Teleport any item whose PoI now lies inside swapped item a or b into the vacated cavity!
        const double dx_a2b = old_a.x - new_a.x;
        const double dy_a2b = old_a.y - new_a.y;
        const double dx_b2a = old_b.x - new_b.x;
        const double dy_b2a = old_b.y - new_b.y;
        auto inside_item = [](Pt p, const PlacedItem& host) -> bool {
            if (p.x < host.aabb.min_x || p.x > host.aabb.max_x || p.y < host.aabb.min_y || p.y > host.aabb.max_y) {
                return false;
            }
            if (host.is_circle) return dist2(p, host.poi) <= host.radius * host.radius;
            return point_in_polygon(p, host.verts) != 0;
        };

        for (int c = 0; c < N; ++c) {
            if (c == a || c == b || !cde.items[c].active) continue;
            Pt pc = cde.items[c].poi;
            if (inside_item(pc, pa)) {
                Transform2D tc = cde.items[c].tf;
                tc.x += dx_a2b; tc.y += dy_a2b;
                if (cde.clamp_to_container(cde.items[c].type_idx, tc, buf.item)) cde.move_item(c, tc);
            } else if (inside_item(pc, pb)) {
                Transform2D tc = cde.items[c].tf;
                tc.x += dx_b2a; tc.y += dy_b2a;
                if (cde.clamp_to_container(cde.items[c].type_idx, tc, buf.item)) cde.move_item(c, tc);
            }
        }
        rebuild_graph(false);
        return true;
    }

    std::array<double, GeoBanditLNS::kDim> build_bandit_context(
        int strikes_since_best, int stall_limit, bool deep_mode) const {
        std::array<double, GeoBanditLNS::kDim> x{};
        int n_coll = 0;
        int n_wall_pinch = 0;
        double sum_w = 0.0, max_w = 1.0;
        int w_cnt = 0;
        const double pinch_pad = 25.0;
        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active || !item_colliding(i)) continue;
            n_coll++;
            const auto& a = cde.items[i].aabb;
            bool near_wall = (a.min_y < pinch_pad || a.max_y > cde.W - pinch_pad ||
                              (!cde.periodic && (a.min_x < pinch_pad || a.max_x > cde.L - pinch_pad)) ||
                              item_obs_loss[i] > 1e-12);
            if (near_wall) n_wall_pinch++;
            double mw = max_incident_weight(i);
            sum_w += mw;
            if (mw > max_w) max_w = mw;
            w_cnt++;
        }
        double mean_w = (w_cnt > 0) ? (sum_w / w_cnt) : 1.0;
        x[0] = 1.0;
        x[1] = std::clamp(static_cast<double>(n_coll) / std::max(1, N), 0.0, 1.0);
        x[2] = std::clamp(std::log1p(std::max(0.0, total_u_loss)) / 14.0, 0.0, 1.0);
        x[3] = std::clamp(static_cast<double>(strikes_since_best) / std::max(1, stall_limit), 0.0, 1.0);
        x[4] = 1.0 - std::exp(-0.15 * (max_w / std::max(1.0, mean_w)));
        x[5] = cde.periodic ? 1.0 : 0.0;
        x[6] = cde.frieze_p2 ? 1.0 : 0.0;
        x[7] = deep_mode ? 1.0 : 0.0;
        x[8] = area_cv_norm;
        x[9] = (n_coll > 0) ? (static_cast<double>(n_wall_pinch) / n_coll) : 0.0;
        return x;
    }

    // Fast 24x8 coarse occupancy grid scan (< 20 microseconds) to locate the largest interior void pocket!
    bool find_largest_void_pocket(Pt& out_center) const {
        constexpr int GX = 24;
        constexpr int GY = 8;
        if (cde.L <= 1.0 || cde.W <= 1.0) return false;
        const double cw = cde.L / GX;
        const double ch = cde.W / GY;
        uint8_t occ[GX * GY]{};

        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active) continue;
            const auto& it = cde.items[i];
            // Stamp surrogate disks (fast conservative interior occupancy!)
            for (int k = 0; k < it.soa.n; ++k) {
                double dx = it.soa.x[k];
                double dy = it.soa.y[k];
                double r = it.soa.r[k];
                int ix0 = std::clamp(static_cast<int>(std::floor((dx - r) / cw)), 0, GX - 1);
                int ix1 = std::clamp(static_cast<int>(std::floor((dx + r) / cw)), 0, GX - 1);
                int iy0 = std::clamp(static_cast<int>(std::floor((dy - r) / ch)), 0, GY - 1);
                int iy1 = std::clamp(static_cast<int>(std::floor((dy + r) / ch)), 0, GY - 1);
                for (int iy = iy0; iy <= iy1; ++iy) {
                    for (int ix = ix0; ix <= ix1; ++ix) {
                        occ[iy * GX + ix] = 1;
                    }
                }
            }
        }
        // Score each empty cell by number of empty 3x3 neighbors (prefers genuine open pockets!)
        int best_score = -1;
        int best_ix = -1, best_iy = -1;
        for (int iy = 0; iy < GY; ++iy) {
            for (int ix = 0; ix < GX; ++ix) {
                if (occ[iy * GX + ix]) continue;
                int sc = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = iy + dy;
                    if (ny < 0 || ny >= GY) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = ix + dx;
                        if (cde.periodic) nx = (nx + GX) % GX;
                        if (nx < 0 || nx >= GX) continue;
                        if (!occ[ny * GX + nx]) sc++;
                    }
                }
                if (sc > best_score) {
                    best_score = sc;
                    best_ix = ix;
                    best_iy = iy;
                }
            }
        }
        if (best_ix < 0) return false;
        out_center = {(best_ix + 0.5) * cw, (best_iy + 0.5) * ch};
        return true;
    }

    int apply_alns_perturbation(double win_x0, double win_x1, int op, const Timer& global_timer, bool deep_explore = false) {
        if (global_timer.past_reserve(1.1)) return -1;
        int worst_i = -1;
        double worst_l = -1.0;
        for (int i = 0; i < N; ++i) {
            if (!cde.items[i].active || !item_colliding(i)) continue;
            double wl = current_weighted_loss(i);
            if (wl > worst_l) { worst_l = wl; worst_i = i; }
        }
        if (worst_i < 0) return -1;

        const int cluster_cap = deep_explore ? 14 : 9;
        std::vector<int> nbrs;

        if (op == 0) {
            // Arm 0: Sparrow Large-Item Swap + PoI-Contained Cavity Teleport
            if (!apply_large_swap_teleport()) {
                int partner = -1;
                for (int tries = 0; tries < 24; ++tries) {
                    int j = rng.randint(N);
                    if (j != worst_i && cde.items[j].active) { partner = j; break; }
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
                    }
                }
            }
        } else if (op == 1) {
            // Arm 1: GLS High-Stress Deadlock Cluster Evict + 5-Axis ACD Repair
            cde.query_neighbors_within_radius(worst_i, deep_explore ? 280.0 : 210.0, buf, nbrs);
            std::vector<int> cluster;
            cluster.push_back(worst_i);
            for (int j : nbrs) {
                if (static_cast<int>(cluster.size()) >= cluster_cap) break;
                cluster.push_back(j);
            }
            std::sort(cluster.begin(), cluster.end(), [&](int a, int b) {
                return cde.protos[cde.items[a].type_idx].area > cde.protos[cde.items[b].type_idx].area;
            });
            for (int id : cluster) cde.remove_item(id);
            rebuild_graph(false);
            for (int id : cluster) {
                const auto& pp = cde.protos[cde.items[id].type_idx];
                const double md = std::max(8.0, std::min(pp.calipers.obb_wid, pp.calipers.obb_len));
                Transform2D best_tf = cde.items[id].tf;
                cde.clamp_to_container(pp.type_idx, best_tf, buf.item);
                if (global_timer.past_reserve(1.1)) {
                    commit_move(id, best_tf);
                    continue;
                }
                double best_ul = 0.0;
                double best_wl = cde.evaluate_move_loss(id, best_tf, buf, pair_weights, N, &best_ul);
                double cx0 = std::max(0.0, best_tf.x - 520.0);
                double cx1 = std::min(cde.L, best_tf.x + 520.0);
                for (int k = 0; k < 48 && best_wl > 0.0; ++k) {
                    Transform2D cand;
                    cand.x = cde.periodic ? rng.uniform(0.0, cde.L) : rng.uniform(cx0, cx1);
                    cand.y = rng.uniform(0.0, cde.W);
                    cand.theta = pp.is_circle ? 0.0 : project_valid_angle(pp.type_idx, (kTwoPi / 16.0) * rng.randint(16));
                    if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                    double ul = 0.0;
                    double wl = cde.evaluate_move_loss(id, cand, buf, pair_weights, N, &ul, nullptr, best_wl + 1e-8);
                    if (wl < best_wl) { best_wl = wl; best_ul = ul; best_tf = cand; }
                }
                if (best_wl > 0.0) best_tf = run_acd_5axis(id, best_tf, best_wl, best_ul, 0.15 * md, 0.01 * md, 0.06, 0.005, 16);
                commit_move(id, best_tf);
            }
        } else if (op == 2) {
            // Arm 2: Coarse-Grid Void-Pocket Blocker Destroy + Pocket-Guided Re-insert!
            Pt void_c{0.0, 0.0};
            bool has_void = find_largest_void_pocket(void_c);
            std::vector<int> evict;
            if (has_void) {
                // Find blocking items bordering the detected void pocket!
                std::vector<std::pair<double, int>> dist_list;
                dist_list.reserve(N);
                for (int j = 0; j < N; ++j) {
                    if (!cde.items[j].active || j == worst_i) continue;
                    Pt pc{0.5 * (cde.items[j].aabb.min_x + cde.items[j].aabb.max_x),
                          0.5 * (cde.items[j].aabb.min_y + cde.items[j].aabb.max_y)};
                    double d2 = dist2(pc, void_c);
                    dist_list.push_back({d2, j});
                }
                std::sort(dist_list.begin(), dist_list.end());
                int take = std::min<int>(deep_explore ? 8 : 5, static_cast<int>(dist_list.size()));
                for (int k = 0; k < take; ++k) evict.push_back(dist_list[k].second);
            } else {
                // Fallback: evict small filler pieces around worst_i
                cde.query_neighbors_within_radius(worst_i, 380.0, buf, nbrs);
                double max_a = 0.0;
                for (const auto& pp : cde.protos) max_a = std::max(max_a, pp.area);
                for (int j : nbrs) {
                    if (cde.protos[cde.items[j].type_idx].area < 0.28 * max_a && static_cast<int>(evict.size()) < 14) {
                        evict.push_back(j);
                    }
                }
            }

            if (!evict.empty()) {
                for (int id : evict) cde.remove_item(id);
                rebuild_graph(false);
                // First try moving worst_i directly into the opened void pocket!
                if (has_void && !global_timer.past_reserve(1.1)) {
                    const auto& pp = cde.protos[cde.items[worst_i].type_idx];
                    const double md = std::max(8.0, std::min(pp.calipers.obb_wid, pp.calipers.obb_len));
                    Transform2D best_tf = cde.items[worst_i].tf;
                    double best_ul = 0.0;
                    double best_wl = cde.evaluate_move_loss(worst_i, best_tf, buf, pair_weights, N, &best_ul);
                    for (int k = 0; k < 24 && best_wl > 0.0; ++k) {
                        Transform2D cand{
                            void_c.x + rng.normal() * 85.0,
                            void_c.y + rng.normal() * 85.0,
                            pp.is_circle ? 0.0 : project_valid_angle(pp.type_idx, (kTwoPi / 16.0) * rng.randint(16))
                        };
                        if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                        double ul = 0.0;
                        double wl = cde.evaluate_move_loss(worst_i, cand, buf, pair_weights, N, &ul, nullptr, best_wl + 1e-8);
                        if (wl < best_wl) { best_wl = wl; best_ul = ul; best_tf = cand; }
                    }
                    if (best_wl > 0.0) best_tf = run_acd_5axis(worst_i, best_tf, best_wl, best_ul, 0.16 * md, 0.01 * md, 0.06, 0.005, 16);
                    commit_move(worst_i, best_tf);
                } else if (!global_timer.past_reserve(1.1)) {
                    search_and_move_item(worst_i, win_x0, win_x1, 20, 26, true, false);
                }
                // Re-insert evicted blockers (largest first) with ACD
                std::sort(evict.begin(), evict.end(), [&](int a, int b) {
                    return cde.protos[cde.items[a].type_idx].area > cde.protos[cde.items[b].type_idx].area;
                });
                for (int id : evict) {
                    const auto& pp = cde.protos[cde.items[id].type_idx];
                    const double md = std::max(8.0, std::min(pp.calipers.obb_wid, pp.calipers.obb_len));
                    Transform2D best_tf = cde.items[id].tf;
                    cde.clamp_to_container(pp.type_idx, best_tf, buf.item);
                    if (global_timer.past_reserve(1.1)) {
                        commit_move(id, best_tf);
                        continue;
                    }
                    double best_ul = 0.0;
                    double best_wl = cde.evaluate_move_loss(id, best_tf, buf, pair_weights, N, &best_ul);
                    for (int k = 0; k < 48 && best_wl > 0.0; ++k) {
                        Transform2D cand;
                        if (has_void && k < 16) {
                            cand.x = void_c.x + rng.normal() * 140.0;
                            cand.y = void_c.y + rng.normal() * 140.0;
                        } else {
                            cand.x = rng.uniform(0.0, cde.L);
                            cand.y = rng.uniform(0.0, cde.W);
                        }
                        cand.theta = pp.is_circle ? 0.0 : project_valid_angle(pp.type_idx, (kTwoPi / 16.0) * rng.randint(16));
                        if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                        double ul = 0.0;
                        double wl = cde.evaluate_move_loss(id, cand, buf, pair_weights, N, &ul, nullptr, best_wl + 1e-8);
                        if (wl < best_wl) { best_wl = wl; best_ul = ul; best_tf = cand; }
                    }
                    if (best_wl > 0.0) best_tf = run_acd_5axis(id, best_tf, best_wl, best_ul, 0.15 * md, 0.01 * md, 0.06, 0.005, 16);
                    commit_move(id, best_tf);
                }
            }
        } else {
            // Arm 3: Frontier / Wall / Obstacle-Pinch Evict + Cooperative Compaction + Multi-Angle Repair
            cde.query_neighbors_within_radius(worst_i, deep_explore ? 320.0 : 250.0, buf, nbrs);
            std::vector<int> evict;
            evict.push_back(worst_i);
            for (int j : nbrs) {
                if (item_colliding(j) && static_cast<int>(evict.size()) < cluster_cap) evict.push_back(j);
            }
            for (int j : nbrs) {
                if (!item_colliding(j) && static_cast<int>(evict.size()) < cluster_cap) evict.push_back(j);
            }
            std::sort(evict.begin(), evict.end(), [&](int a, int b) {
                return cde.protos[cde.items[a].type_idx].area > cde.protos[cde.items[b].type_idx].area;
            });
            for (int id : evict) cde.remove_item(id);
            rebuild_graph(false);
            if (!cde.periodic && is_zero_collision() && !global_timer.past_reserve(1.2)) {
                BarrierVBDConfig vcfg;
                vcfg.num_passes = 2;
                vcfg.d_hat_init = 2.0;
                vcfg.d_hat_final = 0.8;
                vcfg.time_budget_ms = 18.0;
                barrier_vbd_compact(cde, vcfg);
            } else if (!cde.periodic && colliding_edges <= static_cast<int>(evict.size()) * 2 && total_obs_loss <= 1e-12) {
                compact_left_feasible(cde, 1, &global_timer);
            }
            rebuild_graph(false);
            for (int id : evict) {
                const auto& pp = cde.protos[cde.items[id].type_idx];
                const double md = std::max(8.0, std::min(pp.calipers.obb_wid, pp.calipers.obb_len));
                Transform2D best_tf = cde.items[id].tf;
                cde.clamp_to_container(pp.type_idx, best_tf, buf.item);
                if (global_timer.past_reserve(1.1)) {
                    commit_move(id, best_tf);
                    continue;
                }
                double best_ul = 0.0;
                double best_wl = cde.evaluate_move_loss(id, best_tf, buf, pair_weights, N, &best_ul);
                for (int k = 0; k < 60 && best_wl > 0.0; ++k) {
                    Transform2D cand;
                    cand.x = rng.uniform(0.0, cde.L);
                    cand.y = rng.uniform(0.0, cde.W);
                    cand.theta = pp.is_circle ? 0.0 : project_valid_angle(pp.type_idx, (kTwoPi / 16.0) * rng.randint(16));
                    if (!cde.clamp_to_container(pp.type_idx, cand, buf.item)) continue;
                    double ul = 0.0;
                    double wl = cde.evaluate_move_loss(id, cand, buf, pair_weights, N, &ul, nullptr, best_wl + 1e-8);
                    if (wl < best_wl) { best_wl = wl; best_ul = ul; best_tf = cand; }
                }
                if (best_wl > 0.0) best_tf = run_acd_5axis(id, best_tf, best_wl, best_ul, 0.15 * md, 0.01 * md, 0.06, 0.005, 16);
                commit_move(id, best_tf);
            }
        }
        return op;
    }

    // Exact Sparrow GLS Separation (Random-Order Shuffle, Non-Colliding-Only 0.95 Cooling,
    // 2% Substantial Improvement Reset, and restore_but_keep_weights Backtracking!)
    bool separate(double budget_sec, const Timer& global_timer, int stall_limit = 90, bool deep_mode = false) {
        if (is_zero_collision()) return true;

        auto t_start = Clock::now();
        auto step_expired = [&]() {
            if (global_timer.past_reserve(1.3)) return true;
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
            if (pool.size() > 8) pool.resize(8);
        };

        // Track sparse elevated pair indices for O(#elevated) non-colliding cooling!
        std::vector<int> elevated_idx;
        std::vector<uint8_t> in_elevated(static_cast<size_t>(N) * N, 0);
        std::vector<uint32_t> coll_stamp(static_cast<size_t>(N) * N, 0);
        uint32_t cur_stamp = 0;
        for (int i = 0; i < N; ++i) {
            for (int j = i; j < N; ++j) {
                int idx = i * N + j;
                if (pair_weights[idx] > 1.0001) {
                    in_elevated[idx] = 1;
                    elevated_idx.push_back(idx);
                }
            }
        }

        double best_loss = total_u_loss;
        double subst_loss = total_u_loss;
        save_snapshot(best_loss);

        int strikes_since_alns = 0;
        int strikes_since_best = 0;
        double window_pad = 380.0;
        std::vector<int> active_list;
        std::vector<int> nbr_tmp;

        for (int strike = 0; strike < 6000; ++strike) {
            if (is_zero_collision()) return true;
            if (step_expired() || strikes_since_best >= stall_limit) break;

            double min_cx = cde.L, max_cx = 0.0;
            active_list.clear();
            for (int i = 0; i < N; ++i) {
                if (cde.items[i].active && item_colliding(i)) {
                    active_list.push_back(i);
                    min_cx = std::min(min_cx, cde.items[i].aabb.min_x);
                    max_cx = std::max(max_cx, cde.items[i].aabb.max_x);
                }
            }
            if (active_list.empty()) return true;

            double win_x0 = cde.periodic ? 0.0 : std::max(0.0, min_cx - window_pad);
            double win_x1 = cde.periodic ? cde.L : std::min(cde.L, max_cx + window_pad);

            // Nudge non-colliding blocking neighbors for slack
            if ((strike & 1) == 1) {
                int seed_id = active_list[rng.randint(static_cast<int>(active_list.size()))];
                Pt seed_c{cde.items[seed_id].tf.x, cde.items[seed_id].tf.y};
                cde.query_neighbors_within_radius(seed_id, 180.0, buf, nbr_tmp);
                int nudged = 0;
                for (int nb : nbr_tmp) {
                    if (!item_colliding(nb) && nudged < 7) {
                        Pt away{cde.items[nb].tf.x - seed_c.x, cde.items[nb].tf.y - seed_c.y};
                        if (nudge_neighbor_for_slack(nb, away)) nudged++;
                    }
                }
            }

            // Sparrow Alg. 10: Random-order shuffle of colliding items (eliminates deterministic 2-cycles!)
            for (int k = static_cast<int>(active_list.size()) - 1; k > 0; --k) {
                std::swap(active_list[k], active_list[rng.randint(k + 1)]);
            }

            int n_foc = (N <= 100) ? (deep_mode ? 25 : 20) : (deep_mode ? 20 : 15);
            int n_div = (N <= 100) ? (deep_mode ? 40 : 30) : (deep_mode ? 30 : 22);
            bool allow_wave = (strikes_since_best >= 6);

            for (int id : active_list) {
                if (is_zero_collision()) return true;
                if (step_expired()) break;
                if (!item_colliding(id)) continue;
                search_and_move_item(id, win_x0, win_x1, n_foc, n_div, deep_mode || (active_list.size() <= 4), allow_wave);
            }

            if (is_zero_collision()) return true;

            if (total_u_loss < best_loss - 1e-9) {
                best_loss = total_u_loss;
                save_snapshot(best_loss);
            }
            // Sparrow 2% Substantial-Improvement Reset (Alg. 9)!
            if (total_u_loss < subst_loss * 0.98) {
                subst_loss = total_u_loss;
                strikes_since_best = 0;
                strikes_since_alns = 0;
            } else {
                strikes_since_best++;
                strikes_since_alns++;
            }

            // Exact Sparrow Alg. 8 GLS Weight Update EVERY iteration:
            //   - Colliding pair: w *= 1.2 + 0.8*(sev/max_sev), capped at 1e8
            //   - Non-colliding elevated pair ONLY: w = max(1.0, w * 0.95)
            ++cur_stamp;
            double max_sev = 0.0;
            for (int i = 0; i < N; ++i) {
                if (item_self_loss[i] > max_sev) max_sev = item_self_loss[i];
                for (const auto& h : adj[i]) {
                    if (h.info.severity > max_sev) max_sev = h.info.severity;
                }
            }
            if (max_sev > 1e-12) {
                for (int i = 0; i < N; ++i) {
                    const size_t row = static_cast<size_t>(i) * N;
                    if (item_self_loss[i] > 1e-12) {
                        int idx = i * N + i;
                        coll_stamp[idx] = cur_stamp;
                        double mult = 1.2 + 0.8 * (item_self_loss[i] / max_sev);
                        pair_weights[idx] = std::min(1e8, std::max(2.5, pair_weights[idx]) * mult);
                        if (!in_elevated[idx]) { in_elevated[idx] = 1; elevated_idx.push_back(idx); }
                    }
                    for (const auto& h : adj[i]) {
                        int j = h.other_id;
                        if (i < j) {
                            int idx = i * N + j;
                            coll_stamp[idx] = cur_stamp;
                            double mult = 1.2 + 0.8 * (h.info.severity / max_sev);
                            double nw = std::min(1e8, pair_weights[idx] * mult);
                            pair_weights[row + j] = nw;
                            pair_weights[static_cast<size_t>(j) * N + i] = nw;
                            if (!in_elevated[idx]) { in_elevated[idx] = 1; elevated_idx.push_back(idx); }
                        }
                    }
                }
            }
            // Cool ONLY non-colliding elevated pairs by 0.95 (O(#elevated)!)
            size_t write_pos = 0;
            for (size_t k = 0; k < elevated_idx.size(); ++k) {
                int idx = elevated_idx[k];
                if (coll_stamp[idx] == cur_stamp) {
                    elevated_idx[write_pos++] = idx;
                } else {
                    int i = idx / N;
                    int j = idx % N;
                    double nw = std::max(1.0, pair_weights[idx] * 0.95);
                    pair_weights[idx] = nw;
                    if (i != j) pair_weights[j * N + i] = nw;
                    if (nw > 1.0001) {
                        elevated_idx[write_pos++] = idx;
                    } else {
                        in_elevated[idx] = 0;
                    }
                }
            }
            elevated_idx.resize(write_pos);

            // Sparrow restore_but_keep_weights + Large-Item Swap / ALNS escape!
            if (strikes_since_alns >= 8) {
                window_pad = std::min(cde.L, window_pad * 1.8 + 350.0);
                // Restore best near-feasible geometry while KEEPING learned GLS weights!
                if (!pool.empty() && total_u_loss > 1.5 * best_loss) {
                    // Folded half-normal bias toward best snapshots in pool (sparrow Sec. 9)
                    double z = std::min(0.999, std::fabs(rng.normal() * 0.30));
                    int pi = std::min<int>(static_cast<int>(pool.size()) - 1, static_cast<int>(z * pool.size()));
                    const auto& snap = pool[pi];
                    for (int i = 0; i < N; ++i) {
                        if (cde.items[i].active) cde.move_item(i, snap.tfs[i]);
                    }
                    rebuild_graph(false);
                }
                auto ctx = build_bandit_context(strikes_since_best, stall_limit, deep_mode);
                std::array<bool, GeoBanditLNS::kArms> allowed = {true, true, true, true};
                int chosen_op = bandit.select_arm(ctx, rng, allowed);
                double before_alns = total_u_loss;
                auto t_op0 = Clock::now();
                int op = apply_alns_perturbation(win_x0, win_x1, chosen_op, global_timer, strikes_since_best >= 18);
                double op_ms = std::max(0.5, std::chrono::duration<double, std::milli>(Clock::now() - t_op0).count());
                if (is_zero_collision()) {
                    if (op >= 0) bandit.update(op, ctx, 2.5);
                    return true;
                }
                if (op >= 0) {
                    bool beat_best = (total_u_loss < best_loss - 1e-9);
                    double rel_drop = (before_alns - total_u_loss) / std::max(1.0, before_alns);
                    double reward = std::clamp(rel_drop * 4.0 / std::sqrt(op_ms), -0.5, 2.0) +
                                    (beat_best ? 0.6 : 0.0);
                    bandit.update(op, ctx, reward);
                }
                strikes_since_alns = 0;
            }
        }
        return is_zero_collision();
    }
};

// ============================================================================
// Strategy B V7: Frieze-Group p1 (Translation) & p2 (180-deg Half-Turn SO(2))
// + Exact Seam-Aware Multi-Tile Transition DP (with Free 180-deg Twins)
// + T-Shape 90-deg Transposed End-Block Tail Solver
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

// Exact Frieze-Group p2 Unroller (alternating even T0 & odd 180-deg half-turn T1 = sigma_dx(T0), pure SO(2)!)
// Combines fixed-index baselines m0 in {0, 1} with an exact O(N_tile^2) Minimum-Overhang p2 Seam Cut
// over canonicalized orbits c_{x,i} in [0, dx], selecting M contiguous collision-free orbit elements per piece!
UnrollResult unroll_frieze_p2_items(
    const std::vector<PieceProto>& protos,
    const std::vector<ItemSpecTF>& tile_items,
    double dx,
    int k_sets,
    double L_sheet,
    double W_sheet,
    int forced_M = 0,
    bool allow_seam_cut = true) {
    UnrollResult best_res;
    if (dx <= 1e-6 || tile_items.empty()) return best_res;

    const size_t N = tile_items.size();
    struct NormOrbitItem {
        int type_idx;
        Transform2D tf; // Canonical representative with AABB center cx in [0, dx]
        double lo0;
        double hi0;
    };
    std::vector<NormOrbitItem> norm;
    norm.reserve(N);

    double raw_min0 = std::numeric_limits<double>::infinity();
    double raw_max0 = -std::numeric_limits<double>::infinity();
    const double per2 = 2.0 * dx;

    for (const auto& it : tile_items) {
        AABB raw_loc = rotated_local_aabb(protos[it.type_idx], it.tf.theta, false);
        raw_min0 = std::min(raw_min0, it.tf.x + raw_loc.min_x);
        raw_max0 = std::max(raw_max0, it.tf.x + raw_loc.max_x);

        Transform2D ctf = it.tf;
        double cx = ctf.x + 0.5 * (raw_loc.min_x + raw_loc.max_x);
        double q2 = std::floor(cx / per2);
        ctf.x -= q2 * per2;
        cx -= q2 * per2;
        if (cx < 0.0) { ctf.x += per2; cx += per2; }
        if (cx >= per2) { ctf.x -= per2; cx -= per2; }
        AABB cloc = raw_loc;
        if (cx > dx) {
            ctf.x = per2 - ctf.x;
            ctf.y = W_sheet - ctf.y;
            ctf.theta = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(ctf.theta + kPi);
            cloc = rotated_local_aabb(protos[it.type_idx], ctf.theta, false);
        }
        norm.push_back({it.type_idx, ctf, ctf.x + cloc.min_x, ctf.x + cloc.max_x});
    }

    const double pad = 5e-5;
    const double L_usable = L_sheet - 2.0 * pad;

    // 1. Evaluate legacy uniform-index phases m0 in {0, 1} on raw tile_items (monotone baseline guarantee)
    auto raw_tile_bounds = [&](int m, double& lo, double& hi) {
        if ((m & 1) == 0) {
            double sh = static_cast<double>(m) * dx;
            lo = sh + raw_min0; hi = sh + raw_max0;
        } else {
            double sh = static_cast<double>(m + 1) * dx;
            lo = sh - raw_max0; hi = sh - raw_min0;
        }
    };

    for (int m0 : {0, 1}) {
        int M = forced_M;
        double span_min = 0.0, span_max = 0.0;
        if (M <= 0) {
            int max_try = static_cast<int>(std::floor(L_usable / dx)) + 4;
            int best_M = 0;
            double cur_lo = std::numeric_limits<double>::infinity();
            double cur_hi = -std::numeric_limits<double>::infinity();
            for (int c = 1; c <= max_try; ++c) {
                double lo, hi;
                raw_tile_bounds(m0 + c - 1, lo, hi);
                cur_lo = std::min(cur_lo, lo);
                cur_hi = std::max(cur_hi, hi);
                if (cur_hi - cur_lo <= L_usable) {
                    best_M = c;
                    span_min = cur_lo;
                    span_max = cur_hi;
                } else if (c > best_M + 2) {
                    break;
                }
            }
            M = best_M;
        } else {
            span_min = std::numeric_limits<double>::infinity();
            span_max = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < M; ++c) {
                double lo, hi;
                raw_tile_bounds(m0 + c, lo, hi);
                span_min = std::min(span_min, lo);
                span_max = std::max(span_max, hi);
            }
        }
        if (M <= 0) continue;
        double tot_w = span_max - span_min;
        if (forced_M <= 0 && tot_w > L_usable) continue;

        if (M > best_res.M_copies || (M == best_res.M_copies && (pad + tot_w) < best_res.max_x - 1e-6)) {
            UnrollResult cur;
            cur.M_copies = M;
            cur.n_total = M * k_sets;
            cur.span = (M == 1) ? tot_w : (raw_max0 - raw_min0);
            cur.overhang = std::max(0.0, cur.span - dx);
            cur.max_x = pad + tot_w;
            cur.items.reserve(static_cast<size_t>(M) * N);
            const double shift_all = pad - span_min;
            for (int c = 0; c < M; ++c) {
                int m = m0 + c;
                if ((m & 1) == 0) {
                    double sh = static_cast<double>(m) * dx + shift_all;
                    for (const auto& it : tile_items) {
                        cur.items.push_back({it.type_idx, {it.tf.x + sh, it.tf.y, it.tf.theta}});
                    }
                } else {
                    double sh = static_cast<double>(m + 1) * dx + shift_all;
                    for (const auto& it : tile_items) {
                        double nt = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(it.tf.theta + kPi);
                        cur.items.push_back({it.type_idx, {sh - it.tf.x, W_sheet - it.tf.y, nt}});
                    }
                }
            }
            best_res = std::move(cur);
        }
    }

    if (!allow_seam_cut) return best_res;

    // 2. Exact Minimum-Overhang p2 Seam Cut over canonical orbits (cx in [0, dx] => x_min(i, m) monotone in m!)
    auto item_lo = [&](size_t i, int m) -> double {
        if ((m & 1) == 0) return static_cast<double>(m) * dx + norm[i].lo0;
        return static_cast<double>(m + 1) * dx - norm[i].hi0;
    };
    auto item_hi = [&](size_t i, int m) -> double {
        if ((m & 1) == 0) return static_cast<double>(m) * dx + norm[i].hi0;
        return static_cast<double>(m + 1) * dx - norm[i].lo0;
    };

    std::vector<double> cand_cuts;
    cand_cuts.reserve(2 * N);
    for (size_t i = 0; i < N; ++i) {
        cand_cuts.push_back(item_lo(i, 0));
        cand_cuts.push_back(item_lo(i, 1));
    }

    std::vector<int> k_start(N, 0);
    std::vector<int> best_k_start;
    int best_cut_M = best_res.M_copies;
    double best_cut_tot_w = (best_res.M_copies > 0) ? (best_res.max_x - pad) : std::numeric_limits<double>::infinity();
    double best_cut_span1 = 0.0;
    double best_cut_min = 0.0;
    double best_cut_s = 0.0;

    for (double s : cand_cuts) {
        double lo_all = std::numeric_limits<double>::infinity();
        double hi_1 = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < N; ++i) {
            int m = 2 * static_cast<int>(std::floor((s - norm[i].lo0) / per2));
            while (item_lo(i, m - 1) >= s - 1e-9) --m;
            while (item_lo(i, m) < s - 1e-9) ++m;
            k_start[i] = m;
            lo_all = std::min(lo_all, item_lo(i, m));
            hi_1 = std::max(hi_1, item_hi(i, m));
        }

        int M = forced_M;
        double span_max = hi_1;
        if (M <= 0) {
            if (hi_1 - lo_all > L_usable) continue;
            int max_try = static_cast<int>(std::floor(L_usable / dx)) + 4;
            int cur_best_M = 1;
            double cur_hi = hi_1;
            for (int c = 2; c <= max_try; ++c) {
                for (size_t i = 0; i < N; ++i) {
                    cur_hi = std::max(cur_hi, item_hi(i, k_start[i] + c - 1));
                }
                if (cur_hi - lo_all <= L_usable) {
                    cur_best_M = c;
                    span_max = cur_hi;
                } else {
                    break; // Since item_hi(i, m) is non-decreasing in m, cur_hi only grows!
                }
            }
            M = cur_best_M;
        } else {
            span_max = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < M; ++c) {
                for (size_t i = 0; i < N; ++i) {
                    span_max = std::max(span_max, item_hi(i, k_start[i] + c));
                }
            }
        }
        double tot_w = span_max - lo_all;
        if (forced_M <= 0 && tot_w > L_usable) continue;

        if (M > best_cut_M || (M == best_cut_M && tot_w < best_cut_tot_w - 1e-6)) {
            best_cut_M = M;
            best_cut_tot_w = tot_w;
            best_cut_span1 = hi_1 - lo_all;
            best_cut_min = lo_all;
            best_cut_s = s;
            best_k_start = k_start;
        }
    }

    if (!best_k_start.empty()) {
        UnrollResult cur;
        cur.M_copies = best_cut_M;
        cur.n_total = best_cut_M * k_sets;
        cur.span = best_cut_span1;
        cur.overhang = std::max(0.0, cur.span - dx);
        cur.cut_s = best_cut_s;
        cur.max_x = pad + best_cut_tot_w;
        cur.items.reserve(static_cast<size_t>(best_cut_M) * N);
        const double shift_all = pad - best_cut_min;
        // Emit copy-by-copy (c = 0 .. M-1) so each contiguous block of N items forms 1 crystal slice (k_sets kits)!
        for (int c = 0; c < best_cut_M; ++c) {
            for (size_t i = 0; i < N; ++i) {
                int m = best_k_start[i] + c;
                const auto& src = norm[i];
                if ((m & 1) == 0) {
                    double sh = static_cast<double>(m) * dx + shift_all;
                    cur.items.push_back({src.type_idx, {src.tf.x + sh, src.tf.y, src.tf.theta}});
                } else {
                    double sh = static_cast<double>(m + 1) * dx + shift_all;
                    double nt = protos[src.type_idx].is_circle ? 0.0 : wrap_angle(src.tf.theta + kPi);
                    cur.items.push_back({src.type_idx, {sh - src.tf.x, W_sheet - src.tf.y, nt}});
                }
            }
        }
        best_res = std::move(cur);
    }
    return best_res;
}

// T-Shape 90-deg Transposed End-Block Tail Solver (Cui 2005/2006):
// Packs 1..3 extra complete sets vertically inside [x_start, L] x [0, W] via exact SO(2) -90deg rotation!
int try_tshape_tail_sets(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    CDE& flat_cde,
    double& cur_max_x,
    const Timer& global_timer) {
    if (!prob.obstacles.empty()) return 0;
    const double x_start = cur_max_x + flat_cde.g_eff + 0.05;
    const double tail_w = prob.L - x_start - 1e-4;
    if (tail_w < 240.0 || global_timer.past_reserve(0.55)) return 0;

    // Preprocess lightweight transposed prototypes for container (L' = W, W' = tail_w)
    const int T = static_cast<int>(prob.pieces.size());
    std::vector<PieceProto> t_protos;
    t_protos.reserve(T);
    for (int t = 0; t < T; ++t) {
        PieceProto pp = preprocess_piece(prob.pieces[t], t, prob.W, tail_w);
        if (pp.is_circle && 2.0 * pp.radius > tail_w - 1e-3) return 0;
        if (!pp.is_circle && pp.valid_angles.empty()) return 0;
        t_protos.push_back(std::move(pp));
    }

    double a_set = 0.0;
    for (const auto& pp : t_protos) a_set += pp.quantity * pp.inflated_area;
    int max_k = std::min(3, static_cast<int>(std::floor((prob.W * tail_w) / std::max(1.0, a_set))));
    if (max_k <= 0) return 0;

    std::vector<PairProto> empty_pairs;
    int added = 0;
    std::vector<ItemSpecTF> best_t_items;
    for (int k = max_k; k >= 1 && !global_timer.past_reserve(0.55); --k) {
        for (OrderMode om : {OrderMode::AREA_DESC, OrderMode::HULL_DESC}) {
            std::vector<ItemSpecTF> cand;
            double mx = 0.0;
            if (run_constructive_batch(t_protos, empty_pairs, nullptr, nullptr, prob.W, tail_w, k, k,
                                       false, true, true, true, om, global_timer, cand, mx)) {
                if (mx <= prob.W - 1e-4) {
                    added = k;
                    best_t_items = std::move(cand);
                    break;
                }
            }
        }
        if (added > 0) break;
    }
    if (added <= 0) return 0;

    // Exact rigid SO(2) -90deg inverse mapping: (u, v) -> (x_start + v, W - u, theta - pi/2)
    EvalBuffer eb;
    std::vector<ItemSpecTF> mapped;
    mapped.reserve(best_t_items.size());
    for (const auto& it : best_t_items) {
        double nt = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(it.tf.theta - 0.5 * kPi);
        Transform2D mtf{x_start + it.tf.y, prob.W - it.tf.x, nt};
        if (!flat_cde.is_feasible(it.type_idx, mtf, -1, eb)) return 0;
        mapped.push_back({it.type_idx, mtf});
    }
    for (const auto& it : mapped) flat_cde.add_item(it.type_idx, it.tf);
    cur_max_x = compact_left_feasible(flat_cde, 1, &global_timer);
    return added;
}

// ============================================================================
// Exact Seam-Aware 2-Hop Markov Multi-Tile Transition DP (with Free 180-deg Twins)
// Combines p1 + p2 + cascade tiles across k=1..4 with exact Minkowski contact shifts,
// completely eliminating Zero-Shift Collapse and 2-hop multi-period overhang collisions!
// ============================================================================
struct PoolTileNorm {
    int k_sets = 0;
    bool is_p2 = false;
    bool is_twin = false;
    double dx_self = 0.0;
    double span = 0.0;
    double util = 0.0;
    double g_eff = kDefaultGapEff;
    std::vector<ItemSpecTF> items;
    std::vector<PlacedItem> geom;
};

double compute_exact_tile_shift(
    const PoolTileNorm& A, const PoolTileNorm& B, double g_eff) {
    auto disjoint_at = [&](double delta) -> bool {
        for (const auto& pa : A.geom) {
            if (pa.aabb.max_x + g_eff < delta) continue; // Fast left-side skip (B starts at x=0)
            for (const auto& pb : B.geom) {
                if (pa.aabb.max_x + g_eff < pb.aabb.min_x + delta) continue;
                if (pb.aabb.max_x + delta + g_eff < pa.aabb.min_x) continue;
                if (pa.aabb.max_y + g_eff < pb.aabb.min_y || pb.aabb.max_y + g_eff < pa.aabb.min_y) continue;
                if (evaluate_pair_collision(pa, pb, delta, g_eff, false).collided) return false;
            }
        }
        return true;
    };

    double hi = A.span + g_eff + 0.05;
    double lo = std::max(0.0, A.span - std::min(A.span, B.span) - 10.0);
    if (!disjoint_at(hi)) hi += 50.0;
    if (disjoint_at(lo)) {
        lo = 0.0;
        if (disjoint_at(lo)) return 0.0;
    }
    for (int it = 0; it < 14; ++it) {
        double mid = 0.5 * (lo + hi);
        if (disjoint_at(mid)) hi = mid;
        else lo = mid;
    }
    return hi;
}

void solve_multitile_transition_dp(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<BestPeriodicTile>& all_tiles,
    int n_ub,
    const Timer& global_timer,
    SharedState& shared,
    bool verbose,
    std::vector<ItemSpecTF>* out_plus1_seed = nullptr,
    double* out_plus1_L = nullptr,
    bool use_2hop_dp = true) {
    if (!prob.obstacles.empty() || all_tiles.empty() || global_timer.past_reserve(0.45)) return;

    int n_set_inst = 0;
    double one_set_floor = 0.0;
    for (const auto& pp : protos) {
        n_set_inst += pp.quantity;
        one_set_floor += pp.quantity * pp.inflated_area;
    }
    one_set_floor /= std::max(1.0, prob.W);
    const size_t max_src = (n_set_inst >= 20) ? 5 : 8;

    std::vector<BestPeriodicTile> sorted_src = all_tiles;
    std::sort(sorted_src.begin(), sorted_src.end(), [](const BestPeriodicTile& a, const BestPeriodicTile& b) {
        return a.tile_util > b.tile_util;
    });
    if (sorted_src.size() > max_src) sorted_src.resize(max_src);

    std::vector<PoolTileNorm> pool;
    pool.reserve(max_src * 2);

    auto push_normalized = [&](const std::vector<ItemSpecTF>& raw, int k_sets, bool is_p2, bool is_twin,
                               double dx_self, double util, double g_use) {
        if (raw.empty()) return;
        double min_x = std::numeric_limits<double>::infinity();
        double max_x = -std::numeric_limits<double>::infinity();
        for (const auto& it : raw) {
            AABB loc = rotated_local_aabb(protos[it.type_idx], it.tf.theta, false);
            min_x = std::min(min_x, it.tf.x + loc.min_x);
            max_x = std::max(max_x, it.tf.x + loc.max_x);
        }
        PoolTileNorm pt;
        pt.k_sets = k_sets;
        pt.is_p2 = is_p2;
        pt.is_twin = is_twin;
        pt.dx_self = dx_self;
        pt.span = max_x - min_x;
        pt.util = util;
        pt.g_eff = g_use;
        pt.items.reserve(raw.size());
        pt.geom.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            Transform2D tf = raw[i].tf;
            tf.x -= min_x;
            pt.items.push_back({raw[i].type_idx, tf});
            build_item_geometry(protos[raw[i].type_idx], tf, false, pt.geom[i]);
            pt.geom[i].active = true;
        }
        pool.push_back(std::move(pt));
    };

    for (const auto& t : sorted_src) {
        if (!t.valid || t.items.empty() || t.k_sets <= 0) continue;
        std::vector<ItemSpecTF> base_norm;
        if (!t.is_p2) {
            UnrollResult u1 = unroll_periodic_items(protos, t.items, t.dx, t.k_sets, 1e9, 1);
            if (u1.items.empty()) continue;
            base_norm = std::move(u1.items);
        } else if (use_2hop_dp) {
            UnrollResult u1 = unroll_frieze_p2_items(protos, t.items, t.dx, t.k_sets, 1e9, prob.W, 1, true);
            base_norm = u1.items.empty() ? t.items : std::move(u1.items);
        } else {
            base_norm = t.items;
        }
        push_normalized(base_norm, t.k_sets, t.is_p2, false, t.dx, t.tile_util, t.g_eff);

        // Add FREE 180-deg rotated twin (pure SO(2), zero mirroring — for p2 this IS the exact odd tile T1!)
        const auto& ref = pool.back();
        std::vector<ItemSpecTF> twin_raw;
        twin_raw.reserve(ref.items.size());
        for (const auto& it : ref.items) {
            double nt = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(it.tf.theta + kPi);
            twin_raw.push_back({it.type_idx, {ref.span - it.tf.x, prob.W - it.tf.y, nt}});
        }
        push_normalized(twin_raw, t.k_sets, t.is_p2, true, t.dx, t.tile_util, t.g_eff);
    }

    const int M = static_cast<int>(pool.size());
    if (M < 2) return;

    double g_chain = kDefaultGapEff;
    for (const auto& pt : pool) g_chain = std::min(g_chain, pt.g_eff);
    g_chain = std::max(kTightGapEff, g_chain);

    // 2. Exact pairwise horizontal Minkowski contact shifts shift[i][j] (deadline-guarded!)
    std::vector<double> shift(static_cast<size_t>(M) * M, 1e18);
    for (int i = 0; i < M; ++i) {
        if (global_timer.past_reserve(0.45)) return;
        for (int j = 0; j < M; ++j) {
            if ((j & 3) == 0 && global_timer.past_reserve(0.45)) return;
            shift[static_cast<size_t>(i) * M + j] = compute_exact_tile_shift(pool[i], pool[j], g_chain);
        }
    }

    // 3. Exact 2-Hop Markov Sequence Transition DP: state (s, i, j), i in [0..M] (M = start sentinel), j in [0..M-1]
    const int cur_best_n = shared.best_n.load(std::memory_order_relaxed);
    const int n_max = std::min(n_ub, std::max(cur_best_n + 2, 1));
    struct DPNode {
        double end_x = 1e18;
        double start_x = 1e18;
        double prev_start_x = -1e18;
        int prev_s = -1;
        int prev_i = -1;
    };
    const size_t stride_i = static_cast<size_t>(M);
    const size_t stride_s = static_cast<size_t>(M + 1) * stride_i;
    std::vector<DPNode> dp(static_cast<size_t>(n_max + 1) * stride_s);
    auto at = [&](int s, int i, int j) -> DPNode& {
        return dp[static_cast<size_t>(s) * stride_s + static_cast<size_t>(i) * stride_i + static_cast<size_t>(j)];
    };

    const double pad = 5e-5;
    for (int j = 0; j < M; ++j) {
        int kj = pool[j].k_sets;
        if (kj <= n_max) {
            at(kj, M, j) = {pad + pool[j].span, pad, -1e18, 0, -1};
        }
    }
    for (int s = 1; s < n_max; ++s) {
        for (int i = 0; i <= M; ++i) {
            for (int j = 0; j < M; ++j) {
                const DPNode& cur = at(s, i, j);
                if (cur.end_x >= 1e17) continue;
                for (int m = 0; m < M; ++m) {
                    int ns = s + pool[m].k_sets;
                    if (ns > n_max) continue;
                    double n_start = cur.start_x + shift[static_cast<size_t>(j) * M + m];
                    if (use_2hop_dp && i < M) {
                        double hop2 = cur.prev_start_x + shift[static_cast<size_t>(i) * M + m];
                        if (hop2 > n_start) n_start = hop2;
                    }
                    double n_end = std::max(cur.end_x, n_start + pool[m].span);
                    DPNode& dst = at(ns, j, m);
                    if (n_end < dst.end_x - 1e-6 || (std::fabs(n_end - dst.end_x) <= 1e-6 && n_start < dst.start_x)) {
                        dst = {n_end, n_start, cur.start_x, s, i};
                    }
                }
            }
        }
    }

    // Helper: reconstruct & strictly verify full chain in flat CDE (resolving any residual >=3-hop overlap!)
    auto build_verified_chain = [&](int s_target, int i_end, int j_end, double L_cap,
                                    CDE& flat_cde, double& out_max_x) -> bool {
        std::vector<std::pair<int, double>> seq;
        int cs = s_target, ci = i_end, cj = j_end;
        while (cs > 0 && cj >= 0 && ci >= 0) {
            const DPNode& nd = at(cs, ci, cj);
            if (nd.end_x >= 1e17) break;
            seq.push_back({cj, nd.start_x});
            int ps = nd.prev_s;
            int pi = nd.prev_i;
            cj = (ci < M) ? ci : -1;
            ci = pi;
            cs = ps;
        }
        std::reverse(seq.begin(), seq.end());
        if (seq.empty()) return false;

        flat_cde.init(protos, L_cap, prob.W, false, false, g_chain);
        EvalBuffer eb;
        double cum_extra = 0.0;
        for (size_t idx = 0; idx < seq.size(); ++idx) {
            const auto& tile = pool[seq[idx].first];
            double base_sx = seq[idx].second + cum_extra;

            auto tile_ok = [&](double sx) -> bool {
                for (const auto& it : tile.items) {
                    Transform2D tf = it.tf;
                    tf.x += sx;
                    if (!flat_cde.is_feasible(it.type_idx, tf, -1, eb)) return false;
                }
                return true;
            };

            if (!tile_ok(base_sx)) {
                double lo = 0.0, hi = 250.0;
                while (hi < 1500.0 && !tile_ok(base_sx + hi)) hi *= 2.0;
                if (!tile_ok(base_sx + hi)) return false;
                for (int b = 0; b < 14; ++b) {
                    double mid = 0.5 * (lo + hi);
                    if (tile_ok(base_sx + mid)) hi = mid;
                    else lo = mid;
                }
                cum_extra += hi;
                base_sx += hi;
            }
            for (const auto& it : tile.items) {
                Transform2D tf = it.tf;
                tf.x += base_sx;
                flat_cde.add_item(it.type_idx, tf);
            }
        }
        out_max_x = compact_left_feasible(flat_cde, 1, &global_timer);
        return true;
    };

    // 4. Find best feasible s <= n_max fitting inside prob.L
    int best_s = 0, best_i = -1, best_j = -1;
    double best_end = 1e18;
    for (int s = n_max; s >= 1; --s) {
        for (int i = 0; i <= M; ++i) {
            for (int j = 0; j < M; ++j) {
                if (at(s, i, j).end_x <= prob.L - 1e-4 && at(s, i, j).end_x < best_end) {
                    best_s = s; best_i = i; best_j = j; best_end = at(s, i, j).end_x;
                }
            }
        }
        if (best_s > 0) break;
    }

    if (best_s > 0 && best_j >= 0 && !global_timer.past_reserve(0.45)) {
        CDE flat_cde;
        double mx = 0.0;
        if (build_verified_chain(best_s, best_i, best_j, prob.L, flat_cde, mx) && mx <= prob.L - 1e-4) {
            BarrierVBDConfig vcfg;
            vcfg.num_passes = 5;
            vcfg.d_hat_init = 2.5;
            vcfg.d_hat_final = 0.45;
            vcfg.time_budget_ms = 45.0;
            vcfg.right_wall_L = prob.L;
            auto vstats = barrier_vbd_compact(flat_cde, vcfg);
            mx = vstats.final_max_x;
            int extra = 0;
            int t_extra = 0;
            if (prob.L - mx >= 0.72 * one_set_floor && !global_timer.past_reserve(0.55)) {
                int cap_tail = (flat_cde.items.size() > 350) ? 2 : 3;
                extra = greedy_append_sets(flat_cde, pairs, cap_tail, global_timer, mx);
                t_extra = try_tshape_tail_sets(prob, protos, flat_cde, mx, global_timer);
                if (extra + t_extra > 0) mx = compact_left_feasible(flat_cde, 1, &global_timer);
            }
            std::vector<ItemSpecTF> full_items;
            full_items.reserve(flat_cde.items.size());
            for (const auto& it : flat_cde.items) if (it.active) full_items.push_back({it.type_idx, it.tf});
            std::string tag = "mix_dp" +
                              (vstats.final_max_x < vstats.initial_max_x - 2.0 ? std::string("+vbd") : std::string("")) +
                              (extra > 0 ? ("+tail" + std::to_string(extra)) : std::string("")) +
                              (t_extra > 0 ? std::string("+tshape") : std::string(""));
            try_accept_solution(prob, protos, full_items, best_s + extra + t_extra, mx, tag, shared, verbose);
        }
    }

    // 5. Direct Barrier-VBD Simultaneous Compaction on s = best_n + 1 mixed chain!
    int n_try = shared.best_n.load(std::memory_order_relaxed) + 1;
    if (n_try <= n_max && !global_timer.past_reserve(0.50)) {
        int i_p1 = -1, j_p1 = -1;
        double end_p1 = 1e18;
        for (int i = 0; i <= M; ++i) {
            for (int j = 0; j < M; ++j) {
                if (at(n_try, i, j).end_x < end_p1) {
                    end_p1 = at(n_try, i, j).end_x;
                    i_p1 = i;
                    j_p1 = j;
                }
            }
        }
        bool worth_vbd = (j_p1 >= 0 && end_p1 < prob.L + 260.0);
        if (j_p1 >= 0 && end_p1 < 1e17 && (worth_vbd || (out_plus1_seed && out_plus1_L))) {
            CDE ext_cde;
            double mx = 0.0;
            if (build_verified_chain(n_try, i_p1, j_p1, std::max(prob.L + 2800.0, end_p1 + 500.0), ext_cde, mx)) {
                if (worth_vbd && mx > prob.L - 1e-4) {
                    BarrierVBDConfig vcfg;
                    vcfg.num_passes = 10;
                    vcfg.d_hat_init = 3.2;
                    vcfg.d_hat_final = 0.40;
                    vcfg.time_budget_ms = (mx - prob.L <= 120.0) ? 220.0 : 120.0;
                    auto vstats = barrier_vbd_compact(ext_cde, vcfg);
                    mx = vstats.final_max_x;
                    if (verbose && vstats.initial_max_x - vstats.final_max_x > 5.0) {
                        std::lock_guard<std::mutex> lk(shared.mtx);
                        std::cerr << "  [VBD mix_dp n=" << n_try << "] " << std::fixed << std::setprecision(1)
                                  << vstats.initial_max_x << " -> " << vstats.final_max_x
                                  << " mm (saved " << (vstats.initial_max_x - vstats.final_max_x) << " mm)\n";
                    }
                }
                if (mx <= prob.L - 1e-4) {
                    std::vector<ItemSpecTF> full_items;
                    full_items.reserve(ext_cde.items.size());
                    for (const auto& it : ext_cde.items) if (it.active) full_items.push_back({it.type_idx, it.tf});
                    try_accept_solution(prob, protos, full_items, n_try, mx, "mix_dp+vbd", shared, verbose);
                } else if (out_plus1_seed && out_plus1_L && mx < *out_plus1_L) {
                    *out_plus1_L = mx;
                    out_plus1_seed->clear();
                    for (const auto& it : ext_cde.items) {
                        if (it.active) out_plus1_seed->push_back({it.type_idx, it.tf});
                    }
                }
            }
        }
    }
}

// ============================================================================
// Pillar 4A: Two-Stage Mold-Matched End-Cap Synthesis (FriezeCascade-MoldCap)
// Freezes the last (and for high-overhang crystals, first via 180-deg SO(2)!)
// periodic crystal seam as an exact non-convex mold via CDE::add_ghost_item,
// then elastically molds k_R in {1, 2} (and k_L in {0, 1}) free garment kits
// directly into the jagged crystal overhang teeth + wall corners!
// ============================================================================
bool compress_right_mold_subproblem(
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<ItemSpecTF>& frozen_bulk,
    double seam_window_span,
    double W_sheet,
    double L_target_world,
    int k_free_sets,
    double sub_budget_sec,
    bool enable_pocket_teleport,
    const Timer& global_timer,
    FastRNG& rng,
    std::vector<ItemSpecTF>& out_free_world,
    double& out_world_max_x) {
    out_free_world.clear();
    if (frozen_bulk.empty() || k_free_sets <= 0 || global_timer.past_reserve(0.95)) return false;

    double bulk_max_x = 0.0;
    std::vector<AABB> bulk_boxes(frozen_bulk.size());
    for (size_t i = 0; i < frozen_bulk.size(); ++i) {
        AABB loc = rotated_local_aabb(protos[frozen_bulk[i].type_idx], frozen_bulk[i].tf.theta, false);
        bulk_boxes[i] = {frozen_bulk[i].tf.x + loc.min_x, frozen_bulk[i].tf.y + loc.min_y,
                         frozen_bulk[i].tf.x + loc.max_x, frozen_bulk[i].tf.y + loc.max_y};
        if (bulk_boxes[i].max_x > bulk_max_x) bulk_max_x = bulk_boxes[i].max_x;
    }

    // Any item with max_x < x_origin - 5.0 cannot touch free items inside [x_origin, inf) (g_eff ~ 1.0 mm < 5.0 mm!)
    const double x_origin = std::max(0.0, bulk_max_x - std::max(260.0, seam_window_span + 35.0));
    const double L_target_sub = std::max(60.0, L_target_world - x_origin);
    const double L_init_sub = L_target_sub + 1800.0;

    CDE sub_cde;
    sub_cde.init(protos, L_init_sub, W_sheet, false, false, kTightGapEff);
    for (size_t i = 0; i < frozen_bulk.size(); ++i) {
        if (bulk_boxes[i].max_x < x_origin - 5.0) continue;
        Transform2D stf = frozen_bulk[i].tf;
        stf.x -= x_origin;
        sub_cde.add_ghost_item(frozen_bulk[i].type_idx, stf, false);
    }

    double sub_mx = 0.0;
    if (greedy_append_sets(sub_cde, pairs, k_free_sets, global_timer, sub_mx) < k_free_sets) {
        return false;
    }
    sub_mx = compact_left_feasible(sub_cde, 2, &global_timer);

    {
        BarrierVBDConfig vcfg;
        vcfg.num_passes = 6;
        vcfg.d_hat_init = 2.8;
        vcfg.d_hat_final = 0.42;
        vcfg.time_budget_ms = 45.0;
        auto vs = barrier_vbd_compact(sub_cde, vcfg);
        sub_mx = vs.final_max_x;
    }

    Timer sub_t(sub_budget_sec);
    if (sub_mx > L_target_sub - 1e-4 && sub_budget_sec >= 0.12 && !global_timer.past_reserve(1.0)) {
        double L_curr = sub_mx + 0.05;
        sub_cde.set_length(L_curr + 15.0, false);
        SeparationEngine sep(sub_cde, rng, enable_pocket_teleport);
        double step_cap = std::clamp(0.38 * (L_curr - L_target_sub), 14.0, 75.0);
        int backoffs = 0;
        EvalBuffer eb;

        while (L_curr > L_target_sub + 1e-5 && !sub_t.past_deadline(sub_budget_sec) && !global_timer.past_reserve(1.0)) {
            double excess = L_curr - L_target_sub;
            double step = (excess <= 18.0) ? excess : std::min(excess, step_cap);
            double L_next = std::max(L_target_sub, L_curr - step);

            std::vector<Transform2D> saved(sub_cde.items.size());
            for (size_t i = 0; i < sub_cde.items.size(); ++i) saved[i] = sub_cde.items[i].tf;

            sub_cde.set_length(L_next, false);
            bool clamp_ok = true;
            for (size_t i = 0; i < sub_cde.items.size(); ++i) {
                if (!sub_cde.items[i].active) continue;
                Transform2D tf = saved[i];
                if (sub_cde.items[i].aabb.max_x > L_next - sub_cde.bound_margin) {
                    tf.x -= (sub_cde.items[i].aabb.max_x - (L_next - sub_cde.bound_margin - 0.05));
                }
                if (!sub_cde.clamp_to_container(sub_cde.items[i].type_idx, tf, eb.item)) {
                    clamp_ok = false; break;
                }
                sub_cde.move_item(static_cast<int>(i), tf);
            }

            bool ok = false;
            if (clamp_ok) {
                sep.on_shrink_update(true);
                double rem_b = std::max(0.08, sub_budget_sec - sub_t.elapsed());
                ok = sep.separate(std::min(rem_b * 0.65, 0.55), global_timer, 70, excess <= 65.0);
            }
            if (ok) {
                double mx = compact_left_feasible(sub_cde, 1, &global_timer);
                BarrierVBDConfig vcfg;
                vcfg.num_passes = 4;
                vcfg.d_hat_init = 2.2;
                vcfg.d_hat_final = 0.42;
                vcfg.time_budget_ms = 28.0;
                mx = barrier_vbd_compact(sub_cde, vcfg).final_max_x;
                L_curr = std::min(L_next, mx + 0.02);
                backoffs = 0;
            } else {
                sub_cde.set_length(L_curr + 2.0, false);
                for (size_t i = 0; i < saved.size(); ++i) sub_cde.move_item(static_cast<int>(i), saved[i]);
                step_cap = std::max(3.0, step * 0.45);
                if (++backoffs >= 4) break;
            }
        }
        sub_mx = 0.0;
        for (const auto& it : sub_cde.items) {
            if (it.active && it.aabb.max_x > sub_mx) sub_mx = it.aabb.max_x;
        }
    }

    out_free_world.reserve(sub_cde.items.size());
    double world_mx = bulk_max_x;
    for (const auto& it : sub_cde.items) {
        if (!it.active) continue;
        Transform2D wtf = it.tf;
        wtf.x += x_origin;
        out_free_world.push_back({it.type_idx, wtf});
        if (x_origin + it.aabb.max_x > world_mx) world_mx = x_origin + it.aabb.max_x;
    }
    out_world_max_x = world_mx;
    return true;
}

bool solve_mold_matched_endcaps(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<BestPeriodicTile>& all_tiles,
    const SolverConfig& cfg,
    const Timer& global_timer,
    FastRNG& rng,
    SharedState& shared,
    bool verbose,
    std::vector<ItemSpecTF>* out_plus1_seed = nullptr,
    double* out_plus1_L = nullptr) {
    if (!cfg.enable_mold_cap || !prob.obstacles.empty() || all_tiles.empty() || global_timer.past_reserve(1.1)) {
        return false;
    }
    const int cur_best = shared.best_n.load(std::memory_order_relaxed);
    if (cur_best <= 0 || cur_best >= shared.n_tight_ub) return false;
    const int n_try = cur_best + 1;

    double one_set_floor = 0.0;
    for (const auto& pp : protos) one_set_floor += pp.quantity * pp.inflated_area;
    one_set_floor /= std::max(1.0, prob.W);

    std::vector<BestPeriodicTile> top_tiles = all_tiles;
    std::sort(top_tiles.begin(), top_tiles.end(), [](const BestPeriodicTile& a, const BestPeriodicTile& b) {
        return a.tile_util > b.tile_util;
    });
    if (top_tiles.size() > 3) top_tiles.resize(3);

    const double pad = 5e-5;

    auto evaluate_full_assembly = [&](std::vector<ItemSpecTF>&& full_items, double world_mx, const std::string& tag) -> bool {
        if (world_mx <= prob.L - 1e-4) {
            if (try_accept_solution(prob, protos, full_items, n_try, world_mx, tag, shared, verbose)) {
                return true;
            }
        }
        // Unfreeze the entire crystal + end-cap assembly for cooperative full-sheet Barrier-VBD relaxation!
        if (world_mx <= prob.L + 210.0 && !global_timer.past_reserve(0.95)) {
            CDE full_cde;
            full_cde.init(protos, std::max(prob.L + 600.0, world_mx + 120.0), prob.W, false, false, kTightGapEff);
            EvalBuffer eb;
            bool ok_all = true;
            for (const auto& it : full_items) {
                if (!full_cde.is_feasible(it.type_idx, it.tf, -1, eb)) { ok_all = false; break; }
                full_cde.add_item(it.type_idx, it.tf);
            }
            if (ok_all) {
                double mx = compact_left_feasible(full_cde, 1, &global_timer);
                BarrierVBDConfig vcfg;
                vcfg.num_passes = 10;
                vcfg.d_hat_init = 3.0;
                vcfg.d_hat_final = 0.40;
                vcfg.time_budget_ms = (mx - prob.L <= 110.0) ? 190.0 : 100.0;
                mx = barrier_vbd_compact(full_cde, vcfg).final_max_x;
                full_items.clear();
                for (const auto& it : full_cde.items) {
                    if (it.active) full_items.push_back({it.type_idx, it.tf});
                }
                world_mx = mx;
                if (world_mx <= prob.L - 1e-4) {
                    if (try_accept_solution(prob, protos, full_items, n_try, world_mx, tag + "+vbd", shared, verbose)) {
                        return true;
                    }
                }
            }
        }
        if (out_plus1_seed && out_plus1_L && world_mx < *out_plus1_L) {
            *out_plus1_L = world_mx;
            *out_plus1_seed = std::move(full_items);
        }
        return false;
    };

    for (const auto& tile : top_tiles) {
        if (!tile.valid || tile.k_sets <= 0 || tile.items.empty() || global_timer.past_reserve(1.1)) break;
        if (shared.best_n.load(std::memory_order_relaxed) >= n_try) return true;
        const int kc = tile.k_sets;

        // Mode A: Right Mold-Matched End-Cap (k_L = 0, k_R in {1, 2})
        for (int k_R : {1, 2}) {
            if (n_try <= k_R || (n_try - k_R) % kc != 0) continue;
            int r_bulk = (n_try - k_R) / kc;
            if (r_bulk <= 0) continue;

            UnrollResult ur = tile.is_p2
                                  ? unroll_frieze_p2_items(protos, tile.items, tile.dx, kc, 1e9, prob.W, r_bulk, cfg.enable_multiperiod)
                                  : unroll_periodic_items(protos, tile.items, tile.dx, kc, 1e9, r_bulk);
            if (ur.items.empty()) continue;
            // Fast area-overhang pruning: skip if bulk + minimum possible right-cap length is way over sheet L
            if (ur.max_x + k_R * one_set_floor * 0.85 - ur.overhang > prob.L + 220.0) continue;

            std::vector<ItemSpecTF> right_free;
            double world_mx = 0.0;
            double sub_b = std::clamp(global_timer.remaining() * 0.14, 0.18, 0.55);
            if (compress_right_mold_subproblem(
                    protos, pairs, ur.items, std::max(ur.span, tile.dx), prob.W, prob.L,
                    k_R, sub_b, cfg.enable_pocket_teleport, global_timer, rng, right_free, world_mx)) {
                std::vector<ItemSpecTF> full = ur.items;
                full.insert(full.end(), right_free.begin(), right_free.end());
                if (evaluate_full_assembly(std::move(full), world_mx, "mold_endcap")) return true;
            }
        }

        // Mode B: Dual Left (180-deg SO(2) Mold) + Right Mold-Cap when crystal overhang is large (> 32 mm)
        for (int k_R : {1, 2}) {
            const int k_L = 1;
            if (n_try <= k_L + k_R || (n_try - k_L - k_R) % kc != 0) continue;
            int r_bulk = (n_try - k_L - k_R) / kc;
            if (r_bulk < 1 || global_timer.past_reserve(1.2)) continue;

            UnrollResult ur = tile.is_p2
                                  ? unroll_frieze_p2_items(protos, tile.items, tile.dx, kc, 1e9, prob.W, r_bulk, cfg.enable_multiperiod)
                                  : unroll_periodic_items(protos, tile.items, tile.dx, kc, 1e9, r_bulk);
            if (ur.items.empty() || ur.overhang < 32.0) continue;
            if (ur.max_x + (k_L + k_R) * one_set_floor * 0.82 - ur.overhang > prob.L + 240.0) continue;

            // Stage 1: Map bulk via exact 180-deg SO(2) rotation around (X_ref/2, W/2) so LEFT seam becomes RIGHT seam!
            const double X_ref = ur.max_x + 10.0;
            std::vector<ItemSpecTF> rot_bulk;
            rot_bulk.reserve(ur.items.size());
            for (const auto& it : ur.items) {
                double nt = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(it.tf.theta + kPi);
                rot_bulk.push_back({it.type_idx, {X_ref - it.tf.x, prob.W - it.tf.y, nt}});
            }
            std::vector<ItemSpecTF> left_rot_free;
            double left_rot_mx = 0.0;
            double sub_bL = std::clamp(global_timer.remaining() * 0.10, 0.14, 0.35);
            // Target tightest possible left cap close to X_ref
            if (!compress_right_mold_subproblem(
                    protos, pairs, rot_bulk, std::max(ur.span, tile.dx), prob.W,
                    X_ref + std::max(40.0, one_set_floor * 0.70), k_L, sub_bL,
                    cfg.enable_pocket_teleport, global_timer, rng, left_rot_free, left_rot_mx)) {
                continue;
            }
            // Inverse 180-deg SO(2) back to world coordinates & shift flush to x = pad!
            double min_world_x = pad;
            std::vector<ItemSpecTF> left_plus_bulk;
            left_plus_bulk.reserve(left_rot_free.size() + ur.items.size());
            for (const auto& it : left_rot_free) {
                double nt = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(it.tf.theta + kPi);
                Transform2D wtf{X_ref - it.tf.x, prob.W - it.tf.y, nt};
                AABB loc = rotated_local_aabb(protos[it.type_idx], wtf.theta, false);
                min_world_x = std::min(min_world_x, wtf.x + loc.min_x);
                left_plus_bulk.push_back({it.type_idx, wtf});
            }
            for (const auto& it : ur.items) left_plus_bulk.push_back(it);
            const double shift_r = pad - min_world_x;
            for (auto& it : left_plus_bulk) it.tf.x += shift_r;

            // Stage 2: Right Mold-Matched End-Cap on the shifted (Left-Cap + Bulk) assembly!
            std::vector<ItemSpecTF> right_free;
            double world_mx = 0.0;
            double sub_bR = std::clamp(global_timer.remaining() * 0.12, 0.16, 0.45);
            if (compress_right_mold_subproblem(
                    protos, pairs, left_plus_bulk, std::max(ur.span, tile.dx), prob.W, prob.L,
                    k_R, sub_bR, cfg.enable_pocket_teleport, global_timer, rng, right_free, world_mx)) {
                left_plus_bulk.insert(left_plus_bulk.end(), right_free.begin(), right_free.end());
                if (evaluate_full_assembly(std::move(left_plus_bulk), world_mx, "mold_dual_endcap")) return true;
            }
        }
    }
    return false;
}

// ============================================================================
// Pillar 4B: Defect-Zone Crystal Bridging (for localized fabric defect obstacles!)
// Unrolls a defect-free Frieze crystal across [0, prob.L], excises ONLY the
// complete-kit crystal slices overlapping defect polygons, and packs free kits
// tightly into the excised defect gaps + right tail around prob.obstacles!
// ============================================================================
void solve_defect_bridge_crystal(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<BestPeriodicTile>& all_tiles,
    const SolverConfig& cfg,
    const Timer& global_timer,
    SharedState& shared,
    bool verbose) {
    if (prob.obstacles.empty() || !cfg.enable_mold_cap || all_tiles.empty() || global_timer.past_reserve(1.2)) return;

    std::vector<BestPeriodicTile> top_tiles = all_tiles;
    std::sort(top_tiles.begin(), top_tiles.end(), [](const BestPeriodicTile& a, const BestPeriodicTile& b) {
        return a.tile_util > b.tile_util;
    });
    if (top_tiles.size() > 2) top_tiles.resize(2);

    const size_t n_per_set = [&]() {
        size_t s = 0;
        for (const auto& pp : protos) s += static_cast<size_t>(pp.quantity);
        return s;
    }();
    if (n_per_set == 0) return;

    for (const auto& tile : top_tiles) {
        if (!tile.valid || tile.k_sets <= 0 || global_timer.past_reserve(1.2)) break;
        const size_t slice_sz = static_cast<size_t>(tile.k_sets) * n_per_set;
        if (tile.items.size() != slice_sz) continue;

        UnrollResult ur = tile.is_p2
                              ? unroll_frieze_p2_items(protos, tile.items, tile.dx, tile.k_sets, prob.L, prob.W, 0, cfg.enable_multiperiod)
                              : unroll_periodic_items(protos, tile.items, tile.dx, tile.k_sets, prob.L, 0);
        if (ur.M_copies <= 1 || ur.items.size() != static_cast<size_t>(ur.M_copies) * slice_sz) continue;

        CDE bridge_cde;
        bridge_cde.init(protos, prob.L, prob.W, false, false, kTightGapEff);
        bridge_cde.set_obstacles_from_specs(prob.obstacles);
        EvalBuffer eb;

        int kept_sets = 0;
        for (int c = 0; c < ur.M_copies; ++c) {
            bool slice_ok = true;
            const size_t base = static_cast<size_t>(c) * slice_sz;
            for (size_t j = 0; j < slice_sz; ++j) {
                const auto& it = ur.items[base + j];
                if (!bridge_cde.is_feasible(it.type_idx, it.tf, -1, eb)) {
                    slice_ok = false;
                    break;
                }
            }
            if (slice_ok) {
                for (size_t j = 0; j < slice_sz; ++j) {
                    const auto& it = ur.items[base + j];
                    bridge_cde.add_item(it.type_idx, it.tf);
                }
                kept_sets += tile.k_sets;
            }
        }
        if (kept_sets <= 0) continue;

        double mx = 0.0;
        for (const auto& it : bridge_cde.items) {
            if (it.active && it.aabb.max_x > mx) mx = it.aabb.max_x;
        }
        // Pack free kits directly into the excised defect gaps and right tail, then VBD-polish + append again!
        int extra1 = greedy_append_sets(bridge_cde, pairs, 6, global_timer, mx);
        BarrierVBDConfig vcfg;
        vcfg.num_passes = 6;
        vcfg.d_hat_init = 2.8;
        vcfg.d_hat_final = 0.42;
        vcfg.time_budget_ms = 65.0;
        vcfg.right_wall_L = prob.L;
        mx = barrier_vbd_compact(bridge_cde, vcfg).final_max_x;
        int extra2 = greedy_append_sets(bridge_cde, pairs, 3, global_timer, mx);
        if (extra2 > 0) mx = compact_left_feasible(bridge_cde, 1, &global_timer);

        int total_n = kept_sets + extra1 + extra2;
        if (total_n > 0) {
            std::vector<ItemSpecTF> out;
            out.reserve(bridge_cde.items.size());
            for (const auto& it : bridge_cde.items) {
                if (it.active) out.push_back({it.type_idx, it.tf});
            }
            try_accept_solution(prob, protos, out, total_n, mx, "defect_bridge_crystal", shared, verbose);
        }
    }
}


void run_periodic_strategy(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<PocketClusterProto>& clusters,
    const SolverConfig& cfg,
    double A_set,
    int n_ub,
    int k_sets,
    double budget_sec,
    const Timer& global_timer,
    FastRNG& rng,
    SharedState& shared,
    bool verbose,
    bool use_p2 = false,
    bool record_only = false) {
    if (!prob.obstacles.empty() && !record_only) return;
    Timer local_t(budget_sec);

    double min_dx_floor = 0.0;
    for (const auto& pp : protos) min_dx_floor += pp.quantity * pp.inflated_area;
    min_dx_floor = (k_sets * min_dx_floor) / prob.W;

    const bool do_cascade = (use_p2 && cfg.enable_cascade && k_sets <= 2 && budget_sec >= 2.2);
    const int max_starts = (budget_sec >= 12.0) ? 5 : 3;
    const double explore_deadline = budget_sec * (do_cascade ? 0.72 : 0.80);
    const double p2_comp_deadline = budget_sec * (do_cascade ? 0.86 : 0.98);

    bool has_best_tile = false;
    double best_tile_dx = std::numeric_limits<double>::infinity();
    std::vector<ItemSpecTF> best_tile_items;
    double last_full_unroll_dx = std::numeric_limits<double>::infinity();
    int last_full_unroll_n = -1;
    const double one_set_floor = std::max(1.0, min_dx_floor / std::max(1, k_sets));

    auto unroll_and_record_ext = [&](CDE& pcde, int cur_k, bool cur_is_p2, const char* tag_prefix,
                                     bool track_best_base, bool allow_unroll, bool force_full = false) -> bool {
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

            if (track_best_base && pcde.L < best_tile_dx) {
                has_best_tile = true;
                best_tile_dx = pcde.L;
                best_tile_items = tile_vec;
            }

            double util = (cur_k * A_set) / (pcde.L * prob.W);
            BestPeriodicTile tile_snap;
            tile_snap.valid = true;
            tile_snap.k_sets = cur_k;
            tile_snap.is_p2 = cur_is_p2;
            tile_snap.dx = pcde.L;
            tile_snap.tile_util = util;
            tile_snap.g_eff = pcde.g_eff;
            tile_snap.items = tile_vec;
            shared.record_tile(tile_snap);

            if (allow_unroll && !record_only && prob.obstacles.empty() && !global_timer.past_reserve(0.85)) {
                UnrollResult ur = cur_is_p2
                                      ? unroll_frieze_p2_items(protos, tile_vec, pcde.L, cur_k, prob.L, prob.W, 0, cfg.enable_multiperiod)
                                      : unroll_periodic_items(protos, tile_vec, pcde.L, cur_k, prob.L, 0);
                if (ur.n_total > 0) {
                    int cur_best = shared.best_n.load(std::memory_order_relaxed);
                    double rem_len = std::max(0.0, prob.L - ur.max_x);
                    int max_tail = static_cast<int>(std::floor((rem_len + 130.0) / one_set_floor));
                    bool direct_beat = (ur.n_total > cur_best) || (cur_best == 0);
                    bool tail_possible = (ur.n_total + max_tail > cur_best);
                    bool big_dx_drop = (last_full_unroll_dx > 1e17) ||
                                       ((pcde.L / cur_k) <= (last_full_unroll_dx * 0.986)) ||
                                       (ur.n_total > last_full_unroll_n);
                    const bool large_sheet = (ur.items.size() > 340);

                    if (force_full || direct_beat || (tail_possible && big_dx_drop && (!large_sheet || rem_len >= 0.75 * one_set_floor))) {
                        last_full_unroll_dx = pcde.L / cur_k;
                        last_full_unroll_n = ur.n_total;
                        CDE flat_cde;
                        flat_cde.init(protos, prob.L, prob.W, false, false, pcde.g_eff);
                        for (const auto& it : ur.items) flat_cde.add_item(it.type_idx, it.tf);
                        double final_max_x = compact_left_feasible(flat_cde, 1, &global_timer);
                        if ((force_full || tail_possible) && (!large_sheet || force_full) && !global_timer.past_reserve(0.95)) {
                            BarrierVBDConfig vcfg;
                            vcfg.num_passes = force_full ? 6 : 4;
                            vcfg.d_hat_init = 2.4;
                            vcfg.d_hat_final = 0.45;
                            vcfg.time_budget_ms = force_full ? 55.0 : 25.0;
                            vcfg.right_wall_L = prob.L;
                            auto vstats = barrier_vbd_compact(flat_cde, vcfg);
                            final_max_x = vstats.final_max_x;
                        }
                        int extra = 0;
                        int t_extra = 0;
                        if ((force_full || tail_possible || direct_beat) &&
                            (prob.L - final_max_x >= 0.72 * one_set_floor) &&
                            !global_timer.past_reserve(1.0)) {
                            int cap_tail = large_sheet ? 2 : 4;
                            extra = greedy_append_sets(flat_cde, pairs, cap_tail, global_timer, final_max_x);
                            t_extra = try_tshape_tail_sets(prob, protos, flat_cde, final_max_x, global_timer);
                            if (extra + t_extra > 0) final_max_x = compact_left_feasible(flat_cde, 1, &global_timer);
                        }
                        std::vector<ItemSpecTF> full_items;
                        full_items.reserve(flat_cde.items.size());
                        for (const auto& it : flat_cde.items) {
                            if (it.active) full_items.push_back({it.type_idx, it.tf});
                        }
                        int n_cand = ur.n_total + extra + t_extra;
                        std::string tag = std::string(tag_prefix) + std::to_string(cur_k) +
                                          (extra > 0 ? ("+tail" + std::to_string(extra)) : "") +
                                          (t_extra > 0 ? ("+tshape" + std::to_string(t_extra)) : "");
                        try_accept_solution(prob, protos, full_items, n_cand, final_max_x, tag, shared, verbose);
                    }
                }
            }
        }
        if (prev_outer) pcde.set_use_outer(true);
        return tile_ok;
    };

    auto unroll_and_record = [&](CDE& pcde, bool allow_unroll, bool force_full = false) -> bool {
        return unroll_and_record_ext(
            pcde, k_sets, use_p2, use_p2 ? "frieze_p2_k" : "periodic_k", true, allow_unroll, force_full);
    };

    // Helper: shrink periodic tile via Vertical Split-Axis Shift (seam-preserving for both p1 & p2!)
    // or proportional x-scale.
    auto apply_periodic_shrink = [&](CDE& pcde,
                                     const std::vector<Transform2D>& saved_tfs,
                                     const std::vector<double>& saved_cx,
                                     double saved_dx,
                                     double target_dx,
                                     bool use_split_axis,
                                     double split_pos) -> bool {
        double delta = saved_dx - target_dx;
        double scale = target_dx / std::max(1.0, saved_dx);
        pcde.set_length(target_dx, true);
        EvalBuffer eb;
        for (size_t i = 0; i < pcde.items.size(); ++i) {
            Transform2D tf = saved_tfs[i];
            if (use_split_axis) {
                if (saved_cx[i] > split_pos) tf.x -= delta;
            } else {
                tf.x *= scale;
            }
            if (!pcde.clamp_to_container(pcde.items[i].type_idx, tf, eb.item)) {
                const auto& pp = protos[pcde.items[i].type_idx];
                bool fixed = false;
                for (double ang : pp.smart_angles) {
                    Transform2D c{tf.x, tf.y, ang};
                    if (pcde.clamp_to_container(pp.type_idx, c, eb.item)) {
                        tf = c; fixed = true; break;
                    }
                }
                if (!fixed) return false;
            }
            pcde.move_item(static_cast<int>(i), tf);
        }
        return true;
    };

    // ========================================================================
    // Phase A: Multi-Start Exploration (Multi-Period Shingling Winding Enabled!)
    // ========================================================================
    for (int run_idx = 0; run_idx < max_starts && !local_t.past_deadline(explore_deadline) && !global_timer.past_reserve(1.4); ++run_idx) {
        if (!record_only && shared.best_n.load(std::memory_order_relaxed) >= n_ub) break;

        std::vector<ItemSpecTF> init_items;
        double init_max_x = std::numeric_limits<double>::infinity();
        OrderMode om = (run_idx % 3 == 0) ? OrderMode::AREA_DESC
                                          : ((run_idx % 3 == 1) ? OrderMode::HULL_DESC : OrderMode::LENGTH_DESC);
        bool up = (run_idx % 2 == 0);
        const std::vector<PocketClusterProto>* use_cl = (!clusters.empty() && (run_idx % 2 == 1 || run_idx == 0)) ? &clusters : nullptr;

        for (bool seff : {false, true}) {
            std::vector<ItemSpecTF> c_items;
            double c_mx = 0.0;
            if (run_constructive_batch(protos, pairs, use_cl, nullptr, prob.L, prob.W, k_sets, k_sets,
                                       up, true, seff, true, om, global_timer, c_items, c_mx)) {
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
        double width_floor = cfg.enable_multiperiod
                                 ? (min_dx_floor * 1.02)
                                 : (use_p2 ? (max_item_w / 1.80 + kDefaultGapEff + 4.0)
                                           : (max_item_w + kDefaultGapEff + 6.0));
        double dx_curr = std::max(init_max_x + kDefaultGapEff + 3.0, width_floor);

        CDE pcde;
        pcde.init(protos, dx_curr, prob.W, true, true, kDefaultGapEff, use_p2);
        pcde.allow_multiperiod_winding = cfg.enable_multiperiod;
        pcde.set_max_periodic_span(prob.L - 1.0);
        for (const auto& it : init_items) pcde.add_item(it.type_idx, it.tf);

        SeparationEngine sep(pcde, rng, cfg.enable_pocket_teleport);
        if (!sep.is_zero_collision()) {
            sep.separate(1.0, global_timer, 50, false);
        }

        unroll_and_record(pcde, true);

        double shrink_frac = 0.022;
        int consec_ok = 0;
        int backoffs = 0;
        int step_num = 0;

        while (!local_t.past_deadline(explore_deadline) && !global_timer.past_reserve(1.4)) {
            if (!record_only && shared.best_n.load(std::memory_order_relaxed) >= n_ub) break;
            if (dx_curr <= min_dx_floor * 1.002) break;

            bool near_floor = (dx_curr < min_dx_floor * 1.18);
            if (near_floor) {
                if (pcde.use_outer) pcde.set_use_outer(false);
                if (pcde.g_eff > kTightGapEff + 1e-6) pcde.set_gap_eff(kTightGapEff);
            }

            std::vector<Transform2D> saved_tfs(pcde.items.size());
            std::vector<double> saved_cx(pcde.items.size());
            for (size_t i = 0; i < pcde.items.size(); ++i) {
                saved_tfs[i] = pcde.items[i].tf;
                saved_cx[i] = 0.5 * (pcde.items[i].aabb.min_x + pcde.items[i].aabb.max_x);
            }
            double saved_dx = dx_curr;

            double target_dx = std::max(min_dx_floor * 1.0005, dx_curr * (1.0 - shrink_frac));
            bool use_split = ((step_num & 1) == 0 && backoffs <= 2);
            double split_pos = (step_num % 4 == 0)
                                   ? (0.5 * saved_dx)
                                   : rng.uniform(0.15 * saved_dx, 0.85 * saved_dx);
            step_num++;

            bool all_inside = apply_periodic_shrink(pcde, saved_tfs, saved_cx, saved_dx, target_dx, use_split, split_pos);
            if (!all_inside && use_split) {
                all_inside = apply_periodic_shrink(pcde, saved_tfs, saved_cx, saved_dx, target_dx, false, 0.5 * saved_dx);
            }

            bool ok = false;
            if (all_inside) {
                sep.on_shrink_update(true);
                double rem_exp = std::max(0.4, explore_deadline - local_t.elapsed());
                double step_budget = std::clamp(rem_exp * 0.34, 0.7, near_floor ? 5.5 : 3.2);
                int stall_lim = near_floor ? 110 : 75;
                ok = sep.separate(step_budget, global_timer, stall_lim, near_floor);
            }

            if (ok) {
                dx_curr = target_dx;
                backoffs = 0;
                consec_ok++;
                if (consec_ok >= 2) {
                    shrink_frac = std::min(0.022, shrink_frac * 1.25);
                    consec_ok = 0;
                }
                if (verbose) {
                    double tile_util = (k_sets * A_set) / (dx_curr * prob.W);
                    std::lock_guard<std::mutex> lk(shared.mtx);
                    std::cerr << "  [" << (use_p2 ? "P2" : "P1") << " k=" << k_sets << " r=" << run_idx
                              << "] dx=" << std::fixed << std::setprecision(1) << dx_curr
                              << " tile_util=" << std::setprecision(2) << (tile_util * 100.0)
                              << "% (t=" << global_timer.elapsed() << "s)\n";
                }
                unroll_and_record(pcde, true);
            } else {
                pcde.set_length(saved_dx, true);
                for (size_t i = 0; i < saved_tfs.size(); ++i) pcde.move_item(static_cast<int>(i), saved_tfs[i]);
                shrink_frac *= 0.5;
                consec_ok = 0;
                backoffs++;
                if (shrink_frac < 0.0005 || backoffs >= 6) {
                    if (pcde.use_outer || pcde.g_eff > kTightGapEff + 1e-6) {
                        pcde.set_use_outer(false);
                        pcde.set_gap_eff(kTightGapEff);
                        shrink_frac = 0.007;
                        backoffs = 0;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    // ========================================================================
    // Phase B: Sparrow Dedicated Compression Phase on Base Crystal
    // ========================================================================
    if (has_best_tile && best_tile_dx > min_dx_floor * 1.001 &&
        (record_only || shared.best_n.load(std::memory_order_relaxed) < n_ub) &&
        !local_t.past_deadline(p2_comp_deadline) && !global_timer.past_reserve(1.4)) {

        double dx_curr = best_tile_dx;
        CDE pcde;
        pcde.init(protos, dx_curr, prob.W, true, false, kTightGapEff, use_p2);
        pcde.allow_multiperiod_winding = cfg.enable_multiperiod;
        pcde.set_max_periodic_span(prob.L - 1.0);
        for (const auto& it : best_tile_items) pcde.add_item(it.type_idx, it.tf);
        SeparationEngine sep(pcde, rng, cfg.enable_pocket_teleport);

        const double comp_start = local_t.elapsed();
        const double comp_span = std::max(0.35, p2_comp_deadline - comp_start);
        int comp_backoffs = 0;

        while (!local_t.past_deadline(p2_comp_deadline) && !local_t.past_reserve(0.25) && !global_timer.past_reserve(1.4)) {
            if (!record_only && shared.best_n.load(std::memory_order_relaxed) >= n_ub) break;
            if (dx_curr <= min_dx_floor * 1.0008) break;

            double frac_done = std::clamp((local_t.elapsed() - comp_start) / comp_span, 0.0, 1.0);
            double r_c = 0.0055 * (1.0 - frac_done) + 0.0006 * frac_done;
            if (comp_backoffs > 0) r_c *= std::pow(0.65, std::min(comp_backoffs, 4));
            r_c = std::max(0.0004, r_c);

            double target_dx = std::max(min_dx_floor * 1.0003, dx_curr * (1.0 - r_c));
            if (dx_curr - target_dx < 0.08) break;

            std::vector<Transform2D> saved_tfs(pcde.items.size());
            std::vector<double> saved_cx(pcde.items.size());
            for (size_t i = 0; i < pcde.items.size(); ++i) {
                saved_tfs[i] = pcde.items[i].tf;
                saved_cx[i] = 0.5 * (pcde.items[i].aabb.min_x + pcde.items[i].aabb.max_x);
            }
            double saved_dx = dx_curr;

            bool use_split = (comp_backoffs < 2);
            double split_pos = rng.uniform(0.05 * saved_dx, 0.95 * saved_dx);
            bool all_inside = apply_periodic_shrink(pcde, saved_tfs, saved_cx, saved_dx, target_dx, use_split, split_pos);
            if (!all_inside && use_split) {
                all_inside = apply_periodic_shrink(pcde, saved_tfs, saved_cx, saved_dx, target_dx, false, 0.5 * saved_dx);
            }

            bool ok = false;
            if (all_inside) {
                sep.on_shrink_update(true);
                double rem_comp = std::max(0.25, p2_comp_deadline - local_t.elapsed());
                double step_budget = std::clamp(rem_comp * 0.48, 0.35, 2.8);
                ok = sep.separate(step_budget, global_timer, 120, true);
            }

            if (ok) {
                dx_curr = target_dx;
                comp_backoffs = 0;
                if (verbose) {
                    double tile_util = (k_sets * A_set) / (dx_curr * prob.W);
                    std::lock_guard<std::mutex> lk(shared.mtx);
                    std::cerr << "  [" << (use_p2 ? "P2" : "P1") << "-COMP k=" << k_sets
                              << "] dx=" << std::fixed << std::setprecision(1) << dx_curr
                              << " tile_util=" << std::setprecision(2) << (tile_util * 100.0)
                              << "% (t=" << global_timer.elapsed() << "s)\n";
                }
                unroll_and_record(pcde, true, false);
            } else {
                pcde.set_length(saved_dx, true);
                for (size_t i = 0; i < saved_tfs.size(); ++i) pcde.move_item(static_cast<int>(i), saved_tfs[i]);
                comp_backoffs++;
                if (comp_backoffs >= (do_cascade ? 4 : 5)) break;
            }
        }
        if (!global_timer.past_reserve(1.2)) {
            unroll_and_record(pcde, true, true);
        }
    } else if (has_best_tile && !global_timer.past_reserve(1.2)) {
        CDE pcde;
        pcde.init(protos, best_tile_dx, prob.W, true, false, kTightGapEff, use_p2);
        pcde.allow_multiperiod_winding = cfg.enable_multiperiod;
        pcde.set_max_periodic_span(prob.L - 1.0);
        for (const auto& it : best_tile_items) pcde.add_item(it.type_idx, it.tf);
        unroll_and_record(pcde, true, true);
    }

    // ========================================================================
    // Phase C: Palais Symmetry-Breaking Cascade p2(k, dx*) -> p1(2k, 2*dx*)!
    // Exact index-2 normal subgroup lift Gamma_p1(2*dx*) <| Gamma_p2(dx*) with
    // zero initial overlaps, followed by antisymmetric normal-bundle kicks
    // (delta_y1 = +delta_y0, delta_theta1 = -delta_theta0, asymmetric split_pos)
    // to escape Palais symmetric saddle submanifolds and cross y = W/2!
    // ========================================================================
    if (do_cascade && has_best_tile &&
        (record_only || shared.best_n.load(std::memory_order_relaxed) < n_ub) &&
        !local_t.past_reserve(0.30) && !global_timer.past_reserve(1.3)) {
        const int k_lift = 2 * k_sets;
        const double T_floor = 2.0 * min_dx_floor;
        double T_curr = 2.0 * best_tile_dx;

        CDE lift_cde;
        lift_cde.init(protos, T_curr, prob.W, true, false, kTightGapEff, false /* pure Frieze p1! */);
        lift_cde.allow_multiperiod_winding = cfg.enable_multiperiod;
        lift_cde.set_max_periodic_span(prob.L - 1.0);

        for (const auto& it : best_tile_items) {
            // Copy 0 (even coset)
            lift_cde.add_item(it.type_idx, it.tf);
            // Copy 1 (odd 180-deg half-turn coset sigma_dx*(it))
            double nt = protos[it.type_idx].is_circle ? 0.0 : wrap_angle(it.tf.theta + kPi);
            Transform2D tf1{T_curr - it.tf.x, prob.W - it.tf.y, nt};
            lift_cde.add_item(it.type_idx, tf1);
        }

        SeparationEngine lift_sep(lift_cde, rng, cfg.enable_pocket_teleport);
        if (!lift_sep.is_zero_collision()) {
            lift_sep.separate(0.35, global_timer, 45, true);
        }
        if (lift_sep.is_zero_collision()) {
            unroll_and_record_ext(lift_cde, k_lift, false, "frieze_cascade_k", false, true, false);
        }

        const double casc_start = local_t.elapsed();
        const double casc_span = std::max(0.35, (budget_sec - 0.20) - casc_start);
        int casc_backoffs = 0;
        int casc_step = 0;
        EvalBuffer eb;

        while (!local_t.past_reserve(0.20) && !global_timer.past_reserve(1.3)) {
            if (!record_only && shared.best_n.load(std::memory_order_relaxed) >= n_ub) break;
            if (T_curr <= T_floor * 1.0006) break;

            double frac_done = std::clamp((local_t.elapsed() - casc_start) / casc_span, 0.0, 1.0);
            double r_c = 0.0075 * (1.0 - frac_done) + 0.0008 * frac_done;
            if (casc_backoffs > 0) r_c *= std::pow(0.60, std::min(casc_backoffs, 4));
            r_c = std::max(0.0004, r_c);

            double target_T = std::max(T_floor * 1.0003, T_curr * (1.0 - r_c));
            if (T_curr - target_T < 0.10) break;

            std::vector<Transform2D> saved_tfs(lift_cde.items.size());
            std::vector<double> saved_cx(lift_cde.items.size());
            for (size_t i = 0; i < lift_cde.items.size(); ++i) {
                saved_tfs[i] = lift_cde.items[i].tf;
                saved_cx[i] = 0.5 * (lift_cde.items[i].aabb.min_x + lift_cde.items[i].aabb.max_x);
            }
            double saved_T = T_curr;

            // Asymmetric split_pos away from T/2 breaks p2 seam conjugacy immediately!
            double split_pos = ((casc_step & 1) == 0)
                                   ? rng.uniform(0.12 * saved_T, 0.43 * saved_T)
                                   : rng.uniform(0.57 * saved_T, 0.88 * saved_T);
            casc_step++;

            bool all_inside = apply_periodic_shrink(lift_cde, saved_tfs, saved_cx, saved_T, target_T, true, split_pos);
            if (!all_inside) {
                all_inside = apply_periodic_shrink(lift_cde, saved_tfs, saved_cx, saved_T, target_T, false, 0.5 * saved_T);
            }

            // Inject Palais antisymmetric normal-bundle kick N(Fix(Sigma)): (dy_1 = +dy_0, dth_1 = -dth_0)
            // on midline-adjacent pairs (|y - W/2| < 0.24 * W) so midline self-blocking escapes across y = W/2!
            if (all_inside && casc_backoffs <= 2) {
                const double kick_amp = std::min(7.5, 0.40 * (saved_T - target_T) + 1.4);
                for (size_t idx = 0; idx + 1 < lift_cde.items.size(); idx += 2) {
                    double cy0 = 0.5 * (lift_cde.items[idx].aabb.min_y + lift_cde.items[idx].aabb.max_y);
                    if (std::fabs(cy0 - 0.5 * prob.W) > 0.24 * prob.W) continue;
                    double dy = rng.uniform(-kick_amp, kick_amp);
                    double dth = rng.uniform(-0.032, 0.032);
                    Transform2D t0 = lift_cde.items[idx].tf;
                    Transform2D t1 = lift_cde.items[idx + 1].tf;
                    t0.y += dy;
                    t1.y += dy; // Same y-direction => antisymmetric wrt half-turn sigma!
                    if (!protos[lift_cde.items[idx].type_idx].is_circle) {
                        t0.theta = wrap_angle(t0.theta + dth);
                        t1.theta = wrap_angle(t1.theta - dth); // Opposite rotation => antisymmetric wrt d(sigma) = diag(-1,-1,+1)!
                    }
                    if (lift_cde.clamp_to_container(lift_cde.items[idx].type_idx, t0, eb.item) &&
                        lift_cde.clamp_to_container(lift_cde.items[idx + 1].type_idx, t1, eb.item)) {
                        lift_cde.move_item(static_cast<int>(idx), t0);
                        lift_cde.move_item(static_cast<int>(idx + 1), t1);
                    }
                }
            }

            bool ok = false;
            if (all_inside) {
                lift_sep.on_shrink_update(true);
                double step_budget = std::clamp(local_t.remaining() * 0.48, 0.35, 2.8);
                ok = lift_sep.separate(step_budget, global_timer, 115, true);
            }

            if (ok) {
                T_curr = target_T;
                casc_backoffs = 0;
                if (verbose) {
                    double tile_util = (k_lift * A_set) / (T_curr * prob.W);
                    std::lock_guard<std::mutex> lk(shared.mtx);
                    std::cerr << "  [P2->P1 CASCADE k=" << k_lift << "] T=" << std::fixed << std::setprecision(1)
                              << T_curr << " (dx_eq=" << (0.5 * T_curr) << " vs p2=" << best_tile_dx
                              << ") tile_util=" << std::setprecision(2) << (tile_util * 100.0)
                              << "% (t=" << global_timer.elapsed() << "s)\n";
                }
                unroll_and_record_ext(lift_cde, k_lift, false, "frieze_cascade_k", false, true, false);
            } else {
                lift_cde.set_length(saved_T, true);
                for (size_t i = 0; i < saved_tfs.size(); ++i) lift_cde.move_item(static_cast<int>(i), saved_tfs[i]);
                casc_backoffs++;
                if (casc_backoffs >= 5) break;
            }
        }
        if (T_curr < 2.0 * best_tile_dx - 0.15 && !global_timer.past_reserve(1.1)) {
            unroll_and_record_ext(lift_cde, k_lift, false, "frieze_cascade_k", false, true, true);
        }
    }
}

// ============================================================================
// Phase 2: Multi-Tile + Mold-Cap + Pocket-Clustered Seed Race + Persistent GLS +
// Barrier-VBD + Periodic/Flat Convex-Deficiency Pocket Teleportation
// ============================================================================
bool try_push_plus_one(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<PocketClusterProto>& clusters,
    const SolverConfig& cfg,
    SharedState& shared,
    const Timer& global_timer,
    FastRNG& rng,
    bool verbose,
    int attempt_idx) {
    BestSolution snap = shared.snapshot_best();
    if (snap.n >= shared.n_tight_ub) return false;
    const int n_try = snap.n + 1;
    double L_ext = std::max(prob.L + 2800.0, snap.max_x + 2800.0);

    std::vector<ItemSpecTF> best_seed;
    double best_L = std::numeric_limits<double>::infinity();
    std::string seed_tag = "append";

    const std::vector<ObstacleSpec>* obs_ptr = prob.obstacles.empty() ? nullptr : &prob.obstacles;
    bool try_init1 = (attempt_idx == 0 || attempt_idx % 3 == 0);
    bool try_init2 = true;
    auto all_tiles = shared.get_all_tiles();
    bool try_init3 = (prob.obstacles.empty() && !all_tiles.empty());

    // Seed 1: Greedy append +1 set onto current best layout
    if (try_init1 && snap.n > 0) {
        CDE c1;
        c1.init(protos, L_ext, prob.W, false, true, kDefaultGapEff);
        if (obs_ptr) c1.set_obstacles_from_specs(*obs_ptr);
        for (const auto& it : snap.items) c1.add_item(it.type_idx, it.tf);
        double mx = 0.0;
        if (greedy_append_sets(c1, pairs, 1, global_timer, mx) >= 1) {
            mx = compact_left_feasible(c1, 2, &global_timer);
            if (mx < best_L) {
                best_L = mx;
                seed_tag = "append";
                best_seed.clear();
                for (const auto& it : c1.items) if (it.active) best_seed.push_back({it.type_idx, it.tf});
            }
        }
    }

    // Seed 2: Global batch constructive (alternating pocket clusters, dual pairs, orderings)
    if (try_init2 && !global_timer.past_reserve(2.2)) {
        std::vector<ItemSpecTF> c2;
        double mx2 = 0.0;
        OrderMode om = (attempt_idx % 3 == 0) ? OrderMode::AREA_DESC
                                              : ((attempt_idx % 3 == 1) ? OrderMode::HULL_DESC : OrderMode::LENGTH_DESC);
        bool use_p = (attempt_idx % 2 == 0);
        bool seff = ((attempt_idx / 2) % 2 == 0);
        const std::vector<PocketClusterProto>* cl_ptr = (!clusters.empty() && (attempt_idx % 2 == 1)) ? &clusters : nullptr;
        if (run_constructive_batch(protos, pairs, cl_ptr, obs_ptr, L_ext, prob.W, n_try, n_try,
                                   use_p, true, seff, true, om, global_timer, c2, mx2)) {
            if (mx2 < best_L) {
                best_L = mx2;
                seed_tag = cl_ptr ? "pocket_batch" : "global_batch";
                best_seed = std::move(c2);
            }
        }
    }

    // Seed 2B: Core-Skeleton + Void-Filler Two-Stage Decomposition (for skewed garment sets!)
    if (try_init2 && (attempt_idx % 2 == 1) && protos.size() >= 4 && !global_timer.past_reserve(2.4)) {
        double max_a = 0.0, min_a = 1e18;
        int n_small_inst = 0, n_tot_inst = 0;
        for (const auto& pp : protos) {
            if (pp.area > max_a) max_a = pp.area;
            if (pp.area < min_a) min_a = pp.area;
            n_tot_inst += pp.quantity;
        }
        for (const auto& pp : protos) {
            if (pp.area < 0.22 * max_a) n_small_inst += pp.quantity;
        }
        if (max_a > 4.0 * std::max(1.0, min_a) && n_small_inst * 3 >= n_tot_inst) {
            CDE skel;
            skel.init(protos, L_ext, prob.W, false, false, kTightGapEff);
            if (obs_ptr) skel.set_obstacles_from_specs(*obs_ptr);
            EvalBuffer seb;
            std::vector<int> order = make_type_order(protos, OrderMode::AREA_DESC);
            std::vector<int> core_types, filler_types;
            for (int tid : order) {
                if (protos[tid].area >= 0.22 * max_a) core_types.push_back(tid);
                else filler_types.push_back(tid);
            }
            bool sk_ok = true;
            std::vector<double> y_top, y_bot;
            int cnt = 0;
            for (int tid : core_types) {
                int rem = n_try * protos[tid].quantity;
                collect_contact_y_edges(skel, y_top, y_bot);
                if (pairs[tid].valid) {
                    while (rem >= 2 && !global_timer.past_reserve(2.4)) {
                        Transform2D ta, tb; double mx = 0.0;
                        if (!find_bl_pair(skel, pairs[tid], 0.0, (cnt & 1) != 0, true, &y_top, &y_bot, seb, ta, tb, mx)) break;
                        skel.add_item(tid, ta);
                        skel.add_item(tid, tb);
                        rem -= 2; cnt++;
                    }
                }
                while (rem > 0 && !global_timer.past_reserve(2.4)) {
                    Transform2D tf; double mx = 0.0;
                    if (!find_bl_single(skel, tid, 0.0, (cnt & 1) != 0, true, nullptr, &y_top, &y_bot, seb, tf, mx)) {
                        sk_ok = false; break;
                    }
                    skel.add_item(tid, tf);
                    rem--; cnt++;
                }
                if (!sk_ok) break;
            }
            if (sk_ok && !global_timer.past_reserve(2.4)) {
                compact_left_feasible(skel, 1, &global_timer);
                BarrierVBDConfig vcfg;
                vcfg.num_passes = 5;
                vcfg.d_hat_init = 2.8;
                vcfg.d_hat_final = 0.5;
                vcfg.time_budget_ms = 55.0;
                barrier_vbd_compact(skel, vcfg);

                std::vector<Pt> pockets = build_pocket_candidates(skel);
                collect_contact_y_edges(skel, y_top, y_bot);
                for (int tid : filler_types) {
                    int rem = n_try * protos[tid].quantity;
                    while (rem > 0 && !global_timer.past_reserve(2.4)) {
                        Transform2D tf; double mx = 0.0;
                        if (!find_bl_single(skel, tid, 0.0, (cnt & 1) != 0, false, &pockets, &y_top, &y_bot, seb, tf, mx)) {
                            sk_ok = false; break;
                        }
                        skel.add_item(tid, tf);
                        rem--; cnt++;
                    }
                    if (!sk_ok) break;
                }
            }
            if (sk_ok) {
                BarrierVBDConfig vcfg2;
                vcfg2.num_passes = 4;
                vcfg2.d_hat_init = 2.2;
                vcfg2.d_hat_final = 0.45;
                vcfg2.time_budget_ms = 45.0;
                auto vs = barrier_vbd_compact(skel, vcfg2);
                double mx_sk = vs.final_max_x;
                if (mx_sk < best_L) {
                    best_L = mx_sk;
                    seed_tag = "core_void_vbd";
                    best_seed.clear();
                    for (const auto& it : skel.items) if (it.active) best_seed.push_back({it.type_idx, it.tf});
                }
            }
        }
    }

    // Seed 3: Unroll ALL recorded periodic tiles (p1, Frieze p2, & cascade, k=1..4) + greedy tail!
    if (try_init3 && !global_timer.past_reserve(2.2)) {
        for (const auto& tile : all_tiles) {
            if (!tile.valid || tile.k_sets <= 0 || n_try < tile.k_sets) continue;
            int M_full = n_try / tile.k_sets;
            int rem_sets = n_try - M_full * tile.k_sets;
            UnrollResult ur = tile.is_p2
                                  ? unroll_frieze_p2_items(protos, tile.items, tile.dx, tile.k_sets, L_ext, prob.W, M_full, cfg.enable_multiperiod)
                                  : unroll_periodic_items(protos, tile.items, tile.dx, tile.k_sets, L_ext, M_full);
            if (ur.items.empty()) continue;
            CDE c3;
            c3.init(protos, std::max(L_ext, ur.max_x + 2500.0), prob.W, false, false, kTightGapEff);
            for (const auto& it : ur.items) c3.add_item(it.type_idx, it.tf);
            double mx3 = compact_left_feasible(c3, 1, &global_timer);
            bool ok3 = true;
            if (rem_sets > 0) {
                if (greedy_append_sets(c3, pairs, rem_sets, global_timer, mx3) < rem_sets) ok3 = false;
            }
            if (ok3) {
                mx3 = compact_left_feasible(c3, 2, &global_timer);
                if (mx3 < best_L) {
                    best_L = mx3;
                    seed_tag = (tile.is_p2 ? "frieze_p2_unroll_k" : "periodic_unroll_k") + std::to_string(tile.k_sets);
                    best_seed.clear();
                    for (const auto& it : c3.items) if (it.active) best_seed.push_back({it.type_idx, it.tf});
                }
            }
        }

        // Seed 4: Exact Seam-Aware 2-Hop Multi-Tile Transition DP (p1 + p2 + cascade + free 180-deg twins)!
        if (!all_tiles.empty() && !global_timer.past_reserve(2.0)) {
            std::vector<ItemSpecTF> dp_seed;
            double dp_L = best_L;
            solve_multitile_transition_dp(
                prob, protos, pairs, all_tiles, std::min(shared.n_tight_ub, std::max(n_try + 1, snap.n + 2)),
                global_timer, shared, verbose, &dp_seed, &dp_L, cfg.enable_multiperiod);
            if (shared.best_n.load(std::memory_order_relaxed) >= n_try) return true;
            if (!dp_seed.empty() && dp_L < best_L) {
                best_L = dp_L;
                seed_tag = "mix_dp_unroll";
                best_seed = std::move(dp_seed);
            }
        }

        // Seed 5: Two-Stage Mold-Matched End-Cap Synthesis (direct win OR ultra-tight end-cap-molded n+1 seed!)
        if (cfg.enable_mold_cap && !all_tiles.empty() &&
            (cfg.time_limit >= 16.0 || (attempt_idx & 1) == 0) && !global_timer.past_reserve(1.9)) {
            std::vector<ItemSpecTF> mold_seed;
            double mold_L = best_L;
            if (solve_mold_matched_endcaps(
                    prob, protos, pairs, all_tiles, cfg, global_timer, rng, shared, verbose, &mold_seed, &mold_L)) {
                return true;
            }
            if (shared.best_n.load(std::memory_order_relaxed) >= n_try) return true;
            if (!mold_seed.empty() && mold_L < best_L) {
                best_L = mold_L;
                seed_tag = "mold_endcap_seed";
                best_seed = std::move(mold_seed);
            }
        }
    } else if (!prob.obstacles.empty() && cfg.enable_mold_cap && !all_tiles.empty() && !global_timer.past_reserve(2.0)) {
        // Seed 3-Obs: Unroll top defect-free crystal across [0, L_ext], excise slices overlapping obstacles,
        // and pack the missing rem_sets kits directly into the excised defect gaps + right tail!
        size_t n_per_set = 0;
        for (const auto& pp : protos) n_per_set += static_cast<size_t>(pp.quantity);
        for (const auto& tile : all_tiles) {
            if (!tile.valid || tile.k_sets <= 0 || n_per_set == 0) continue;
            const size_t slice_sz = static_cast<size_t>(tile.k_sets) * n_per_set;
            if (tile.items.size() != slice_sz) continue;
            int M_try = (n_try + tile.k_sets - 1) / tile.k_sets + 2;
            UnrollResult ur = tile.is_p2
                                  ? unroll_frieze_p2_items(protos, tile.items, tile.dx, tile.k_sets, L_ext, prob.W, M_try, cfg.enable_multiperiod)
                                  : unroll_periodic_items(protos, tile.items, tile.dx, tile.k_sets, L_ext, M_try);
            if (ur.M_copies <= 0 || ur.items.size() != static_cast<size_t>(ur.M_copies) * slice_sz) continue;

            CDE dc;
            dc.init(protos, std::max(L_ext, ur.max_x + 1800.0), prob.W, false, false, kTightGapEff);
            dc.set_obstacles_from_specs(prob.obstacles);
            EvalBuffer eb;
            int kept_sets = 0;
            for (int c = 0; c < ur.M_copies && kept_sets + tile.k_sets <= n_try; ++c) {
                bool slice_ok = true;
                const size_t base = static_cast<size_t>(c) * slice_sz;
                for (size_t j = 0; j < slice_sz; ++j) {
                    if (!dc.is_feasible(ur.items[base + j].type_idx, ur.items[base + j].tf, -1, eb)) {
                        slice_ok = false; break;
                    }
                }
                if (slice_ok) {
                    for (size_t j = 0; j < slice_sz; ++j) dc.add_item(ur.items[base + j].type_idx, ur.items[base + j].tf);
                    kept_sets += tile.k_sets;
                }
            }
            int rem_sets = n_try - kept_sets;
            double mx_d = 0.0;
            for (const auto& it : dc.items) if (it.active && it.aabb.max_x > mx_d) mx_d = it.aabb.max_x;
            bool ok_d = true;
            if (rem_sets > 0) {
                if (greedy_append_sets(dc, pairs, rem_sets, global_timer, mx_d) < rem_sets) ok_d = false;
            }
            if (ok_d) {
                mx_d = compact_left_feasible(dc, 1, &global_timer);
                if (mx_d < best_L) {
                    best_L = mx_d;
                    seed_tag = "defect_crystal_seed";
                    best_seed.clear();
                    for (const auto& it : dc.items) if (it.active) best_seed.push_back({it.type_idx, it.tf});
                }
            }
        }
    }

    if (best_seed.empty()) return false;
    if (shared.best_n.load(std::memory_order_relaxed) >= n_try) return false;

    double L_curr = best_L + 0.1;
    if (verbose) {
        std::lock_guard<std::mutex> lk(shared.mtx);
        std::cerr << "[PHASE2 a=" << attempt_idx << "] Trying n=" << n_try << " seed=" << seed_tag
                  << " L_curr=" << std::fixed << std::setprecision(1) << L_curr
                  << " (excess=" << (L_curr - prob.L) << " mm)\n";
    }

    if (L_curr <= prob.L) {
        return try_accept_solution(prob, protos, best_seed, n_try, best_L, "phase2_" + seed_tag, shared, verbose);
    }

    CDE cde;
    bool is_tight_unroll = (seed_tag.rfind("periodic_unroll", 0) == 0 ||
                            seed_tag.rfind("frieze_p2_unroll", 0) == 0 ||
                            seed_tag == "mix_dp_unroll" ||
                            seed_tag == "mold_endcap_seed" ||
                            seed_tag == "defect_crystal_seed" ||
                            seed_tag == "core_void_vbd");
    bool start_outer = (!is_tight_unroll && (L_curr - prob.L) > 85.0);
    double start_gap = ((L_curr - prob.L) <= 120.0 || is_tight_unroll) ? kTightGapEff : kDefaultGapEff;
    cde.init(protos, std::max(prob.L + 10.0, L_curr + 50.0), prob.W, false, false, start_gap);
    if (obs_ptr) cde.set_obstacles_from_specs(*obs_ptr);
    for (const auto& it : best_seed) cde.add_item(it.type_idx, it.tf);

    // Pre-GLS Simultaneous Multi-Body 2D Rigid Barrier-VBD Compaction!
    if (!global_timer.past_reserve(1.5)) {
        BarrierVBDConfig vcfg;
        vcfg.num_passes = 10;
        vcfg.d_hat_init = 3.2;
        vcfg.d_hat_final = 0.40;
        vcfg.time_budget_ms = (L_curr - prob.L <= 120.0) ? 240.0 : 120.0;
        auto vstats = barrier_vbd_compact(cde, vcfg);
        if (vstats.final_max_x < L_curr - 0.5) {
            if (verbose && (L_curr - vstats.final_max_x) > 3.0) {
                std::lock_guard<std::mutex> lk(shared.mtx);
                std::cerr << "  [VBD pre-P2 n=" << n_try << "] " << std::fixed << std::setprecision(1)
                          << vstats.initial_max_x << " -> " << vstats.final_max_x
                          << " mm (saved " << (vstats.initial_max_x - vstats.final_max_x) << " mm)\n";
            }
            L_curr = vstats.final_max_x + 0.05;
        }
        if (vstats.final_max_x <= prob.L - 1e-4) {
            std::vector<ItemSpecTF> out;
            out.reserve(cde.items.size());
            for (const auto& it : cde.items) if (it.active) out.push_back({it.type_idx, it.tf});
            if (try_accept_solution(prob, protos, out, n_try, vstats.final_max_x, "phase2_vbd", shared, verbose)) {
                return true;
            }
        }
    }
    if (start_outer && (L_curr - prob.L) > 85.0) cde.set_use_outer(true);
    const int N_items = static_cast<int>(cde.items.size());

    // Persistent SeparationEngine across shrink steps!
    SeparationEngine sep(cde, rng, cfg.enable_pocket_teleport);

    double shrink_cap = (N_items <= 120 && (L_curr - prob.L) > 250.0)
                            ? std::clamp(0.015 * L_curr, 35.0, 90.0)
                            : std::clamp(0.006 * L_curr, 16.0, 42.0);
    int consec_ok = 0;
    int backoffs = 0;
    EvalBuffer eb;

    while (L_curr > prob.L + 1e-6 && !global_timer.past_reserve(1.4)) {
        if (shared.best_n.load(std::memory_order_relaxed) >= n_try) return false;

        double excess = L_curr - prob.L;
        bool in_compression = (excess <= 85.0);
        if (in_compression) {
            if (cde.use_outer) cde.set_use_outer(false);
            if (cde.g_eff > kTightGapEff + 1e-6) cde.set_gap_eff(kTightGapEff);
        }

        double step = std::min(excess, shrink_cap);
        if (excess <= 16.0) step = excess;

        bool use_split_axis = (prob.obstacles.empty() && excess <= 240.0 &&
                               ((backoffs == 0 && (attempt_idx % 2 == 0)) || backoffs == 1));
        bool use_micro_global = (!use_split_axis && prob.obstacles.empty() && excess <= 180.0 &&
                                 ((backoffs == 0 && (attempt_idx % 2 == 1)) || backoffs == 2));
        if (use_split_axis) {
            step = std::min(excess, std::clamp(0.0040 * L_curr, 8.0, 26.0));
        } else if (use_micro_global) {
            step = std::min(excess, std::clamp(0.0028 * L_curr, 6.0, 18.0));
        }
        double L_target = std::max(prob.L, L_curr - step);

        std::vector<Transform2D> saved_tfs(cde.items.size());
        std::vector<double> saved_cx(cde.items.size(), 0.0);
        std::vector<uint8_t> saved_active(cde.items.size(), 0);
        for (size_t i = 0; i < cde.items.size(); ++i) {
            saved_tfs[i] = cde.items[i].tf;
            saved_cx[i] = 0.5 * (cde.items[i].aabb.min_x + cde.items[i].aabb.max_x);
            saved_active[i] = cde.items[i].active ? 1 : 0;
        }

        bool use_gentle_scale = use_micro_global || (!use_split_axis && N_items <= 115 && excess > 280.0 && backoffs == 0 && prob.obstacles.empty());
        double scale = L_target / std::max(1.0, L_curr);
        double split_pos = rng.uniform(0.12 * L_curr, 0.88 * L_curr);
        double delta = L_curr - L_target;

        cde.set_length(L_target, false);
        bool all_ok = true;
        if (use_split_axis) {
            for (size_t i = 0; i < cde.items.size(); ++i) {
                if (!cde.items[i].active) continue;
                Transform2D tf = saved_tfs[i];
                if (saved_cx[i] > split_pos) tf.x -= delta;
                if (!cde.clamp_to_container(cde.items[i].type_idx, tf, eb.item)) {
                    all_ok = false; break;
                }
                cde.move_item(static_cast<int>(i), tf);
            }
        } else if (use_gentle_scale) {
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
            std::vector<int> evicted;
            for (size_t i = 0; i < cde.items.size(); ++i) {
                if (cde.items[i].active && cde.items[i].aabb.max_x > L_target - cde.bound_margin) {
                    evicted.push_back(static_cast<int>(i));
                }
            }
            if (!evicted.empty() && evicted.size() <= 35) {
                for (int id : evicted) cde.remove_item(id);
                compact_left_feasible(cde, 1, &global_timer);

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
            sep.on_shrink_update(true);
            double step_budget = std::clamp(global_timer.remaining() * 0.30, 1.2, in_compression ? 12.0 : 5.5);
            int stall_lim = in_compression ? 130 : ((N_items <= 200) ? 95 : 75);
            sep_ok = sep.separate(step_budget, global_timer, stall_lim, in_compression);
        }

        if (sep_ok) {
            double mx = compact_left_feasible(cde, 1, &global_timer);
            if (!cde.use_outer && mx > prob.L - 1e-4 && !global_timer.past_reserve(1.3)) {
                BarrierVBDConfig vcfg;
                vcfg.num_passes = 4;
                vcfg.d_hat_init = 2.4;
                vcfg.d_hat_final = 0.45;
                vcfg.time_budget_ms = 40.0;
                auto vstats = barrier_vbd_compact(cde, vcfg);
                mx = vstats.final_max_x;
            }
            L_curr = std::min(L_target, mx + 0.05);
            backoffs = 0;
            consec_ok++;
            if (consec_ok >= 2) {
                shrink_cap = std::min(95.0, shrink_cap * 1.40);
                consec_ok = 0;
            }
            if (verbose) {
                std::lock_guard<std::mutex> lk(shared.mtx);
                std::cerr << "  [P2 n=" << n_try << "] shrunk -> L_curr=" << std::fixed
                          << std::setprecision(1) << L_curr << " (rem=" << (L_curr - prob.L)
                          << " mm, t=" << global_timer.elapsed() << "s)\n";
            }
            if (L_curr <= prob.L + 1e-6) {
                if (cde.use_outer) {
                    cde.set_use_outer(false);
                    cde.set_gap_eff(kTightGapEff);
                    sep.on_shrink_update(false);
                    if (!sep.is_zero_collision()) {
                        if (!sep.separate(std::min(5.0, global_timer.remaining() - 1.5), global_timer, 90, true)) {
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
                if (try_accept_solution(prob, protos, out, n_try, final_mx, "phase2_gls", shared, verbose)) {
                    return true;
                }
            }
        } else {
            cde.set_length(L_curr + 1.0, false);
            for (size_t i = 0; i < saved_tfs.size(); ++i) {
                if (saved_active[i]) cde.move_item(static_cast<int>(i), saved_tfs[i]);
            }
            shrink_cap = std::max(2.5, step * 0.45);
            consec_ok = 0;
            backoffs++;
            if (backoffs >= 5) {
                if (cde.use_outer || cde.g_eff > kTightGapEff + 1e-6) {
                    cde.set_use_outer(false);
                    cde.set_gap_eff(kTightGapEff);
                    shrink_cap = std::max(8.0, excess * 0.35);
                    backoffs = 0;
                } else {
                    break;
                }
            }
        }
    }
    return false;
}

void run_flat_constructive_portfolio(
    const ProblemInput& prob,
    const std::vector<PieceProto>& protos,
    const std::vector<PairProto>& pairs,
    const std::vector<PocketClusterProto>& clusters,
    int n_ub,
    double deadline_sec,
    int primary_order_mode,
    bool prefer_clusters,
    const Timer& timer,
    SharedState& shared,
    bool verbose) {
    const std::vector<ObstacleSpec>* obs_ptr = prob.obstacles.empty() ? nullptr : &prob.obstacles;

    // 1. Always establish an immediate valid lower bound first (<0.5s)!
    {
        CDE cde;
        cde.init(protos, prob.L, prob.W, false, true, kDefaultGapEff);
        if (obs_ptr) cde.set_obstacles_from_specs(*obs_ptr);
        EvalBuffer buf;
        std::vector<int> type_order = make_type_order(protos, OrderMode::AREA_DESC);
        double max_area = protos[type_order[0]].area;
        std::vector<double> y_top, y_bot;

        int batch_sz = 2;
        int total_sets = 0;
        while (total_sets < n_ub && (total_sets == 0 || !timer.past_deadline(deadline_sec))) {
            int step_sets = std::min(batch_sz, n_ub - total_sets);
            std::vector<int> added_ids;
            bool ok = true;
            std::vector<Pt> pockets = build_pocket_candidates(cde);
            collect_contact_y_edges(cde, y_top, y_bot);
            int cnt = 0;
            for (int tid : type_order) {
                int rem = step_sets * protos[tid].quantity;
                bool is_small = (protos[tid].area < 0.22 * max_area);
                if (pairs[tid].valid) {
                    while (rem >= 2) {
                        Transform2D ta, tb; double mx = 0.0;
                        bool gtop = ((cnt & 1) != 0);
                        if (!find_bl_pair(cde, pairs[tid], 0.0, gtop, true, &y_top, &y_bot, buf, ta, tb, mx)) break;
                        added_ids.push_back(cde.add_item(tid, ta));
                        added_ids.push_back(cde.add_item(tid, tb));
                        rem -= 2; cnt++;
                    }
                }
                while (rem > 0) {
                    Transform2D tf; double mx = 0.0;
                    bool gtop = ((cnt & 1) != 0);
                    if (!find_bl_single(cde, tid, 0.0, gtop, !is_small,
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
            double max_x = compact_left_feasible(cde, 2, &timer);
            std::vector<ItemSpecTF> placed;
            for (const auto& it : cde.items) if (it.active) placed.push_back({it.type_idx, it.tf});
            try_accept_solution(prob, protos, placed, total_sets, max_x, "flat_2set_seff", shared, verbose);
        }
    }

    // 2. Constructive global batch portfolio (including Pocket-Clustered + Dual 0/180 Pair variants!)
    struct BatchVariant {
        OrderMode om;
        bool pairs;
        bool clusters;
        bool alt_g;
        bool seff;
        const char* name;
    };
    std::vector<BatchVariant> variants;
    if (prefer_clusters && !clusters.empty()) {
        variants.push_back({static_cast<OrderMode>(primary_order_mode), true, true, true, true, "flat_pocket_seff"});
        variants.push_back({OrderMode::HULL_DESC, true, true, true, false, "flat_pocket_hull"});
    }
    variants.push_back({OrderMode::AREA_DESC, true, false, true, true, "flat_global_seff_pair"});
    variants.push_back({OrderMode::AREA_DESC, true, false, true, false, "flat_global_area_pair"});
    variants.push_back({OrderMode::AREA_DESC, false, false, true, true, "flat_global_seff_free"});
    variants.push_back({OrderMode::HULL_DESC, true, false, false, true, "flat_global_hull_seff"});
    variants.push_back({OrderMode::LENGTH_DESC, true, false, true, false, "flat_global_len_pair"});
    if (!clusters.empty() && !prefer_clusters) {
        variants.push_back({OrderMode::AREA_DESC, true, true, true, false, "flat_pocket_area"});
    }
    variants.push_back({OrderMode::AREA_DESC, false, false, false, false, "flat_global_area_free"});

    for (const auto& v : variants) {
        if (shared.best_n.load(std::memory_order_relaxed) >= n_ub || timer.past_deadline(deadline_sec)) break;
        int n_probe = std::max(1, shared.best_n.load(std::memory_order_relaxed));
        const std::vector<PocketClusterProto>* cl_ptr = v.clusters ? &clusters : nullptr;
        while (n_probe <= n_ub && !timer.past_deadline(deadline_sec)) {
            std::vector<ItemSpecTF> cand_items;
            double cand_mx = 0.0;
            bool ok = run_constructive_batch(
                protos, pairs, cl_ptr, obs_ptr, prob.L, prob.W, n_probe, n_probe,
                v.pairs, v.alt_g, v.seff, true, v.om, timer, cand_items, cand_mx);
            if (!ok && n_probe == shared.best_n.load(std::memory_order_relaxed) + 1) {
                ok = run_constructive_batch(
                    protos, pairs, cl_ptr, obs_ptr, prob.L, prob.W, n_probe, n_probe,
                    v.pairs, v.alt_g, v.seff, false, v.om, timer, cand_items, cand_mx);
            }
            if (ok) {
                try_accept_solution(prob, protos, cand_items, n_probe, cand_mx, v.name, shared, verbose);
                n_probe++;
            } else {
                break;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <input.json> <output.json> [--time SEC] [--seed U64]"
                  << " [--mode auto|flat|periodic|p2|baseline] [--ablation A0|A1|A2|A3|A4]"
                  << " [--threads N] [--obstacles file.json] [--no-ml]"
                  << " [--no-multiperiod] [--no-p2] [--no-cascade] [--no-pocket-teleport] [--no-mold-cap]"
                  << " [--dump-features] [--progress] [--verbose]\n";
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
        else if (arg == "--ablation" && i + 1 < argc) cfg.ablation = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) cfg.threads = std::stoi(argv[++i]);
        else if (arg == "--force-k" && i + 1 < argc) cfg.force_k = std::stoi(argv[++i]);
        else if (arg == "--obstacles" && i + 1 < argc) cfg.obstacles_path = argv[++i];
        else if (arg == "--no-ml") cfg.use_ml = false;
        else if (arg == "--no-multiperiod") cfg.enable_multiperiod = false;
        else if (arg == "--no-p2") cfg.enable_p2 = false;
        else if (arg == "--no-cascade") cfg.enable_cascade = false;
        else if (arg == "--no-pocket-teleport") cfg.enable_pocket_teleport = false;
        else if (arg == "--no-mold-cap") cfg.enable_mold_cap = false;
        else if (arg == "--dump-features") cfg.dump_features = true;
        else if (arg == "--progress") cfg.progress = true;
        else if (arg == "--verbose" || arg == "-v") cfg.verbose = true;
    }

    // Apply clean unconfounded 5-tier ablation presets if specified
    if (cfg.ablation == "A0") {
        cfg.mode = "flat";
        cfg.enable_multiperiod = false;
        cfg.enable_p2 = false;
        cfg.enable_cascade = false;
        cfg.enable_pocket_teleport = false;
        cfg.enable_mold_cap = false;
    } else if (cfg.ablation == "A1") {
        cfg.enable_multiperiod = false;
        cfg.enable_p2 = true;
        cfg.enable_cascade = false;
        cfg.enable_pocket_teleport = false;
        cfg.enable_mold_cap = false;
    } else if (cfg.ablation == "A2") {
        cfg.enable_multiperiod = true;
        cfg.enable_p2 = true;
        cfg.enable_cascade = false;
        cfg.enable_pocket_teleport = false;
        cfg.enable_mold_cap = false;
    } else if (cfg.ablation == "A3") {
        cfg.enable_multiperiod = true;
        cfg.enable_p2 = true;
        cfg.enable_cascade = true;
        cfg.enable_pocket_teleport = true;
        cfg.enable_mold_cap = false;
    } else if (cfg.ablation == "A4") {
        cfg.enable_multiperiod = true;
        cfg.enable_p2 = true;
        cfg.enable_cascade = true;
        cfg.enable_pocket_teleport = true;
        cfg.enable_mold_cap = true;
    }

    Timer timer(cfg.time_limit);

    ProblemInput prob;
    try {
        prob = load_problem_file(input_path);
        if (!cfg.obstacles_path.empty()) {
            std::string obs_txt = read_file_to_string(cfg.obstacles_path);
            json_detail::Parser op(obs_txt);
            auto extra_obs = op.parse_obstacles_array();
            for (auto& o : extra_obs) prob.obstacles.push_back(std::move(o));
        }
    } catch (const std::exception& e) {
        std::cerr << "Error loading input JSON: " << e.what() << "\n";
        return 2;
    }

    const size_t T = prob.pieces.size();
    std::vector<PieceProto> protos;
    protos.reserve(T);
    double A_set = 0.0;
    double A_set_inf = 0.0;
    double A_set_rigorous_lb = 0.0; // Cauchy-Crofton hull-perimeter Minkowski r0=0.499999 lower bound
    double D_feret_max = 0.0;
    double obb_wid_max = 0.0;
    bool impossible = (T == 0 || prob.L <= 0.0 || prob.W <= 0.0);

    constexpr double kDilRadSafe = 0.499999; // Respects official checker 1e-6 mm tolerance!
    for (size_t i = 0; i < T; ++i) {
        protos.push_back(preprocess_piece(prob.pieces[i], static_cast<int>(i), prob.L, prob.W));
        const auto& pp = protos.back();
        if (pp.quantity > 0 && pp.valid_angles.empty()) impossible = true;
        A_set += pp.quantity * pp.area;
        A_set_inf += pp.quantity * pp.inflated_area;
        double hull_perim = pp.is_circle ? (2.0 * kPi * pp.radius) : polygon_perimeter(pp.hull_verts);
        double dil_lb = pp.area + kDilRadSafe * hull_perim + kPi * kDilRadSafe * kDilRadSafe;
        A_set_rigorous_lb += pp.quantity * dil_lb;
        D_feret_max = std::max(D_feret_max, pp.calipers.d_feret);
        obb_wid_max = std::max(obb_wid_max, pp.calipers.obb_wid);
    }

    if (impossible || A_set <= 0.0) {
        if (cfg.dump_features) {
            std::cout << "{}\n";
            return 0;
        }
        SolutionOutput empty_sol;
        write_solution_file(output_path, empty_sol);
        if (cfg.verbose) {
            std::cerr << "[DONE] Impossible instance -> wrote valid empty solution (n=0) in "
                      << std::fixed << std::setprecision(3) << timer.elapsed() << "s\n";
        }
        return 0;
    }

    double obs_area_in_sheet = 0.0;
    for (const auto& ob : prob.obstacles) {
        if (ob.vertices.size() >= 3) {
            AABB b = polygon_aabb(ob.vertices);
            if (b.min_x >= 0.0 && b.max_x <= prob.L && b.min_y >= 0.0 && b.max_y <= prob.W) {
                obs_area_in_sheet += polygon_area(ob.vertices);
            }
        }
    }

    const int n_naive_ub = static_cast<int>(std::floor(std::max(0.0, prob.L * prob.W - obs_area_in_sheet) / A_set));
    const int n_tight_est = static_cast<int>(std::floor(
        std::max(0.0, (prob.L + 1.0) * (prob.W + 1.0) - obs_area_in_sheet) / std::max(1e-9, A_set_inf)));
    const int n_rigorous_ub = std::min(
        n_naive_ub,
        static_cast<int>(std::floor(
            std::max(0.0, (prob.L + 1.0) * (prob.W + 1.0) - obs_area_in_sheet) / std::max(1e-9, A_set_rigorous_lb))));

    // Precompute Dual 0-deg / 180-deg Pairs + Cross-Type Concavity Pocket Clusters
    std::vector<PairProto> pairs(T);
    int n_pairs = 0, n_zero_pairs = 0;
    double sum_pair_gain = 0.0;
    for (size_t i = 0; i < T; ++i) {
        pairs[i] = precompute_best_pair(protos[i], prob.L, prob.W, kDefaultGapEff);
        if (pairs[i].valid) {
            n_pairs++;
            sum_pair_gain += pairs[i].density_gain;
            if (pairs[i].is_zero_deg) n_zero_pairs++;
        }
    }
    double packed_guest_area = 0.0;
    std::vector<PocketClusterProto> clusters = precompute_pocket_clusters(protos, prob.L, prob.W, kDefaultGapEff, packed_guest_area);

    ProblemFeatures feats = extract_problem_features(
        prob, protos, A_set, n_tight_est, packed_guest_area,
        (n_pairs > 0) ? (sum_pair_gain / n_pairs) : 0.0,
        (n_pairs > 0) ? (static_cast<double>(n_zero_pairs) / n_pairs) : 0.0);

    if (cfg.dump_features) {
        std::cout << feats.to_json() << "\n";
        return 0;
    }

    int num_threads = cfg.threads;
    if (num_threads <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        num_threads = static_cast<int>(std::min(4u, std::max(1u, hw)));
    }
    if (cfg.mode == "baseline") num_threads = 1;

    RouterPlan plan = predict_router_plan(
        feats, A_set_inf, obb_wid_max, D_feret_max, prob.W, n_rigorous_ub, !prob.obstacles.empty(), cfg.use_ml);
    if (cfg.force_k > 0 && cfg.force_k <= n_rigorous_ub) {
        plan.periodic_k_order = {cfg.force_k};
        plan.prefer_periodic = true;
        plan.router_tag = "forced_k" + std::to_string(cfg.force_k);
    }

    if (cfg.verbose) {
        std::cerr << "[INIT V8 FriezeCascade-MoldCap] L=" << prob.L << " W=" << prob.W << " types=" << T
                  << " inst=" << static_cast<int>(feats.n_inst)
                  << " A_set=" << std::fixed << std::setprecision(1) << A_set
                  << " n_ub=" << n_rigorous_ub << " (est=" << n_tight_est << ", naive=" << n_naive_ub << ")"
                  << " lambda=" << std::setprecision(2) << plan.lambda_tension
                  << " pairs=" << n_pairs << "/" << T
                  << " pockets=" << clusters.size()
                  << " obs=" << prob.obstacles.size() << " threads=" << num_threads
                  << " router=" << plan.router_tag
                  << (cfg.ablation.empty() ? "" : (" abl=" + cfg.ablation))
                  << " preproc=" << std::setprecision(3) << timer.elapsed() << "s\n";
    }

    SharedState shared;
    shared.progress = cfg.progress;
    shared.global_timer = &timer;
    shared.n_tight_ub = n_rigorous_ub;

    const bool do_defect_bridge = (!prob.obstacles.empty() && plan.allow_defect_bridge &&
                                   cfg.enable_mold_cap && cfg.mode == "auto" && n_rigorous_ub >= 4);

    if (cfg.mode == "baseline") {
        run_baseline_blf4(prob, protos, n_rigorous_ub, timer, shared, cfg.verbose);
    } else if (num_threads <= 1) {
        // Clean sequential execution (1 thread)
        FastRNG rng(cfg.seed);
        const double p1a_deadline = std::min(14.0, cfg.time_limit * 0.25);
        if (cfg.mode == "auto" || cfg.mode == "flat") {
            run_flat_constructive_portfolio(
                prob, protos, pairs, clusters, n_rigorous_ub, p1a_deadline,
                plan.primary_order_mode, plan.prefer_pocket_clusters, timer, shared, cfg.verbose);
        }
        bool do_periodic = prob.obstacles.empty() &&
                           ((cfg.mode == "periodic") || (cfg.mode == "p2") || (cfg.mode == "auto" && plan.prefer_periodic));
        if (do_periodic && !plan.periodic_k_order.empty() &&
            shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(2.2)) {
            bool force_p2 = (cfg.mode == "p2") && cfg.enable_p2;
            int max_k = std::min<int>(3, static_cast<int>(plan.periodic_k_order.size()));
            double per_total = (cfg.mode == "periodic" || cfg.mode == "p2")
                                   ? std::max(1.5, timer.remaining() - 2.0)
                                   : std::min(42.0, cfg.time_limit * 0.44);
            double each_b = per_total / static_cast<double>(max_k + ((force_p2 || !cfg.enable_p2) ? 0 : 1));
            for (int ki = 0; ki < max_k; ++ki) {
                if (shared.best_n.load(std::memory_order_relaxed) >= n_rigorous_ub || timer.past_reserve(2.2)) break;
                run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                      plan.periodic_k_order[ki], each_b, timer, rng, shared, cfg.verbose, force_p2);
            }
            if (!force_p2 && cfg.enable_p2 &&
                shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(2.2)) {
                int k_p2 = (plan.p2_primary_k > 0) ? plan.p2_primary_k : 1;
                run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                      k_p2, each_b, timer, rng, shared, cfg.verbose, true);
            }
            if (!timer.past_reserve(1.9)) {
                auto tiles = shared.get_all_tiles();
                solve_multitile_transition_dp(
                    prob, protos, pairs, tiles, n_rigorous_ub, timer, shared, cfg.verbose,
                    nullptr, nullptr, cfg.enable_multiperiod);
                if (cfg.enable_mold_cap && shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub) {
                    solve_mold_matched_endcaps(prob, protos, pairs, tiles, cfg, timer, rng, shared, cfg.verbose);
                }
            }
        } else if (do_defect_bridge &&
                   shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(2.5)) {
            double c_b = std::min(12.0, cfg.time_limit * 0.24);
            run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                  1, c_b, timer, rng, shared, cfg.verbose, cfg.enable_p2, true /* record_only */);
            auto tiles = shared.get_all_tiles();
            solve_defect_bridge_crystal(prob, protos, pairs, tiles, cfg, timer, shared, cfg.verbose);
        }
        if (cfg.mode != "periodic" && cfg.mode != "p2" &&
            shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(2.0)) {
            if (shared.best_n.load(std::memory_order_relaxed) == 0) {
                std::vector<ItemSpecTF> cand;
                double mx = 0.0;
                const std::vector<ObstacleSpec>* obs_ptr = prob.obstacles.empty() ? nullptr : &prob.obstacles;
                if (run_constructive_batch(protos, pairs, nullptr, obs_ptr, prob.L, prob.W, 1, 1,
                                           false, false, false, false, OrderMode::AREA_DESC, timer, cand, mx)) {
                    try_accept_solution(prob, protos, cand, 1, mx, "flat_n1_exact", shared, cfg.verbose);
                }
            }
            int attempt = 0;
            while (shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(1.8)) {
                bool gained = try_push_plus_one(prob, protos, pairs, clusters, cfg, shared, timer, rng, cfg.verbose, attempt);
                if (gained) attempt = 0;
                else {
                    attempt++;
                    rng.s ^= 0x517CC1B727220A95ULL;
                }
            }
        }
    } else {
        // ====================================================================
        // Lock-Free Multi-Thread Portfolio (Frieze p2->p1 Cascade + p1 + 2-Hop Mix-DP + Mold-Cap + P2)
        // ====================================================================
        bool allow_periodic = prob.obstacles.empty() && !plan.periodic_k_order.empty() &&
                              (cfg.mode == "periodic" || cfg.mode == "p2" || (cfg.mode == "auto" && plan.prefer_periodic));
        std::vector<std::thread> workers;
        workers.reserve(num_threads);

        auto phase2_worker_loop = [&](int worker_id, int seed_offset) {
            FastRNG wrng(cfg.seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(worker_id + 17)));
            int attempt = seed_offset;
            uint64_t last_dp_ver = 0;
            while (shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(1.4)) {
                if (shared.best_n.load(std::memory_order_relaxed) == 0 && timer.elapsed() < 1.5) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    continue;
                }
                uint64_t cur_ver = shared.pool_version.load(std::memory_order_relaxed);
                if (cur_ver > last_dp_ver) {
                    last_dp_ver = cur_ver;
                    auto tiles = shared.get_all_tiles();
                    if (prob.obstacles.empty()) {
                        solve_multitile_transition_dp(
                            prob, protos, pairs, tiles, n_rigorous_ub, timer, shared, cfg.verbose,
                            nullptr, nullptr, cfg.enable_multiperiod);
                    } else if (do_defect_bridge) {
                        solve_defect_bridge_crystal(prob, protos, pairs, tiles, cfg, timer, shared, cfg.verbose);
                    }
                }
                if (shared.best_n.load(std::memory_order_relaxed) >= n_rigorous_ub || timer.past_reserve(1.4)) break;
                bool gained = try_push_plus_one(prob, protos, pairs, clusters, cfg, shared, timer, wrng, cfg.verbose, attempt);
                if (gained) attempt = seed_offset;
                else {
                    attempt += 2;
                    wrng.s ^= 0x517CC1B727220A95ULL;
                }
            }
        };

        for (int wid = 0; wid < num_threads; ++wid) {
            workers.emplace_back([&, wid]() {
                FastRNG wrng(cfg.seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(wid + 1)));

                if (cfg.mode == "periodic" || cfg.mode == "p2") {
                    if (plan.periodic_k_order.empty()) return;
                    bool force_p2 = (cfg.mode == "p2") && cfg.enable_p2;
                    int k = plan.periodic_k_order[wid % plan.periodic_k_order.size()];
                    run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                          k, std::max(1.5, cfg.time_limit - 2.0), timer, wrng, shared, cfg.verbose, force_p2);
                    return;
                }

                if (wid == 0) {
                    // Worker 0: Fast Constructive Portfolio -> Frieze-Group p2 (+ Palais p2->p1(2k) Cascade!) -> Phase 2!
                    const double p1a_deadline = allow_periodic
                                                    ? std::min(4.5, cfg.time_limit * 0.18)
                                                    : std::min(12.0, cfg.time_limit * 0.25);
                    run_flat_constructive_portfolio(
                        prob, protos, pairs, clusters, n_rigorous_ub, p1a_deadline,
                        plan.primary_order_mode, plan.prefer_pocket_clusters, timer, shared, cfg.verbose);
                    if (shared.best_n.load(std::memory_order_relaxed) == 0 && !timer.past_reserve(2.2)) {
                        std::vector<ItemSpecTF> cand;
                        double mx = 0.0;
                        const std::vector<ObstacleSpec>* obs_ptr = prob.obstacles.empty() ? nullptr : &prob.obstacles;
                        if (run_constructive_batch(protos, pairs, nullptr, obs_ptr, prob.L, prob.W, 1, 1,
                                                   false, false, false, false, OrderMode::AREA_DESC, timer, cand, mx)) {
                            try_accept_solution(prob, protos, cand, 1, mx, "flat_n1_exact", shared, cfg.verbose);
                        }
                    }
                    if (allow_periodic && shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(2.3)) {
                        bool run_p2 = cfg.enable_p2;
                        int k_p2_a = (plan.p2_primary_k > 0) ? plan.p2_primary_k
                                                             : ((feats.n_inst < 10.0 && n_rigorous_ub >= 4) ? 2 : 1);
                        double p2_frac = (cfg.time_limit >= 25.0) ? 0.74 : 0.94;
                        double p2_budget = std::max(2.4, (timer.remaining() - 1.6) * p2_frac);
                        run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                              k_p2_a, p2_budget, timer, wrng, shared, cfg.verbose, run_p2);
                        int k_p2_b = (k_p2_a == 1 && n_rigorous_ub >= 4) ? 2 : 1;
                        if (k_p2_b != k_p2_a &&
                            shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(5.5)) {
                            run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                                  k_p2_b, std::max(2.0, timer.remaining() - 1.6),
                                                  timer, wrng, shared, cfg.verbose, run_p2);
                        }
                    }
                    phase2_worker_loop(wid, 0);
                } else if (wid == 1 && allow_periodic) {
                    // Worker 1: Full-budget Primary Frieze-p1 Periodic k
                    int k_pri = plan.periodic_k_order[0];
                    double per_b = std::max(2.0, cfg.time_limit - 1.7);
                    run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                          k_pri, per_b, timer, wrng, shared, cfg.verbose, false);
                    phase2_worker_loop(wid, 1);
                } else if (wid == 1 && do_defect_bridge) {
                    // Worker 1 (Obstacle Mode): Defect-Free Crystal Synthesis -> Defect-Zone Crystal Bridging -> Phase 2!
                    double c_b = std::min(14.0, std::max(2.5, cfg.time_limit * 0.28));
                    run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                          1, c_b, timer, wrng, shared, cfg.verbose, cfg.enable_p2, true /* record_only */);
                    auto tiles = shared.get_all_tiles();
                    solve_defect_bridge_crystal(prob, protos, pairs, tiles, cfg, timer, shared, cfg.verbose);
                    phase2_worker_loop(wid, 1);
                } else if (wid == 2 && allow_periodic && plan.periodic_k_order.size() >= 2) {
                    // Worker 2: Secondary Frieze-p1 Periodic k -> Tertiary k -> Phase 2
                    int k_sec = plan.periodic_k_order[1];
                    double per_b = std::max(2.0, (plan.periodic_k_order.size() >= 3 ? cfg.time_limit * 0.66 : cfg.time_limit - 1.7));
                    run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                          k_sec, per_b, timer, wrng, shared, cfg.verbose, false);
                    if (plan.periodic_k_order.size() >= 3 &&
                        shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub && !timer.past_reserve(3.2)) {
                        run_periodic_strategy(prob, protos, pairs, clusters, cfg, A_set, n_rigorous_ub,
                                              plan.periodic_k_order[2], std::max(2.0, timer.remaining() - 1.7),
                                              timer, wrng, shared, cfg.verbose, false);
                    }
                    phase2_worker_loop(wid, 2);
                } else {
                    // Worker 3+: Live 2-Hop Mix-DP + Mold-Matched End-Caps + Diversified Phase 2 Compression!
                    while (shared.best_n.load(std::memory_order_relaxed) == 0 && timer.elapsed() < 2.0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(60));
                    }
                    phase2_worker_loop(wid, wid);
                }
            });
        }

        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }

        // Final post-join Exact 2-Hop Mix-DP + Mold-Matched End-Cap Synthesis over the complete crystal pool!
        if (prob.obstacles.empty() && shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub &&
            timer.remaining() > 0.50) {
            auto final_tiles = shared.get_all_tiles();
            if (!final_tiles.empty()) {
                solve_multitile_transition_dp(
                    prob, protos, pairs, final_tiles, n_rigorous_ub, timer, shared, cfg.verbose,
                    nullptr, nullptr, cfg.enable_multiperiod);
                if (cfg.enable_mold_cap &&
                    shared.best_n.load(std::memory_order_relaxed) < n_rigorous_ub &&
                    timer.remaining() > 0.85) {
                    FastRNG frng(cfg.seed ^ 0xA5A5A5A55A5A5A5AULL);
                    solve_mold_matched_endcaps(prob, protos, pairs, final_tiles, cfg, timer, frng, shared, cfg.verbose);
                }
            }
        }
    }

    // ========================================================================
    // Phase 3: Final Serialize -> Re-Parse -> Independent Official Verification!
    // ========================================================================
    BestSolution final_best = shared.snapshot_best();
    std::string json_text = serialize_solution_json(final_best.sol);
    SolutionOutput reparsed = parse_solution_json(json_text);
    CheckResult final_cr = verify_solution(prob, reparsed, CheckOptions::official());
    if (!final_cr.valid) {
        std::cerr << "[FATAL] Final serialized solution failed official verification! Falling back to empty.\n";
        for (const auto& e : final_cr.errors) std::cerr << "  " << e << "\n";
        SolutionOutput empty_sol;
        write_solution_file(output_path, empty_sol);
        return 3;
    }

    write_solution_file(output_path, final_best.sol);

    if (cfg.verbose) {
        std::cerr << "[DONE] valid=1 n=" << final_cr.n
                  << " (rigorous_ub=" << n_rigorous_ub << ", tight_est=" << n_tight_est << ", naive_ub=" << n_naive_ub << ")"
                  << " WA=" << std::fixed << std::setprecision(2) << final_cr.WA
                  << " util=" << (final_cr.utilization * 100.0) << "%"
                  << " min_gap=" << std::setprecision(5) << final_cr.min_gap_observed
                  << " max_fit=" << std::scientific << final_cr.max_fit_err
                  << " src=" << final_best.source
                  << " time=" << std::fixed << std::setprecision(3) << timer.elapsed() << "s\n";
    }
    return 0;
}

