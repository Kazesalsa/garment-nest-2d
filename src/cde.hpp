#pragma once

#include "geom.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace nest {

constexpr double kDefaultGapEff = 1.002; // Safe internal margin (> 1.0 mm + 2000*eps)
constexpr double kEdgeBlockSize = 8;

struct EdgeBlock {
    int start = 0;
    int end = 0;
    AABB aabb;
};

struct PlacedItem {
    int id = -1;
    int type_idx = -1;
    bool active = false;
    bool is_circle = false;
    double radius = 0.0;
    double diameter = 0.0;
    double shape_penalty = 1.0;

    Transform2D tf;
    AABB aabb;
    Pt poi{0.0, 0.0};
    std::vector<Disk> disks;
    std::vector<Pt> verts;
    std::vector<EdgeBlock> blocks;

    // Grid cell range currently occupied (for O(cells) incremental remove/update)
    int gx0 = 0, gx1 = -1, gy0 = 0, gy1 = -1;
};

struct CollisionInfo {
    bool collided = false;
    bool deep_overlap = false; // True if crossing edges, inclusion, or disk overlap
    double severity = 0.0;     // Sparrow-style continuous severity >= 0
    double exact_dist = std::numeric_limits<double>::infinity();
    bool has_normal = false;
    Pt push_dir{0.0, 0.0};     // Unit vector pushing item A away from item B
    Pt contact_a{0.0, 0.0};    // Contact/lever point on item A (for SE(2) torque)
};

// Reusable workspace for evaluating prospective placements with zero heap allocations
struct EvalBuffer {
    PlacedItem item;
    std::vector<uint32_t> seen;
    uint32_t stamp = 0;
};

inline void build_item_geometry(
    const PieceProto& proto,
    Transform2D tf,
    bool use_outer,
    PlacedItem& out) {
    out.type_idx = proto.type_idx;
    out.is_circle = proto.is_circle;
    out.radius = proto.radius;
    out.diameter = proto.calipers.d_feret;
    out.shape_penalty = proto.shape_penalty;
    out.tf = tf;

    if (proto.is_circle) {
        Pt c{tf.x, tf.y};
        out.poi = c;
        out.aabb = {c.x - proto.radius, c.y - proto.radius,
                    c.x + proto.radius, c.y + proto.radius};
        out.disks.resize(1);
        out.disks[0] = {c, proto.radius};
        out.verts.clear();
        out.blocks.clear();
        return;
    }

    const double cs = std::cos(tf.theta);
    const double sn = std::sin(tf.theta);
    const auto& src = (use_outer && !proto.outer_verts.empty()) ? proto.outer_verts : proto.local_verts;

    const size_t nv = src.size();
    out.verts.resize(nv);
    AABB box;
    for (size_t i = 0; i < nv; ++i) {
        Pt p{tf.x + cs * src[i].x - sn * src[i].y,
             tf.y + sn * src[i].x + cs * src[i].y};
        out.verts[i] = p;
        box.expand(p);
    }
    out.aabb = box;

    // Transform surrogate disks (disks[0] is guaranteed PoI #1)
    const size_t nd = proto.disks.size();
    out.disks.resize(nd);
    for (size_t i = 0; i < nd; ++i) {
        Pt c{tf.x + cs * proto.disks[i].c.x - sn * proto.disks[i].c.y,
             tf.y + sn * proto.disks[i].c.x + cs * proto.disks[i].c.y};
        out.disks[i] = {c, proto.disks[i].r};
    }
    out.poi = (nd > 0) ? out.disks[0].c : Pt{tf.x, tf.y};

    // Build flat edge-AABB blocks for fast narrow-phase pruning on polygons > 20 vertices
    out.blocks.clear();
    if (nv > 20) {
        const int nvi = static_cast<int>(nv);
        const int bsz = static_cast<int>(kEdgeBlockSize);
        for (int s = 0; s < nvi; s += bsz) {
            int e = std::min(nvi, s + bsz);
            AABB eb;
            for (int k = s; k < e; ++k) {
                eb.expand(out.verts[k]);
                eb.expand(out.verts[(k + 1 == nvi) ? 0 : (k + 1)]);
            }
            out.blocks.push_back({s, e, eb});
        }
    }
}

// Compute Sparrow Section 6.2 & 6.3 decaying disk overlap severity (including kerf g/2 on each disk)
inline double compute_sparrow_disk_severity(
    const PlacedItem& a, const PlacedItem& b, double shift_bx, double g_eff) {
    const double eps = 0.01 * std::max(a.diameter, b.diameter);
    const double half_g = 0.5 * g_eff;
    double alpha = 0.0;
    for (const auto& da : a.disks) {
        const double ra = da.r + half_g;
        const double diam_a = 2.0 * ra;
        for (const auto& db : b.disks) {
            const double rb = db.r + half_g;
            const double dx = da.c.x - (db.c.x + shift_bx);
            const double dy = da.c.y - db.c.y;
            const double d = std::hypot(dx, dy);
            const double delta = (ra + rb) - d; // >0 if effective disks overlap
            double delta_p;
            if (delta > eps) {
                delta_p = delta;
            } else {
                delta_p = (eps * eps) / (-delta + 2.0 * eps);
            }
            alpha += delta_p * std::min(diam_a, 2.0 * rb);
        }
    }
    const double lambda_ab = std::sqrt(a.shape_penalty * b.shape_penalty);
    return std::sqrt(std::max(alpha, 1e-12)) * lambda_ab;
}

// Evaluate collision & severity between A and (B shifted by +shift_bx along x)
inline CollisionInfo evaluate_pair_collision(
    const PlacedItem& a,
    const PlacedItem& b,
    double shift_bx,
    double g_eff,
    bool need_severity) {
    CollisionInfo info;
    const double g2 = g_eff * g_eff;

    // 1. Fast AABB check with margin g_eff
    if (a.aabb.max_x + g_eff < b.aabb.min_x + shift_bx ||
        b.aabb.max_x + shift_bx + g_eff < a.aabb.min_x ||
        a.aabb.max_y + g_eff < b.aabb.min_y ||
        b.aabb.max_y + g_eff < a.aabb.min_y) {
        return info;
    }

    // 2. Circle-Circle exact O(1)
    if (a.is_circle && b.is_circle) {
        Pt cb{b.poi.x + shift_bx, b.poi.y};
        double cdist = dist(a.poi, cb);
        double d = cdist - (a.radius + b.radius);
        if (d < g_eff) {
            info.collided = true;
            info.deep_overlap = (d <= 0.0);
            info.exact_dist = std::max(0.0, d);
            if (need_severity) {
                double sev = compute_sparrow_disk_severity(a, b, shift_bx, g_eff);
                double deficit = g_eff - info.exact_dist;
                info.severity = sev + deficit * std::sqrt(a.shape_penalty * b.shape_penalty);
                if (cdist > 1e-12) {
                    info.push_dir = (a.poi - cb) / cdist;
                    info.contact_a = a.poi - info.push_dir * a.radius;
                    info.has_normal = true;
                }
            }
        }
        return info;
    }

    // 3. Fail-fast disk check (sound: every disk lies strictly inside its polygon!)
    {
        bool disk_hit = false;
        double worst_pen = -1.0;
        Pt worst_da{0.0, 0.0}, worst_db{0.0, 0.0};
        for (const auto& da : a.disks) {
            for (const auto& db : b.disks) {
                double rsum = da.r + db.r + g_eff;
                double dx = da.c.x - (db.c.x + shift_bx);
                double dy = da.c.y - db.c.y;
                double d2 = dx * dx + dy * dy;
                if (d2 < rsum * rsum) {
                    disk_hit = true;
                    if (!need_severity) {
                        info.collided = true;
                        info.deep_overlap = true;
                        info.exact_dist = 0.0;
                        return info;
                    }
                    double pen = rsum - std::sqrt(d2);
                    if (pen > worst_pen) {
                        worst_pen = pen;
                        worst_da = da.c;
                        worst_db = {db.c.x + shift_bx, db.c.y};
                    }
                }
            }
        }
        if (disk_hit) {
            info.collided = true;
            info.deep_overlap = true;
            info.exact_dist = 0.0;
            info.severity = compute_sparrow_disk_severity(a, b, shift_bx, g_eff);
            double d = dist(worst_da, worst_db);
            if (d > 1e-12) {
                info.push_dir = (worst_da - worst_db) / d;
                info.contact_a = worst_da;
                info.has_normal = true;
            }
            return info;
        }
    }

    // 4. Circle-Polygon exact narrow-phase
    if (a.is_circle != b.is_circle) {
        const PlacedItem& circ = a.is_circle ? a : b;
        const PlacedItem& poly = a.is_circle ? b : a;
        const double poly_shift = a.is_circle ? shift_bx : 0.0;
        const double circ_shift = a.is_circle ? 0.0 : shift_bx;
        Pt cc{circ.poi.x + circ_shift, circ.poi.y};
        Pt cc_in_poly{cc.x - poly_shift, cc.y};

        // Check inclusion first
        if (point_in_polygon(cc_in_poly, poly.verts) != 0) {
            info.collided = true;
            info.deep_overlap = true;
            info.exact_dist = 0.0;
            if (need_severity) {
                info.severity = compute_sparrow_disk_severity(a, b, shift_bx, g_eff) * 1.5;
                Pt pb_w{b.poi.x + shift_bx, b.poi.y};
                double d = dist(a.poi, pb_w);
                if (d > 1e-12) {
                    info.push_dir = (a.poi - pb_w) / d;
                    info.contact_a = a.poi;
                    info.has_normal = true;
                }
            }
            return info;
        }

        const double thresh = circ.radius + g_eff;
        const double thresh2 = thresh * thresh;
        double best_d2 = std::numeric_limits<double>::infinity();
        Pt best_q{0.0, 0.0};
        const int nv = static_cast<int>(poly.verts.size());

        auto scan_range = [&](int s, int e) {
            for (int k = s; k < e; ++k) {
                Pt p0 = poly.verts[k];
                Pt p1 = poly.verts[(k + 1 == nv) ? 0 : (k + 1)];
                Pt q;
                double d2 = point_segment_dist2(cc_in_poly, p0, p1, &q);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_q = q;
                    if (!need_severity && best_d2 < thresh2) return;
                }
            }
        };

        if (!poly.blocks.empty()) {
            for (const auto& blk : poly.blocks) {
                if (cc_in_poly.x + thresh < blk.aabb.min_x || cc_in_poly.x - thresh > blk.aabb.max_x ||
                    cc_in_poly.y + thresh < blk.aabb.min_y || cc_in_poly.y - thresh > blk.aabb.max_y) {
                    continue;
                }
                scan_range(blk.start, blk.end);
                if (!need_severity && best_d2 < thresh2) break;
            }
        } else {
            scan_range(0, nv);
        }

        if (best_d2 < thresh2) {
            info.collided = true;
            double d = std::sqrt(best_d2) - circ.radius;
            info.deep_overlap = (d <= 0.0);
            info.exact_dist = std::max(0.0, d);
            if (need_severity) {
                double sev = compute_sparrow_disk_severity(a, b, shift_bx, g_eff);
                double deficit = g_eff - info.exact_dist;
                info.severity = sev + deficit * std::sqrt(a.shape_penalty * b.shape_penalty);
                Pt q_world{best_q.x + poly_shift, best_q.y};
                double cdist = dist(cc, q_world);
                if (cdist > 1e-12) {
                    Pt dir_poly_to_circ = (cc - q_world) / cdist;
                    if (a.is_circle) {
                        info.push_dir = dir_poly_to_circ;
                        info.contact_a = cc - dir_poly_to_circ * circ.radius;
                    } else {
                        info.push_dir = {-dir_poly_to_circ.x, -dir_poly_to_circ.y};
                        info.contact_a = q_world;
                    }
                    info.has_normal = true;
                }
            }
        }
        return info;
    }

    // 5. Polygon-Polygon exact narrow-phase with Edge-Block pruning
    const int na = static_cast<int>(a.verts.size());
    const int nb = static_cast<int>(b.verts.size());
    double best_d2 = std::numeric_limits<double>::infinity();
    Pt best_pa{0.0, 0.0}, best_pb{0.0, 0.0};
    bool edge_crossed = false;

    auto scan_edge_ranges = [&](int sa, int ea, int sb, int eb) {
        for (int i = sa; i < ea; ++i) {
            Pt a0 = a.verts[i];
            Pt a1 = a.verts[(i + 1 == na) ? 0 : (i + 1)];
            double ax0 = std::min(a0.x, a1.x), ax1 = std::max(a0.x, a1.x);
            double ay0 = std::min(a0.y, a1.y), ay1 = std::max(a0.y, a1.y);

            for (int j = sb; j < eb; ++j) {
                Pt b0{b.verts[j].x + shift_bx, b.verts[j].y};
                Pt b1{b.verts[(j + 1 == nb) ? 0 : (j + 1)].x + shift_bx,
                      b.verts[(j + 1 == nb) ? 0 : (j + 1)].y};
                double bx0 = std::min(b0.x, b1.x), bx1 = std::max(b0.x, b1.x);
                double by0 = std::min(b0.y, b1.y), by1 = std::max(b0.y, b1.y);

                double dx = 0.0;
                if (ax1 < bx0) dx = bx0 - ax1;
                else if (bx1 < ax0) dx = ax0 - bx1;
                double dy = 0.0;
                if (ay1 < by0) dy = by0 - ay1;
                else if (by1 < ay0) dy = ay0 - by1;

                double lb2 = dx * dx + dy * dy;
                if (lb2 >= g2 || lb2 >= best_d2) continue;

                Pt pa, pb;
                double d2 = segment_segment_dist2(a0, a1, b0, b1, &pa, &pb);
                if (d2 == 0.0) {
                    edge_crossed = true;
                    best_d2 = 0.0;
                    best_pa = pa;
                    best_pb = pb;
                    return;
                }
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_pa = pa;
                    best_pb = pb;
                    if (!need_severity && best_d2 < g2) return;
                }
            }
        }
    };

    if (!a.blocks.empty() && !b.blocks.empty()) {
        for (const auto& ba : a.blocks) {
            for (const auto& bb : b.blocks) {
                if (ba.aabb.max_x + g_eff < bb.aabb.min_x + shift_bx ||
                    bb.aabb.max_x + shift_bx + g_eff < ba.aabb.min_x ||
                    ba.aabb.max_y + g_eff < bb.aabb.min_y ||
                    bb.aabb.max_y + g_eff < ba.aabb.min_y) {
                    continue;
                }
                scan_edge_ranges(ba.start, ba.end, bb.start, bb.end);
                if (edge_crossed || (!need_severity && best_d2 < g2)) goto after_edges;
            }
        }
    } else if (!a.blocks.empty()) {
        for (const auto& ba : a.blocks) {
            if (ba.aabb.max_x + g_eff < b.aabb.min_x + shift_bx ||
                b.aabb.max_x + shift_bx + g_eff < ba.aabb.min_x ||
                ba.aabb.max_y + g_eff < b.aabb.min_y ||
                b.aabb.max_y + g_eff < ba.aabb.min_y) {
                continue;
            }
            scan_edge_ranges(ba.start, ba.end, 0, nb);
            if (edge_crossed || (!need_severity && best_d2 < g2)) goto after_edges;
        }
    } else if (!b.blocks.empty()) {
        for (const auto& bb : b.blocks) {
            if (a.aabb.max_x + g_eff < bb.aabb.min_x + shift_bx ||
                bb.aabb.max_x + shift_bx + g_eff < a.aabb.min_x ||
                a.aabb.max_y + g_eff < bb.aabb.min_y ||
                bb.aabb.max_y + g_eff < a.aabb.min_y) {
                continue;
            }
            scan_edge_ranges(0, na, bb.start, bb.end);
            if (edge_crossed || (!need_severity && best_d2 < g2)) goto after_edges;
        }
    } else {
        scan_edge_ranges(0, na, 0, nb);
    }

after_edges:
    if (edge_crossed) {
        info.collided = true;
        info.deep_overlap = true;
        info.exact_dist = 0.0;
        if (need_severity) {
            info.severity = compute_sparrow_disk_severity(a, b, shift_bx, g_eff);
            Pt pb_w{b.poi.x + shift_bx, b.poi.y};
            double d = dist(a.poi, pb_w);
            if (d > 1e-12) {
                info.push_dir = (a.poi - pb_w) / d;
                info.contact_a = best_pa;
                info.has_normal = true;
            }
        }
        return info;
    }

    if (best_d2 < g2) {
        info.collided = true;
        info.deep_overlap = false;
        info.exact_dist = std::sqrt(best_d2);
        if (need_severity) {
            double sev = compute_sparrow_disk_severity(a, b, shift_bx, g_eff);
            double deficit = g_eff - info.exact_dist;
            info.severity = sev + deficit * std::sqrt(a.shape_penalty * b.shape_penalty);
            double d = std::sqrt(best_d2);
            if (d > 1e-12) {
                info.push_dir = (best_pa - best_pb) / d;
                info.contact_a = best_pa;
                info.has_normal = true;
            }
        }
        return info;
    }

    // 6. Complete inclusion test at deepest interior PoI #1 (E4)
    Pt poiA_in_B{a.poi.x - shift_bx, a.poi.y};
    Pt poiB_in_A{b.poi.x + shift_bx, b.poi.y};
    if (point_in_polygon(poiA_in_B, b.verts) != 0 || point_in_polygon(poiB_in_A, a.verts) != 0) {
        info.collided = true;
        info.deep_overlap = true;
        info.exact_dist = 0.0;
        if (need_severity) {
            info.severity = compute_sparrow_disk_severity(a, b, shift_bx, g_eff) * 1.5;
            Pt pb_w{b.poi.x + shift_bx, b.poi.y};
            double d = dist(a.poi, pb_w);
            if (d > 1e-12) {
                info.push_dir = (a.poi - pb_w) / d;
                info.contact_a = a.poi;
                info.has_normal = true;
            }
        }
        return info;
    }

    return info;
}

// ============================================================================
// Collision Detection Engine (Flat [0, L] x [0, W] AND Periodic S^1_dx x [0, W])
// ============================================================================
class CDE {
public:
    bool periodic = false;
    double L = 6000.0; // Strip length (Flat) or cylinder circumference dx (Periodic)
    double W = 1500.0;
    double g_eff = kDefaultGapEff;
    double bound_margin = 2e-5; // Strictly inside [0, L] x [0, W] for strict_solver() safety
    bool use_outer = true;

    std::vector<PieceProto> protos;
    std::vector<PlacedItem> items;

    // Flat uniform spatial hash grid (in periodic mode, cell_x = L / nx is an exact divisor of L!)
    double cell_x = 180.0;
    double cell_y = 180.0;
    int nx = 1;
    int ny = 1;
    std::vector<std::vector<int>> cells;

    void init(const std::vector<PieceProto>& protos_, double L_, double W_,
              bool periodic_ = false, bool use_outer_ = true, double g_eff_ = kDefaultGapEff) {
        protos = protos_;
        L = L_;
        W = W_;
        periodic = periodic_;
        use_outer = use_outer_;
        g_eff = g_eff_;
        bound_margin = 2e-5;
        items.clear();
        rebuild_grid();
    }

    void rebuild_grid() {
        cell_y = std::max(80.0, std::min(200.0, W / 8.0));
        if (periodic) {
            nx = std::max(1, static_cast<int>(std::round(L / cell_y)));
            cell_x = L / static_cast<double>(nx);
        } else {
            cell_x = cell_y;
            double max_x = std::max(L * 1.25, L + 1000.0);
            nx = std::max(1, static_cast<int>(std::ceil(max_x / cell_x)) + 1);
        }
        ny = std::max(1, static_cast<int>(std::ceil(W / cell_y)) + 1);
        cells.assign(static_cast<size_t>(nx * ny), {});
        for (auto& it : items) {
            it.gx0 = 0; it.gx1 = -1; it.gy0 = 0; it.gy1 = -1;
            if (it.active) {
                if (periodic) canonicalize_periodic_item(it);
                insert_into_grid(it);
            }
        }
    }

    void set_length(double new_L, bool rebuild = false) {
        L = new_L;
        if (rebuild || periodic || new_L > (nx - 1) * cell_x) {
            rebuild_grid();
        }
    }

    void set_use_outer(bool flag) {
        if (use_outer == flag) return;
        use_outer = flag;
        for (auto& it : items) {
            if (!it.active) continue;
            remove_from_grid(it);
            build_item_geometry(protos[it.type_idx], it.tf, use_outer, it);
            if (periodic) canonicalize_periodic_item(it);
            insert_into_grid(it);
        }
    }

    // Wrap angle into [0, 2*pi) and x into [0, L) in periodic mode
    Transform2D normalize_tf(Transform2D tf) const {
        tf.theta = wrap_angle(tf.theta);
        if (periodic && L > 1e-9) {
            tf.x = std::fmod(tf.x, L);
            if (tf.x < 0.0) tf.x += L;
            if (tf.x >= L) tf.x -= L;
        }
        return tf;
    }

    // Shift item by integer multiple of L so its AABB x-center lies strictly in [0, L)
    // Guarantees periodic image shifts sh in {-1, 0, +1} are 100% mathematically complete!
    void canonicalize_periodic_item(PlacedItem& it) const {
        if (!periodic || L <= 1e-9) return;
        double cx = 0.5 * (it.aabb.min_x + it.aabb.max_x);
        double target = std::fmod(cx, L);
        if (target < 0.0) target += L;
        if (target >= L) target -= L;
        double dx = target - cx;
        if (std::fabs(dx) > 1e-9) {
            it.tf.x += dx;
            it.aabb.min_x += dx;
            it.aabb.max_x += dx;
            it.poi.x += dx;
            for (auto& d : it.disks) d.c.x += dx;
            for (auto& v : it.verts) v.x += dx;
            for (auto& b : it.blocks) {
                b.aabb.min_x += dx;
                b.aabb.max_x += dx;
            }
        }
    }

    // Check container bounds (and periodic self-wrap width guard G5!)
    bool inside_container(const PlacedItem& it) const {
        double m = bound_margin;
        // Relax margin to 0 only if the piece itself is virtually as tall/wide as the sheet
        double my = (it.aabb.height() > W - 4.0 * m) ? 0.0 : m;
        if (it.aabb.min_y < my || it.aabb.max_y > W - my) return false;
        if (periodic) {
            // Strict self-collision guard across periodic seam (G5)
            if (it.aabb.width() > L - g_eff) return false;
            return true;
        } else {
            double mx = (it.aabb.width() > L - 4.0 * m) ? 0.0 : m;
            return it.aabb.min_x >= mx && it.aabb.max_x <= L - mx;
        }
    }

    // Clamp transform x, y so item stays strictly inside container (fast projection!)
    bool clamp_to_container(int type_idx, Transform2D& tf, PlacedItem& buf) const {
        tf = normalize_tf(tf);
        build_item_geometry(protos[type_idx], tf, use_outer, buf);
        double h = buf.aabb.height();
        double w = buf.aabb.width();
        if (h > W) return false;
        double my = (h > W - 4.0 * bound_margin) ? 0.0 : bound_margin;
        if (periodic) {
            if (w > L - g_eff) return false;
        } else {
            if (w > L) return false;
        }
        if (buf.aabb.min_y < my) tf.y += (my - buf.aabb.min_y);
        else if (buf.aabb.max_y > W - my) tf.y -= (buf.aabb.max_y - (W - my));

        if (!periodic) {
            double mx = (w > L - 4.0 * bound_margin) ? 0.0 : bound_margin;
            if (buf.aabb.min_x < mx) tf.x += (mx - buf.aabb.min_x);
            else if (buf.aabb.max_x > L - mx) tf.x -= (buf.aabb.max_x - (L - mx));
        }
        build_item_geometry(protos[type_idx], tf, use_outer, buf);
        if (periodic) {
            canonicalize_periodic_item(buf);
            tf = buf.tf;
        }
        return inside_container(buf);
    }

    int add_item(int type_idx, Transform2D tf) {
        int id = static_cast<int>(items.size());
        items.emplace_back();
        PlacedItem& it = items.back();
        it.id = id;
        it.active = true;
        tf = normalize_tf(tf);
        build_item_geometry(protos[type_idx], tf, use_outer, it);
        if (periodic) canonicalize_periodic_item(it);
        insert_into_grid(it);
        return id;
    }

    void remove_item(int id) {
        PlacedItem& it = items[id];
        if (!it.active) return;
        remove_from_grid(it);
        it.active = false;
    }

    void move_item(int id, Transform2D tf) {
        PlacedItem& it = items[id];
        if (it.active) remove_from_grid(it);
        it.active = true;
        tf = normalize_tf(tf);
        build_item_geometry(protos[it.type_idx], tf, use_outer, it);
        if (periodic) canonicalize_periodic_item(it);
        insert_into_grid(it);
    }

    // Fast boolean feasibility check for a prospective item placement (returns true iff 0 collisions)
    bool is_feasible(int type_idx, Transform2D tf, int ignore_id, EvalBuffer& buf) const {
        tf = normalize_tf(tf);
        build_item_geometry(protos[type_idx], tf, use_outer, buf.item);
        if (periodic) canonicalize_periodic_item(buf.item);
        if (!inside_container(buf.item)) return false;

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;

        int gx0, gx1, gy0, gy1;
        compute_cell_range(buf.item.aabb, pad, gx0, gx1, gy0, gy1);

        const int shift_lo = periodic ? -1 : 0;
        const int shift_hi = periodic ? 1 : 0;

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == ignore_id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;

                    for (int sh = shift_lo; sh <= shift_hi; ++sh) {
                        auto ci = evaluate_pair_collision(buf.item, other, sh * L, g_eff, false);
                        if (ci.collided) return false;
                    }
                }
            }
        }
        return true;
    }

    // Collect all colliding neighbors + severity + SE(2) gap normal for a prospective placement
    struct NeighborHit {
        int other_id = -1;
        CollisionInfo info;
    };

    void query_collisions(
        int type_idx, Transform2D tf, int ignore_id, EvalBuffer& buf,
        std::vector<NeighborHit>& hits_out) const {
        hits_out.clear();
        tf = normalize_tf(tf);
        build_item_geometry(protos[type_idx], tf, use_outer, buf.item);
        if (periodic) canonicalize_periodic_item(buf.item);

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;

        int gx0, gx1, gy0, gy1;
        compute_cell_range(buf.item.aabb, pad, gx0, gx1, gy0, gy1);

        const int shift_lo = periodic ? -1 : 0;
        const int shift_hi = periodic ? 1 : 0;

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == ignore_id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;

                    CollisionInfo worst;
                    for (int sh = shift_lo; sh <= shift_hi; ++sh) {
                        auto ci = evaluate_pair_collision(buf.item, other, sh * L, g_eff, true);
                        if (ci.collided && (!worst.collided || ci.severity > worst.severity)) {
                            worst = ci;
                        }
                    }
                    if (worst.collided) {
                        hits_out.push_back({j, worst});
                    }
                }
            }
        }
    }

    // Collect all active items whose AABB lies within `radius` of item `id`'s AABB (for Windowed GLS!)
    void query_neighbors_within_radius(
        int id, double radius, EvalBuffer& buf, std::vector<int>& out) const {
        out.clear();
        if (id < 0 || id >= static_cast<int>(items.size()) || !items[id].active) return;
        const AABB& a = items[id].aabb;

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        int gx0, gx1, gy0, gy1;
        compute_cell_range(a, radius + 1.0, gx0, gx1, gy0, gy1);

        const int shift_lo = periodic ? -1 : 0;
        const int shift_hi = periodic ? 1 : 0;

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;
                    for (int sh = shift_lo; sh <= shift_hi; ++sh) {
                        AABB ob = other.aabb;
                        ob.min_x += sh * L;
                        ob.max_x += sh * L;
                        if (a.overlaps_margin(ob, radius)) {
                            out.push_back(j);
                            break;
                        }
                    }
                }
            }
        }
    }

    // Evaluate weighted GLS loss of moving item `id` to prospective transform `tf`
    // (returns +inf if outside container bounds)
    double evaluate_move_loss(
        int id, Transform2D tf, EvalBuffer& buf,
        const std::vector<double>& pair_weights, int stride,
        double* out_unweighted = nullptr,
        std::vector<NeighborHit>* out_hits = nullptr) const {
        tf = normalize_tf(tf);
        build_item_geometry(protos[items[id].type_idx], tf, use_outer, buf.item);
        if (periodic) canonicalize_periodic_item(buf.item);
        if (!inside_container(buf.item)) return std::numeric_limits<double>::infinity();

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;

        int gx0, gx1, gy0, gy1;
        compute_cell_range(buf.item.aabb, pad, gx0, gx1, gy0, gy1);

        const int shift_lo = periodic ? -1 : 0;
        const int shift_hi = periodic ? 1 : 0;

        double w_loss = 0.0;
        double u_loss = 0.0;
        if (out_hits) out_hits->clear();

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;

                    CollisionInfo worst;
                    for (int sh = shift_lo; sh <= shift_hi; ++sh) {
                        auto ci = evaluate_pair_collision(buf.item, other, sh * L, g_eff, true);
                        if (ci.collided && (!worst.collided || ci.severity > worst.severity)) {
                            worst = ci;
                        }
                    }
                    if (worst.collided) {
                        double w = pair_weights.empty() ? 1.0 : pair_weights[static_cast<size_t>(id) * stride + j];
                        w_loss += w * worst.severity;
                        u_loss += worst.severity;
                        if (out_hits) out_hits->push_back({j, worst});
                    }
                }
            }
        }
        if (out_unweighted) *out_unweighted = u_loss;
        return w_loss;
    }

private:
    void ensure_seen(EvalBuffer& buf) const {
        if (buf.seen.size() < items.size()) {
            buf.seen.assign(items.size() + 64, 0);
            buf.stamp = 0;
        }
        if (buf.stamp == std::numeric_limits<uint32_t>::max() - 1) {
            std::fill(buf.seen.begin(), buf.seen.end(), 0);
            buf.stamp = 0;
        }
    }

    int wrap_cx(int cx_raw) const {
        if (periodic) {
            int m = cx_raw % nx;
            return (m < 0) ? (m + nx) : m;
        }
        return std::clamp(cx_raw, 0, nx - 1);
    }

    void compute_cell_range(const AABB& b, double pad, int& gx0, int& gx1, int& gy0, int& gy1) const {
        gy0 = std::clamp(static_cast<int>(std::floor((b.min_y - pad) / cell_y)), 0, ny - 1);
        gy1 = std::clamp(static_cast<int>(std::floor((b.max_y + pad) / cell_y)), 0, ny - 1);
        if (periodic) {
            gx0 = static_cast<int>(std::floor((b.min_x - pad) / cell_x));
            gx1 = static_cast<int>(std::floor((b.max_x + pad) / cell_x));
            if (gx1 - gx0 + 1 >= nx) {
                gx0 = 0;
                gx1 = nx - 1;
            }
        } else {
            gx0 = std::clamp(static_cast<int>(std::floor((b.min_x - pad) / cell_x)), 0, nx - 1);
            gx1 = std::clamp(static_cast<int>(std::floor((b.max_x + pad) / cell_x)), 0, nx - 1);
        }
    }

    void insert_into_grid(PlacedItem& it) {
        compute_cell_range(it.aabb, 0.5 * g_eff + 0.5, it.gx0, it.gx1, it.gy0, it.gy1);
        for (int cy = it.gy0; cy <= it.gy1; ++cy) {
            for (int cx_raw = it.gx0; cx_raw <= it.gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                cells[static_cast<size_t>(cy * nx + cx)].push_back(it.id);
            }
        }
    }

    void remove_from_grid(PlacedItem& it) {
        if (it.gx1 < it.gx0 || it.gy1 < it.gy0) return;
        for (int cy = it.gy0; cy <= it.gy1; ++cy) {
            for (int cx_raw = it.gx0; cx_raw <= it.gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (size_t k = 0; k < bucket.size(); ++k) {
                    if (bucket[k] == it.id) {
                        bucket[k] = bucket.back();
                        bucket.pop_back();
                        break;
                    }
                }
            }
        }
        it.gx0 = 0; it.gx1 = -1; it.gy0 = 0; it.gy1 = -1;
    }
};

} // namespace nest
