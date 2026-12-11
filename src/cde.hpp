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

constexpr int kMaxSurrogatePoles = 24;

struct DisksSoA {
    int n = 0;
    alignas(32) float x[kMaxSurrogatePoles]{};
    alignas(32) float y[kMaxSurrogatePoles]{};
    alignas(32) float r[kMaxSurrogatePoles]{};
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
    DisksSoA soa; // 32-byte aligned float SoA surrogate poles for AVX2 disk severity
    std::vector<Pt> verts;
    std::vector<EdgeBlock> blocks;

    // Grid cell range currently occupied (for O(cells) incremental remove/update)
    int gx0 = 0, gx1 = -1, gy0 = 0, gy1 = -1;

    void sync_soa() {
        int nd = std::min(kMaxSurrogatePoles, static_cast<int>(disks.size()));
        soa.n = nd;
        for (int i = 0; i < nd; ++i) {
            soa.x[i] = static_cast<float>(disks[i].c.x);
            soa.y[i] = static_cast<float>(disks[i].c.y);
            soa.r[i] = static_cast<float>(disks[i].r);
        }
    }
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
    PlacedItem ht_item; // Half-turn image sigma_0(item) for Frieze-Group p2
    std::vector<uint32_t> seen;
    uint32_t stamp = 0;
};

inline void shift_item_x(PlacedItem& it, double dx) {
    if (std::fabs(dx) <= 1e-12) return;
    it.tf.x += dx;
    it.aabb.min_x += dx;
    it.aabb.max_x += dx;
    it.poi.x += dx;
    for (auto& d : it.disks) d.c.x += dx;
    const float fdx = static_cast<float>(dx);
    for (int i = 0; i < it.soa.n; ++i) it.soa.x[i] += fdx;
    for (auto& v : it.verts) v.x += dx;
    for (auto& b : it.blocks) {
        b.aabb.min_x += dx;
        b.aabb.max_x += dx;
    }
}

// Pure SO(2) 180-degree half-turn around (0, W/2): (x, y, theta) -> (-x, W - y, theta + pi).
// Preserves CCW winding (det = +1, zero reflection) and strip bounds y in [0, W]!
inline void build_half_turn_image(const PlacedItem& src, double W, PlacedItem& dst) {
    dst.id = src.id;
    dst.type_idx = src.type_idx;
    dst.active = src.active;
    dst.is_circle = src.is_circle;
    dst.radius = src.radius;
    dst.diameter = src.diameter;
    dst.shape_penalty = src.shape_penalty;
    dst.tf = {-src.tf.x, W - src.tf.y, wrap_angle(src.tf.theta + kPi)};
    dst.poi = {-src.poi.x, W - src.poi.y};
    dst.aabb = {-src.aabb.max_x, W - src.aabb.max_y, -src.aabb.min_x, W - src.aabb.min_y};
    dst.disks.resize(src.disks.size());
    for (size_t i = 0; i < src.disks.size(); ++i) {
        dst.disks[i] = {{-src.disks[i].c.x, W - src.disks[i].c.y}, src.disks[i].r};
    }
    dst.soa.n = src.soa.n;
    const float fW = static_cast<float>(W);
    for (int i = 0; i < src.soa.n; ++i) {
        dst.soa.x[i] = -src.soa.x[i];
        dst.soa.y[i] = fW - src.soa.y[i];
        dst.soa.r[i] = src.soa.r[i];
    }
    dst.verts.resize(src.verts.size());
    for (size_t i = 0; i < src.verts.size(); ++i) {
        dst.verts[i] = {-src.verts[i].x, W - src.verts[i].y};
    }
    dst.blocks.resize(src.blocks.size());
    for (size_t i = 0; i < src.blocks.size(); ++i) {
        const auto& sb = src.blocks[i];
        dst.blocks[i] = {sb.start, sb.end,
                         {-sb.aabb.max_x, W - sb.aabb.max_y, -sb.aabb.min_x, W - sb.aabb.min_y}};
    }
}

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
        out.soa.n = 1;
        out.soa.x[0] = static_cast<float>(c.x);
        out.soa.y[0] = static_cast<float>(c.y);
        out.soa.r[0] = static_cast<float>(proto.radius);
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

    // Transform surrogate disks (disks[0] is guaranteed PoI #1) + populate aligned float SoA
    const size_t nd = std::min<size_t>(kMaxSurrogatePoles, proto.disks.size());
    out.disks.resize(nd);
    out.soa.n = static_cast<int>(nd);
    for (size_t i = 0; i < nd; ++i) {
        Pt c{tf.x + cs * proto.disks[i].c.x - sn * proto.disks[i].c.y,
             tf.y + sn * proto.disks[i].c.x + cs * proto.disks[i].c.y};
        out.disks[i] = {c, proto.disks[i].r};
        out.soa.x[i] = static_cast<float>(c.x);
        out.soa.y[i] = static_cast<float>(c.y);
        out.soa.r[i] = static_cast<float>(proto.disks[i].r);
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

// Compute Sparrow Section 6.2 & 6.3 decaying disk overlap severity (AVX2 float SoA inner loop!)
inline double compute_sparrow_disk_severity(
    const PlacedItem& a, const PlacedItem& b, double shift_bx, double g_eff) {
    const float eps = static_cast<float>(0.01 * std::max(a.diameter, b.diameter));
    const float eps2 = eps * eps;
    const float two_eps = 2.0f * eps;
    const float half_g = static_cast<float>(0.5 * g_eff);
    const float fsh = static_cast<float>(shift_bx);
    const int na = a.soa.n;
    const int nb = b.soa.n;
    float alpha = 0.0f;
    for (int i = 0; i < na; ++i) {
        const float ax = a.soa.x[i] - fsh;
        const float ay = a.soa.y[i];
        const float ra = a.soa.r[i] + half_g;
        const float diam_a = 2.0f * ra;
        for (int j = 0; j < nb; ++j) {
            const float rb = b.soa.r[j] + half_g;
            const float dx = ax - b.soa.x[j];
            const float dy = ay - b.soa.y[j];
            const float d = std::sqrt(dx * dx + dy * dy);
            const float delta = (ra + rb) - d;
            const float delta_p = (delta > eps) ? delta : (eps2 / (-delta + two_eps));
            const float min_d = (diam_a < 2.0f * rb) ? diam_a : (2.0f * rb);
            alpha += delta_p * min_d;
        }
    }
    const double lambda_ab = std::sqrt(a.shape_penalty * b.shape_penalty);
    return std::sqrt(std::max(static_cast<double>(alpha), 1e-12)) * lambda_ab;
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
// Collision Detection Engine:
//   - Flat [0, L] x [0, W] (with optional static defect obstacles)
//   - Periodic Frieze p1 (S^1_dx x [0, W], pure translation)
//   - Periodic Frieze p2 (180-deg half-turn SO(2) around (0, W/2) & (dx, W/2))
// ============================================================================
class CDE {
public:
    bool periodic = false;
    bool frieze_p2 = false; // If true (with periodic=true), odd tiles undergo SO(2) 180-deg half-turn!
    bool allow_multiperiod_winding = true; // Unlocks multi-period Venetian-blind shingling (w_x > dx)
    double L = 6000.0;      // Strip length (Flat) or half-pitch/pitch dx (Periodic)
    double W = 1500.0;
    double max_periodic_span = 5999.0; // Physical finite-sheet span cap when periodic == true
    double g_eff = kDefaultGapEff;
    double bound_margin = 2e-5; // Strictly inside [0, L] x [0, W] for strict_solver() safety
    bool use_outer = true;

    std::vector<PieceProto> protos;
    std::vector<PlacedItem> items;
    std::vector<PlacedItem> ht_items;  // Cached sigma_0(items[j]) images when frieze_p2 == true
    std::vector<PlacedItem> obstacles; // Optional static fabric defect zones OR frozen ghost mold pieces
    AABB obstacles_aabb;

    // Flat uniform spatial hash grid (in periodic p1 mode, cell_x = L / nx is an exact divisor of L!)
    double cell_x = 180.0;
    double cell_y = 180.0;
    int nx = 1;
    int ny = 1;
    std::vector<std::vector<int>> cells;

    void init(const std::vector<PieceProto>& protos_, double L_, double W_,
              bool periodic_ = false, bool use_outer_ = true,
              double g_eff_ = kDefaultGapEff, bool frieze_p2_ = false) {
        protos = protos_;
        L = L_;
        W = W_;
        periodic = periodic_;
        frieze_p2 = periodic_ && frieze_p2_;
        use_outer = use_outer_;
        g_eff = g_eff_;
        bound_margin = 2e-5;
        items.clear();
        ht_items.clear();
        obstacles.clear();
        obstacles_aabb = AABB{};
        rebuild_grid();
    }

    void set_max_periodic_span(double span_cap) {
        max_periodic_span = std::max(10.0, span_cap);
    }

    double periodic_max_width() const {
        if (!allow_multiperiod_winding) {
            return frieze_p2 ? (1.85 * L - g_eff) : (L - g_eff);
        }
        const double T = frieze_p2 ? (2.0 * L) : L;
        return std::min(max_periodic_span, 6.0 * T - g_eff);
    }

    void set_gap_eff(double new_g) {
        if (std::fabs(g_eff - new_g) < 1e-12) return;
        g_eff = new_g;
    }

    void clear_obstacles() {
        obstacles.clear();
        obstacles_aabb = AABB{};
    }

    void add_obstacle(const std::vector<Pt>& world_verts) {
        if (world_verts.size() < 3) return;
        PlacedItem ob;
        ob.id = -1 - static_cast<int>(obstacles.size());
        ob.type_idx = -1;
        ob.active = true;
        ob.is_circle = false;
        ob.verts = world_verts;
        if (polygon_signed_area(ob.verts) < 0.0) {
            std::reverse(ob.verts.begin(), ob.verts.end());
        }
        ob.aabb = polygon_aabb(ob.verts);
        ob.diameter = std::hypot(ob.aabb.width(), ob.aabb.height());
        ob.shape_penalty = 2.0;
        ob.poi = compute_single_poi(ob.verts, {}, 0.5).c;
        auto ob_hull = convex_hull(ob.verts);
        ob.disks = compute_surrogate_disks(ob.verts, compute_calipers(ob_hull), 8);
        ob.sync_soa();
        ob.blocks.clear();
        const int nvi = static_cast<int>(ob.verts.size());
        const int bsz = static_cast<int>(kEdgeBlockSize);
        for (int s = 0; s < nvi; s += bsz) {
            int e = std::min(nvi, s + bsz);
            AABB ba;
            for (int k = s; k < e; ++k) {
                ba.expand(ob.verts[k]);
                ba.expand(ob.verts[(k + 1 == nvi) ? 0 : (k + 1)]);
            }
            ob.blocks.push_back({s, e, ba});
        }
        obstacles_aabb.expand(ob.aabb);
        obstacles.push_back(std::move(ob));
    }

    // Add an exact frozen ghost crystal piece (polygon OR circle) as a static mold obstacle!
    void add_ghost_item(int type_idx, Transform2D tf, bool use_outer_geom = false) {
        if (type_idx < 0 || type_idx >= static_cast<int>(protos.size())) return;
        PlacedItem ob;
        ob.id = -1 - static_cast<int>(obstacles.size());
        ob.active = true;
        build_item_geometry(protos[type_idx], tf, use_outer_geom, ob);
        obstacles_aabb.expand(ob.aabb);
        obstacles.push_back(std::move(ob));
    }

    void set_obstacles_from_specs(const std::vector<ObstacleSpec>& specs) {
        clear_obstacles();
        for (const auto& s : specs) add_obstacle(s.vertices);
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
        if (frieze_p2) ht_items.resize(items.size());
        for (size_t idx = 0; idx < items.size(); ++idx) {
            auto& it = items[idx];
            it.gx0 = 0; it.gx1 = -1; it.gy0 = 0; it.gy1 = -1;
            if (it.active) {
                if (periodic) canonicalize_periodic_item(it);
                if (frieze_p2) build_half_turn_image(it, W, ht_items[idx]);
                insert_into_grid(it);
            } else if (frieze_p2) {
                ht_items[idx].active = false;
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
        if (frieze_p2) ht_items.resize(items.size());
        for (size_t idx = 0; idx < items.size(); ++idx) {
            auto& it = items[idx];
            if (!it.active) continue;
            remove_from_grid(it);
            build_item_geometry(protos[it.type_idx], it.tf, use_outer, it);
            if (periodic) canonicalize_periodic_item(it);
            if (frieze_p2) build_half_turn_image(it, W, ht_items[idx]);
            insert_into_grid(it);
        }
    }

    // Wrap angle into [0, 2*pi) and x into [0, L) (p1) or [0, 2L) (p2)
    Transform2D normalize_tf(Transform2D tf) const {
        tf.theta = wrap_angle(tf.theta);
        if (periodic && L > 1e-9) {
            double per = frieze_p2 ? (2.0 * L) : L;
            tf.x = std::fmod(tf.x, per);
            if (tf.x < 0.0) tf.x += per;
            if (tf.x >= per) tf.x -= per;
        }
        return tf;
    }

    // Canonicalize AABB x-center into [0, L) preserving exact symmetry orbit (p1 or p2)
    void canonicalize_periodic_item(PlacedItem& it) const {
        if (!periodic || L <= 1e-9) return;
        double cx = 0.5 * (it.aabb.min_x + it.aabb.max_x);
        if (!frieze_p2) {
            double target = std::fmod(cx, L);
            if (target < 0.0) target += L;
            if (target >= L) target -= L;
            double dx = target - cx;
            if (std::fabs(dx) > 1e-9) shift_item_x(it, dx);
        } else {
            const double per2 = 2.0 * L;
            double mod2 = std::fmod(cx, per2);
            if (mod2 < 0.0) mod2 += per2;
            if (mod2 >= per2) mod2 -= per2;
            double dx = mod2 - cx;
            if (std::fabs(dx) > 1e-9) shift_item_x(it, dx);
            if (mod2 >= L) {
                // Fold [L, 2L) back into (0, L] via exact half-turn around (L, W/2)!
                PlacedItem tmp;
                build_half_turn_image(it, W, tmp);
                shift_item_x(tmp, 2.0 * L);
                it = std::move(tmp);
            }
        }
    }

    // Check container bounds (and multi-period winding span cap!)
    bool inside_container(const PlacedItem& it) const {
        double m = bound_margin;
        double my = (it.aabb.height() > W - 4.0 * m) ? 0.0 : m;
        if (it.aabb.min_y < my || it.aabb.max_y > W - my) return false;
        if (periodic) {
            if (it.aabb.width() > periodic_max_width()) return false;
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
            if (w > periodic_max_width()) return false;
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
        if (frieze_p2) {
            ht_items.emplace_back();
            build_half_turn_image(it, W, ht_items.back());
        }
        insert_into_grid(it);
        return id;
    }

    void remove_item(int id) {
        PlacedItem& it = items[id];
        if (!it.active) return;
        remove_from_grid(it);
        it.active = false;
        if (frieze_p2 && id < static_cast<int>(ht_items.size())) {
            ht_items[id].active = false;
        }
    }

    void move_item(int id, Transform2D tf) {
        PlacedItem& it = items[id];
        if (it.active) remove_from_grid(it);
        it.active = true;
        tf = normalize_tf(tf);
        build_item_geometry(protos[it.type_idx], tf, use_outer, it);
        if (periodic) canonicalize_periodic_item(it);
        if (frieze_p2) {
            if (static_cast<int>(ht_items.size()) <= id) ht_items.resize(items.size());
            build_half_turn_image(it, W, ht_items[id]);
        }
        insert_into_grid(it);
    }

    // Exact self-collision boolean check across ALL periodic images (both translational & half-turn)
    bool has_periodic_self_collision(const PlacedItem& item, PlacedItem& ht_buf) const {
        if (!periodic || L <= 1e-9) return false;
        const double T = frieze_p2 ? (2.0 * L) : L;
        const int q_self_max = static_cast<int>(std::floor((item.aabb.width() + g_eff) / T));
        for (int q = 1; q <= q_self_max; ++q) {
            if (evaluate_pair_collision(item, item, q * T, g_eff, false).collided) return true;
        }
        if (frieze_p2) {
            build_half_turn_image(item, W, ht_buf);
            if (item.aabb.max_y + g_eff >= ht_buf.aabb.min_y &&
                ht_buf.aabb.max_y + g_eff >= item.aabb.min_y) {
                const int q_lo = static_cast<int>(std::ceil((item.aabb.min_x - ht_buf.aabb.max_x - g_eff) / T));
                const int q_hi = static_cast<int>(std::floor((item.aabb.max_x - ht_buf.aabb.min_x + g_eff) / T));
                for (int q = q_lo; q <= q_hi; ++q) {
                    if (evaluate_pair_collision(item, ht_buf, q * T, g_eff, false).collided) return true;
                }
            }
        }
        return false;
    }

    // Fast boolean feasibility check for a prospective item placement (returns true iff 0 collisions)
    bool is_feasible(int type_idx, Transform2D tf, int ignore_id, EvalBuffer& buf) const {
        tf = normalize_tf(tf);
        build_item_geometry(protos[type_idx], tf, use_outer, buf.item);
        if (periodic) canonicalize_periodic_item(buf.item);
        if (!inside_container(buf.item)) return false;

        if (periodic && has_periodic_self_collision(buf.item, buf.ht_item)) return false;

        if (frieze_p2) {
            const double T2 = 2.0 * L;
            const AABB& a = buf.item.aabb;
            const int N = static_cast<int>(items.size());
            for (int j = 0; j < N; ++j) {
                if (j == ignore_id || !items[j].active) continue;
                const AABB& b = items[j].aabb;
                if (a.max_y + g_eff >= b.min_y && b.max_y + g_eff >= a.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((a.min_x - b.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((a.max_x - b.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        if (evaluate_pair_collision(buf.item, items[j], q * T2, g_eff, false).collided) return false;
                    }
                }
                const AABB& hb = ht_items[j].aabb;
                if (a.max_y + g_eff >= hb.min_y && hb.max_y + g_eff >= a.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((a.min_x - hb.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((a.max_x - hb.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        if (evaluate_pair_collision(buf.item, ht_items[j], q * T2, g_eff, false).collided) return false;
                    }
                }
            }
            return true;
        }

        if (!obstacles.empty() && !periodic && buf.item.aabb.overlaps_margin(obstacles_aabb, g_eff)) {
            for (const auto& ob : obstacles) {
                if (!buf.item.aabb.overlaps_margin(ob.aabb, g_eff)) continue;
                auto ci = evaluate_pair_collision(buf.item, ob, 0.0, g_eff, false);
                if (ci.collided) return false;
            }
        }

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;
        const AABB& a = buf.item.aabb;

        int gx0, gx1, gy0, gy1;
        compute_cell_range(a, pad, gx0, gx1, gy0, gy1);

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == ignore_id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;
                    if (a.max_y + g_eff < other.aabb.min_y || other.aabb.max_y + g_eff < a.min_y) continue;

                    if (periodic) {
                        const int q_lo = static_cast<int>(std::ceil((a.min_x - other.aabb.max_x - g_eff) / L));
                        const int q_hi = static_cast<int>(std::floor((a.max_x - other.aabb.min_x + g_eff) / L));
                        for (int q = q_lo; q <= q_hi; ++q) {
                            if (evaluate_pair_collision(buf.item, other, q * L, g_eff, false).collided) return false;
                        }
                    } else {
                        if (evaluate_pair_collision(buf.item, other, 0.0, g_eff, false).collided) return false;
                    }
                }
            }
        }
        return true;
    }

    // Evaluate static obstacle / frozen ghost mold collision severity for an item
    double query_obstacle_loss(
        const PlacedItem& item,
        std::vector<CollisionInfo>* obs_hits = nullptr) const {
        if (obs_hits) obs_hits->clear();
        if (obstacles.empty() || periodic) return 0.0;
        if (!item.aabb.overlaps_margin(obstacles_aabb, g_eff)) return 0.0;
        double loss = 0.0;
        for (const auto& ob : obstacles) {
            if (!item.aabb.overlaps_margin(ob.aabb, g_eff)) continue;
            auto ci = evaluate_pair_collision(item, ob, 0.0, g_eff, true);
            if (ci.collided) {
                loss += ci.severity;
                if (obs_hits) obs_hits->push_back(ci);
            }
        }
        return loss;
    }

    // Evaluate exact periodic self-collision severity (both p1 translational & p2 half-turn self-images!)
    double query_periodic_self_loss(
        const PlacedItem& item, PlacedItem& ht_buf,
        std::vector<CollisionInfo>* self_hits = nullptr) const {
        if (self_hits) self_hits->clear();
        if (!periodic || L <= 1e-9) return 0.0;
        double loss = 0.0;
        const double T = frieze_p2 ? (2.0 * L) : L;
        const int q_self_max = static_cast<int>(std::floor((item.aabb.width() + g_eff) / T));
        for (int q = 1; q <= q_self_max; ++q) {
            auto ci = evaluate_pair_collision(item, item, q * T, g_eff, true);
            if (ci.collided) {
                loss += ci.severity;
                if (self_hits) self_hits->push_back(ci);
            }
        }
        if (frieze_p2) {
            build_half_turn_image(item, W, ht_buf);
            if (item.aabb.max_y + g_eff >= ht_buf.aabb.min_y &&
                ht_buf.aabb.max_y + g_eff >= item.aabb.min_y) {
                const int q_lo = static_cast<int>(std::ceil((item.aabb.min_x - ht_buf.aabb.max_x - g_eff) / T));
                const int q_hi = static_cast<int>(std::floor((item.aabb.max_x - ht_buf.aabb.min_x + g_eff) / T));
                for (int q = q_lo; q <= q_hi; ++q) {
                    auto ci = evaluate_pair_collision(item, ht_buf, q * T, g_eff, true);
                    if (ci.collided) {
                        loss += ci.severity;
                        if (self_hits) self_hits->push_back(ci);
                    }
                }
            }
        }
        return loss;
    }

    double query_p2_self_loss(
        const PlacedItem& item, PlacedItem& ht_buf,
        std::vector<CollisionInfo>* self_hits = nullptr) const {
        return query_periodic_self_loss(item, ht_buf, self_hits);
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

        if (frieze_p2) {
            const double T2 = 2.0 * L;
            const AABB& a = buf.item.aabb;
            const int N = static_cast<int>(items.size());
            for (int j = 0; j < N; ++j) {
                if (j == ignore_id || !items[j].active) continue;
                CollisionInfo worst;
                auto upd = [&](const CollisionInfo& ci) {
                    if (ci.collided && (!worst.collided || ci.severity > worst.severity)) worst = ci;
                };
                const AABB& b = items[j].aabb;
                if (a.max_y + g_eff >= b.min_y && b.max_y + g_eff >= a.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((a.min_x - b.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((a.max_x - b.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        upd(evaluate_pair_collision(buf.item, items[j], q * T2, g_eff, true));
                    }
                }
                const AABB& hb = ht_items[j].aabb;
                if (a.max_y + g_eff >= hb.min_y && hb.max_y + g_eff >= a.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((a.min_x - hb.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((a.max_x - hb.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        upd(evaluate_pair_collision(buf.item, ht_items[j], q * T2, g_eff, true));
                    }
                }
                if (worst.collided) hits_out.push_back({j, worst});
            }
            return;
        }

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;
        const AABB& a = buf.item.aabb;

        int gx0, gx1, gy0, gy1;
        compute_cell_range(a, pad, gx0, gx1, gy0, gy1);

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == ignore_id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;
                    if (a.max_y + g_eff < other.aabb.min_y || other.aabb.max_y + g_eff < a.min_y) continue;

                    CollisionInfo worst;
                    if (periodic) {
                        const int q_lo = static_cast<int>(std::ceil((a.min_x - other.aabb.max_x - g_eff) / L));
                        const int q_hi = static_cast<int>(std::floor((a.max_x - other.aabb.min_x + g_eff) / L));
                        for (int q = q_lo; q <= q_hi; ++q) {
                            auto ci = evaluate_pair_collision(buf.item, other, q * L, g_eff, true);
                            if (ci.collided && (!worst.collided || ci.severity > worst.severity)) worst = ci;
                        }
                    } else {
                        worst = evaluate_pair_collision(buf.item, other, 0.0, g_eff, true);
                    }
                    if (worst.collided) {
                        hits_out.push_back({j, worst});
                    }
                }
            }
        }
    }

    // Collect all active items whose periodic/flat AABB lies within `radius` of item `id`'s AABB
    void query_neighbors_within_radius(
        int id, double radius, EvalBuffer& buf, std::vector<int>& out) const {
        out.clear();
        if (id < 0 || id >= static_cast<int>(items.size()) || !items[id].active) return;
        const AABB& a = items[id].aabb;

        if (frieze_p2) {
            const double T2 = 2.0 * L;
            const int N = static_cast<int>(items.size());
            for (int j = 0; j < N; ++j) {
                if (j == id || !items[j].active) continue;
                const AABB& b = items[j].aabb;
                if (a.max_y + radius >= b.min_y && b.max_y + radius >= a.min_y) {
                    int q_lo = static_cast<int>(std::ceil((a.min_x - b.max_x - radius) / T2));
                    int q_hi = static_cast<int>(std::floor((a.max_x - b.min_x + radius) / T2));
                    if (q_lo <= q_hi) { out.push_back(j); continue; }
                }
                const AABB& hb = ht_items[j].aabb;
                if (a.max_y + radius >= hb.min_y && hb.max_y + radius >= a.min_y) {
                    int q_lo = static_cast<int>(std::ceil((a.min_x - hb.max_x - radius) / T2));
                    int q_hi = static_cast<int>(std::floor((a.max_x - hb.min_x + radius) / T2));
                    if (q_lo <= q_hi) { out.push_back(j); continue; }
                }
            }
            return;
        }

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        int gx0, gx1, gy0, gy1;
        compute_cell_range(a, radius + 1.0, gx0, gx1, gy0, gy1);

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;
                    if (a.max_y + radius < other.aabb.min_y || other.aabb.max_y + radius < a.min_y) continue;
                    if (periodic) {
                        int q_lo = static_cast<int>(std::ceil((a.min_x - other.aabb.max_x - radius) / L));
                        int q_hi = static_cast<int>(std::floor((a.max_x - other.aabb.min_x + radius) / L));
                        if (q_lo <= q_hi) out.push_back(j);
                    } else {
                        if (a.overlaps_margin(other.aabb, radius)) out.push_back(j);
                    }
                }
            }
        }
    }

    // Evaluate weighted GLS loss of moving item `id` to prospective transform `tf`
    // Supports optional `upper_bound` early-abort (sparrow/jagua-rs style!)
    double evaluate_move_loss(
        int id, Transform2D tf, EvalBuffer& buf,
        const std::vector<double>& pair_weights, int stride,
        double* out_unweighted = nullptr,
        std::vector<NeighborHit>* out_hits = nullptr,
        double upper_bound = std::numeric_limits<double>::infinity()) const {
        tf = normalize_tf(tf);
        build_item_geometry(protos[items[id].type_idx], tf, use_outer, buf.item);
        if (periodic) canonicalize_periodic_item(buf.item);
        if (!inside_container(buf.item)) return std::numeric_limits<double>::infinity();

        double w_loss = 0.0;
        double u_loss = 0.0;
        if (out_hits) out_hits->clear();
        const bool can_abort = (!out_hits && std::isfinite(upper_bound));

        if (periodic) {
            double self_sev = query_periodic_self_loss(buf.item, buf.ht_item, nullptr);
            if (self_sev > 0.0) {
                double sw = pair_weights.empty()
                                ? 2.5
                                : std::max(2.5, pair_weights[static_cast<size_t>(id) * stride + id]);
                w_loss += sw * self_sev;
                u_loss += self_sev;
                if (can_abort && w_loss > upper_bound) {
                    if (out_unweighted) *out_unweighted = u_loss;
                    return w_loss;
                }
            }
        }

        if (frieze_p2) {
            const double T2 = 2.0 * L;
            const AABB& a = buf.item.aabb;
            const int N = static_cast<int>(items.size());
            for (int j = 0; j < N; ++j) {
                if (j == id || !items[j].active) continue;
                CollisionInfo worst;
                auto upd = [&](const CollisionInfo& ci) {
                    if (ci.collided && (!worst.collided || ci.severity > worst.severity)) worst = ci;
                };
                const AABB& b = items[j].aabb;
                if (a.max_y + g_eff >= b.min_y && b.max_y + g_eff >= a.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((a.min_x - b.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((a.max_x - b.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        upd(evaluate_pair_collision(buf.item, items[j], q * T2, g_eff, true));
                    }
                }
                const AABB& hb = ht_items[j].aabb;
                if (a.max_y + g_eff >= hb.min_y && hb.max_y + g_eff >= a.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((a.min_x - hb.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((a.max_x - hb.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        upd(evaluate_pair_collision(buf.item, ht_items[j], q * T2, g_eff, true));
                    }
                }
                if (worst.collided) {
                    double w = pair_weights.empty() ? 1.0 : pair_weights[static_cast<size_t>(id) * stride + j];
                    w_loss += w * worst.severity;
                    u_loss += worst.severity;
                    if (out_hits) out_hits->push_back({j, worst});
                    if (can_abort && w_loss > upper_bound) {
                        if (out_unweighted) *out_unweighted = u_loss;
                        return w_loss;
                    }
                }
            }
            if (out_unweighted) *out_unweighted = u_loss;
            return w_loss;
        }

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;
        const AABB& a = buf.item.aabb;

        int gx0, gx1, gy0, gy1;
        compute_cell_range(a, pad, gx0, gx1, gy0, gy1);

        if (!obstacles.empty() && !periodic && a.overlaps_margin(obstacles_aabb, g_eff)) {
            double obs_sev = query_obstacle_loss(buf.item, nullptr);
            if (obs_sev > 0.0) {
                w_loss += 6.0 * obs_sev;
                u_loss += obs_sev;
                if (can_abort && w_loss > upper_bound) {
                    if (out_unweighted) *out_unweighted = u_loss;
                    return w_loss;
                }
            }
        }

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;
                    if (a.max_y + g_eff < other.aabb.min_y || other.aabb.max_y + g_eff < a.min_y) continue;

                    CollisionInfo worst;
                    if (periodic) {
                        const int q_lo = static_cast<int>(std::ceil((a.min_x - other.aabb.max_x - g_eff) / L));
                        const int q_hi = static_cast<int>(std::floor((a.max_x - other.aabb.min_x + g_eff) / L));
                        for (int q = q_lo; q <= q_hi; ++q) {
                            auto ci = evaluate_pair_collision(buf.item, other, q * L, g_eff, true);
                            if (ci.collided && (!worst.collided || ci.severity > worst.severity)) worst = ci;
                        }
                    } else {
                        worst = evaluate_pair_collision(buf.item, other, 0.0, g_eff, true);
                    }
                    if (worst.collided) {
                        double w = pair_weights.empty() ? 1.0 : pair_weights[static_cast<size_t>(id) * stride + j];
                        w_loss += w * worst.severity;
                        u_loss += worst.severity;
                        if (out_hits) out_hits->push_back({j, worst});
                        if (can_abort && w_loss > upper_bound) {
                            if (out_unweighted) *out_unweighted = u_loss;
                            return w_loss;
                        }
                    }
                }
            }
        }
        if (out_unweighted) *out_unweighted = u_loss;
        return w_loss;
    }

    // Ultra-fast smooth surrogate-disk loss (clamps flush to walls via hull, supports upper_bound early-abort!)
    double evaluate_move_surrogate_loss(
        int id, Transform2D& tf, EvalBuffer& buf,
        const std::vector<double>& pair_weights, int stride,
        double upper_bound = std::numeric_limits<double>::infinity()) const {
        const PieceProto& pp = protos[items[id].type_idx];
        tf = normalize_tf(tf);
        const double cs = std::cos(tf.theta);
        const double sn = std::sin(tf.theta);

        AABB aabb;
        if (pp.is_circle) {
            aabb = {tf.x - pp.radius, tf.y - pp.radius, tf.x + pp.radius, tf.y + pp.radius};
        } else {
            const auto& hv = pp.hull_verts.empty() ? pp.local_verts : pp.hull_verts;
            for (const Pt& v : hv) {
                aabb.expand(Pt{tf.x + cs * v.x - sn * v.y, tf.y + sn * v.x + cs * v.y});
            }
        }
        double h = aabb.height();
        double w = aabb.width();
        if (h > W) return std::numeric_limits<double>::infinity();
        double m = bound_margin;
        double my = (h > W - 4.0 * m) ? 0.0 : m;
        if (aabb.min_y < my) {
            double dy = my - aabb.min_y;
            tf.y += dy; aabb.min_y += dy; aabb.max_y += dy;
        } else if (aabb.max_y > W - my) {
            double dy = aabb.max_y - (W - my);
            tf.y -= dy; aabb.min_y -= dy; aabb.max_y -= dy;
        }

        if (periodic) {
            if (w > periodic_max_width()) return std::numeric_limits<double>::infinity();
            if (L > 1e-9) {
                if (!frieze_p2) {
                    double cx = 0.5 * (aabb.min_x + aabb.max_x);
                    double target = std::fmod(cx, L);
                    if (target < 0.0) target += L;
                    if (target >= L) target -= L;
                    double shift_self = target - cx;
                    aabb.min_x += shift_self; aabb.max_x += shift_self; tf.x += shift_self;
                } else {
                    const double per2 = 2.0 * L;
                    double cx = 0.5 * (aabb.min_x + aabb.max_x);
                    double mod2 = std::fmod(cx, per2);
                    if (mod2 < 0.0) mod2 += per2;
                    if (mod2 >= per2) mod2 -= per2;
                    double shift_self = mod2 - cx;
                    aabb.min_x += shift_self; aabb.max_x += shift_self; tf.x += shift_self;
                    if (mod2 >= L) {
                        tf = {2.0 * L - tf.x, W - tf.y, wrap_angle(tf.theta + kPi)};
                        aabb = {2.0 * L - aabb.max_x, W - aabb.max_y, 2.0 * L - aabb.min_x, W - aabb.min_y};
                    }
                }
            }
        } else {
            if (w > L) return std::numeric_limits<double>::infinity();
            double mx = (w > L - 4.0 * m) ? 0.0 : m;
            if (aabb.min_x < mx) {
                double dx = mx - aabb.min_x;
                tf.x += dx; aabb.min_x += dx; aabb.max_x += dx;
            } else if (aabb.max_x > L - mx) {
                double dx = aabb.max_x - (L - mx);
                tf.x -= dx; aabb.min_x -= dx; aabb.max_x -= dx;
            }
        }

        const double cs2 = std::cos(tf.theta);
        const double sn2 = std::sin(tf.theta);
        const int nd = std::min(kMaxSurrogatePoles, static_cast<int>(pp.disks.size()));
        buf.item.soa.n = nd;
        for (int k = 0; k < nd; ++k) {
            const Disk& d = pp.disks[k];
            buf.item.soa.x[k] = static_cast<float>(tf.x + cs2 * d.c.x - sn2 * d.c.y);
            buf.item.soa.y[k] = static_cast<float>(tf.y + sn2 * d.c.x + cs2 * d.c.y);
            buf.item.soa.r[k] = static_cast<float>(d.r);
        }
        buf.item.diameter = pp.calipers.d_feret;
        buf.item.shape_penalty = pp.shape_penalty;

        double w_loss = 0.0;
        const bool can_abort = std::isfinite(upper_bound);

        if (periodic && L > 1e-9) {
            const double T = frieze_p2 ? (2.0 * L) : L;
            const double sw = pair_weights.empty()
                                  ? 2.5
                                  : std::max(2.5, pair_weights[static_cast<size_t>(id) * stride + id]);
            const int q_self_max = static_cast<int>(std::floor((w + g_eff) / T));
            for (int q = 1; q <= q_self_max; ++q) {
                w_loss += sw * compute_sparrow_disk_severity(buf.item, buf.item, q * T, g_eff);
            }
            if (frieze_p2) {
                const float fW = static_cast<float>(W);
                buf.ht_item.soa.n = nd;
                for (int k = 0; k < nd; ++k) {
                    buf.ht_item.soa.x[k] = -buf.item.soa.x[k];
                    buf.ht_item.soa.y[k] = fW - buf.item.soa.y[k];
                    buf.ht_item.soa.r[k] = buf.item.soa.r[k];
                }
                buf.ht_item.diameter = buf.item.diameter;
                buf.ht_item.shape_penalty = buf.item.shape_penalty;
                AABB hta = {-aabb.max_x, W - aabb.max_y, -aabb.min_x, W - aabb.min_y};
                if (aabb.max_y + g_eff >= hta.min_y && hta.max_y + g_eff >= aabb.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((aabb.min_x - hta.max_x - g_eff) / T));
                    const int q_hi = static_cast<int>(std::floor((aabb.max_x - hta.min_x + g_eff) / T));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        w_loss += sw * compute_sparrow_disk_severity(buf.item, buf.ht_item, q * T, g_eff);
                    }
                }
            }
            if (can_abort && w_loss > upper_bound) return w_loss;
        }

        if (frieze_p2) {
            const double T2 = 2.0 * L;
            const int N = static_cast<int>(items.size());
            for (int j = 0; j < N; ++j) {
                if (j == id || !items[j].active) continue;
                double best_s = 0.0;
                const AABB& b = items[j].aabb;
                if (aabb.max_y + g_eff >= b.min_y && b.max_y + g_eff >= aabb.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((aabb.min_x - b.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((aabb.max_x - b.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        best_s = std::max(best_s, compute_sparrow_disk_severity(buf.item, items[j], q * T2, g_eff));
                    }
                }
                const AABB& hb = ht_items[j].aabb;
                if (aabb.max_y + g_eff >= hb.min_y && hb.max_y + g_eff >= aabb.min_y) {
                    const int q_lo = static_cast<int>(std::ceil((aabb.min_x - hb.max_x - g_eff) / T2));
                    const int q_hi = static_cast<int>(std::floor((aabb.max_x - hb.min_x + g_eff) / T2));
                    for (int q = q_lo; q <= q_hi; ++q) {
                        best_s = std::max(best_s, compute_sparrow_disk_severity(buf.item, ht_items[j], q * T2, g_eff));
                    }
                }
                if (best_s > 0.0) {
                    double pw = pair_weights.empty() ? 1.0 : pair_weights[static_cast<size_t>(id) * stride + j];
                    w_loss += pw * best_s;
                    if (can_abort && w_loss > upper_bound) return w_loss;
                }
            }
            return w_loss;
        }

        ensure_seen(buf);
        const uint32_t st = ++buf.stamp;
        const double pad = g_eff + 1.0;
        int gx0, gx1, gy0, gy1;
        compute_cell_range(aabb, pad, gx0, gx1, gy0, gy1);

        if (!obstacles.empty() && !periodic && aabb.overlaps_margin(obstacles_aabb, g_eff)) {
            for (const auto& ob : obstacles) {
                if (!aabb.overlaps_margin(ob.aabb, g_eff)) continue;
                w_loss += 6.0 * compute_sparrow_disk_severity(buf.item, ob, 0.0, g_eff);
                if (can_abort && w_loss > upper_bound) return w_loss;
            }
        }

        for (int cy = gy0; cy <= gy1; ++cy) {
            for (int cx_raw = gx0; cx_raw <= gx1; ++cx_raw) {
                int cx = wrap_cx(cx_raw);
                const auto& bucket = cells[static_cast<size_t>(cy * nx + cx)];
                for (int j : bucket) {
                    if (j == id || buf.seen[j] == st) continue;
                    buf.seen[j] = st;
                    const PlacedItem& other = items[j];
                    if (!other.active) continue;
                    if (aabb.max_y + g_eff < other.aabb.min_y || other.aabb.max_y + g_eff < aabb.min_y) continue;

                    double best_s = 0.0;
                    if (periodic) {
                        const int q_lo = static_cast<int>(std::ceil((aabb.min_x - other.aabb.max_x - g_eff) / L));
                        const int q_hi = static_cast<int>(std::floor((aabb.max_x - other.aabb.min_x + g_eff) / L));
                        for (int q = q_lo; q <= q_hi; ++q) {
                            double sev = compute_sparrow_disk_severity(buf.item, other, q * L, g_eff);
                            if (sev > best_s) best_s = sev;
                        }
                    } else {
                        if (aabb.overlaps_margin(other.aabb, g_eff)) {
                            best_s = compute_sparrow_disk_severity(buf.item, other, 0.0, g_eff);
                        }
                    }
                    if (best_s > 0.0) {
                        double pw = pair_weights.empty() ? 1.0 : pair_weights[static_cast<size_t>(id) * stride + j];
                        w_loss += pw * best_s;
                        if (can_abort && w_loss > upper_bound) return w_loss;
                    }
                }
            }
        }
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
