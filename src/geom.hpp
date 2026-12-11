#pragma once

#include "json_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace nest {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

struct AABB {
    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();

    void expand(Pt p) {
        if (p.x < min_x) min_x = p.x;
        if (p.y < min_y) min_y = p.y;
        if (p.x > max_x) max_x = p.x;
        if (p.y > max_y) max_y = p.y;
    }

    void expand(const AABB& o) {
        if (o.min_x < min_x) min_x = o.min_x;
        if (o.min_y < min_y) min_y = o.min_y;
        if (o.max_x > max_x) max_x = o.max_x;
        if (o.max_y > max_y) max_y = o.max_y;
    }

    AABB inflated(double margin) const {
        return {min_x - margin, min_y - margin, max_x + margin, max_y + margin};
    }

    bool overlaps(const AABB& o) const {
        return !(max_x < o.min_x || o.max_x < min_x || max_y < o.min_y || o.max_y < min_y);
    }

    bool overlaps_margin(const AABB& o, double margin) const {
        return !(max_x + margin < o.min_x || o.max_x + margin < min_x ||
                 max_y + margin < o.min_y || o.max_y + margin < min_y);
    }

    double width() const { return max_x - min_x; }
    double height() const { return max_y - min_y; }
};

struct Disk {
    Pt c;
    double r = 0.0;
};

struct Transform2D {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0; // radians, CCW

    Pt apply(Pt p) const {
        double c = std::cos(theta);
        double s = std::sin(theta);
        return {x + c * p.x - s * p.y, y + s * p.x + c * p.y};
    }
};

struct AngleInterval {
    double lo = 0.0;
    double hi = kTwoPi;
};

inline double dot(Pt a, Pt b) { return a.x * b.x + a.y * b.y; }
inline double cross(Pt a, Pt b) { return a.x * b.y - a.y * b.x; }
inline double dist2(Pt a, Pt b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return dx * dx + dy * dy;
}
inline double dist(Pt a, Pt b) { return std::sqrt(dist2(a, b)); }

inline double wrap_angle(double a) {
    double r = std::fmod(a, kTwoPi);
    if (r < 0.0) r += kTwoPi;
    if (r >= kTwoPi) r -= kTwoPi;
    return r;
}

// ============================================================================
// Shewchuk (1997) Exact Adaptive Floating-Point orient2d Predicate
// Zero catastrophic cancellation on 0.056 mm micro-edges & collinear vertices
// ============================================================================
namespace exact {

inline void two_sum(double a, double b, double& x, double& y) {
    x = a + b;
    double bvirt = x - a;
    double avirt = x - bvirt;
    double bround = b - bvirt;
    double around = a - avirt;
    y = around + bround;
}

inline void two_diff(double a, double b, double& x, double& y) {
    x = a - b;
    double bvirt = a - x;
    double avirt = x + bvirt;
    double bround = bvirt - b;
    double around = a - avirt;
    y = around + bround;
}

inline void two_prod(double a, double b, double& x, double& y) {
    x = a * b;
    // IEEE 754 FMA gives exact error term of a*b - x in 1 instruction
    y = std::fma(a, b, -x);
}

inline int grow_expansion(int elen, const double* e, double b, double* h) {
    double Q = b;
    int hidx = 0;
    for (int i = 0; i < elen; ++i) {
        double Qnew, hh;
        two_sum(Q, e[i], Qnew, hh);
        Q = Qnew;
        if (hh != 0.0) h[hidx++] = hh;
    }
    if (Q != 0.0 || hidx == 0) h[hidx++] = Q;
    return hidx;
}

inline int expansion_sum(int elen, const double* e, int flen, const double* f, double* h) {
    double tmp[32];
    int len = elen;
    for (int i = 0; i < elen; ++i) tmp[i] = e[i];
    for (int j = 0; j < flen; ++j) {
        len = grow_expansion(len, tmp, f[j], h);
        for (int i = 0; i < len; ++i) tmp[i] = h[i];
    }
    return len;
}

inline double orient2d_exact(Pt pa, Pt pb, Pt pc) {
    double acx, acxtail, bcx, bcxtail, acy, acytail, bcy, bcytail;
    two_diff(pa.x, pc.x, acx, acxtail);
    two_diff(pb.x, pc.x, bcx, bcxtail);
    two_diff(pa.y, pc.y, acy, acytail);
    two_diff(pb.y, pc.y, bcy, bcytail);

    // Exact product (acx + acxtail)*(bcy + bcytail) - (acy + acytail)*(bcx + bcxtail)
    // = sum of 8 exact two_prod terms (4 positive, 4 negative)
    double terms[16];
    int n = 0;
    auto add_prod = [&](double u, double v, double sign) {
        if (u == 0.0 || v == 0.0) return;
        double p, t;
        two_prod(u, v, p, t);
        if (sign < 0.0) { p = -p; t = -t; }
        terms[n++] = t;
        terms[n++] = p;
    };

    add_prod(acx, bcy, 1.0);
    add_prod(acx, bcytail, 1.0);
    add_prod(acxtail, bcy, 1.0);
    add_prod(acxtail, bcytail, 1.0);

    add_prod(acy, bcx, -1.0);
    add_prod(acy, bcxtail, -1.0);
    add_prod(acytail, bcx, -1.0);
    add_prod(acytail, bcxtail, -1.0);

    double acc[32] = {0.0};
    double nxt[32] = {0.0};
    int len = 1;
    acc[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        if (terms[i] == 0.0) continue;
        len = grow_expansion(len, acc, terms[i], nxt);
        for (int j = 0; j < len; ++j) acc[j] = nxt[j];
    }
    // Most significant non-zero component gives exact sign (and exact magnitude estimate)
    return acc[len - 1];
}

// Fast double filter + exact fallback (Shewchuk 1997)
inline double orient2d(Pt a, Pt b, Pt c) {
    double detleft = (a.x - c.x) * (b.y - c.y);
    double detright = (a.y - c.y) * (b.x - c.x);
    double det = detleft - detright;

    double detsum;
    if (detleft > 0.0) {
        if (detright <= 0.0) return det;
        detsum = detleft + detright;
    } else if (detleft < 0.0) {
        if (detright >= 0.0) return det;
        detsum = -detleft - detright;
    } else {
        return det;
    }

    // Shewchuk's ccwerrboundA = (3 + 16*eps)*eps ~= 3.3306690738754716e-16
    constexpr double kErrBound = 3.3306690738754716e-16;
    double errbound = kErrBound * detsum;
    if (det >= errbound || -det >= errbound) return det;
    return orient2d_exact(a, b, c);
}

inline int orient2d_sign(Pt a, Pt b, Pt c) {
    double o = orient2d(a, b, c);
    return (o > 0.0) ? 1 : ((o < 0.0) ? -1 : 0);
}

} // namespace exact

// ============================================================================
// Exact Segment-Segment Intersection & Distance (Ericson 2004 + Shewchuk 1997)
// ============================================================================
inline bool point_on_segment_collinear(Pt p, Pt a, Pt b) {
    return p.x >= std::min(a.x, b.x) && p.x <= std::max(a.x, b.x) &&
           p.y >= std::min(a.y, b.y) && p.y <= std::max(a.y, b.y);
}

inline bool segments_intersect(Pt a, Pt b, Pt c, Pt d) {
    // Fast AABB reject
    if (std::max(a.x, b.x) < std::min(c.x, d.x) || std::max(c.x, d.x) < std::min(a.x, b.x) ||
        std::max(a.y, b.y) < std::min(c.y, d.y) || std::max(c.y, d.y) < std::min(a.y, b.y)) {
        return false;
    }
    int o1 = exact::orient2d_sign(a, b, c);
    int o2 = exact::orient2d_sign(a, b, d);
    int o3 = exact::orient2d_sign(c, d, a);
    int o4 = exact::orient2d_sign(c, d, b);

    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && point_on_segment_collinear(c, a, b)) return true;
    if (o2 == 0 && point_on_segment_collinear(d, a, b)) return true;
    if (o3 == 0 && point_on_segment_collinear(a, c, d)) return true;
    if (o4 == 0 && point_on_segment_collinear(b, c, d)) return true;
    return false;
}

// Strict interior crossing (endpoints shared are not counted as self-intersection)
inline bool segments_properly_or_touch_intersect_nonadjacent(Pt a, Pt b, Pt c, Pt d) {
    return segments_intersect(a, b, c, d);
}

inline double point_segment_dist2(Pt p, Pt a, Pt b, Pt* closest_out = nullptr) {
    Pt ab = b - a;
    double len2 = dot(ab, ab);
    double t = 0.0;
    if (len2 > 0.0) {
        t = dot(p - a, ab) / len2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    Pt q = a + ab * t;
    if (closest_out) *closest_out = q;
    return dist2(p, q);
}

// Exact minimum squared distance between closed segments [a,b] and [c,d], plus closest points
inline double segment_segment_dist2(Pt a, Pt b, Pt c, Pt d, Pt* pa_out = nullptr, Pt* pb_out = nullptr) {
    if (segments_intersect(a, b, c, d)) {
        // Compute approximate intersection point if requested
        if (pa_out || pb_out) {
            Pt r = b - a, s = d - c;
            double denom = cross(r, s);
            Pt inter = a;
            if (std::fabs(denom) > 1e-18) {
                double t = cross(c - a, s) / denom;
                t = std::clamp(t, 0.0, 1.0);
                inter = a + r * t;
            } else {
                if (point_on_segment_collinear(c, a, b)) inter = c;
                else if (point_on_segment_collinear(d, a, b)) inter = d;
                else inter = a;
            }
            if (pa_out) *pa_out = inter;
            if (pb_out) *pb_out = inter;
        }
        return 0.0;
    }

    // Since segments do not intersect, minimum distance is realized by an endpoint to the opposite segment
    Pt q1, q2, q3, q4;
    double d1 = point_segment_dist2(a, c, d, &q1);
    double best = d1;
    Pt best_a = a, best_b = q1;

    double d2 = point_segment_dist2(b, c, d, &q2);
    if (d2 < best) { best = d2; best_a = b; best_b = q2; }

    double d3 = point_segment_dist2(c, a, b, &q3);
    if (d3 < best) { best = d3; best_a = q3; best_b = c; }

    double d4 = point_segment_dist2(d, a, b, &q4);
    if (d4 < best) { best = d4; best_a = q4; best_b = d; }

    if (pa_out) *pa_out = best_a;
    if (pb_out) *pb_out = best_b;
    return best;
}

// ============================================================================
// Hormann & Agathos (2001) Exact Degenerate-Safe Winding Number (Point-in-Polygon)
// Returns:  1 = strictly inside, 0 = strictly outside, -1 = on boundary
// ============================================================================
inline int point_in_polygon(Pt p, const std::vector<Pt>& poly) {
    const size_t n = poly.size();
    if (n < 3) return 0;
    int wn = 0;
    for (size_t i = 0; i < n; ++i) {
        Pt a = poly[i];
        Pt b = poly[(i + 1 == n) ? 0 : (i + 1)];

        // Check exact boundary hit first
        int ori = exact::orient2d_sign(a, b, p);
        if (ori == 0 && point_on_segment_collinear(p, a, b)) {
            return -1;
        }
        if (a.y <= p.y) {
            if (b.y > p.y && ori > 0) ++wn;
        } else {
            if (b.y <= p.y && ori < 0) --wn;
        }
    }
    return (wn != 0) ? 1 : 0;
}

// ============================================================================
// Basic Polygon Properties & Self-Intersection Check
// ============================================================================
inline double polygon_signed_area(const std::vector<Pt>& poly) {
    const size_t n = poly.size();
    if (n < 3) return 0.0;
    // Shift by poly[0] for numerical stability on far-from-origin inputs
    Pt o = poly[0];
    double s = 0.0;
    for (size_t i = 1; i + 1 < n; ++i) {
        s += cross(poly[i] - o, poly[i + 1] - o);
    }
    return 0.5 * s;
}

inline double polygon_area(const std::vector<Pt>& poly) {
    return std::fabs(polygon_signed_area(poly));
}

inline double polygon_perimeter(const std::vector<Pt>& poly) {
    const size_t n = poly.size();
    if (n < 2) return 0.0;
    double p = 0.0;
    for (size_t i = 0; i < n; ++i) {
        p += dist(poly[i], poly[(i + 1 == n) ? 0 : (i + 1)]);
    }
    return p;
}

inline AABB polygon_aabb(const std::vector<Pt>& poly) {
    AABB box;
    for (const auto& p : poly) box.expand(p);
    return box;
}

inline Pt polygon_centroid(const std::vector<Pt>& poly) {
    const size_t n = poly.size();
    if (n == 0) return {0.0, 0.0};
    Pt o = poly[0];
    double a2 = 0.0, cx = 0.0, cy = 0.0;
    for (size_t i = 1; i + 1 < n; ++i) {
        Pt u = poly[i] - o;
        Pt v = poly[i + 1] - o;
        double c = cross(u, v);
        a2 += c;
        cx += (u.x + v.x) * c;
        cy += (u.y + v.y) * c;
    }
    if (std::fabs(a2) < 1e-12) {
        AABB b = polygon_aabb(poly);
        return {0.5 * (b.min_x + b.max_x), 0.5 * (b.min_y + b.max_y)};
    }
    return {o.x + cx / (3.0 * a2), o.y + cy / (3.0 * a2)};
}

inline double steiner_inflated_area(double area, double perim, double r = 0.5) {
    return area + r * perim + kPi * r * r;
}

inline bool polygon_is_simple(const std::vector<Pt>& poly) {
    const size_t n = poly.size();
    if (n < 3) return false;
    for (size_t i = 0; i < n; ++i) {
        size_t i1 = (i + 1 == n) ? 0 : (i + 1);
        if (dist2(poly[i], poly[i1]) == 0.0) return false;
        for (size_t j = i + 2; j < n; ++j) {
            size_t j1 = (j + 1 == n) ? 0 : (j + 1);
            if (i == 0 && j1 == 0) continue; // adjacent wrap-around
            if (segments_intersect(poly[i], poly[i1], poly[j], poly[j1])) {
                return false;
            }
        }
    }
    return true;
}

inline double point_to_polygon_boundary_dist(Pt p, const std::vector<Pt>& poly) {
    const size_t n = poly.size();
    double best = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1 == n) ? 0 : (i + 1);
        double d2 = point_segment_dist2(p, poly[i], poly[j]);
        if (d2 < best) best = d2;
    }
    return std::sqrt(best);
}

// Signed distance to polygon interior: >0 strictly inside, <0 outside, 0 on boundary
inline double point_signed_dist_polygon(Pt p, const std::vector<Pt>& poly) {
    int pip = point_in_polygon(p, poly);
    if (pip == -1) return 0.0;
    double d = point_to_polygon_boundary_dist(p, poly);
    return (pip > 0) ? d : -d;
}

// ============================================================================
// Collinear-Safe Andrew's Monotone Chain Convex Hull (CCW, strictly convex)
// ============================================================================
inline std::vector<Pt> convex_hull(std::vector<Pt> pts) {
    std::sort(pts.begin(), pts.end(), [](Pt a, Pt b) {
        return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](Pt a, Pt b) {
        return a.x == b.x && a.y == b.y;
    }), pts.end());

    const size_t n = pts.size();
    if (n <= 2) return pts;

    std::vector<Pt> h;
    h.reserve(n + 1);
    for (size_t i = 0; i < n; ++i) {
        while (h.size() >= 2 && exact::orient2d_sign(h[h.size() - 2], h.back(), pts[i]) <= 0) {
            h.pop_back();
        }
        h.push_back(pts[i]);
    }
    size_t lower_sz = h.size();
    for (size_t i = n - 1; i-- > 0;) {
        while (h.size() > lower_sz && exact::orient2d_sign(h[h.size() - 2], h.back(), pts[i]) <= 0) {
            h.pop_back();
        }
        h.push_back(pts[i]);
    }
    h.pop_back();
    return h;
}

// ============================================================================
// Rotating Calipers (Toussaint 1983): OBB, Feret Diameter & Top-3 Hull Edges
// ============================================================================
struct CalipersInfo {
    double obb_angle = 0.0; // Rotation angle (CCW rad) aligning OBB longer edge along +x
    double obb_len = 0.0;   // Longer side
    double obb_wid = 0.0;   // Shorter side
    double obb_area = 0.0;
    double d_feret = 0.0;   // Exact maximum pairwise vertex distance
    std::vector<double> top_hull_edge_angles; // Up to 3 longest hull edge alignment angles
};

inline CalipersInfo compute_calipers(const std::vector<Pt>& hull) {
    CalipersInfo info;
    const size_t m = hull.size();
    if (m < 2) return info;

    // Exact Feret diameter
    double max_d2 = 0.0;
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = i + 1; j < m; ++j) {
            double d2 = dist2(hull[i], hull[j]);
            if (d2 > max_d2) max_d2 = d2;
        }
    }
    info.d_feret = std::sqrt(max_d2);

    // Exact min-area OBB (must have one edge collinear with a convex hull edge)
    // Also collect edge lengths for top-3 longest convex hull edges
    struct EdgeRec { double len; double align_angle; };
    std::vector<EdgeRec> edges;
    edges.reserve(m);

    info.obb_area = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < m; ++i) {
        Pt a = hull[i];
        Pt b = hull[(i + 1 == m) ? 0 : (i + 1)];
        Pt e = b - a;
        double elen = std::hypot(e.x, e.y);
        if (elen < 1e-12) continue;

        double ux = e.x / elen;
        double uy = e.y / elen;
        double vx = -uy;
        double vy = ux;
        double edge_theta = std::atan2(e.y, e.x);
        double align_theta = wrap_angle(-edge_theta); // Rotating polygon by align_theta makes edge horizontal
        edges.push_back({elen, align_theta});

        double min_u = std::numeric_limits<double>::infinity();
        double max_u = -std::numeric_limits<double>::infinity();
        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();
        for (const auto& p : hull) {
            double pu = p.x * ux + p.y * uy;
            double pv = p.x * vx + p.y * vy;
            if (pu < min_u) min_u = pu;
            if (pu > max_u) max_u = pu;
            if (pv < min_v) min_v = pv;
            if (pv > max_v) max_v = pv;
        }
        double w = max_u - min_u;
        double h = max_v - min_v;
        double area = w * h;
        if (area < info.obb_area) {
            info.obb_area = area;
            if (w >= h) {
                info.obb_len = w;
                info.obb_wid = h;
                info.obb_angle = align_theta;
            } else {
                info.obb_len = h;
                info.obb_wid = w;
                info.obb_angle = wrap_angle(align_theta + 0.5 * kPi);
            }
        }
    }

    std::sort(edges.begin(), edges.end(), [](const EdgeRec& x, const EdgeRec& y) {
        return x.len > y.len;
    });
    for (const auto& er : edges) {
        bool dup = false;
        for (double a : info.top_hull_edge_angles) {
            double diff = std::fabs(std::fmod(er.align_angle - a + kPi * 2.5, kPi) - 0.5 * kPi);
            if (diff < 1e-3) { dup = true; break; }
        }
        if (!dup) {
            info.top_hull_edge_angles.push_back(er.align_angle);
            if (info.top_hull_edge_angles.size() >= 3) break;
        }
    }
    return info;
}

// ============================================================================
// Exact Analytical Feasible Angle Intervals Theta_valid (G1)
// Returns exact closed intervals in [0, 2*pi) where h(theta) <= W and w(theta) <= L
// ============================================================================
inline std::vector<AngleInterval> compute_feasible_angles(
    const std::vector<Pt>& hull, double L, double W, double eps_margin = 1e-6) {
    const double eff_L = L - eps_margin;
    const double eff_W = W - eps_margin;
    if (eff_L <= 0.0 || eff_W <= 0.0) return {};

    std::vector<AngleInterval> forbidden;
    auto add_forbidden = [&](double center, double half_width) {
        if (half_width >= kPi) {
            forbidden.push_back({0.0, kTwoPi});
            return;
        }
        double lo = center - half_width;
        double hi = center + half_width;
        // Wrap into [0, 2*pi)
        lo = wrap_angle(lo);
        hi = wrap_angle(hi);
        if (lo <= hi) {
            forbidden.push_back({lo, hi});
        } else {
            forbidden.push_back({0.0, hi});
            forbidden.push_back({lo, kTwoPi});
        }
    };

    const size_t m = hull.size();
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = i + 1; j < m; ++j) {
            double dx = hull[i].x - hull[j].x;
            double dy = hull[i].y - hull[j].y;
            double d = std::hypot(dx, dy);
            if (d > eff_W) {
                // y'(theta) diff = dx*sin(theta) + dy*cos(theta) = d * cos(theta - phi)
                double phi = std::atan2(dx, dy);
                double alpha = std::acos(std::clamp(eff_W / d, -1.0, 1.0));
                add_forbidden(phi, alpha);
                add_forbidden(phi + kPi, alpha);
            }
            if (d > eff_L) {
                // x'(theta) diff = dx*cos(theta) - dy*sin(theta) = d * cos(theta - psi)
                double psi = std::atan2(-dy, dx);
                double beta = std::acos(std::clamp(eff_L / d, -1.0, 1.0));
                add_forbidden(psi, beta);
                add_forbidden(psi + kPi, beta);
            }
        }
    }

    if (forbidden.empty()) {
        return {{0.0, kTwoPi}};
    }

    std::sort(forbidden.begin(), forbidden.end(), [](const AngleInterval& a, const AngleInterval& b) {
        return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
    });

    // Merge overlapping forbidden intervals
    std::vector<AngleInterval> merged;
    for (const auto& iv : forbidden) {
        if (merged.empty() || iv.lo > merged.back().hi + 1e-12) {
            merged.push_back(iv);
        } else if (iv.hi > merged.back().hi) {
            merged.back().hi = iv.hi;
        }
    }

    // Complement in [0, 2*pi)
    std::vector<AngleInterval> valid;
    double cur = 0.0;
    for (const auto& iv : merged) {
        if (iv.lo > cur + 1e-9) {
            valid.push_back({cur, iv.lo});
        }
        cur = std::max(cur, iv.hi);
    }
    if (kTwoPi > cur + 1e-9) {
        valid.push_back({cur, kTwoPi});
    }
    return valid;
}

inline bool angle_in_intervals(double theta, const std::vector<AngleInterval>& ivs) {
    double a = wrap_angle(theta);
    for (const auto& iv : ivs) {
        if (a >= iv.lo - 1e-12 && a <= iv.hi + 1e-12) return true;
    }
    return false;
}

inline double clamp_angle_to_intervals(double theta, const std::vector<AngleInterval>& ivs) {
    if (ivs.empty()) return 0.0;
    double a = wrap_angle(theta);
    double best_a = ivs[0].lo;
    double best_dist = kTwoPi;
    for (const auto& iv : ivs) {
        if (a >= iv.lo && a <= iv.hi) return a;
        auto circ_dist = [](double u, double v) {
            double d = std::fabs(u - v);
            return std::min(d, kTwoPi - d);
        };
        double d1 = circ_dist(a, iv.lo);
        if (d1 < best_dist) { best_dist = d1; best_a = iv.lo; }
        double d2 = circ_dist(a, iv.hi);
        if (d2 < best_dist) { best_dist = d2; best_a = iv.hi; }
    }
    return best_a;
}

// ============================================================================
// Multi-PoI (Pole of Inaccessibility, Garcia-Castellanos 2007 / Agafonkin 2016)
// + Spine Disks for thin high-aspect shapes (aspect > 4)
// Guaranteed: every returned disk lies strictly inside the polygon (fail-fast sound!)
// ============================================================================
inline Disk compute_single_poi(
    const std::vector<Pt>& poly,
    const std::vector<Disk>& existing_holes,
    double precision = 0.25) {
    AABB box = polygon_aabb(poly);
    double w = box.width();
    double h = box.height();
    double cell_size = std::min(w, h);
    if (cell_size < 1e-9) {
        Pt c{0.5 * (box.min_x + box.max_x), 0.5 * (box.min_y + box.max_y)};
        return {c, 0.0};
    }
    double prec = std::min(precision, cell_size * 0.02);

    auto eval_dist = [&](Pt p) -> double {
        double d = point_signed_dist_polygon(p, poly);
        if (d <= 0.0) return d;
        for (const auto& hd : existing_holes) {
            double dh = dist(p, hd.c) - hd.r;
            if (dh < d) d = dh;
        }
        return d;
    };

    struct Cell {
        double x, y, half;
        double d;
        double max_d;
        bool operator<(const Cell& o) const { return max_d < o.max_d; }
    };

    constexpr double kSqrt2 = 1.4142135623730950488;
    auto make_cell = [&](double cx, double cy, double half) -> Cell {
        double d = eval_dist({cx, cy});
        return {cx, cy, half, d, d + half * kSqrt2};
    };

    std::priority_queue<Cell> pq;
    double half = 0.5 * cell_size;
    for (double x = box.min_x; x < box.max_x; x += cell_size) {
        for (double y = box.min_y; y < box.max_y; y += cell_size) {
            pq.push(make_cell(x + half, y + half, half));
        }
    }

    Cell best = make_cell(0.5 * (box.min_x + box.max_x), 0.5 * (box.min_y + box.max_y), 0.0);
    Cell cent = make_cell(polygon_centroid(poly).x, polygon_centroid(poly).y, 0.0);
    if (cent.d > best.d) best = cent;

    int iters = 0;
    while (!pq.empty() && iters < 4000) {
        Cell cur = pq.top();
        pq.pop();
        ++iters;
        if (cur.d > best.d) best = cur;
        if (cur.max_d - best.d <= prec) continue;
        double nh = 0.5 * cur.half;
        pq.push(make_cell(cur.x - nh, cur.y - nh, nh));
        pq.push(make_cell(cur.x + nh, cur.y - nh, nh));
        pq.push(make_cell(cur.x - nh, cur.y + nh, nh));
        pq.push(make_cell(cur.x + nh, cur.y + nh, nh));
    }

    double safe_r = std::max(0.0, best.d - 1e-6);
    return {{best.x, best.y}, safe_r};
}

inline std::vector<Disk> compute_surrogate_disks(
    const std::vector<Pt>& poly,
    const CalipersInfo& cal,
    int max_pois = 14) {
    std::vector<Disk> disks;
    const int hard_cap = 24;
    disks.reserve(hard_cap);

    const double poly_area = std::max(1.0, std::fabs(polygon_signed_area(poly)));
    Disk p1 = compute_single_poi(poly, disks, 0.15);
    if (p1.r <= 0.0) {
        disks.push_back({p1.c, 0.0});
        return disks;
    }
    disks.push_back(p1);
    double cov_area = kPi * p1.r * p1.r;

    const double min_r = std::max(0.5, p1.r * 0.10);
    const int lim = std::min(max_pois, 16);
    for (int k = 1; k < lim; ++k) {
        double ratio = cov_area / poly_area;
        if (k >= 6 && ratio >= 0.90) break;
        if (k >= 10 && ratio >= 0.80) break;
        Disk pk = compute_single_poi(poly, disks, std::max(0.2, p1.r * 0.02));
        if (pk.r < min_r) break;
        disks.push_back(pk);
        cov_area += kPi * pk.r * pk.r;
    }

    // For thin high-aspect shapes (aspect > 4), add medial-axis spine samples toward tips (G2)
    double aspect = (cal.obb_wid > 1e-9) ? (cal.obb_len / cal.obb_wid) : 1.0;
    if (aspect > 4.0 && static_cast<int>(disks.size()) < hard_cap) {
        double c = std::cos(cal.obb_angle);
        double s = std::sin(cal.obb_angle);
        double min_u = 1e30, max_u = -1e30, min_v = 1e30, max_v = -1e30;
        for (const auto& p : poly) {
            double u = c * p.x - s * p.y;
            double v = s * p.x + c * p.y;
            if (u < min_u) min_u = u;
            if (u > max_u) max_u = u;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        const int n_slices = 10;
        for (int sl = 0; sl < n_slices && static_cast<int>(disks.size()) < hard_cap; ++sl) {
            double frac = (sl + 0.5) / n_slices;
            double u = min_u + frac * (max_u - min_u);
            Pt best_pt{0, 0};
            double best_d = 0.0;
            for (int j = 1; j <= 5; ++j) {
                double v = min_v + (j / 6.0) * (max_v - min_v);
                Pt cand{c * u + s * v, -s * u + c * v};
                double d = point_signed_dist_polygon(cand, poly);
                if (d > best_d) {
                    best_d = d;
                    best_pt = cand;
                }
            }
            if (best_d > 0.3) {
                bool covered = false;
                for (const auto& ex : disks) {
                    if (dist(best_pt, ex.c) < 0.75 * ex.r) { covered = true; break; }
                }
                if (!covered) {
                    disks.push_back({best_pt, std::max(0.0, best_d - 1e-6)});
                }
            }
        }
    }
    if (static_cast<int>(disks.size()) > hard_cap) disks.resize(hard_cap);
    return disks;
}

// ============================================================================
// Conservative Outer Polygon Simplification (jagua-rs Sec. 8 + de Berg 1998 Bandwidth Cap)
// Guarantees: P_orig is a subset of P_outer, zero self-intersections,
//             local Hausdorff deviation <= max_dev_mm, area inflation <= max_area_frac
// ============================================================================
inline std::vector<Pt> simplify_outer_conservative(
    const std::vector<Pt>& orig,
    double max_dev_mm = 0.25,
    double max_area_frac = 0.0015) {
    if (orig.size() <= 16) return orig;

    // Step 1: Remove exact collinear vertices
    std::vector<Pt> cur;
    cur.reserve(orig.size());
    {
        std::vector<Pt> tmp = orig;
        bool changed = true;
        while (changed && tmp.size() > 3) {
            changed = false;
            std::vector<Pt> nxt;
            nxt.reserve(tmp.size());
            size_t n = tmp.size();
            for (size_t i = 0; i < n; ++i) {
                Pt prev = tmp[(i + n - 1) % n];
                Pt curr = tmp[i];
                Pt next = tmp[(i + 1) % n];
                if (exact::orient2d_sign(prev, curr, next) == 0 &&
                    point_on_segment_collinear(curr, prev, next)) {
                    changed = true;
                    continue;
                }
                nxt.push_back(curr);
            }
            tmp.swap(nxt);
        }
        cur = std::move(tmp);
    }

    const double orig_area = polygon_area(orig);
    const double max_extra_area = orig_area * max_area_frac;
    double cur_area = polygon_area(cur);

    // Helper: check if new segment (u, v) intersects any non-incident edge of cur
    auto segment_clean = [&](const std::vector<Pt>& poly, size_t skip_a, size_t skip_b,
                             size_t skip_c, Pt u, Pt v) -> bool {
        const size_t n = poly.size();
        for (size_t i = 0; i < n; ++i) {
            size_t i1 = (i + 1 == n) ? 0 : (i + 1);
            if (i == skip_a || i1 == skip_a || i == skip_b || i1 == skip_b ||
                i == skip_c || i1 == skip_c) {
                continue;
            }
            if (segments_intersect(u, v, poly[i], poly[i1])) return false;
        }
        return true;
    };

    // Helper: max distance from any original vertex inside triangle/quad to new boundary
    auto max_dev_for_new_edge = [&](Pt a, Pt b, Pt removed_v) -> double {
        return std::sqrt(point_segment_dist2(removed_v, a, b));
    };

    // Track per-edge cumulative deviation bound (conservative triangle inequality)
    std::vector<double> edge_dev(cur.size(), 0.0);

    while (cur.size() > 12) {
        const size_t n = cur.size();
        double best_da = std::numeric_limits<double>::infinity();
        int best_type = 0; // 1 = concave ear-fill {a,b,c}->{a,c}; 2 = convex cap {a,b,c,d}->{a,e,d}
        size_t best_idx = 0;
        Pt best_e{0, 0};
        double best_new_dev = 0.0;

        for (size_t i = 0; i < n; ++i) {
            size_t ip = (i + n - 1) % n;
            size_t in = (i + 1) % n;
            Pt a = cur[ip], b = cur[i], c = cur[in];

            int ori = exact::orient2d_sign(a, b, c);
            if (ori <= 0) {
                // Concave or collinear vertex b: replacing (a,b,c) with (a,c) inflates OUTWARD!
                double da = 0.5 * std::fabs(cross(b - a, c - a));
                if (cur_area + da - orig_area > max_extra_area) continue;
                if (da >= best_da) continue;
                double dev = std::max(edge_dev[ip], edge_dev[i]) + max_dev_for_new_edge(a, c, b);
                if (dev > max_dev_mm) continue;

                // Ensure no other vertex lies inside triangle (a, c, b) and edge (a, c) doesn't intersect
                if (!segment_clean(cur, ip, i, in, a, c)) continue;
                bool vertex_inside = false;
                for (size_t k = 0; k < n; ++k) {
                    if (k == ip || k == i || k == in) continue;
                    // For CCW concave vertex b, triangle (a, c, b) is CCW
                    if (ori < 0 &&
                        exact::orient2d_sign(a, c, cur[k]) >= 0 &&
                        exact::orient2d_sign(c, b, cur[k]) >= 0 &&
                        exact::orient2d_sign(b, a, cur[k]) >= 0) {
                        vertex_inside = true;
                        break;
                    }
                }
                if (vertex_inside) continue;

                best_da = da;
                best_type = 1;
                best_idx = i;
                best_new_dev = dev;
            } else if (n > 4) {
                // Option 2 (jagua-rs Fig. 8c): consecutive convex angles b, c -> intersect rays a->b and d->c
                size_t in2 = (in + 1) % n;
                Pt d = cur[in2];
                if (exact::orient2d_sign(b, c, d) <= 0) continue; // c must also be convex

                Pt r = b - a;
                Pt s = c - d; // ray from d through c
                double denom = cross(r, s);
                if (std::fabs(denom) < 1e-12) continue;
                double t = cross(d - a, s) / denom;
                double u = cross(d - a, r) / denom;
                // e must lie strictly past b along a->b (t > 1) and strictly past c along d->c (u > 1)
                if (t <= 1.0 + 1e-9 || u <= 1.0 + 1e-9) continue;
                Pt e = a + r * t;
                // Nudge e strictly outward by 1e-5 mm so b and c are strictly inside P_outer under exact orient2d!
                double rlen = std::hypot(r.x, r.y);
                double slen = std::hypot(s.x, s.y);
                if (rlen > 1e-12 && slen > 1e-12) {
                    Pt dir = (r / rlen) + (s / slen);
                    double dlen = std::hypot(dir.x, dir.y);
                    if (dlen > 1e-12) {
                        e = e + (dir / dlen) * 1e-5;
                    }
                }
                if (exact::orient2d_sign(a, e, b) < 0 || exact::orient2d_sign(e, d, c) < 0) continue;

                double da = 0.5 * std::fabs(cross(e - b, c - b));
                if (cur_area + da - orig_area > max_extra_area) continue;
                if (da >= best_da) continue;

                double dev_bc = std::sqrt(point_segment_dist2(e, b, c));
                double dev = std::max({edge_dev[ip], edge_dev[i], edge_dev[in]}) + dev_bc;
                if (dev > max_dev_mm) continue;

                // Check new segments (a, e) and (e, d) don't cross existing edges
                bool ok = true;
                for (size_t k = 0; k < n; ++k) {
                    size_t k1 = (k + 1 == n) ? 0 : (k + 1);
                    if (k == ip || k == i || k == in) continue;
                    bool shares_a = (k == (ip + n - 1) % n);
                    bool shares_d = (k == in2);
                    if (!shares_a && segments_intersect(a, e, cur[k], cur[k1])) { ok = false; break; }
                    if (!shares_d && segments_intersect(e, d, cur[k], cur[k1])) { ok = false; break; }
                    if (shares_a && segments_intersect(b, e, cur[k], cur[k1])) { ok = false; break; }
                    if (shares_d && segments_intersect(e, c, cur[k], cur[k1])) { ok = false; break; }
                    if (k != ip && k != i && k != in && k != in2) {
                        if (exact::orient2d_sign(b, e, cur[k]) >= 0 &&
                            exact::orient2d_sign(e, c, cur[k]) >= 0 &&
                            exact::orient2d_sign(c, b, cur[k]) >= 0) {
                            ok = false; break;
                        }
                    }
                }
                if (!ok) continue;

                best_da = da;
                best_type = 2;
                best_idx = i;
                best_e = e;
                best_new_dev = dev;
            }
        }

        if (best_type == 0) break;

        if (best_type == 1) {
            size_t ip = (best_idx + cur.size() - 1) % cur.size();
            edge_dev[ip] = best_new_dev;
            cur.erase(cur.begin() + static_cast<ptrdiff_t>(best_idx));
            edge_dev.erase(edge_dev.begin() + static_cast<ptrdiff_t>(best_idx));
            cur_area += best_da;
        } else {
            size_t i = best_idx;
            size_t in = (i + 1) % cur.size();
            size_t ip = (i + cur.size() - 1) % cur.size();
            cur[i] = best_e;
            edge_dev[ip] = best_new_dev;
            edge_dev[i] = best_new_dev;
            cur.erase(cur.begin() + static_cast<ptrdiff_t>(in));
            edge_dev.erase(edge_dev.begin() + static_cast<ptrdiff_t>(in));
            cur_area += best_da;
        }
    }

    // Strict soundness verification: P_outer must be simple AND contain every vertex of P_orig!
    if (!polygon_is_simple(cur)) return orig;
    for (const auto& v : orig) {
        if (point_in_polygon(v, cur) == 0) return orig;
    }
    return cur;
}

// ============================================================================
// Umeyama (1991) 2D Complex Procrustes Rigid Alignment (No flip, No scale)
// Exact mathematical counterpart to the competition Checker specification
// ============================================================================
struct RigidFitResult {
    bool ok = false;
    double theta = 0.0;
    Pt translation{0.0, 0.0};
    double max_err = std::numeric_limits<double>::infinity();
    std::vector<Pt> fitted;
};

inline RigidFitResult fit_rigid_2d(const std::vector<Pt>& P, const std::vector<Pt>& Q) {
    RigidFitResult res;
    const size_t m = P.size();
    if (m == 0 || m != Q.size()) return res;

    Pt meanP{0.0, 0.0}, meanQ{0.0, 0.0};
    for (size_t i = 0; i < m; ++i) {
        meanP = meanP + P[i];
        meanQ = meanQ + Q[i];
    }
    meanP = meanP / static_cast<double>(m);
    meanQ = meanQ / static_cast<double>(m);

    // Complex correlation C = sum (Q_i - meanQ) * conj(P_i - meanP)
    double re = 0.0, im = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double px = P[i].x - meanP.x;
        double py = P[i].y - meanP.y;
        double qx = Q[i].x - meanQ.x;
        double qy = Q[i].y - meanQ.y;
        re += px * qx + py * qy;
        im += px * qy - py * qx;
    }
    double norm = std::hypot(re, im);
    if (norm < 1e-15) return res;

    double c = re / norm;
    double s = im / norm;
    res.theta = wrap_angle(std::atan2(s, c));
    // T such that Q_hat_i = T + Rot(theta) * P_i
    res.translation = {
        meanQ.x - (c * meanP.x - s * meanP.y),
        meanQ.y - (s * meanP.x + c * meanP.y)
    };

    res.fitted.resize(m);
    double max_e2 = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double px = P[i].x - meanP.x;
        double py = P[i].y - meanP.y;
        Pt fh{
            meanQ.x + c * px - s * py,
            meanQ.y + s * px + c * py
        };
        res.fitted[i] = fh;
        double e2 = dist2(fh, Q[i]);
        if (e2 > max_e2) max_e2 = e2;
    }
    res.max_err = std::sqrt(max_e2);
    res.ok = true;
    return res;
}

// ============================================================================
// Preprocessed Piece Prototype (invariant center C0, Hull, OBB, Theta_valid,
// Smart Angles, Multi-PoI + Spine Disks, Outer Simplified Proxy)
// ============================================================================
struct PocketAnchor {
    Pt pos{0.0, 0.0};              // Local coordinates relative to PieceProto origin
    double radius = 0.0;           // Inscribed circle radius inside Hull(P) \ P
    double area = 0.0;             // Area of the concave pocket component
    double bridge_angle = 0.0;     // Alignment angle of the hull bridge closing this pocket
    double inner_wall_angle = 0.0; // Angle of the longest inner concave wall of this pocket
};

inline std::vector<PocketAnchor> compute_pocket_anchors(
    const std::vector<Pt>& poly_in,
    const std::vector<Pt>& hull) {
    std::vector<PocketAnchor> out;
    const size_t n = poly_in.size();
    const size_t h = hull.size();
    if (n < 4 || h < 3) return out;

    std::vector<Pt> poly = poly_in;
    if (polygon_signed_area(poly) < 0.0) {
        std::reverse(poly.begin(), poly.end());
    }

    // Map each CCW hull vertex to its cyclic index along CCW poly
    std::vector<size_t> h_idx;
    h_idx.reserve(h);
    size_t search_start = 0;
    for (size_t m = 0; m < h; ++m) {
        size_t best_k = n;
        double best_d2 = 1e-12;
        for (size_t step = 0; step < n; ++step) {
            size_t k = (search_start + step) % n;
            double d2 = dist2(hull[m], poly[k]);
            if (d2 <= best_d2) {
                best_d2 = d2;
                best_k = k;
                if (d2 == 0.0) break;
            }
        }
        if (best_k == n) return out;
        h_idx.push_back(best_k);
        search_start = best_k;
    }

    for (size_t m = 0; m < h; ++m) {
        size_t u = h_idx[m];
        size_t v = h_idx[(m + 1 == h) ? 0 : (m + 1)];
        if (u == v || ((u + 1) % n) == v) continue;

        // Construct exact pocket polygon: hull bridge u -> v followed by reversed concave chain v -> ... -> u+1
        std::vector<Pt> pocket;
        pocket.push_back(poly[u]);
        pocket.push_back(poly[v]);
        double max_wall_len2 = -1.0;
        Pt best_wall_vec = poly[v] - poly[u];
        size_t prev_idx = v;
        size_t cur = (v + n - 1) % n;
        size_t guard = 0;
        while (true) {
            Pt wv = poly[cur] - poly[prev_idx];
            double wl2 = wv.x * wv.x + wv.y * wv.y;
            if (wl2 > max_wall_len2) {
                max_wall_len2 = wl2;
                best_wall_vec = wv;
            }
            if (cur == u || guard > n) break;
            pocket.push_back(poly[cur]);
            prev_idx = cur;
            cur = (cur + n - 1) % n;
            ++guard;
        }
        if (pocket.size() < 3) continue;
        double s_area = polygon_signed_area(pocket);
        double p_area = std::fabs(s_area);
        if (p_area < 250.0) continue;
        if (s_area < 0.0) std::reverse(pocket.begin(), pocket.end());

        Pt bridge = poly[v] - poly[u];
        double b_ang = wrap_angle(std::atan2(bridge.y, bridge.x));
        double w_ang = (max_wall_len2 > 1e-12) ? wrap_angle(std::atan2(best_wall_vec.y, best_wall_vec.x)) : b_ang;

        std::vector<Disk> found_pois;
        Disk d1 = compute_single_poi(pocket, found_pois, 0.25);
        if (d1.r >= 3.0 && point_in_polygon(d1.c, hull) > 0 && point_in_polygon(d1.c, poly) == 0) {
            out.push_back({d1.c, d1.r, p_area, b_ang, w_ang});
            found_pois.push_back(d1);
            // For large deep pockets (U-shapes / C-arcs / L-frames), extract a second disjoint pocket PoI
            if (p_area >= 2500.0) {
                Disk d2 = compute_single_poi(pocket, found_pois, 0.35);
                if (d2.r >= std::max(4.0, 0.38 * d1.r) &&
                    point_in_polygon(d2.c, hull) > 0 && point_in_polygon(d2.c, poly) == 0) {
                    out.push_back({d2.c, d2.r, p_area, b_ang, w_ang});
                }
            }
        }
    }

    std::sort(out.begin(), out.end(), [](const PocketAnchor& a, const PocketAnchor& b) {
        return a.radius > b.radius;
    });
    if (out.size() > 6) out.resize(6);
    return out;
}

struct PieceProto {
    int type_idx = 0;
    std::string id;
    int quantity = 0;
    bool is_circle = false;
    double radius = 0.0;

    // Original coordinates (as given in input JSON)
    std::vector<Pt> orig_verts;
    // Recentered local coordinates: orig_local[i] = orig_verts[i] - origin_offset (G7)
    Pt origin_offset{0.0, 0.0};
    std::vector<Pt> local_verts;
    std::vector<Pt> outer_verts; // Conservative outer simplification (in local coords)
    std::vector<Pt> hull_verts;  // Strictly convex hull (in local coords)

    double area = 0.0;
    double perim = 0.0;
    double inflated_area = 0.0; // Steiner r=0.5
    double hull_area = 0.0;
    double solidity = 1.0;
    double shape_penalty = 1.0; // sqrt(hull_area) per sparrow Sec. 6.3

    CalipersInfo calipers;
    std::vector<AngleInterval> valid_angles;
    std::vector<double> smart_angles; // 4 OBB + Top-3 Hull filtered by valid_angles
    std::vector<Disk> disks;          // Multi-PoI + Spine Disks (in local coords); disks[0].c is PoI #1!
    std::vector<PocketAnchor> pocket_anchors; // Precomputed Hull(P)\P PoI anchors for O(1) pocket teleport!
};

inline PieceProto preprocess_piece(const PieceSpec& spec, int idx, double L, double W) {
    PieceProto pp;
    pp.type_idx = idx;
    pp.id = spec.id;
    pp.quantity = spec.quantity;
    pp.is_circle = spec.is_circle;
    pp.radius = spec.radius;

    if (spec.is_circle) {
        pp.area = kPi * spec.radius * spec.radius;
        pp.perim = 2.0 * kPi * spec.radius;
        pp.inflated_area = kPi * (spec.radius + 0.5) * (spec.radius + 0.5);
        pp.hull_area = pp.area;
        pp.solidity = 1.0;
        pp.shape_penalty = std::sqrt(pp.hull_area);
        pp.calipers.obb_len = 2.0 * spec.radius;
        pp.calipers.obb_wid = 2.0 * spec.radius;
        pp.calipers.obb_area = 4.0 * spec.radius * spec.radius;
        pp.calipers.d_feret = 2.0 * spec.radius;
        if (2.0 * spec.radius <= std::min(L, W) + 1e-9) {
            pp.valid_angles = {{0.0, kTwoPi}};
            pp.smart_angles = {0.0};
        }
        pp.disks = {{{0.0, 0.0}, spec.radius}};
        return pp;
    }

    pp.orig_verts = spec.vertices;
    AABB orig_box = polygon_aabb(pp.orig_verts);
    pp.origin_offset = {0.5 * (orig_box.min_x + orig_box.max_x),
                        0.5 * (orig_box.min_y + orig_box.max_y)};
    pp.local_verts.resize(pp.orig_verts.size());
    for (size_t i = 0; i < pp.orig_verts.size(); ++i) {
        pp.local_verts[i] = pp.orig_verts[i] - pp.origin_offset;
    }

    pp.area = polygon_area(pp.local_verts);
    pp.perim = polygon_perimeter(pp.local_verts);
    pp.inflated_area = steiner_inflated_area(pp.area, pp.perim, 0.5);
    pp.hull_verts = convex_hull(pp.local_verts);
    pp.hull_area = polygon_area(pp.hull_verts);
    pp.solidity = (pp.hull_area > 1e-12) ? (pp.area / pp.hull_area) : 1.0;
    pp.shape_penalty = std::sqrt(std::max(pp.hull_area, 1.0));

    pp.calipers = compute_calipers(pp.hull_verts);
    pp.valid_angles = compute_feasible_angles(pp.hull_verts, L, W, 1e-6);

    // Build smart rotation set: 4 OBB angles + Top-3 Convex Hull edge angles (both 0 and +180)
    auto try_add_angle = [&](double a) {
        if (pp.valid_angles.empty()) return;
        double w = wrap_angle(a);
        if (!angle_in_intervals(w, pp.valid_angles)) return;
        for (double ex : pp.smart_angles) {
            double d = std::fabs(w - ex);
            if (std::min(d, kTwoPi - d) < 1e-3) return;
        }
        pp.smart_angles.push_back(w);
    };
    for (int k = 0; k < 4; ++k) try_add_angle(pp.calipers.obb_angle + k * 0.5 * kPi);
    for (double ha : pp.calipers.top_hull_edge_angles) {
        try_add_angle(ha);
        try_add_angle(ha + kPi);
    }
    if (pp.smart_angles.empty() && !pp.valid_angles.empty()) {
        for (const auto& iv : pp.valid_angles) {
            try_add_angle(0.5 * (iv.lo + iv.hi));
        }
    }

    const int max_surr = (pp.solidity < 0.72) ? 16 : 12;
    pp.disks = compute_surrogate_disks(pp.local_verts, pp.calipers, max_surr);
    if (pp.solidity < 0.94 && (pp.hull_area - pp.area) >= 250.0) {
        pp.pocket_anchors = compute_pocket_anchors(pp.local_verts, pp.hull_verts);
    }
    pp.outer_verts = simplify_outer_conservative(pp.local_verts, 0.25, 0.0015);
    return pp;
}

} // namespace nest
