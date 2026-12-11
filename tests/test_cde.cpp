#include "../src/barrier_vbd.hpp"
#include "../src/cde.hpp"
#include "../src/checker.hpp"
#include "../src/geobandit.hpp"
#include "../src/geom.hpp"
#include "../src/json_io.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace nest;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const std::string& name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << name << "\n";
    }
}

int main() {
    // Build synthetic prototypes: 100x100 square, 200x200 U-shape, radius-30 circle, 40x40 small square
    PieceSpec sq;
    sq.id = "sq"; sq.quantity = 1; sq.is_circle = false;
    sq.vertices = {{0,0}, {100,0}, {100,100}, {0,100}};

    PieceSpec u_shape;
    u_shape.id = "U"; u_shape.quantity = 1; u_shape.is_circle = false;
    // Outer 200x200, inner pocket [40,160] x [40,200] (120mm wide, 160mm deep!)
    u_shape.vertices = {
        {0,0}, {200,0}, {200,200}, {160,200},
        {160,40}, {40,40}, {40,200}, {0,200}
    };

    PieceSpec small_sq;
    small_sq.id = "small"; small_sq.quantity = 1; small_sq.is_circle = false;
    small_sq.vertices = {{0,0}, {40,0}, {40,40}, {0,40}};

    PieceSpec circ;
    circ.id = "C"; circ.quantity = 1; circ.is_circle = true; circ.radius = 30.0;

    std::vector<PieceProto> protos;
    protos.push_back(preprocess_piece(sq, 0, 1000.0, 1000.0));
    protos.push_back(preprocess_piece(u_shape, 1, 1000.0, 1000.0));
    protos.push_back(preprocess_piece(small_sq, 2, 1000.0, 1000.0));
    protos.push_back(preprocess_piece(circ, 3, 1000.0, 1000.0));

    // =========================================================================
    // 1. Flat mode: grazing vs safe, SE(2) push_dir, concave pocket, circles
    // =========================================================================
    {
        CDE cde;
        cde.init(protos, 1000.0, 1000.0, false, false, 1.002);
        EvalBuffer buf;

        // Place sq #0 at center (100, 100) -> [50, 150] x [50, 150]
        int id0 = cde.add_item(0, {100.0, 100.0, 0.0});
        check(id0 == 0, "Flat: add_item returns 0");

        // Prospective sq at (200.5, 100) -> gap = 0.5 < 1.002 -> NOT feasible!
        check(!cde.is_feasible(0, {200.5, 100.0, 0.0}, -1, buf),
              "Flat: polygon gap 0.5mm detected as collision");

        // Query collisions and verify push_dir points in +X (away from item 0)
        std::vector<CDE::NeighborHit> hits;
        cde.query_collisions(0, {200.5, 100.0, 0.0}, -1, buf, hits);
        check(hits.size() == 1 && hits[0].other_id == 0, "Flat: query_collisions finds 1 hit");
        check(hits[0].info.has_normal && hits[0].info.push_dir.x > 0.99 &&
                  std::fabs(hits[0].info.push_dir.y) < 1e-6,
              "Flat: SE(2) push_dir points +X away from obstacle");

        // Prospective sq at (201.01, 100) -> gap = 1.01 > 1.002 -> feasible!
        check(cde.is_feasible(0, {201.01, 100.0, 0.0}, -1, buf),
              "Flat: polygon gap 1.01mm is feasible");

        // Out-of-bounds test (min_x = 0.0 < bound_margin=2e-5)
        check(!cde.is_feasible(0, {49.9, 100.0, 0.0}, -1, buf),
              "Flat: out-of-bounds rejected");

        // Concave U-shape at (500, 500) -> spans [400, 600] x [400, 600], pocket [440,560] x [440,600]
        int idU = cde.add_item(1, {500.0, 500.0, 0.0});
        (void)idU;
        // Small 40x40 square centered inside pocket at (500, 500) -> [480,520] x [480,520] -> clearance 40mm!
        check(cde.is_feasible(2, {500.0, 500.0, 0.0}, -1, buf),
              "Flat: small square nested cleanly inside U-shape concave pocket");
        // Small square grazing U-shape bottom wall at y=460.5 ([440.5, 480.5]) -> gap 0.5mm -> collision!
        check(!cde.is_feasible(2, {500.0, 460.5, 0.0}, -1, buf),
              "Flat: small square grazing U-shape pocket floor detected");
        // Complete inclusion inside U-shape bottom bar (y=420, centered at 500,420)
        check(!cde.is_feasible(2, {500.0, 420.0, 0.0}, -1, buf),
              "Flat: overlap with U-shape solid bar detected");

        // Circle-Circle and Circle-Polygon
        int idC = cde.add_item(3, {800.0, 500.0, 0.0}); // r=30 -> [770,830]
        (void)idC;
        check(!cde.is_feasible(3, {860.8, 500.0, 0.0}, -1, buf),
              "Flat: circle-circle gap 0.8mm detected");
        check(cde.is_feasible(3, {861.1, 500.0, 0.0}, -1, buf),
              "Flat: circle-circle gap 1.1mm feasible");
        // Square [669.5, 769.5] near circle [770, 830] -> gap 0.5mm -> collision
        check(!cde.is_feasible(0, {719.5, 500.0, 0.0}, -1, buf),
              "Flat: circle-polygon gap 0.5mm detected");
        check(cde.is_feasible(0, {718.9, 500.0, 0.0}, -1, buf),
              "Flat: circle-polygon gap 1.1mm feasible");
    }

    // =========================================================================
    // 2. Periodic mode: non-multiple circumference L = 650.0, wrap-around seam!
    // =========================================================================
    {
        CDE cde;
        cde.init(protos, 650.0, 1000.0, true, false, 1.002);
        EvalBuffer buf;

        // Place sq at x = 600 -> spans [550, 650] (right edge exactly on seam x = 650 == 0!)
        int id0 = cde.add_item(0, {600.0, 500.0, 0.0});
        check(id0 == 0, "Periodic: add_item near seam");

        // Prospective sq at x = 50.5 -> spans [0.5, 100.5] -> gap across seam to [550, 650] is 0.5mm!
        check(!cde.is_feasible(0, {50.5, 500.0, 0.0}, -1, buf),
              "Periodic: seam wrap-around collision (gap 0.5mm on L=650) detected");

        // Verify push_dir pushes prospective item in +X away from seam!
        std::vector<CDE::NeighborHit> hits;
        cde.query_collisions(0, {50.5, 500.0, 0.0}, -1, buf, hits);
        check(hits.size() == 1 && hits[0].other_id == 0 &&
                  hits[0].info.has_normal && hits[0].info.push_dir.x > 0.99,
              "Periodic: seam push_dir points +X across wrap boundary");

        // Prospective sq at x = 51.1 -> spans [1.1, 101.1] -> gap across seam is 1.1mm -> feasible!
        check(cde.is_feasible(0, {51.1, 500.0, 0.0}, -1, buf),
              "Periodic: seam wrap-around safe gap 1.1mm feasible");

        // Add second item at x = 55.0 (5mm across seam from id0), test radius query across seam!
        int id1 = cde.add_item(0, {55.0, 500.0, 0.0});
        std::vector<int> nbrs;
        cde.query_neighbors_within_radius(id1, 20.0, buf, nbrs);
        check(nbrs.size() == 1 && nbrs[0] == id0,
              "Periodic: query_neighbors_within_radius finds neighbor across seam");

        // Self-wrap guard G5: shrink circumference to L = 100.5 -> sq width 100 > L - 1.002 = 99.498 -> rejected!
        CDE cde_tight;
        cde_tight.init(protos, 100.5, 1000.0, true, false, 1.002);
        check(!cde_tight.is_feasible(0, {50.0, 500.0, 0.0}, -1, buf),
              "Periodic: self-wrap guard (G5) rejects item wider than L - g_eff");
    }

    // =========================================================================
    // 3. Stress 256-vertex EdgeBlock + Outer soundness + Speed bench on real file
    // =========================================================================
    {
        ProblemInput st1 = load_problem_file("tests/stress_cases/stress_01_circles_256v.json");
        std::vector<PieceProto> st_protos;
        for (size_t i = 0; i < st1.pieces.size(); ++i) {
            st_protos.push_back(preprocess_piece(st1.pieces[i], static_cast<int>(i), st1.L, st1.W));
        }
        CDE cde_outer, cde_exact;
        cde_outer.init(st_protos, st1.L, st1.W, false, true, 1.002);
        cde_exact.init(st_protos, st1.L, st1.W, false, false, 1.002);
        cde_outer.add_item(0, {500.0, 500.0, 0.3});
        cde_exact.add_item(0, {500.0, 500.0, 0.3});

        EvalBuffer buf_o, buf_e;
        int false_safe = 0;
        for (int k = 0; k < 200; ++k) {
            double x = 200.0 + (k % 20) * 35.0;
            double y = 200.0 + (k / 20) * 60.0;
            Transform2D tf{x, y, 0.1 * k};
            bool ok_outer = cde_outer.is_feasible(1, tf, -1, buf_o);
            bool ok_exact = cde_exact.is_feasible(1, tf, -1, buf_e);
            // Soundness: outer feasible MUST imply exact feasible!
            if (ok_outer && !ok_exact) ++false_safe;
        }
        check(false_safe == 0, "Stress 256v: outer simplification is 100% conservative (0 false-safe)");
    }

    // =========================================================================
    // 4. Speed benchmark: 10,000 is_feasible + 2,000 evaluate_move_loss on set_000000
    // =========================================================================
    {
        const std::string train0 =
            "/home/tan_tai/.gemini/antigravity/brain/bffc2874-5e15-4b1b-a43f-7f8fc37eaa49/scratch/ITHackathon/train/set_000000.json";
        ProblemInput prob = load_problem_file(train0);
        std::vector<PieceProto> pps;
        for (size_t i = 0; i < prob.pieces.size(); ++i) {
            pps.push_back(preprocess_piece(prob.pieces[i], static_cast<int>(i), prob.L, prob.W));
        }
        CDE cde;
        cde.init(pps, prob.L, prob.W, false, true, 1.002);
        EvalBuffer buf;
        // Scatter 400 items across [0, 6000] x [0, 1500]
        uint64_t rng = 123456789ULL;
        auto next_u01 = [&]() {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return (rng & 0xFFFFFFFFULL) / 4294967296.0;
        };
        for (int i = 0; i < 400; ++i) {
            int tid = i % static_cast<int>(pps.size());
            Transform2D tf{300.0 + next_u01() * 5400.0, 200.0 + next_u01() * 1100.0, next_u01() * kTwoPi};
            cde.clamp_to_container(tid, tf, buf.item);
            cde.add_item(tid, tf);
        }

        auto t0 = std::chrono::steady_clock::now();
        int feas_cnt = 0;
        for (int q = 0; q < 10000; ++q) {
            int tid = q % static_cast<int>(pps.size());
            Transform2D tf{300.0 + next_u01() * 5400.0, 200.0 + next_u01() * 1100.0, next_u01() * kTwoPi};
            if (cde.is_feasible(tid, tf, -1, buf)) ++feas_cnt;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms_feas = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<double> empty_w;
        double sum_loss = 0.0;
        for (int q = 0; q < 2000; ++q) {
            int id = q % 400;
            Transform2D tf = cde.items[id].tf;
            tf.x += (next_u01() - 0.5) * 80.0;
            tf.y += (next_u01() - 0.5) * 80.0;
            tf.theta += (next_u01() - 0.5) * 0.2;
            double l = cde.evaluate_move_loss(id, tf, buf, empty_w, 0);
            if (std::isfinite(l)) sum_loss += l;
        }
        auto t2 = std::chrono::steady_clock::now();
        double ms_loss = std::chrono::duration<double, std::milli>(t2 - t1).count();

        std::cout << "[BENCH] 400-item sheet: 10,000 is_feasible in " << ms_feas << " ms ("
                  << static_cast<int>(10000.0 / (ms_feas * 1e-3)) << " q/s, feas=" << feas_cnt << ")\n";
        std::cout << "[BENCH] 400-item sheet:  2,000 evaluate_move_loss in " << ms_loss << " ms ("
                  << static_cast<int>(2000.0 / (ms_loss * 1e-3)) << " q/s, sum_loss=" << sum_loss << ")\n";
        check(ms_feas < 2000.0, "Speed: 10,000 is_feasible < 2000 ms");
    }

    // =========================================================================
    // 5. Frieze-Group p2 (180-deg half-turn SO(2), zero mirroring) exact tests
    // =========================================================================
    {
        ProblemInput prob;
        prob.L = 2000.0; prob.W = 200.0;
        PieceSpec rect;
        rect.id = "LONG"; rect.quantity = 1; rect.is_circle = false;
        // 120 x 40 rectangle centered at (0, 0) after preprocessing
        rect.vertices = {{0, 0}, {120, 0}, {120, 40}, {0, 40}};
        prob.pieces.push_back(rect);
        std::vector<PieceProto> pps;
        pps.push_back(preprocess_piece(prob.pieces[0], 0, prob.L, prob.W));

        // Half-pitch dx = 100 < width 120! Illegal in p1, LEGAL in p2 if placed away from y = W/2 = 100!
        CDE p1_cde, p2_cde;
        p1_cde.init(pps, 100.0, 200.0, true, false, 1.002, false);
        p2_cde.init(pps, 100.0, 200.0, true, false, 1.002, true);
        EvalBuffer eb;

        // Placed near top wall (y = 170 => y in [150, 190], half-turn image in [10, 50] => disjoint!)
        Transform2D top_tf{50.0, 170.0, 0.0};
        check(!p1_cde.is_feasible(0, top_tf, -1, eb), "p1 rejects 120mm piece in dx=100mm");
        check(p2_cde.is_feasible(0, top_tf, -1, eb), "p2 ALLOWS 120mm piece in dx=100mm via top/bottom alternating lanes!");

        // Placed right on the half-turn center (0, 100) => collides with OWN 180-deg image sigma_0!
        Transform2D center_seam{0.0, 100.0, 0.0};
        check(!p2_cde.is_feasible(0, center_seam, -1, eb), "p2 catches self-collision at half-turn center (0, W/2)");

        // Add piece at (50, 170) to p2_cde; now test another piece near bottom-right (50, 30) which collides with
        // Tile +1 half-turn image of piece 0 at (200 - 50, 200 - 170) = (150, 30) vs Tile -1 at (-50, 30)!
        // Wait: at (50, 30), its x is [-10, 110], while Tile -1 of item 0 has x in [-110, 10] => OVERLAP on [-10, 10]!
        p2_cde.add_item(0, top_tf);
        Transform2D bot_collide{50.0, 30.0, 0.0};
        check(!p2_cde.is_feasible(0, bot_collide, -1, eb), "p2 catches cross-seam collision with Tile -1/+1 half-turn neighbor");

        // Verify unrolling 6 alternating p2 tiles (m=0..5) onto flat sheet has ZERO collisions!
        CDE flat_chk;
        flat_chk.init(pps, 2000.0, 200.0, false, false, 1.002, false);
        bool unroll_ok = true;
        for (int m = 0; m < 6; ++m) {
            Transform2D tf;
            if (m % 2 == 0) {
                int q = m / 2;
                tf = {top_tf.x + 2.0 * q * 100.0 + 100.0, top_tf.y, top_tf.theta};
            } else {
                int q = m / 2;
                tf = {2.0 * (q + 1) * 100.0 - top_tf.x + 100.0, 200.0 - top_tf.y, wrap_angle(top_tf.theta + kPi)};
            }
            if (!flat_chk.is_feasible(0, tf, -1, eb)) { unroll_ok = false; break; }
            flat_chk.add_item(0, tf);
        }
        check(unroll_ok, "p2 6-tile alternating SO(2) unroll has 0 collisions on flat sheet!");
    }

    // =========================================================================
    // 6. 2D Rigid Barrier-VBD Simultaneous Compaction + Zero-Violation Proof
    // =========================================================================
    {
        ProblemInput prob;
        prob.L = 1500.0; prob.W = 300.0;
        PieceSpec tri;
        tri.id = "TRI"; tri.quantity = 6; tri.is_circle = false;
        tri.vertices = {{0, 0}, {120, 0}, {40, 95}};
        PieceSpec circ;
        circ.id = "CIRC"; circ.quantity = 2; circ.is_circle = true;
        circ.radius = 35.0;
        prob.pieces.push_back(tri);
        prob.pieces.push_back(circ);

        std::vector<PieceProto> pps;
        pps.push_back(preprocess_piece(prob.pieces[0], 0, prob.L, prob.W));
        pps.push_back(preprocess_piece(prob.pieces[1], 1, prob.L, prob.W));

        CDE vbd_cde;
        vbd_cde.init(pps, prob.L, prob.W, false, false, 1.002, false);
        // Place loosely spaced tilted triangles and circles across [100, 1250]
        vbd_cde.add_item(0, {140.0, 90.0, 0.18});
        vbd_cde.add_item(0, {320.0, 195.0, kPi - 0.14});
        vbd_cde.add_item(0, {520.0, 95.0, 0.12});
        vbd_cde.add_item(0, {720.0, 190.0, kPi + 0.15});
        vbd_cde.add_item(0, {920.0, 95.0, -0.10});
        vbd_cde.add_item(0, {1120.0, 195.0, kPi});
        vbd_cde.add_item(1, {435.0, 240.0, 0.0});
        vbd_cde.add_item(1, {830.0, 235.0, 0.0});

        {
            EvalBuffer init_eb;
            bool init_feas = true;
            for (int i = 0; i < static_cast<int>(vbd_cde.items.size()); ++i) {
                if (!vbd_cde.is_feasible(vbd_cde.items[i].type_idx, vbd_cde.items[i].tf, i, init_eb)) init_feas = false;
            }
            check(init_feas, "Barrier-VBD initial 8-body layout is strictly feasible");
        }

        BarrierVBDConfig vcfg;
        vcfg.num_passes = 14;
        vcfg.d_hat_init = 3.5;
        vcfg.d_hat_final = 0.40;
        vcfg.time_budget_ms = 200.0;
        auto t0 = std::chrono::steady_clock::now();
        auto vstats = barrier_vbd_compact(vbd_cde, vcfg);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::cout << "[BENCH] Barrier-VBD 8-body compaction: " << vstats.initial_max_x
                  << " -> " << vstats.final_max_x << " mm (saved "
                  << (vstats.initial_max_x - vstats.final_max_x) << " mm in " << ms << " ms, moves="
                  << vstats.accepted_moves << ")\n";
        check(vstats.final_max_x < vstats.initial_max_x - 80.0, "Barrier-VBD compacts max_x by > 80 mm");
        check(ms < 150.0, "Barrier-VBD completes fast (< 150 ms)");

        // Independently verify final layout via strict official checker!
        SolutionOutput sol;
        for (const auto& it : vbd_cde.items) {
            if (!it.active) continue;
            PlacementOut po;
            po.set_id = 0;
            po.piece_id = prob.pieces[it.type_idx].id;
            if (it.is_circle) {
                po.is_circle = true;
                po.center = {it.tf.x, it.tf.y};
            } else {
                po.is_circle = false;
                po.vertices = it.verts;
            }
            sol.placements.push_back(std::move(po));
        }
        CheckResult cr = verify_solution(prob, sol, CheckOptions::official());
        check(cr.valid && cr.errors.empty(), "Barrier-VBD output passes strict official checker (0 errors)");
        check(cr.min_gap_observed >= 1.0 - 1e-6, "Barrier-VBD preserves min_gap >= 1.000 mm strictly");
    }

    // =========================================================================
    // 7. GeoBandit-LNS (d-LinTS) Contextual Arm Convergence Test
    // =========================================================================
    {
        struct MiniRNG {
            uint64_t s = 0x123456789ABCDEFULL;
            double uniform(double a, double b) {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                double u = static_cast<double>((s * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
                return a + (b - a) * u;
            }
        } mrng;

        GeoBanditLNS bandit;
        std::array<bool, GeoBanditLNS::kArms> all_ok = {true, true, true, true};
        std::array<double, GeoBanditLNS::kDim> ctxA = {1, 0.9, 0.8, 0.1, 0.2, 0, 0, 0, 0.9, 0.1};
        std::array<double, GeoBanditLNS::kDim> ctxB = {1, 0.1, 0.2, 0.9, 0.8, 1, 1, 1, 0.1, 0.9};

        // Train 60 online steps: Arm 2 wins on ctxA, Arm 1 wins on ctxB
        for (int t = 0; t < 60; ++t) {
            bool isA = (t % 2 == 0);
            const auto& ctx = isA ? ctxA : ctxB;
            int a = bandit.select_arm(ctx, mrng, all_ok);
            double r = isA ? (a == 2 ? 1.8 : 0.1) : (a == 1 ? 1.8 : 0.1);
            bandit.update(a, ctx, r);
        }
        int hitsA = 0, hitsB = 0;
        for (int t = 0; t < 30; ++t) {
            if (bandit.select_arm(ctxA, mrng, all_ok) == 2) hitsA++;
            if (bandit.select_arm(ctxB, mrng, all_ok) == 1) hitsB++;
        }
        check(hitsA >= 24 && hitsB >= 24, "GeoBandit-LNS d-LinTS learns distinct contextual best arms (>=80% acc)");
    }

    // =========================================================================
    // 8. FriezeCascade-MoldCap Primitives: PocketAnchor, Multi-Period Shingling, Ghost Mold
    // =========================================================================
    {
        // 8a. Convex-Deficiency PocketAnchor on U-shape (120x160 pocket => PoI radius ~ 60 mm!)
        const auto& u_pp = protos[1];
        check(!u_pp.pocket_anchors.empty(), "U-shape extracts >= 1 Convex-Deficiency PocketAnchor");
        if (!u_pp.pocket_anchors.empty()) {
            Pt p = u_pp.pocket_anchors[0].pos;
            check(u_pp.pocket_anchors[0].radius >= 45.0, "U-shape PocketAnchor PoI radius >= 45 mm");
            check(point_in_polygon(p, u_pp.local_verts) == 0 && point_in_polygon(p, u_pp.hull_verts) != 0,
                  "U-shape PocketAnchor lies strictly inside Hull(U) \\ U");
        }

        // 8b. Multi-period winding (w_x ~ 290 mm > 3 * dx = 285 mm): tilted shingling feasible vs horizontal self-overlap rejected!
        PieceSpec bar;
        bar.id = "BAR"; bar.quantity = 1; bar.is_circle = false;
        bar.vertices = {{0, 0}, {300, 0}, {300, 24}, {0, 24}};
        std::vector<PieceProto> bar_pps = {preprocess_piece(bar, 0, 2000.0, 400.0)};

        CDE mp_cde;
        mp_cde.init(bar_pps, 95.0 /* dx = 95 mm < 300/3! */, 400.0, true, false, 1.002, false);
        mp_cde.allow_multiperiod_winding = true;
        mp_cde.set_max_periodic_span(1800.0);
        EvalBuffer eb;
        // Tilted at 0.36 rad: perp separation between period-95 copies is 95*sin(0.36) - 24 = 33.5 - 24 = 9.5 mm > 1.002 mm!
        check(mp_cde.is_feasible(0, {45.0, 200.0, 0.36}, -1, eb),
              "Multi-period p1 accepts tilted bar spanning > 3 periods when shingled cleanly");
        // Horizontal at 0.0 rad: period-95 copies overlap head-to-tail!
        check(!mp_cde.is_feasible(0, {45.0, 200.0, 0.0}, -1, eb),
              "Multi-period p1 rejects horizontal bar self-overlapping across period dx=95");

        // 8c. Ghost Mold (add_ghost_item) polygon + circle clearance & circle-inside-ghost-U-pocket
        CDE mold_cde;
        mold_cde.init(protos, 600.0, 600.0, false, false, 1.002, false);
        mold_cde.add_ghost_item(1, {200.0, 200.0, 0.0}, false); // Frozen U-shape at (200, 200)
        mold_cde.add_ghost_item(3, {450.0, 200.0, 0.0}, false); // Frozen R=30 circle at (450, 200)
        // Circle R=30 placed directly at U-shape's transformed PocketAnchor is feasible!
        if (!u_pp.pocket_anchors.empty()) {
            Pt wp{200.0 + u_pp.pocket_anchors[0].pos.x, 200.0 + u_pp.pocket_anchors[0].pos.y};
            check(mold_cde.is_feasible(3, {wp.x, wp.y, 0.0}, -1, eb),
                  "Circle R=30 fits feasibly at U-shape ghost mold PocketAnchor");
        }
        // Circle R=30 placed 60.5 mm from ghost circle R=30 (gap 0.5 mm < 1.002 mm) is rejected!
        check(!mold_cde.is_feasible(3, {450.0 + 60.5, 200.0, 0.0}, -1, eb),
              "Ghost circle mold enforces exact g_eff >= 1.002 mm clearance");
        // Circle R=30 placed 61.2 mm from ghost circle R=30 (gap 1.2 mm > 1.002 mm) is accepted!
        check(mold_cde.is_feasible(3, {450.0 + 61.2, 200.0, 0.0}, -1, eb),
              "Ghost circle mold accepts valid 1.2 mm clearance");
    }

    std::cout << "=== CDE UNIT TEST SUMMARY: PASS=" << g_pass << " FAIL=" << g_fail << " ===\n";
    return (g_fail == 0) ? 0 : 1;
}
