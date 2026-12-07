#include "../src/cde.hpp"
#include "../src/checker.hpp"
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

    std::cout << "=== CDE UNIT TEST SUMMARY: PASS=" << g_pass << " FAIL=" << g_fail << " ===\n";
    return (g_fail == 0) ? 0 : 1;
}
