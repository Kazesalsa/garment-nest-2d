#include "../src/checker.hpp"
#include "../src/geom.hpp"
#include "../src/json_io.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace nest;
namespace fs = std::filesystem;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_COND(cond, msg)                                                  \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::cerr << "[FAIL] " << (msg) << " (line " << __LINE__ << ")\n"; \
        }                                                                      \
    } while (0)

static std::vector<Pt> xform_pts(const std::vector<Pt>& pts, Pt offset, double dx, double dy, double deg) {
    double rad = deg * kPi / 180.0;
    double c = std::cos(rad), s = std::sin(rad);
    std::vector<Pt> out;
    out.reserve(pts.size());
    for (const auto& p : pts) {
        Pt lp = p - offset;
        out.push_back({dx + c * lp.x - s * lp.y, dy + s * lp.x + c * lp.y});
    }
    return out;
}

static void test_official_example_and_adversarial() {
    // Official example from problem doc: R1 (60x80, qty=2) + C1 (r=50, qty=1)
    ProblemInput prob;
    prob.L = 6000;
    prob.W = 1500;
    prob.pieces.push_back({"R1", 2, false, 0.0, {{0, 0}, {60, 0}, {60, 80}, {0, 80}}});
    prob.pieces.push_back({"C1", 1, true, 50.0, {}});

    // 1. Official valid n=1 example (touching fabric edges x=0, y=0!)
    {
        SolutionOutput sol;
        sol.placements.push_back({1, "R1", false, {}, {{0, 0}, {60, 0}, {60, 80}, {0, 80}}});
        sol.placements.push_back({1, "R1", false, {}, {{180, 0}, {180, 60}, {100, 60}, {100, 0}}});
        sol.placements.push_back({1, "C1", true, {260, 50}, {}});
        auto r = verify_solution(prob, sol);
        CHECK_COND(r.valid && r.n == 1, "Official n=1 example should be valid");
        double expected_A = 2 * 4800.0 + kPi * 2500.0;
        CHECK_COND(std::fabs(r.A_set - expected_A) < 1e-6, "Official example A_set exact");
    }

    // 2. Empty solution valid (n=0, WA = L*W)
    {
        SolutionOutput sol;
        auto r = verify_solution(prob, sol);
        CHECK_COND(r.valid && r.n == 0 && std::fabs(r.WA - 9000000.0) < 1e-6, "Empty solution valid");
    }

    // 3. Exact 1.000000 mm gap (VALID) vs 0.999990 mm gap (INVALID)
    {
        SolutionOutput sol;
        sol.placements.push_back({1, "R1", false, {}, {{0, 0}, {60, 0}, {60, 80}, {0, 80}}});
        sol.placements.push_back({1, "R1", false, {}, {{61.0, 0}, {121.0, 0}, {121.0, 80}, {61.0, 80}}});
        sol.placements.push_back({1, "C1", true, {172.0, 50}, {}}); // edge at x=122 (1.0 mm from 121)
        auto r = verify_solution(prob, sol);
        CHECK_COND(r.valid && r.n == 1, "Exact 1.000000 mm gap (poly-poly and poly-circle) valid");

        // Now move C1 left by 0.00001 mm -> gap 0.99999 mm (INVALID!)
        sol.placements[2].center.x = 171.99999;
        auto r2 = verify_solution(prob, sol);
        CHECK_COND(!r2.valid && r2.n == 0, "0.99999 mm poly-circle gap rejected");
    }

    // 4. Boundary violation (-0.00001 mm) rejected
    {
        SolutionOutput sol;
        sol.placements.push_back({1, "R1", false, {}, {{-0.00001, 0}, {59.99999, 0}, {59.99999, 80}, {-0.00001, 80}}});
        sol.placements.push_back({1, "R1", false, {}, {{100, 0}, {160, 0}, {160, 80}, {100, 80}}});
        sol.placements.push_back({1, "C1", true, {300, 50}, {}});
        auto r = verify_solution(prob, sol);
        CHECK_COND(!r.valid && r.n == 0, "Out of fabric bounds -0.00001 mm rejected");
    }

    // 5. Mirrored / flipped L-shape MUST be rejected by Umeyama 2D!
    {
        ProblemInput pl;
        pl.L = 6000; pl.W = 1500;
        // Asymmetric L-shape (CCW)
        std::vector<Pt> Lpoly = {{0, 0}, {100, 0}, {100, 30}, {30, 30}, {30, 120}, {0, 120}};
        pl.pieces.push_back({"L", 1, false, 0.0, Lpoly});

        // Mirror across X axis (and reverse to keep CCW? even same order is reflection!)
        std::vector<Pt> mirrored;
        for (auto p : Lpoly) mirrored.push_back({200.0 - p.x, p.y + 10.0});
        SolutionOutput sol;
        sol.placements.push_back({1, "L", false, {}, mirrored});
        auto r = verify_solution(pl, sol);
        CHECK_COND(!r.valid && r.n == 0, "Mirrored L-shape rejected");
    }

    // 6. Scaled polygon (1.0001x) rejected
    {
        SolutionOutput sol;
        sol.placements.push_back({1, "R1", false, {}, {{0, 0}, {60.006, 0}, {60.006, 80.008}, {0, 80.008}}});
        sol.placements.push_back({1, "R1", false, {}, {{100, 0}, {160, 0}, {160, 80}, {100, 80}}});
        sol.placements.push_back({1, "C1", true, {300, 50}, {}});
        auto r = verify_solution(prob, sol);
        CHECK_COND(!r.valid && r.n == 0, "Scaled polygon rejected");
    }

    // 7. Complete Inclusion (small square strictly inside big square, no edge crossing!) MUST be rejected!
    {
        ProblemInput pi;
        pi.L = 6000; pi.W = 1500;
        pi.pieces.push_back({"BIG", 1, false, 0.0, {{0, 0}, {200, 0}, {200, 200}, {0, 200}}});
        pi.pieces.push_back({"SML", 1, false, 0.0, {{0, 0}, {20, 0}, {20, 20}, {0, 20}}});
        SolutionOutput sol;
        sol.placements.push_back({1, "BIG", false, {}, {{10, 10}, {210, 10}, {210, 210}, {10, 210}}});
        sol.placements.push_back({1, "SML", false, {}, {{90, 90}, {110, 90}, {110, 110}, {90, 110}}});
        auto r = verify_solution(pi, sol);
        CHECK_COND(!r.valid && r.n == 0, "Complete inclusion (small inside big) rejected");
    }

    // 8. Pocket nesting: small square nested INSIDE concave U-shape pocket with >= 1 mm gap (VALID!)
    {
        ProblemInput pu;
        pu.L = 6000; pu.W = 1500;
        std::vector<Pt> U = {{0, 0}, {200, 0}, {200, 200}, {170, 200}, {170, 30}, {30, 30}, {30, 200}, {0, 200}};
        pu.pieces.push_back({"U", 1, false, 0.0, U});
        pu.pieces.push_back({"SML", 1, false, 0.0, {{0, 0}, {50, 0}, {50, 50}, {0, 50}}});
        SolutionOutput sol;
        sol.placements.push_back({1, "U", false, {}, U});
        // Place SML at [60, 110] x [60, 110]: strictly inside the concave pocket (gap = 30 mm >= 1 mm!)
        sol.placements.push_back({1, "SML", false, {}, {{60, 60}, {110, 60}, {110, 110}, {60, 110}}});
        auto r = verify_solution(pu, sol);
        CHECK_COND(r.valid && r.n == 1, "Pocket nesting inside concave U-shape valid");

        // Now move SML into the solid left wall [5, 25] x [50, 100] -> MUST BE REJECTED!
        sol.placements[1].vertices = {{5, 50}, {25, 50}, {25, 100}, {5, 100}};
        // Wait: size changed (20x50), keep 50x50 overlapping wall at [10,60]x[50,100]
        sol.placements[1].vertices = {{10, 50}, {60, 50}, {60, 100}, {10, 100}};
        auto r2 = verify_solution(pu, sol);
        CHECK_COND(!r2.valid && r2.n == 0, "Overlapping U-shape wall rejected");
    }

    // 9. Partial set (missing 1 piece) rejected
    {
        SolutionOutput sol;
        sol.placements.push_back({1, "R1", false, {}, {{0, 0}, {60, 0}, {60, 80}, {0, 80}}});
        sol.placements.push_back({1, "C1", true, {260, 50}, {}});
        auto r = verify_solution(prob, sol);
        CHECK_COND(!r.valid && r.n == 0, "Incomplete set rejected");
    }

    // 10. Circle-Circle exact gap check
    {
        ProblemInput pc;
        pc.L = 6000; pc.W = 1500;
        pc.pieces.push_back({"C", 2, true, 50.0, {}});
        SolutionOutput sol;
        sol.placements.push_back({1, "C", true, {50.0, 50.0}, {}});
        sol.placements.push_back({1, "C", true, {151.0, 50.0}, {}}); // dist = 101 - 100 = 1.0 mm
        auto r = verify_solution(pc, sol);
        CHECK_COND(r.valid && r.n == 1, "Exact circle-circle 1.0 mm gap valid");

        sol.placements[1].center.x = 150.9999;
        auto r2 = verify_solution(pc, sol);
        CHECK_COND(!r2.valid && r2.n == 0, "Circle-circle 0.9999 mm gap rejected");
    }
}

static void test_stress_cases_and_theta_valid() {
    const std::string sdir = "/home/tan_tai/Documents/antigravity/excited-hertz/tests/stress_cases";

    // Case 2: Far-from-origin [1e6, 1e6] + negative coords + 0.02 mm micro-edge + arbitrary 37.123 deg rotation!
    {
        auto prob = load_problem_file(sdir + "/stress_02_far_neg_micro.json");
        std::vector<PieceProto> protos;
        for (size_t i = 0; i < prob.pieces.size(); ++i) {
            protos.push_back(preprocess_piece(prob.pieces[i], static_cast<int>(i), prob.L, prob.W));
        }

        // Build a valid 1-set layout with arbitrary non-90 deg angles (37.123 deg, 123.456 deg)
        SolutionOutput sol;
        sol.placements.push_back({1, "FarPoly", false, {}, xform_pts(protos[0].orig_verts, protos[0].origin_offset, 300, 300, 37.123)});
        sol.placements.push_back({1, "FarPoly", false, {}, xform_pts(protos[0].orig_verts, protos[0].origin_offset, 800, 300, 217.654)});
        sol.placements.push_back({1, "NegPoly", false, {}, xform_pts(protos[1].orig_verts, protos[1].origin_offset, 1300, 400, 123.456)});
        sol.placements.push_back({1, "NegPoly", false, {}, xform_pts(protos[1].orig_verts, protos[1].origin_offset, 1800, 400, 311.789)});
        sol.placements.push_back({1, "TinyC", true, {2200.123456, 300.654321}, {}});
        sol.placements.push_back({1, "TinyC", true, {2300.0, 300.0}, {}});

        // Round-trip serialize -> parse -> verify (strict!)
        std::string js = serialize_solution_json(sol);
        auto sol_rt = parse_solution_json(js);
        auto r = verify_solution(prob, sol_rt, CheckOptions::strict_solver());
        CHECK_COND(r.valid && r.n == 1 && r.max_fit_err < 1e-8,
                   "Far-from-origin [1e6,1e6] + negative coords + micro-edge arbitrary rotation round-trip valid");
        if (!r.valid) {
            for (const auto& e : r.errors) std::cerr << "   " << e << "\n";
        }
    }

    // Case 3: Piece longer than W=1500 (2100 x 320 mm): verify exact analytical Theta_valid against 3600 angles!
    {
        auto prob = load_problem_file(sdir + "/stress_03_longer_than_W.json");
        auto pp = preprocess_piece(prob.pieces[0], 0, prob.L, prob.W);
        CHECK_COND(!pp.valid_angles.empty(), "2100x320 piece must have non-empty Theta_valid");
        CHECK_COND(angle_in_intervals(0.0, pp.valid_angles), "2100x320 horizontal (0 deg) must be valid");
        CHECK_COND(!angle_in_intervals(0.5 * kPi, pp.valid_angles), "2100x320 vertical (90 deg) must be forbidden");

        int mismatches = 0;
        for (int k = 0; k < 3600; ++k) {
            double ang = (k + 0.5) * kTwoPi / 3600.0;
            double c = std::cos(ang), s = std::sin(ang);
            double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
            for (auto p : pp.hull_verts) {
                double rx = c * p.x - s * p.y;
                double ry = s * p.x + c * p.y;
                min_x = std::min(min_x, rx); max_x = std::max(max_x, rx);
                min_y = std::min(min_y, ry); max_y = std::max(max_y, ry);
            }
            bool num_ok = (max_y - min_y <= prob.W - 1e-4) && (max_x - min_x <= prob.L - 1e-4);
            bool num_bad = (max_y - min_y >= prob.W + 1e-4) || (max_x - min_x >= prob.L + 1e-4);
            bool ana_ok = angle_in_intervals(ang, pp.valid_angles);
            if ((num_ok && !ana_ok) || (num_bad && ana_ok)) ++mismatches;
        }
        CHECK_COND(mismatches == 0, "Analytical Theta_valid matches 3600-angle numerical check with 0 mismatches");
    }

    // Case 4: Impossible 1800x1800 piece -> Theta_valid MUST be empty!
    {
        auto prob = load_problem_file(sdir + "/stress_04_impossible_n0.json");
        auto pp = preprocess_piece(prob.pieces[0], 0, prob.L, prob.W);
        CHECK_COND(pp.valid_angles.empty(), "Impossible 1800x1800 piece has empty Theta_valid");
    }

    // Case 1: 256-vertex dense U-shape + Star64 + Circles
    {
        auto prob = load_problem_file(sdir + "/stress_01_circles_256v.json");
        auto u256 = preprocess_piece(prob.pieces[0], 0, prob.L, prob.W);
        CHECK_COND(u256.orig_verts.size() == 256, "U256 loaded 256 vertices");
        CHECK_COND(u256.outer_verts.size() <= 16, "U256 collinear vertices cleanly collapsed in outer_verts");
        CHECK_COND(point_in_polygon(u256.disks[0].c, u256.local_verts) > 0, "U256 PoI #1 strictly inside polygon");
    }
}

static void test_web_demo_cross_check() {
    // Exact set_0000.json from web demo + our 18-set layout verified in Playwright (WA = 4,038,930 mm^2!)
    const std::string demo_in_json = R"({
        "L": 6000, "W": 1500,
        "pieces": [
            {"id":"A","quantity":2,"vertices":[[0,206],[0,117],[1,82],[4,52],[6,44],[11,34],[19,22],[28,15],[38,8],[53,3],[62,1],[71,0],[122,2],[123,34],[127,94],[130,126],[137,174],[106,188],[86,194],[68,198],[36,203]]},
            {"id":"B","quantity":1,"vertices":[[35,54],[34,54],[0,28],[0,27],[0,26],[34,0],[35,0],[69,26],[69,27],[69,28]]},
            {"id":"C","quantity":1,"vertices":[[786,63],[780,63],[780,60],[430,60],[430,63],[424,63],[424,60],[257,60],[257,63],[251,63],[251,60],[0,60],[0,4],[0,3],[250,3],[250,0],[256,0],[256,3],[424,3],[424,0],[430,0],[430,3],[780,3],[780,0],[786,0],[787,0],[787,3],[849,3],[849,0],[855,0],[856,0],[856,3],[925,3],[931,60],[930,60],[786,60]]},
            {"id":"D","quantity":1,"vertices":[[226,371],[218,351],[211,338],[200,328],[189,322],[177,320],[173,339],[0,302],[4,216],[3,169],[20,169],[28,168],[40,163],[47,159],[57,150],[65,140],[69,132],[72,120],[74,101],[74,73],[70,32],[65,0],[130,0],[171,1],[231,3],[540,20],[566,13],[576,13],[576,29],[582,168],[587,297],[577,299],[551,296],[502,303],[452,312],[396,324],[327,342]]}
        ]
    })";
    const std::string sol_path = "/home/tan_tai/.gemini/antigravity/brain/bffc2874-5e15-4b1b-a43f-7f8fc37eaa49/scratch/test_layout_set0000_90deg.json";
    if (!fs::exists(sol_path)) return;

    auto prob = parse_problem_json(demo_in_json);
    auto sol = load_solution_file(sol_path);
    auto r = verify_solution(prob, sol);
    CHECK_COND(r.valid && r.n == 18, "Web demo 18-set layout verified valid with n=18");
    CHECK_COND(std::fabs(std::round(r.WA) - 4038930.0) < 1.5,
               "Web demo WA matches Playwright screenshot (4,038,930 mm^2)");
    std::cout << "[Web Demo Cross-Check] valid=" << r.valid << " n=" << r.n
              << " WA=" << std::fixed << std::setprecision(2) << r.WA
              << " (web demo reported 4,038,930 mm^2) min_gap=" << r.min_gap_observed << " mm\n";
}

static void test_all_1000_training_files() {
    const std::string train_dir = "/home/tan_tai/.gemini/antigravity/brain/bffc2874-5e15-4b1b-a43f-7f8fc37eaa49/scratch/ITHackathon/train";
    if (!fs::exists(train_dir)) {
        std::cerr << "[WARN] Training directory not found, skipping 1000-file audit\n";
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    int files_ok = 0;
    size_t total_pieces = 0;
    size_t orig_verts_sum = 0;
    size_t outer_verts_sum = 0;
    int bad_poi = 0;
    int bad_outer = 0;
    int empty_valid_ang = 0;

    for (int fidx = 0; fidx < 1000; ++fidx) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/set_%06d.json", fidx);
        auto prob = load_problem_file(train_dir + buf);
        for (size_t i = 0; i < prob.pieces.size(); ++i) {
            auto pp = preprocess_piece(prob.pieces[i], static_cast<int>(i), prob.L, prob.W);
            ++total_pieces;
            orig_verts_sum += pp.local_verts.size();
            outer_verts_sum += pp.outer_verts.size();

            if (pp.valid_angles.empty()) ++empty_valid_ang;
            if (pp.disks.empty() || point_in_polygon(pp.disks[0].c, pp.local_verts) <= 0) ++bad_poi;
            // Verify EVERY original vertex is contained inside or on boundary of outer_verts
            for (const auto& v : pp.local_verts) {
                if (point_in_polygon(v, pp.outer_verts) == 0) {
                    ++bad_outer;
                    break;
                }
            }
        }
        ++files_ok;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK_COND(files_ok == 1000 && total_pieces == 11593, "Loaded all 1,000 train files (11,593 piece types)");
    CHECK_COND(empty_valid_ang == 0, "0 empty Theta_valid across all 11,593 train pieces");
    CHECK_COND(bad_poi == 0, "0 invalid PoI #1 across all 11,593 train pieces (incl. all 381 U-shapes)");
    CHECK_COND(bad_outer == 0, "0 outer_verts containment violations across all 11,593 train pieces");

    double red_pct = 100.0 * (1.0 - static_cast<double>(outer_verts_sum) / static_cast<double>(orig_verts_sum));
    std::cout << "[1000-File Dataset Geom Audit] files=" << files_ok
              << " pieces=" << total_pieces
              << " verts: " << orig_verts_sum << " -> " << outer_verts_sum
              << " (-" << std::fixed << std::setprecision(2) << red_pct << "%)"
              << " total_time=" << std::setprecision(1) << ms << " ms"
              << " (" << std::setprecision(2) << (ms / 1000.0) << " ms/file)\n";
}

int main() {
    test_official_example_and_adversarial();
    test_stress_cases_and_theta_valid();
    test_web_demo_cross_check();
    test_all_1000_training_files();

    std::cout << "\n=== MILESTONE A SUMMARY: PASS=" << g_pass << " FAIL=" << g_fail << " ===\n";
    return (g_fail == 0) ? 0 : 1;
}
