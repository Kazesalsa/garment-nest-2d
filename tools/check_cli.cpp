#include "../src/checker.hpp"

#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input.json> <output.json> [--strict]\n";
        return 2;
    }
    try {
        bool strict = (argc >= 4 && std::string(argv[3]) == "--strict");
        auto prob = nest::load_problem_file(argv[1]);
        auto sol = nest::load_solution_file(argv[2]);
        auto opt = strict ? nest::CheckOptions::strict_solver() : nest::CheckOptions::official();
        auto res = nest::verify_solution(prob, sol, opt);

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "valid=" << (res.valid ? "true" : "false")
                  << " n=" << res.n
                  << " A_set=" << res.A_set
                  << " WA=" << res.WA
                  << " util=" << (res.utilization * 100.0) << "%"
                  << " max_fit_err=" << std::scientific << res.max_fit_err
                  << " min_gap=" << std::fixed << std::setprecision(6)
                  << (std::isfinite(res.min_gap_observed) ? res.min_gap_observed : -1.0)
                  << " errors=" << res.errors.size();
        if (res.min_gap_idx_a >= 0 && res.min_gap_idx_b >= 0) {
            std::cout << " min_gap_pair=" << res.min_gap_idx_a << ":" << res.min_gap_idx_b
                      << "@" << std::fixed << std::setprecision(4)
                      << res.min_gap_pt_a.x << "," << res.min_gap_pt_a.y << "->"
                      << res.min_gap_pt_b.x << "," << res.min_gap_pt_b.y;
        }
        std::cout << "\n";
        for (const auto& e : res.errors) {
            std::cout << "  ERROR: " << e << "\n";
        }
        return res.valid ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "EXCEPTION: " << ex.what() << "\n";
        return 3;
    }
}
