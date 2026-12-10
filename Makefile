CXX      := g++
CXXFLAGS := -O3 -march=native -std=c++20 -pthread -Wall -Wextra

BUILD := build

.PHONY: all clean test stress smoke

all: $(BUILD)/solver $(BUILD)/check_cli

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/solver: src/solver.cpp src/barrier_vbd.hpp src/geobandit.hpp src/cde.hpp src/checker.hpp src/geom.hpp src/json_io.hpp src/meta_router.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/solver.cpp -o $@

$(BUILD)/check_cli: tools/check_cli.cpp src/checker.hpp src/geom.hpp src/json_io.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tools/check_cli.cpp -o $@

$(BUILD)/test_milestone_a: tests/test_milestone_a.cpp src/checker.hpp src/geom.hpp src/json_io.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_milestone_a.cpp -o $@

$(BUILD)/test_cde: tests/test_cde.cpp src/barrier_vbd.hpp src/geobandit.hpp src/cde.hpp src/checker.hpp src/geom.hpp src/json_io.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cde.cpp -o $@

test: $(BUILD)/test_milestone_a $(BUILD)/test_cde
	./$(BUILD)/test_milestone_a
	./$(BUILD)/test_cde

stress: all
	python3 tools/bench.py --suite stress --time 10 --mode auto --workers 4

smoke: all
	python3 tools/bench.py --suite smoke --time 25 --mode auto --workers 4

clean:
	rm -rf $(BUILD)
