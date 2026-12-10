#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nest {

struct Pt {
    double x = 0.0;
    double y = 0.0;

    constexpr Pt() = default;
    constexpr Pt(double x_, double y_) : x(x_), y(y_) {}

    constexpr Pt operator+(const Pt& o) const { return {x + o.x, y + o.y}; }
    constexpr Pt operator-(const Pt& o) const { return {x - o.x, y - o.y}; }
    constexpr Pt operator*(double s) const { return {x * s, y * s}; }
    constexpr Pt operator/(double s) const { return {x / s, y / s}; }
};

struct PieceSpec {
    std::string id;
    int quantity = 0;
    bool is_circle = false;
    double radius = 0.0;          // Only if is_circle == true
    std::vector<Pt> vertices;     // Original CCW vertices if is_circle == false
};

struct ObstacleSpec {
    std::string id;
    std::vector<Pt> vertices;     // World-space polygon vertices (fabric defect / no-cut zone)
};

struct ConstraintProfile {
    double custom_gap = 1.0;      // Default official g = 1.0 mm (extensible for Finals)
    bool has_angle_lock = false;  // Ready for grainline angle restrictions if added in Finals
    std::vector<std::pair<double, double>> allowed_deg_intervals; // [lo_deg, hi_deg]
};

struct ProblemInput {
    double L = 6000.0;
    double W = 1500.0;
    std::vector<PieceSpec> pieces;
    std::vector<ObstacleSpec> obstacles; // Optional fabric defect zones (empty in standard mode)
    ConstraintProfile constraints;
};

struct PlacementOut {
    int set_id = 0;
    std::string piece_id;
    bool is_circle = false;
    Pt center;
    std::vector<Pt> vertices;
};

struct SolutionOutput {
    std::vector<PlacementOut> placements;
};

// Minimal, fast, strict recursive-descent JSON reader (zero external dependencies)
namespace json_detail {

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s), pos_(0), len_(s.size()) {}

    void skip_ws() {
        while (pos_ < len_) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() {
        skip_ws();
        if (pos_ >= len_) throw std::runtime_error("Unexpected EOF in JSON");
        return s_[pos_];
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= len_ || s_[pos_] != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' at pos " + std::to_string(pos_));
        }
        ++pos_;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= len_) throw std::runtime_error("Unterminated escape in JSON string");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) throw std::runtime_error("Invalid \\u escape");
                        unsigned code = std::stoul(s_.substr(pos_, 4), nullptr, 16);
                        pos_ += 4;
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    double parse_number() {
        skip_ws();
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        double v = std::strtod(start, &end);
        if (end == start || !std::isfinite(v)) {
            throw std::runtime_error("Invalid JSON number at pos " + std::to_string(pos_));
        }
        pos_ = static_cast<size_t>(end - s_.c_str());
        return v;
    }

    int parse_int() {
        double v = parse_number();
        double r = std::round(v);
        if (std::fabs(v - r) > 1e-9) {
            throw std::runtime_error("Expected integer in JSON at pos " + std::to_string(pos_));
        }
        return static_cast<int>(r);
    }

    Pt parse_point() {
        expect('[');
        double x = parse_number();
        expect(',');
        double y = parse_number();
        expect(']');
        return {x, y};
    }

    std::vector<Pt> parse_points() {
        std::vector<Pt> pts;
        expect('[');
        if (peek() == ']') {
            ++pos_;
            return pts;
        }
        while (true) {
            pts.push_back(parse_point());
            char c = peek();
            if (c == ',') {
                ++pos_;
            } else if (c == ']') {
                ++pos_;
                break;
            } else {
                throw std::runtime_error("Expected ',' or ']' in vertices array");
            }
        }
        return pts;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') { ++pos_; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                char nxt = peek();
                if (nxt == ',') { ++pos_; }
                else if (nxt == '}') { ++pos_; return; }
                else throw std::runtime_error("Invalid object while skipping");
            }
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') { ++pos_; return; }
            while (true) {
                skip_value();
                char nxt = peek();
                if (nxt == ',') { ++pos_; }
                else if (nxt == ']') { ++pos_; return; }
                else throw std::runtime_error("Invalid array while skipping");
            }
        } else if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
        } else if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
        } else if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
        } else {
            (void)parse_number();
        }
    }

    PieceSpec parse_piece_spec() {
        PieceSpec ps;
        bool has_id = false, has_qty = false, has_verts = false, has_rad = false;
        expect('{');
        if (peek() == '}') { ++pos_; throw std::runtime_error("Empty piece object"); }
        while (true) {
            std::string key = parse_string();
            expect(':');
            if (key == "id") {
                ps.id = parse_string();
                has_id = true;
            } else if (key == "quantity") {
                ps.quantity = parse_int();
                has_qty = true;
            } else if (key == "vertices") {
                ps.vertices = parse_points();
                has_verts = true;
            } else if (key == "radius") {
                ps.radius = parse_number();
                has_rad = true;
            } else {
                skip_value();
            }
            char c = peek();
            if (c == ',') { ++pos_; }
            else if (c == '}') { ++pos_; break; }
            else throw std::runtime_error("Expected ',' or '}' in piece spec");
        }
        if (!has_id || !has_qty || (has_verts == has_rad)) {
            throw std::runtime_error("Malformed piece spec: must have id, quantity, and exactly one of vertices/radius");
        }
        ps.is_circle = has_rad;
        return ps;
    }

    std::vector<ObstacleSpec> parse_obstacles_array() {
        std::vector<ObstacleSpec> obs_list;
        expect('[');
        if (peek() == ']') {
            ++pos_;
            return obs_list;
        }
        int idx = 0;
        while (true) {
            ObstacleSpec ob;
            ob.id = "defect_" + std::to_string(++idx);
            if (peek() == '[') {
                ob.vertices = parse_points();
            } else {
                expect('{');
                if (peek() == '}') {
                    ++pos_;
                } else {
                    while (true) {
                        std::string k = parse_string();
                        expect(':');
                        if (k == "id") ob.id = parse_string();
                        else if (k == "vertices") ob.vertices = parse_points();
                        else skip_value();
                        char c = peek();
                        if (c == ',') { ++pos_; }
                        else if (c == '}') { ++pos_; break; }
                        else throw std::runtime_error("Expected ',' or '}' in obstacle object");
                    }
                }
            }
            if (ob.vertices.size() >= 3) obs_list.push_back(std::move(ob));
            char c = peek();
            if (c == ',') { ++pos_; }
            else if (c == ']') { ++pos_; break; }
            else throw std::runtime_error("Expected ',' or ']' in obstacles array");
        }
        return obs_list;
    }

    ProblemInput parse_problem() {
        ProblemInput prob;
        bool has_pieces = false;
        expect('{');
        if (peek() == '}') { ++pos_; throw std::runtime_error("Empty problem JSON"); }
        while (true) {
            std::string key = parse_string();
            expect(':');
            if (key == "L") {
                prob.L = parse_number();
            } else if (key == "W") {
                prob.W = parse_number();
            } else if (key == "pieces") {
                has_pieces = true;
                expect('[');
                if (peek() == ']') {
                    ++pos_;
                } else {
                    while (true) {
                        prob.pieces.push_back(parse_piece_spec());
                        char c = peek();
                        if (c == ',') { ++pos_; }
                        else if (c == ']') { ++pos_; break; }
                        else throw std::runtime_error("Expected ',' or ']' in pieces array");
                    }
                }
            } else if (key == "obstacles" || key == "defects") {
                prob.obstacles = parse_obstacles_array();
            } else if (key == "gap") {
                prob.constraints.custom_gap = parse_number();
            } else {
                skip_value();
            }
            char c = peek();
            if (c == ',') { ++pos_; }
            else if (c == '}') { ++pos_; break; }
            else throw std::runtime_error("Expected ',' or '}' in problem JSON");
        }
        if (!has_pieces) throw std::runtime_error("Problem JSON missing 'pieces'");
        return prob;
    }

    PlacementOut parse_placement() {
        PlacementOut pl;
        bool has_set = false, has_pid = false, has_verts = false, has_center = false;
        expect('{');
        if (peek() == '}') { ++pos_; throw std::runtime_error("Empty placement object"); }
        while (true) {
            std::string key = parse_string();
            expect(':');
            if (key == "set_id") {
                pl.set_id = parse_int();
                has_set = true;
            } else if (key == "piece_id") {
                pl.piece_id = parse_string();
                has_pid = true;
            } else if (key == "vertices") {
                pl.vertices = parse_points();
                has_verts = true;
            } else if (key == "center") {
                pl.center = parse_point();
                has_center = true;
            } else {
                skip_value();
            }
            char c = peek();
            if (c == ',') { ++pos_; }
            else if (c == '}') { ++pos_; break; }
            else throw std::runtime_error("Expected ',' or '}' in placement object");
        }
        if (!has_set || !has_pid || (has_verts == has_center)) {
            throw std::runtime_error("Malformed placement object");
        }
        pl.is_circle = has_center;
        return pl;
    }

    SolutionOutput parse_solution() {
        SolutionOutput sol;
        bool has_pl = false;
        expect('{');
        if (peek() == '}') { ++pos_; throw std::runtime_error("Empty solution JSON"); }
        while (true) {
            std::string key = parse_string();
            expect(':');
            if (key == "placements") {
                has_pl = true;
                expect('[');
                if (peek() == ']') {
                    ++pos_;
                } else {
                    while (true) {
                        sol.placements.push_back(parse_placement());
                        char c = peek();
                        if (c == ',') { ++pos_; }
                        else if (c == ']') { ++pos_; break; }
                        else throw std::runtime_error("Expected ',' or ']' in placements array");
                    }
                }
            } else {
                skip_value();
            }
            char c = peek();
            if (c == ',') { ++pos_; }
            else if (c == '}') { ++pos_; break; }
            else throw std::runtime_error("Expected ',' or '}' in solution JSON");
        }
        if (!has_pl) throw std::runtime_error("Solution JSON missing 'placements'");
        return sol;
    }

private:
    const std::string& s_;
    size_t pos_;
    size_t len_;
};

inline std::string escape_json_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    out.push_back('"');
    return out;
}

inline void append_coord(std::string& out, double v) {
    if (std::fabs(v) < 5e-11) v = 0.0; // Eliminate -0.0000000000
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf), "%.10f", v);
    if (n <= 0) throw std::runtime_error("snprintf failed");
    // Strip trailing zeros after decimal point while keeping clean readability (exact value preserved)
    int end = n;
    while (end > 0 && buf[end - 1] == '0') --end;
    if (end > 0 && buf[end - 1] == '.') --end;
    if (end == 0 || (end == 1 && buf[0] == '-')) {
        out.push_back('0');
    } else {
        out.append(buf, static_cast<size_t>(end));
    }
}

} // namespace json_detail

inline std::string read_file_to_string(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open file: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

inline ProblemInput parse_problem_json(const std::string& text) {
    json_detail::Parser p(text);
    return p.parse_problem();
}

inline ProblemInput load_problem_file(const std::string& path) {
    return parse_problem_json(read_file_to_string(path));
}

inline SolutionOutput parse_solution_json(const std::string& text) {
    json_detail::Parser p(text);
    return p.parse_solution();
}

inline SolutionOutput load_solution_file(const std::string& path) {
    return parse_solution_json(read_file_to_string(path));
}

inline std::string serialize_solution_json(const SolutionOutput& sol) {
    std::string out;
    out.reserve(sol.placements.size() * 512 + 64);
    out += "{\"placements\":[";
    for (size_t i = 0; i < sol.placements.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& pl = sol.placements[i];
        out += "\n{\"set_id\":";
        out += std::to_string(pl.set_id);
        out += ",\"piece_id\":";
        out += json_detail::escape_json_string(pl.piece_id);
        if (pl.is_circle) {
            out += ",\"center\":[";
            json_detail::append_coord(out, pl.center.x);
            out.push_back(',');
            json_detail::append_coord(out, pl.center.y);
            out += "]}";
        } else {
            out += ",\"vertices\":[";
            for (size_t j = 0; j < pl.vertices.size(); ++j) {
                if (j > 0) out.push_back(',');
                out.push_back('[');
                json_detail::append_coord(out, pl.vertices[j].x);
                out.push_back(',');
                json_detail::append_coord(out, pl.vertices[j].y);
                out.push_back(']');
            }
            out += "]}";
        }
    }
    if (!sol.placements.empty()) out.push_back('\n');
    out += "]}\n";
    return out;
}

inline void write_solution_file(const std::string& path, const SolutionOutput& sol) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Failed to write file: " + path);
    std::string data = serialize_solution_json(sol);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!ofs) throw std::runtime_error("Failed flushing file: " + path);
}

} // namespace nest
