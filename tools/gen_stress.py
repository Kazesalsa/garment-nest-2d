#!/usr/bin/env python3
"""Generate synthetic hidden-test stress cases covering every edge case from the problem statement:
1. Mixed circles (radius >= 1) + concave polygons
2. 256-vertex dense curved / star-like concave polygons + collinear runs
3. Negative & far-from-origin input coordinates ([1e6, 1e6]) + 6 decimal places + micro-edges (0.02 mm)
4. Piece longer than W = 1500 mm (must orient horizontally/diagonally inside Theta_valid)
5. Impossible set (piece 2000 x 2000 mm -> optimal answer is n = 0, placements = [])
"""
import json
import math
import os


def make_star(n_verts: int, r_outer: float, r_inner: float, cx: float = 0.0, cy: float = 0.0):
    pts = []
    for i in range(n_verts):
        ang = 2.0 * math.pi * i / n_verts
        r = r_outer if (i % 2 == 0) else r_inner
        pts.append([round(cx + r * math.cos(ang), 6), round(cy + r * math.sin(ang), 6)])
    return pts


def make_dense_u(n_total: int = 256, w: float = 420.0, h: float = 300.0, thick: float = 45.0):
    # U-shape with dense collinear vertices along edges + rounded inner corners (exact 256 vertices, CCW)
    base = [
        (0.0, 0.0), (w, 0.0), (w, h), (w - thick, h),
        (w - thick, thick), (thick, thick), (thick, h), (0.0, h)
    ]
    pts = []
    per_edge = n_total // len(base)
    rem = n_total % len(base)
    for i in range(len(base)):
        x0, y0 = base[i]
        x1, y1 = base[(i + 1) % len(base)]
        k = per_edge + (1 if i < rem else 0)
        for j in range(k):
            t = j / k
            pts.append([round(x0 + t * (x1 - x0), 6), round(y0 + t * (y1 - y0), 6)])
    return pts


def main():
    out_dir = "/home/tan_tai/Documents/antigravity/excited-hertz/tests/stress_cases"
    os.makedirs(out_dir, exist_ok=True)

    # Case 1: Mixed circles + concave polygons + 6 decimals
    c1 = {
        "L": 6000, "W": 1500,
        "pieces": [
            {"id": "U256", "quantity": 1, "vertices": make_dense_u(256, 360.123456, 260.654321, 42.5)},
            {"id": "C_big", "quantity": 2, "radius": 110},
            {"id": "C_small", "quantity": 3, "radius": 28},
            {"id": "Star64", "quantity": 2, "vertices": make_star(64, 140.0, 55.0)},
        ]
    }
    with open(os.path.join(out_dir, "stress_01_circles_256v.json"), "w") as f:
        json.dump(c1, f)

    # Case 2: Far-from-origin + negative coords + micro-edge (0.02 mm)
    c2 = {
        "L": 6000, "W": 1500,
        "pieces": [
            {
                "id": "FarPoly", "quantity": 2,
                "vertices": [
                    [1000000.0, 1000000.0],
                    [1000300.0, 1000000.0],
                    [1000300.02, 1000000.01],  # 0.022 mm micro-edge!
                    [1000280.0, 1000220.0],
                    [1000050.0, 1000180.0],
                ]
            },
            {
                "id": "NegPoly", "quantity": 2,
                "vertices": [
                    [-450.123456, -320.654321],
                    [-150.123456, -320.654321],
                    [-150.123456, -120.654321],
                    [-350.123456, -120.654321],
                    [-350.123456, -220.654321],
                    [-450.123456, -220.654321],
                ]
            },
            {"id": "TinyC", "quantity": 2, "radius": 15},
        ]
    }
    with open(os.path.join(out_dir, "stress_02_far_neg_micro.json"), "w") as f:
        json.dump(c2, f)

    # Case 3: Piece longer than W=1500 (2100 x 320 mm -> restricted Theta_valid!)
    c3 = {
        "L": 6000, "W": 1500,
        "pieces": [
            {"id": "LongBeam", "quantity": 2, "vertices": [[0, 0], [2100, 0], [2100, 320], [0, 320]]},
            {"id": "CircleMed", "quantity": 2, "radius": 180},
        ]
    }
    with open(os.path.join(out_dir, "stress_03_longer_than_W.json"), "w") as f:
        json.dump(c3, f)

    # Case 4: Impossible piece (1800 x 1800 square -> Theta_valid is empty, optimal n=0)
    c4 = {
        "L": 6000, "W": 1500,
        "pieces": [
            {"id": "TooBig", "quantity": 1, "vertices": [[0, 0], [1800, 0], [1800, 1800], [0, 1800]]},
            {"id": "SmallC", "quantity": 1, "radius": 50},
        ]
    }
    with open(os.path.join(out_dir, "stress_04_impossible_n0.json"), "w") as f:
        json.dump(c4, f)

    print(f"Generated 4 synthetic stress cases in {out_dir}")


if __name__ == "__main__":
    main()
