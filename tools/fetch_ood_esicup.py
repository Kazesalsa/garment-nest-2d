#!/usr/bin/env python3
"""
Fetches public ESICUP & Sparrow (Gardeyn 2025) 2D irregular garment/industrial benchmarks
and converts them into exact IT Hackathon 2026 competition JSON format in tests/ood_esicup/.

Does NOT run the solver — prepares clean OOD test inputs for the user to benchmark!
"""
import json
import math
import urllib.request
from functools import reduce
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
OUT_DIR = WORKSPACE / "tests" / "ood_esicup"
RAW_BASE = "https://raw.githubusercontent.com/JeroenGar/sparrow/main/data/input"

# Selected classic textile/garment (ESICUP) + modern industrial (Gardeyn 2025) instances
TARGETS = [
    ("esicup_swim", "swim.json"),
    ("esicup_trousers", "trousers.json"),
    ("esicup_shirts", "shirts.json"),
    ("esicup_albano", "albano.json"),
    ("esicup_marques", "marques.json"),
    ("esicup_dagli", "dagli.json"),
    ("esicup_mao", "mao.json"),
    ("esicup_jakobs1", "jakobs1.json"),
    ("esicup_jakobs2", "jakobs2.json"),
    ("sparrow_gardeyn0", "gardeyn0.json"),
    ("sparrow_gardeyn1", "gardeyn1.json"),
    ("sparrow_gardeyn4", "gardeyn4.json"),
    ("sparrow_gardeyn5", "gardeyn5.json"),
    ("sparrow_gardeyn7", "gardeyn7.json"),
]


def signed_area(pts):
    n = len(pts)
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def clean_polygon(raw_pts, scale):
    pts = []
    for p in raw_pts:
        x = round(float(p[0]) * scale, 5)
        y = round(float(p[1]) * scale, 5)
        if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 1e-5:
            pts.append([x, y])
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-5:
        pts.pop()
    # Translate to local min=(0, 0) cleanly
    min_x = min(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    pts = [[round(p[0] - min_x, 5), round(p[1] - min_y, 5)] for p in pts]
    # Enforce strict CCW orientation required by competition spec
    if signed_area(pts) < 0.0:
        pts.reverse()
    return pts


def is_simple_polygon(pts):
    n = len(pts)
    if n < 3 or signed_area(pts) <= 1e-6:
        return False
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    def seg_int(a, b, c, d):
        if max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]):
            return False
        if max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1]):
            return False
        o1, o2, o3, o4 = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
        return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if seg_int(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                return False
    return True


def convert_instance(out_name: str, src_file: str):
    url = f"{RAW_BASE}/{src_file}"
    raw = json.loads(urllib.request.urlopen(url, timeout=20).read().decode("utf-8"))

    strip_h = float(raw["strip_height"])
    target_W = 1500.0
    target_L = 6000.0
    scale = target_W / strip_h

    items = raw["items"]
    demands = [int(it["demand"]) for it in items]
    g = reduce(math.gcd, demands) if demands else 1
    q_list = [d // g for d in demands]

    raw_areas = []
    cleaned_polys = []
    for it in items:
        poly = clean_polygon(it["shape"]["data"], scale)
        cleaned_polys.append(poly)
        raw_areas.append(abs(signed_area(poly)))

    a_set = sum(q * a for q, a in zip(q_list, raw_areas))
    while (a_set > 2_800_000.0 or sum(q_list) > 40) and max(q_list) > 1:
        q_list = [max(1, (q + 1) // 2) for q in q_list]
        a_set = sum(q * a for q, a in zip(q_list, raw_areas))

    if a_set > 2_500_000.0:
        extra_s = math.sqrt(1_800_000.0 / a_set)
        cleaned_polys = [
            [[round(x * extra_s, 5), round(y * extra_s, 5)] for x, y in poly]
            for poly in cleaned_polys
        ]
        raw_areas = [abs(signed_area(poly)) for poly in cleaned_polys]
        a_set = sum(q * a for q, a in zip(q_list, raw_areas))

    indexed = list(range(len(items)))
    if len(indexed) > 30:
        indexed.sort(key=lambda i: raw_areas[i], reverse=True)
        indexed = indexed[:30]

    pieces_out = []
    max_nv = 0
    total_q = 0
    for orig_i in indexed:
        poly = cleaned_polys[orig_i]
        if len(poly) < 3 or len(poly) > 256 or not is_simple_polygon(poly):
            continue
        max_nv = max(max_nv, len(poly))
        q = q_list[orig_i]
        total_q += q
        pieces_out.append(
            {
                "id": f"piece{len(pieces_out)}",
                "quantity": q,
                "vertices": poly,
            }
        )

    a_final = sum(p["quantity"] * abs(signed_area(p["vertices"])) for p in pieces_out)
    n_naive = int(math.floor((target_L * target_W) / a_final)) if a_final > 0 else 0

    out_obj = {"L": int(target_L), "W": int(target_W), "pieces": pieces_out}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{out_name}.json"
    out_path.write_text(json.dumps(out_obj, separators=(",", ":")) + "\n")
    print(
        f"  {out_name:20s} <- {src_file:15s} | types={len(pieces_out):2d} pcs/set={total_q:2d} "
        f"max_nv={max_nv:3d} A_set={a_final:10.1f} n_naive={n_naive:2d}"
    )


def main():
    print(f"Downloading & converting {len(TARGETS)} public ESICUP/Sparrow OOD datasets -> {OUT_DIR}/")
    for out_name, src_file in TARGETS:
        try:
            convert_instance(out_name, src_file)
        except Exception as e:
            print(f"  [ERROR] {out_name} ({src_file}): {e}")


if __name__ == "__main__":
    main()
