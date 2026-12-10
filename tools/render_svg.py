#!/usr/bin/env python3
"""
Renders a problem JSON + solution JSON pair into a crisp SVG (with piece colors by type,
set_id labels, fabric boundary, utilization & WA header) for visual nesting diagnostics!
"""
import json
import math
import sys
from pathlib import Path

PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
    "#0d9488", "#be123c", "#ca8a04", "#9333ea", "#0284c7",
    "#059669", "#e11d48", "#b45309", "#6d28d9", "#0369a1",
]


def polygon_area(verts):
    a = 0.0
    n = len(verts)
    for i in range(n):
        x0, y0 = verts[i]
        x1, y1 = verts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * abs(a)


def render(prob_path: Path, sol_path: Path, svg_path: Path, obstacles_path: Path = None):
    with open(prob_path) as f:
        prob = json.load(f)
    with open(sol_path) as f:
        sol = json.load(f)

    obstacles = list(prob.get("obstacles", prob.get("defects", [])))
    if obstacles_path is not None and obstacles_path.exists():
        obs_data = json.loads(obstacles_path.read_text())
        if isinstance(obs_data, dict):
            obs_data = obs_data.get("obstacles", obs_data.get("defects", []))
        obstacles.extend(obs_data)

    L = float(prob["L"])
    W = float(prob["W"])
    type_idx = {}
    type_rad = {}
    a_set = 0.0
    for idx, p in enumerate(prob["pieces"]):
        type_idx[p["id"]] = idx
        q = int(p["quantity"])
        if "radius" in p:
            r = float(p["radius"])
            type_rad[p["id"]] = r
            a_set += q * math.pi * r * r
        else:
            a_set += q * polygon_area(p["vertices"])

    placements = sol.get("placements", [])
    set_ids = sorted({pl["set_id"] for pl in placements})
    n_sets = len(set_ids)
    util = (n_sets * a_set) / (L * W) * 100.0 if (L * W) > 0 else 0.0
    wa = L * W - n_sets * a_set

    scale = 1400.0 / max(L, 1.0)
    margin = 40.0
    header_h = 46.0
    svg_w = L * scale + 2 * margin
    svg_h = W * scale + 2 * margin + header_h

    def tx(x):
        return margin + x * scale

    def ty(y):
        return header_h + margin + (W - y) * scale

    obs_suffix = f" | Defect Zones={len(obstacles)}" if obstacles else ""
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w:.1f}" height="{svg_h:.1f}" '
        f'viewBox="0 0 {svg_w:.1f} {svg_h:.1f}">',
        '<defs><pattern id="defectHatch" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#ef4444" stroke-width="2" stroke-opacity="0.7"/></pattern></defs>',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{margin:.1f}" y="30" fill="#f8fafc" font-family="monospace" font-size="18" font-weight="bold">'
        f'{prob_path.stem} | n={n_sets} sets | Util={util:.2f}% | WA={wa:,.0f} mm² | Pieces={len(placements)}{obs_suffix}</text>',
        f'<rect x="{margin:.1f}" y="{header_h + margin:.1f}" width="{L * scale:.2f}" height="{W * scale:.2f}" '
        f'fill="#1e293b" stroke="#94a3b8" stroke-width="2"/>',
    ]

    for ob in obstacles:
        verts = ob.get("vertices", ob) if isinstance(ob, dict) else ob
        if len(verts) >= 3:
            pts = " ".join(f"{tx(x):.2f},{ty(y):.2f}" for x, y in verts)
            cx = sum(x for x, _ in verts) / len(verts)
            cy = sum(y for _, y in verts) / len(verts)
            lines.append(
                f'<polygon points="{pts}" fill="url(#defectHatch)" stroke="#ef4444" stroke-width="2" stroke-dasharray="6,3"/>'
            )
            lines.append(
                f'<text x="{tx(cx):.1f}" y="{ty(cy):.1f}" fill="#fca5a5" font-family="monospace" font-size="13" '
                f'font-weight="bold" text-anchor="middle">DEFECT</text>'
            )

    for pl in placements:
        pid = pl["piece_id"]
        t = type_idx.get(pid, 0)
        color = PALETTE[t % len(PALETTE)]
        if "center" in pl:
            cx, cy = pl["center"]
            r = type_rad.get(pid, 10.0) * scale
            lines.append(
                f'<circle cx="{tx(cx):.2f}" cy="{ty(cy):.2f}" r="{r:.2f}" '
                f'fill="{color}" fill-opacity="0.72" stroke="#f8fafc" stroke-width="0.6"/>'
            )
        else:
            pts = " ".join(f"{tx(x):.2f},{ty(y):.2f}" for x, y in pl["vertices"])
            lines.append(
                f'<polygon points="{pts}" fill="{color}" fill-opacity="0.72" '
                f'stroke="#f8fafc" stroke-width="0.6"/>'
            )

    lines.append("</svg>\n")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(lines))
    print(f"Rendered {svg_path} (n={n_sets}, util={util:.2f}%)")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print("Usage: render_svg.py <problem.json> <solution.json> <out.svg> [obstacles.json]")
        sys.exit(1)
    obs_p = Path(sys.argv[4]) if len(sys.argv) == 5 else None
    render(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), obs_p)
