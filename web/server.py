#!/usr/bin/env python3
"""
Lightweight zero-dependency local web server for IT Hackathon 2026 Nesting Visualizer.
Calls the compiled native C++20 binary (./build/solver) and independent exact checker (./build/check_cli).
"""
import http.server
import json
import os
import re
import socketserver
import subprocess
import tempfile
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
WEB_DIR = WORKSPACE / "web"
SOLVER_BIN = WORKSPACE / "build" / "solver"
CHECKER_BIN = WORKSPACE / "build" / "check_cli"
STRESS_DIR = WORKSPACE / "tests" / "stress_cases"
TRAIN_DIR = Path(
    "/home/tan_tai/.gemini/antigravity/brain/bffc2874-5e15-4b1b-a43f-7f8fc37eaa49/scratch/ITHackathon/train"
)

SAMPLE_CATALOG = [
    ("set_000000", "Training #0000 (Web Demo Ref, 6 types)", TRAIN_DIR / "set_000000.json"),
    ("set_000902", "Training #0902 (Deep U-Shape Solidity 0.42)", TRAIN_DIR / "set_000902.json"),
    ("set_000376", "Training #0376 (High-Density ~500 pieces)", TRAIN_DIR / "set_000376.json"),
    ("set_000015", "Training #0015 (Max Complexity 40 pcs/set)", TRAIN_DIR / "set_000015.json"),
    ("set_000793", "Training #0793 (Largest Concave Pocket)", TRAIN_DIR / "set_000793.json"),
    ("set_000458", "Training #0458 (Thin Needle Aspect 28:1)", TRAIN_DIR / "set_000458.json"),
    ("stress_01_circles_256v", "Stress #1 (Circles + 256-Vertex U-Shape)", STRESS_DIR / "stress_01_circles_256v.json"),
    ("stress_02_far_neg_micro", "Stress #2 ([1e6,1e6] + Negative + 0.02mm)", STRESS_DIR / "stress_02_far_neg_micro.json"),
    ("stress_03_longer_than_W", "Stress #3 (2100mm Beam > W=1500mm)", STRESS_DIR / "stress_03_longer_than_W.json"),
    ("stress_04_impossible_n0", "Stress #4 (Impossible n=0 Edge Case)", STRESS_DIR / "stress_04_impossible_n0.json"),
]

OOD_DIR = WORKSPACE / "tests" / "ood_esicup"
if OOD_DIR.exists():
    for _p in sorted(OOD_DIR.glob("*.json")):
        SAMPLE_CATALOG.append((_p.stem, f"OOD International: {_p.stem}", _p))


def parse_checker(line: str):
    m = re.search(
        r"valid=(\w+)\s+n=(\d+)\s+A_set=([\d.]+)\s+WA=([\d.]+)\s+util=([\d.]+)%\s+max_fit_err=([\deE.+-]+)\s+min_gap=([\d.eE+-]+)\s+errors=(\d+)",
        line,
    )
    if not m:
        return {"valid": False, "raw": line}
    return {
        "valid": m.group(1) == "true",
        "n": int(m.group(2)),
        "A_set": float(m.group(3)),
        "WA": float(m.group(4)),
        "util_pct": float(m.group(5)),
        "max_fit_err": float(m.group(6)),
        "min_gap": float(m.group(7)),
        "errors": int(m.group(8)),
    }


class NestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def send_json(self, code: int, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/samples":
            items = []
            for sid, label, p in SAMPLE_CATALOG:
                if p.exists():
                    items.append({"id": sid, "label": label})
            self.send_json(200, {"samples": items})
            return
        if self.path.startswith("/api/sample/"):
            sid = self.path.split("/api/sample/", 1)[1]
            for cid, _, p in SAMPLE_CATALOG:
                if cid == sid and p.exists():
                    self.send_json(200, json.loads(p.read_text()))
                    return
            self.send_json(404, {"error": "Sample not found"})
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/solve":
            self.send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw.decode("utf-8"))
            problem = req["problem"]
            time_sec = max(1.0, min(112.0, float(req.get("time_limit", 10.0))))
            mode = req.get("mode", "auto")
            if mode not in ("auto", "flat", "periodic"):
                mode = "auto"
        except Exception as e:
            self.send_json(400, {"error": f"Invalid payload: {e}"})
            return

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.json"
            out_path = Path(td) / "out.json"
            in_path.write_text(json.dumps(problem))

            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    str(SOLVER_BIN),
                    str(in_path),
                    str(out_path),
                    "--time",
                    str(time_sec),
                    "--mode",
                    mode,
                    "--verbose",
                ],
                capture_output=True,
                text=True,
            )
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0 or not out_path.exists():
                self.send_json(500, {"error": "Solver failed", "stderr": proc.stderr})
                return

            chk = subprocess.run(
                [str(CHECKER_BIN), str(in_path), str(out_path)],
                capture_output=True,
                text=True,
            )
            solution = json.loads(out_path.read_text())
            src = "unknown"
            for line in proc.stderr.splitlines():
                if line.startswith("[DONE]"):
                    ms = re.search(r"src=(\S+)", line)
                    if ms:
                        src = ms.group(1)

            self.send_json(
                200,
                {
                    "solution": solution,
                    "check": parse_checker(chk.stdout.strip()),
                    "runtime_s": round(elapsed, 3),
                    "winning_strategy": src,
                    "log": proc.stderr,
                },
            )


def main():
    port = int(os.environ.get("PORT", "8080"))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), NestHandler) as httpd:
        print(f"IT Hackathon 2026 Nesting Visualizer running at http://127.0.0.1:{port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
