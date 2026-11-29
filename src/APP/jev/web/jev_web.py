#!/usr/bin/env python3
###############################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
###############################################################################
"""Open-Jev demo page: typed decisions (choice / noul / score) answered live by Open-Jev 9B.

    jev_web.py --openjev <Open-Jev source dir> --checkpoint <checkpoint dir> [--port 8102] [--device cuda:0]

The MI210 backend is Open-Jev's own predictor (src/jev/serving.py), so the probabilities are exactly the
released model's. Every answer reports input tokens (summed over candidate sequences), seconds and tokens/s.
"""
import argparse
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
MAX_BODY = 1 << 20


class Backends:
    def __init__(self, a):
        sys.path.insert(0, a.openjev)
        import torch
        from jev.serving import load_predictor
        t0 = time.time()
        self.pred = load_predictor(checkpoint=a.checkpoint, device=a.device, max_length=4096,
                                   batch_size=a.batch, backend=a.backend)
        self.lock = threading.Lock()
        self.info = {"model": "Open-Jev 9B (Qwen3.5-9B + LoRA + decision head)", "device": torch.cuda.get_device_name(0),
                     "torch": torch.__version__, "hip": torch.version.hip, "backend": a.backend,
                     "load_seconds": round(time.time() - t0, 1)}
        self.pred.predict({"state": "warm up", "questions": {"q": {"type": "noul", "instructions": "Is this a test?"}}})

    def decide(self, request):
        with self.lock:
            r = self.pred.predict(request)
        sec = r["metadata"]["inference_seconds"]
        tok = r["usage"]["input_tokens"]
        r["perf"] = {"backend": "mi210", "seconds": sec, "input_tokens": tok, "tokens_per_second": tok / sec if sec else 0}
        return r


def make_handler(be):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._send(200, be.info)
            elif self.path == "/health":
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/decide":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "request body too large or empty"})
            try:
                self._send(200, be.decide(json.loads(self.rfile.read(n))))
            except ValueError as e:
                self._send(400, {"error": str(e)})
            except Exception as e:  # report, keep serving
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, format, *args):  # noqa: A002 (base-class parameter name)
            sys.stderr.write("[jev_web] " + format % args + "\n")
    return H


def main():
    ap = argparse.ArgumentParser(description="Open-Jev demo page")
    ap.add_argument("--openjev", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8102)
    a = ap.parse_args()
    be = Backends(a)
    print(f"[jev_web] ready on http://{a.host}:{a.port}/  {be.info}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(be)).serve_forever()


if __name__ == "__main__":
    main()
