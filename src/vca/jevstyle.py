"""Serve the local Jev-Style v3 visibility readout in its own environment."""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from vca.visibility import head_tail


QUESTION = "How much of this past tool result should a coding agent retain for its current goal?"
OPTIONS = {
    "hide": "The result is redundant or irrelevant. Retain only command and exit status.",
    "short": "Only its first line is needed to keep track of past work.",
    "long": "Important details are present near the start or end. Retain those excerpts.",
    "full": "The exact complete result is likely needed to decide or verify the next change.",
}
MAX_CHARS = 2400


class Classifier:
    def __init__(self, model_dir, device, cuda_device):
        import torch

        self.torch = torch
        self.device = device
        self.device_label = f"cuda:{cuda_device}" if device == "cuda" else "cpu"
        if device == "cuda":
            limit = 4 * 1024**3
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, limit / total), device=0)
        sys.path.insert(0, str(model_dir.resolve()))
        from jev_style_decision import JevStyleDecision

        self.model = JevStyleDecision(
            model_dir, device=device, dtype="float16" if device == "cuda" else "float32",
            max_len=2048,
        )

    def decide(self, data):
        state = {
            "goal": head_tail(data["goal"], 1500),
            "command": data["command"][:200],
            "exit": data["exit"],
            "output": head_tail(data["output"], MAX_CHARS),
        }
        result = self.model.decide(state, QUESTION, options=OPTIONS, qtype="choice")
        probabilities = result["probabilities"]
        return {
            "level": max(OPTIONS, key=probabilities.__getitem__),
            "input_tokens": result["input_tokens"],
            "peak_gpu_mib": self.peak_gpu_mib(),
            "device": self.device_label,
        }

    def peak_gpu_mib(self):
        if self.device != "cuda":
            return None
        return round(self.torch.cuda.max_memory_reserved() / 1024**2, 2)


def _serve(classifier, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self._reply(200, {"device": classifier.device_label, "peak_gpu_mib": classifier.peak_gpu_mib()})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/decide":
                self.send_error(404)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request length")
                result = classifier.decide(json.loads(self.rfile.read(length)))
            except (ValueError, RuntimeError, TypeError, KeyError) as exc:
                self._reply(500, {"error": str(exc)})
            else:
                self._reply(200, result)

        def _reply(self, status, data):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_request(self, code="-", size="-"):
            if str(code) != "200":
                super().log_request(code, size)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("device", choices=("cuda", "cpu"))
    parser.add_argument("--cuda-device", type=int, choices=(0, 1), default=0)
    parser.add_argument("--port", type=int, default=8715)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device) if args.device == "cuda" else ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    classifier = Classifier(args.model_dir, args.device, args.cuda_device)
    if args.probe:
        # A dense snippet exercises the bounded context used for live requests.
        sample = {"goal": "Select evidence used by the next tool call. " * 34, "command": "sed -n '1,80p' module.py",
                  "exit": 1, "output": "A=&  i?]:// a8 %; _5 ]x\n" * 110}
        print(json.dumps(classifier.decide(sample)))
        return
    _serve(classifier, args.port)


if __name__ == "__main__":
    main()
