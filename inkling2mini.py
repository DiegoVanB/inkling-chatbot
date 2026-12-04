#!/usr/bin/env python3
"""Local ChatGPT-style chat + coding agent for Inkling-2-Mini.

Starts llama-server with the GGUF model on 127.0.0.1:8081 and serves the
web UI on http://127.0.0.1:8000, proxying /v1/* to llama-server.
/api/agent runs the Code-mode agent loop (see agent.py) inside a project folder.

Usage:  python3 inkling2mini.py [--model PATH] [--port 8000] [--ctx 32768]
"""
import argparse
import atexit
import http.client
import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import agent

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "Inkling-2-Mini-UD-Q3_K_XL.gguf"
LLAMA_HOST, LLAMA_PORT = "127.0.0.1", 8081


def start_llama(model: Path, ctx: int) -> subprocess.Popen:
    exe = shutil.which("llama-server")
    if not exe:
        sys.exit("llama-server not found. Install it with: brew install llama.cpp")
    if not model.exists():
        sys.exit(f"Model not found: {model}")
    cmd = [
        exe, "-m", str(model),
        "--host", LLAMA_HOST, "--port", str(LLAMA_PORT),
        "-c", str(ctx), "-ngl", "999", "--jinja", "-fa", "on",
        "--alias", "inkling-2-mini", "--no-webui",
    ]
    log = open(ROOT / "llama-server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(lambda: proc.poll() is None and proc.terminate())
    print("Loading model", end="", flush=True)
    while True:
        if proc.poll() is not None:
            sys.exit("\nllama-server exited, see llama-server.log")
        try:
            with urllib.request.urlopen(f"http://{LLAMA_HOST}:{LLAMA_PORT}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        print(".", end="", flush=True)
        time.sleep(1)
    print(" ready.", flush=True)
    return proc


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (ROOT / "static" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith(("/v1/", "/health", "/props")):
            self.proxy()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/v1/"):
            self.proxy()
        elif self.path == "/api/agent":
            self.agent()
        elif self.path == "/api/approve":
            j = self.read_json()
            self.send_json({"ok": agent.resolve_approval(j.get("id", ""), bool(j.get("allow")))})
        elif self.path == "/api/workspace":
            j = self.read_json()
            try:
                ws = agent.Workspace(j.get("path", ""))
                self.send_json({"ok": True, "path": str(ws.root),
                                "is_git": (ws.root / ".git").exists(), "tree": ws.list_files(".", 1)})
            except Exception as e:
                self.send_json({"ok": False, "error": str(e)})
        else:
            self.send_error(404)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def agent(self):
        """Streams agent events as newline-delimited JSON."""
        j = self.read_json()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(ev):
            data = (json.dumps(ev) + "\n").encode()
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise agent.ClientGone()

        try:
            agent.run_agent(LLAMA_HOST, LLAMA_PORT, j["workspace"], j["messages"],
                            j.get("effort", "low"), j.get("mode", "ask"), emit)
            emit({"type": "done"})
        except agent.ClientGone:
            return
        except Exception as e:
            try:
                emit({"type": "error", "error": str(e)})
            except agent.ClientGone:
                return
        try:
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def proxy(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        conn = http.client.HTTPConnection(LLAMA_HOST, LLAMA_PORT, timeout=3600)
        conn.request(self.command, self.path, body=body,
                     headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        resp = conn.getresponse()
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while True:
                chunk = resp.read1(8192)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass  # user pressed Stop; closing the upstream conn cancels generation
        finally:
            conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ctx", type=int, default=32768)
    args = ap.parse_args()

    start_llama(args.model, args.ctx)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"Chat UI: http://127.0.0.1:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
