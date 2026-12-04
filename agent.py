"""Coding agent loop for Inkling-2-Mini: tools that act inside one workspace folder."""
import difflib
import fnmatch
import http.client
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

IGNORE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
               ".next", ".idea", ".vscode", "target", ".mypy_cache", ".pytest_cache", "models"}
MAX_OUTPUT = 12000
MAX_STEPS = 40

TOOLS = [
    {"name": "list_files",
     "description": "List files and folders in the project (recursive, ignores .git, node_modules, etc.).",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string", "description": "Folder relative to the project root. Default '.'"},
         "max_depth": {"type": "integer", "description": "How deep to recurse. Default 3"}}}},
    {"name": "read_file",
     "description": "Read a text file from the project. Returns numbered lines.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"},
         "start_line": {"type": "integer", "description": "1-based, default 1"},
         "end_line": {"type": "integer", "description": "Inclusive, default start+399"}},
         "required": ["path"]}},
    {"name": "search",
     "description": "Search file contents in the project with a regular expression. Returns file:line: text matches.",
     "parameters": {"type": "object", "properties": {
         "pattern": {"type": "string", "description": "Python regular expression"},
         "path": {"type": "string", "description": "Folder to search, default '.'"},
         "glob": {"type": "string", "description": "Optional filename filter like '*.py'"}},
         "required": ["pattern"]}},
    {"name": "write_file",
     "description": "Create a new file or fully overwrite an existing one. Parent folders are created.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}},
         "required": ["path", "content"]}},
    {"name": "edit_file",
     "description": "Replace an exact snippet of text in a file. old_text must appear exactly once "
                    "(include enough surrounding lines to make it unique). Read the file first.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
         "required": ["path", "old_text", "new_text"]}},
    {"name": "run_command",
     "description": "Run a shell command (zsh) in the project root, e.g. to run tests, install packages, "
                    "use git or execute a script. Returns exit code and output. Non-interactive only.",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string"},
         "timeout": {"type": "integer", "description": "Seconds, default 120, max 600"}},
         "required": ["command"]}},
]
OPENAI_TOOLS = [{"type": "function", "function": t} for t in TOOLS]
MUTATING = {"write_file", "edit_file"}
COMMANDS = {"run_command"}

SYSTEM_PROMPT = """You are Inkling Code, an autonomous coding agent running locally on the user's Mac.
You are working inside the project folder: {ws}
All file paths are relative to that folder. You cannot touch files outside it.

How to work:
- Explore first: use list_files, search and read_file to understand the code before changing it.
- Make changes with edit_file (small targeted edits) or write_file (new files / full rewrites).
- Always read a file before editing it, and match the existing style.
- Use run_command to run tests, linters, builds or scripts and verify your work. Fix what fails.
- Keep going, calling tools, until the task is fully done. Do not ask the user for permission; the app handles approvals.
- If a tool call is denied by the user, do not retry it; adapt or explain.
- When finished, reply with a short summary of what you changed and how you verified it.

Project snapshot (top level):
{tree}
"""


class Workspace:
    def __init__(self, root: str):
        self.root = Path(os.path.expanduser(root)).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Not a folder: {self.root}")

    def path(self, p: str | None) -> Path:
        p = (p or ".").strip()
        cand = Path(p) if os.path.isabs(p) else self.root / p
        cand = cand.resolve()
        if cand != self.root and not cand.is_relative_to(self.root):
            raise ValueError(f"Path is outside the project: {p}")
        return cand

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.root)) or "."

    # ---- tools ----
    def list_files(self, path=".", max_depth=3):
        base = self.path(path)
        lines, count = [], 0
        def walk(d: Path, depth: int):
            nonlocal count
            try:
                entries = sorted(d.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            except PermissionError:
                return
            for e in entries:
                if e.name in IGNORE_DIRS or e.name == ".DS_Store":
                    continue
                count += 1
                if count > 400:
                    return
                lines.append("  " * depth + e.name + ("/" if e.is_dir() else ""))
                if e.is_dir() and depth + 1 < max_depth:
                    walk(e, depth + 1)
        walk(base, 0)
        if count > 400:
            lines.append("... (truncated, use a deeper path)")
        return "\n".join(lines) or "(empty folder)"

    def read_file(self, path, start_line=1, end_line=None):
        f = self.path(path)
        text = f.read_text(errors="replace").splitlines()
        start = max(1, int(start_line or 1))
        end = min(len(text), int(end_line or start + 399))
        out = "\n".join(f"{i:>5}  {text[i - 1]}" for i in range(start, end + 1))
        if end < len(text):
            out += f"\n... ({len(text)} lines total; read more with start_line={end + 1})"
        return out or "(empty file)"

    def search(self, pattern, path=".", glob=None):
        rx = re.compile(pattern)
        base = self.path(path)
        hits = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
            for name in filenames:
                if glob and not fnmatch.fnmatch(name, glob):
                    continue
                fp = Path(dirpath) / name
                try:
                    if fp.stat().st_size > 2_000_000:
                        continue
                    for n, line in enumerate(fp.read_text(errors="strict").splitlines(), 1):
                        if rx.search(line):
                            hits.append(f"{self.rel(fp)}:{n}: {line.strip()[:200]}")
                            if len(hits) >= 200:
                                return "\n".join(hits) + "\n... (200+ matches, narrow the search)"
                except (UnicodeDecodeError, OSError):
                    continue
        return "\n".join(hits) or "No matches."

    def write_file(self, path, content):
        f = self.path(path)
        existed = f.exists()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
        return f"{'Overwrote' if existed else 'Created'} {self.rel(f)} ({len(content.splitlines())} lines)"

    def edit_file(self, path, old_text, new_text):
        f = self.path(path)
        src = f.read_text()
        n = src.count(old_text)
        if n == 0:
            raise ValueError("old_text not found in file. Read the file again and copy the exact text.")
        if n > 1:
            raise ValueError(f"old_text appears {n} times. Include more surrounding lines so it is unique.")
        f.write_text(src.replace(old_text, new_text, 1))
        return f"Edited {self.rel(f)}"

    def run_command(self, command, timeout=120):
        timeout = max(1, min(int(timeout or 120), 600))
        try:
            p = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True,
                               timeout=timeout, executable="/bin/zsh", stdin=subprocess.DEVNULL)
            out = (p.stdout + ("\n" + p.stderr if p.stderr else "")).strip()
            return f"exit code {p.returncode}\n{out}"
        except subprocess.TimeoutExpired as e:
            return f"Timed out after {timeout}s\n{(e.stdout or '')}"

    # ---- previews for approval ----
    def preview(self, name, args):
        try:
            if name == "run_command":
                return "$ " + args.get("command", "")
            f = self.path(args.get("path"))
            old = f.read_text(errors="replace") if f.exists() else ""
            if name == "write_file":
                new = args.get("content", "")
            else:
                new = old.replace(args.get("old_text", ""), args.get("new_text", ""), 1)
            diff = difflib.unified_diff(old.splitlines(), new.splitlines(),
                                        f"a/{args.get('path')}", f"b/{args.get('path')}", lineterm="", n=2)
            return "\n".join(diff)[:MAX_OUTPUT] or "(no changes)"
        except Exception as e:
            return f"(preview unavailable: {e})"

    def call(self, name, args):
        fn = getattr(self, name, None)
        if name not in {t["name"] for t in TOOLS} or fn is None:
            raise ValueError(f"Unknown tool {name}")
        out = fn(**args)
        if len(out) > MAX_OUTPUT:
            out = out[:MAX_OUTPUT] + f"\n... (output truncated, {len(out)} chars total)"
        return out


# ---- approvals (shared between request threads) ----
_pending: dict[str, dict] = {}


def resolve_approval(call_id: str, allow: bool) -> bool:
    p = _pending.get(call_id)
    if not p:
        return False
    p["allow"] = allow
    p["event"].set()
    return True


class ClientGone(Exception):
    pass


def needs_approval(name, mode):
    if mode == "auto":
        return False
    if name in COMMANDS:
        return True
    return name in MUTATING and mode == "ask"


def run_agent(llama_host, llama_port, workspace: str, messages: list, effort: str, mode: str, emit):
    """Run tool-calling turns until the model answers without tool calls.
    `emit(dict)` streams an event to the browser; it raises ClientGone if the user stopped."""
    ws = Workspace(workspace)
    system = {"role": "system", "content": SYSTEM_PROMPT.format(ws=ws.root, tree=ws.list_files(".", 1))}
    history = [system] + messages
    totals = {"steps": 0, "gen": 0, "gen_ms": 0.0, "prompt": 0, "t0": time.time()}

    for _ in range(MAX_STEPS):
        msg = _stream_completion(llama_host, llama_port, history, effort, emit, totals)
        history.append(msg)
        emit({"type": "message", "message": msg})
        calls = msg.get("tool_calls") or []
        if not calls:
            break
        for tc in calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            ev = {"type": "tool_call", "id": tc["id"], "name": name, "args": args}
            if name in MUTATING or name in COMMANDS:
                ev["preview"] = ws.preview(name, args)
            emit(ev)
            allowed = True
            if needs_approval(name, mode):
                pend = {"event": threading.Event(), "allow": False}
                _pending[tc["id"]] = pend
                emit({"type": "approval", "id": tc["id"]})
                try:
                    while not pend["event"].wait(1.0):
                        emit({"type": "ping"})  # detects a closed browser tab
                finally:
                    _pending.pop(tc["id"], None)
                allowed = pend["allow"]
            if not allowed:
                ok, out = False, "The user denied this action."
            else:
                try:
                    ok, out = True, ws.call(name, args)
                except Exception as e:
                    ok, out = False, f"Error: {e}"
            emit({"type": "tool_result", "id": tc["id"], "ok": ok, "output": out})
            tool_msg = {"role": "tool", "tool_call_id": tc["id"], "name": name, "content": out}
            history.append(tool_msg)
            emit({"type": "message", "message": tool_msg})
    else:
        emit({"type": "content", "text": "\n\n_(Stopped after reaching the step limit.)_"})

    emit({"type": "stats", "steps": totals["steps"], "gen": totals["gen"],
          "gen_tps": totals["gen"] / (totals["gen_ms"] / 1000) if totals["gen_ms"] else 0,
          "prompt": totals["prompt"], "total": time.time() - totals["t0"]})


def _stream_completion(host, port, history, effort, emit, totals):
    body = json.dumps({
        "model": "inkling-2-mini", "stream": True, "messages": history, "tools": OPENAI_TOOLS,
        "chat_template_kwargs": {"reasoning_effort": effort}, "temperature": 0.3,
    })
    conn = http.client.HTTPConnection(host, port, timeout=3600)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"llama-server error {resp.status}: {resp.read()[:500].decode(errors='replace')}")
        content, reasoning, calls, timings = "", "", {}, None
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            j = json.loads(line[5:])
            timings = j.get("timings") or timings
            delta = (j.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning += delta["reasoning_content"]
                emit({"type": "reasoning", "text": delta["reasoning_content"]})
            if delta.get("content"):
                content += delta["content"]
                emit({"type": "content", "text": delta["content"]})
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    finally:
        conn.close()  # if the browser left (ClientGone), this cancels generation
    if timings:
        totals["steps"] += 1
        totals["gen"] += timings.get("predicted_n", 0)
        totals["gen_ms"] += timings.get("predicted_ms", 0)
        totals["prompt"] += timings.get("prompt_n", 0)
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = [{"id": c["id"] or f"call_{i}_{int(time.time()*1000)}", "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"]}}
                             for i, c in sorted(calls.items())]
    return msg
