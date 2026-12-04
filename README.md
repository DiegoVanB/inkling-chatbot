# Inkling 2 Mini — local chat & coding agent

A ChatGPT-style chat UI for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), running fully offline on Apple Silicon via [llama.cpp](https://github.com/ggml-org/llama.cpp) (Metal).

It also includes a local coding agent: switch the header toggle to **Code**, open a project folder, and describe a task. The model works in a loop, calling tools until the task is done.

> The official checkpoint is NVFP4 (NVIDIA-only), so this project uses the `unsloth/Inkling-2-Mini-GGUF` **UD-Q3_K_XL** quant (13.6 GB, 96.3% top-token agreement with Q8).

## Requirements

- macOS on Apple Silicon (M-series), with enough RAM for the model (~16 GB+ recommended)
- [Homebrew](https://brew.sh)
- Python 3.10+ (standard library only — no pip installs)

## Setup

1. Install llama.cpp (needs >= 1.1.0 for the `inkling2_loop` architecture):

   ```bash
   brew install llama.cpp
   ```

2. Download the model (~13.6 GB):

   ```bash
   mkdir -p models && curl -L -o models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
     https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q3_K_XL.gguf
   ```

3. Run:

   ```bash
   python inkling2mini.py
   ```

   Then open http://127.0.0.1:8000

The script starts `llama-server` on `127.0.0.1:8081` and serves the web UI on port 8000, proxying `/v1/*` to the model server.

### Options

```bash
python inkling2mini.py --help
# --model PATH   model file (default: models/Inkling-2-Mini-UD-Q3_K_XL.gguf)
# --port PORT    web UI port (default: 8000)
# --ctx N        context size (default: 32768)
```

## Code mode (local coding agent)

Switch the header toggle to **Code**, open a project folder, and describe a task. The model works in a loop, calling tools until the task is done (see `agent.py`):

| Tool | What it does |
|---|---|
| `list_files`, `read_file`, `search` | Explore the project (always allowed) |
| `write_file`, `edit_file` | Create or change files (diff preview shown) |
| `run_command` | Run shell commands in the project root: tests, builds, git… |

**Permissions** (header dropdown): *Ask before edits & commands* (default), *Auto-edit, ask for commands*, or *Allow everything*. File tools refuse paths outside the project folder. `run_command` runs as your user with the project as working directory, so it is **not** sandboxed — review commands before allowing them.

## Benchmarks

Measured on an M2 Max (64 GB, 38-core GPU) with the UD-Q3_K_XL quant:

| Test | Inkling 2 Mini Q3_K_XL | Llama 3.1 8B Q4_K_M (reference) |
|---|---|---|
| Generation (tg128) | 26.5 tok/s | 55.9 tok/s |
| Prompt processing (pp512) | 266 tok/s | 506 tok/s |
| Prompt processing (pp2048) | 229 tok/s | 490 tok/s |

To reproduce, with the server running: `python3 bench.py` (writes `bench_results.json`).

## Project layout

```
inkling2mini.py   # server: starts llama-server, serves the UI, proxies /v1/*
agent.py          # coding-agent loop and tools
bench.py          # benchmark script
static/index.html # chat/code UI
models/           # GGUF model (gitignored)
```

## Notes & limitations

- Apple Silicon only; the model is not runnable on NVIDIA GPUs with this quant.
- Everything runs locally on `127.0.0.1`; nothing is sent to the cloud.
- The coding agent is powerful and not sandboxed — use the default *Ask before edits & commands* mode and review diffs and commands.

## License

MIT (see `LICENSE`). The model weights are subject to their own license (see the Hugging Face model card).
