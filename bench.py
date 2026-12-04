#!/usr/bin/env python3
"""Benchmark Inkling-2-Mini through the running chat server's OpenAI API.

Measures time-to-first-token, prompt processing speed and generation speed
for several prompt sizes. Run inkling2mini.py first, then: python3 bench.py
"""
import json
import statistics
import sys
import time
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000") + "/v1/chat/completions"

FILLER = ("The history of computing spans mechanical calculators, vacuum tubes, transistors, "
          "integrated circuits and modern multicore processors. ")

CASES = [
    ("short Q, short answer", "What is the capital of Belgium? Answer in one sentence.", 64),
    ("short Q, long answer", "Write a ~400 word explanation of how a CPU cache works.", 600),
    ("code generation", "Write a Python function that parses a CSV file and returns the average of a numeric column, with error handling.", 500),
    ("~2k token prompt", FILLER * 110 + "\nSummarise the text above in 3 bullet points.", 200),
    ("~8k token prompt", FILLER * 440 + "\nSummarise the text above in 3 bullet points.", 200),
]
RUNS = 3


def run(prompt, max_tokens):
    body = json.dumps({
        "model": "inkling-2-mini", "stream": True, "max_tokens": max_tokens, "temperature": 0.7,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"reasoning_effort": "none"},
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; timings = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            j = json.loads(line[5:])
            d = (j.get("choices") or [{}])[0].get("delta", {})
            if ttft is None and (d.get("content") or d.get("reasoning_content")):
                ttft = time.perf_counter() - t0
            timings = j.get("timings", timings)
    total = time.perf_counter() - t0
    return dict(ttft=ttft or total, total=total, prompt_n=timings["prompt_n"],
                pp=timings["prompt_per_second"], gen_n=timings["predicted_n"],
                tg=timings["predicted_per_second"])


def main():
    run("hi", 8)  # warm-up
    rows = []
    print(f"{'case':24} {'prompt tok':>10} {'gen tok':>8} {'TTFT s':>7} {'prompt tok/s':>13} {'gen tok/s':>10} {'total s':>8}")
    for name, prompt, mt in CASES:
        rs = [run(prompt, mt) for _ in range(RUNS)]
        med = lambda k: statistics.median(r[k] for r in rs)
        row = dict(case=name, prompt_n=rs[0]["prompt_n"], gen_n=med("gen_n"), ttft=med("ttft"),
                   pp=med("pp"), tg=med("tg"), total=med("total"))
        rows.append(row)
        print(f"{name:24} {row['prompt_n']:>10} {row['gen_n']:>8.0f} {row['ttft']:>7.2f} {row['pp']:>13.1f} {row['tg']:>10.1f} {row['total']:>8.1f}")
    json.dump(rows, open("bench_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
