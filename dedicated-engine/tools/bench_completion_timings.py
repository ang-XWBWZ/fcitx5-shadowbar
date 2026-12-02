#!/usr/bin/env python3
"""Measure llama.cpp /completion timings (prompt / predicted tok/s) for a running server.

Example:
  bench_completion_timings.py --url http://127.0.0.1:18091 --n-predict 128 --runs 3
"""
import argparse
import json
import statistics
import time
import urllib.request

PROMPT = ("Translate to Chinese, output only the translation:\n\n"
          "Artificial intelligence is changing how people work. Modern models translate "
          "documents, summarize reports and answer questions in real time.")


def call(url, prompt, npred):
    body = {"prompt": prompt, "n_predict": npred, "temperature": 0.2, "top_k": 20,
            "top_p": 0.6, "repeat_penalty": 1.05, "cache_prompt": False, "stream": False}
    req = urllib.request.Request(url.rstrip("/") + "/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r).get("timings", {})


def main():
    ap = argparse.ArgumentParser(description="llama.cpp /completion timings")
    ap.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:18091")
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    call(args.url, "hello", min(8, args.n_predict))  # warm-up
    gens, prefs = [], []
    for _ in range(args.runs):
        t = call(args.url, "[%d] " % time.time_ns() + PROMPT, args.n_predict)
        if t.get("predicted_per_second"):
            gens.append(t["predicted_per_second"])
        if t.get("prompt_per_second"):
            prefs.append(t["prompt_per_second"])
    print(json.dumps({
        "runs": args.runs,
        "decode_tok_s_median": round(statistics.median(gens), 2) if gens else None,
        "prefill_tok_s_median": round(statistics.median(prefs), 2) if prefs else None,
        "decode_tok_s_all": [round(x, 2) for x in gens],
        "prefill_tok_s_all": [round(x, 2) for x in prefs],
    }))


if __name__ == "__main__":
    main()
