#!/usr/bin/env python3
"""HTTP concurrency benchmark for shadowbar-hy-engine / llama-server.

Sends N simultaneous requests and reports aggregate throughput + latency.

Examples:
  bench_http_concurrent.py --url http://127.0.0.1:18099 --mode openai --concurrency 8 --max-tokens 64
  bench_http_concurrent.py --url http://127.0.0.1:8080  --mode llama  --concurrency 16 --max-tokens 48 --big

Modes:
  openai  POST {url}/v1/chat/completions  (dedicated engine, llama-server)
  llama   POST {url}/completion           (llama.cpp native, returns timings)

Output: one JSON object with concurrency, makespan_s, total_completion_tokens,
total_prompt_tokens, agg_gen_tok_s (completion only), agg_total_tok_s (prompt+completion),
lat_p50_s, lat_p90_s, errors.
"""
import argparse
import json
import math
import threading
import time
import urllib.request

SMALL = ("Translate to Chinese, output only the translation:\n\n"
         "Artificial intelligence is changing how people work. Modern models translate "
         "documents, summarize reports and answer questions in real time.")
BIG = SMALL + (" Efficient low-bit quantization matters for running them on affordable "
               "hardware and edge devices.") * 8


def pct(vals, q):
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(v[lo] if lo == hi else v[lo] * (hi - k) + v[hi] * (k - lo), 3)


def build_request(args, nonce):
    prompt = BIG if args.big else SMALL
    text = "[" + str(nonce) + "] " + prompt
    if args.mode == "llama":
        url = args.url.rstrip("/") + "/completion"
        body = {"prompt": text, "n_predict": args.max_tokens, "temperature": 0.2,
                "top_k": 20, "top_p": 0.6, "repeat_penalty": 1.05,
                "cache_prompt": False, "stream": False}
    else:
        url = args.url.rstrip("/") + "/v1/chat/completions"
        body = {"model": args.model, "messages": [{"role": "user", "content": text}],
                "temperature": 0.2, "top_p": 0.6, "top_k": 20,
                "repeat_penalty": 1.05, "max_tokens": args.max_tokens, "stream": False}
    data = json.dumps(body).encode()
    return urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})


def worker(i, args, barrier, lock, results):
    req = build_request(args, "%d-%d" % (i, time.time_ns()))
    barrier.wait()
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            d = json.load(r)
        dt = time.perf_counter() - t0
        if args.mode == "llama":
            tm = d.get("timings", {})
            ct = tm.get("predicted_n") or 0
            pt = tm.get("prompt_n") or 0
        else:
            u = d.get("usage", {})
            ct = u.get("completion_tokens") or 0
            pt = u.get("prompt_tokens") or 0
        with lock:
            results.append((dt, ct, pt))
    except Exception:
        with lock:
            results.append((time.perf_counter() - t0, 0, 0))


def main():
    ap = argparse.ArgumentParser(description="HTTP concurrency benchmark")
    ap.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:18099")
    ap.add_argument("--mode", choices=["openai", "llama"], default="openai")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--model", default="hy-mt2-1.8b-2bit")
    ap.add_argument("--big", action="store_true", help="use a large (~500 token) prompt")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    results = []
    lock = threading.Lock()
    barrier = threading.Barrier(args.concurrency)
    threads = []
    t0 = time.perf_counter()
    for i in range(args.concurrency):
        t = threading.Thread(target=worker, args=(i, args, barrier, lock, results))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    makespan = time.perf_counter() - t0
    cts = [c for _, c, _ in results]
    pts = [p for _, _, p in results]
    dts = [dt for dt, _, _ in results]
    tot_c = sum(cts)
    tot_all = tot_c + sum(pts)
    print(json.dumps({
        "concurrency": args.concurrency,
        "mode": args.mode,
        "makespan_s": round(makespan, 2),
        "total_completion_tokens": tot_c,
        "total_prompt_tokens": sum(pts),
        "agg_gen_tok_s": round(tot_c / makespan, 1) if makespan > 0 else None,
        "agg_total_tok_s": round(tot_all / makespan, 1) if makespan > 0 else None,
        "lat_p50_s": pct(dts, 0.5),
        "lat_p90_s": pct(dts, 0.9),
        "errors": sum(1 for c in cts if c == 0),
    }))


if __name__ == "__main__":
    main()
