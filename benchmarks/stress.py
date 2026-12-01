#!/usr/bin/env python3
"""Concurrent translation benchmark / stress client for OpenAI-compatible servers.

Measures TTFT, total latency, decode tok/s and aggregate throughput.
Supports chat (/v1/chat/completions) and raw completion (/completion) modes.
"""
import argparse, json, sys, time, threading, urllib.error, urllib.request, statistics

def load_corpus(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def pctl(vals, p):
    if not vals: return 0.0
    s = sorted(vals)
    k = max(0, min(len(s)-1, int(round((p/100.0)*(len(s)-1)))))
    return s[k]

def build_payload(mode, model, prompt, max_tokens, stream):
    if mode == "chat":
        return "/v1/chat/completions", {
            "model": model, "stream": stream, "temperature": 0.7, "top_p": 0.8,
            "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    else:
        return "/completion", {
            "model": model, "stream": stream, "temperature": 0.7, "top_p": 0.8,
            "n_predict": max_tokens, "prompt": prompt}

def one_request(base, path, payload, timeout):
    url = base.rstrip("/") + path
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST")
    t0 = time.perf_counter(); first = None; chunks = 0; usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                if "delta" in ch[0]:
                    piece = (ch[0]["delta"] or {}).get("content")
                else:
                    piece = ch[0].get("text")
                if piece:
                    if first is None: first = time.perf_counter()
                    chunks += 1
    t1 = time.perf_counter()
    if usage and usage.get("completion_tokens"):
        ntok = usage["completion_tokens"]
    elif usage and usage.get("completion_tokens") == 0:
        ntok = chunks
    else:
        ntok = chunks
    ttft = ((first - t0) * 1000.0) if first else (t1 - t0)*1000.0
    total = (t1 - t0) * 1000.0
    gen = max(1e-6, t1 - (first if first else t0))
    return {"ttft_ms": ttft, "total_ms": total, "tokens": ntok, "decode_tok_s": ntok/gen}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:18090")
    ap.add_argument("--model", default="hy-mt2-1.8b-2bit")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--mode", choices=["chat","completion"], default="chat")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--label", default="run")
    ap.add_argument("--stream", type=int, default=1)
    a = ap.parse_args()

    cases = load_corpus(a.corpus)
    prompts = [c["prompt"] for c in cases]
    path, _ = build_payload(a.mode, a.model, "", a.max_tokens, True)

    # warmup
    for i in range(a.warmup):
        try:
            one_request(a.endpoint, path, build_payload(a.mode, a.model, prompts[i % len(prompts)], a.max_tokens, True)[1], a.timeout)
        except Exception as e:
            pass

    results = []; errors = []; lock = threading.Lock(); counter = {"i": 0}
    stop_at = time.perf_counter() + a.duration

    def worker():
        idx = threading.local()
        while time.perf_counter() < stop_at:
            with lock:
                n = counter["i"]; counter["i"] += 1
            prompt = prompts[n % len(prompts)]
            payload = build_payload(a.mode, a.model, prompt, a.max_tokens, bool(a.stream))[1]
            try:
                r = one_request(a.endpoint, path, payload, a.timeout)
                with lock: results.append(r)
            except Exception as e:
                with lock: errors.append(str(e))

    threads = [threading.Thread(target=worker) for _ in range(a.concurrency)]
    t_start = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.perf_counter() - t_start

    tt = [r["ttft_ms"] for r in results]; la = [r["total_ms"] for r in results]
    toks = sum(r["tokens"] for r in results)
    dec = [r["decode_tok_s"] for r in results]
    out = {
        "label": a.label, "endpoint": a.endpoint, "mode": a.mode,
        "concurrency": a.concurrency, "duration_s": round(wall,2),
        "requests_ok": len(results), "errors": len(errors),
        "error_rate": round(len(errors)/max(1,len(results)+len(errors)),4),
        "req_per_s": round(len(results)/wall,2),
        "total_tokens": toks, "tokens_per_s": round(toks/wall,2),
        "ttft_p50_ms": round(pctl(tt,50),1), "ttft_p95_ms": round(pctl(tt,95),1),
        "lat_p50_ms": round(pctl(la,50),1), "lat_p95_ms": round(pctl(la,95),1),
        "lat_p99_ms": round(pctl(la,99),1),
        "decode_tok_s_mean": round(statistics.mean(dec),2) if dec else 0.0,
    }
    if errors:
        out["error_sample"] = errors[0][:200]
    print("RESULT " + json.dumps(out, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
