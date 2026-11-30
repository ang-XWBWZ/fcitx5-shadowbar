#!/usr/bin/env python3
"""Benchmark TTFT and throughput against an OpenAI-compatible local server."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

DEFAULT_CASES = [
    ("short_zh_en", "将以下文本翻译为英文：\n你好，请帮我检查这个配置文件的语法是否正确。"),
    (
        "markdown_en_zh",
        "Translate the following Markdown into Chinese while preserving code:\n"
        "Run @@SB0@@ before deployment:\n@@SB1@@",
    ),
    (
        "paragraph_en_zh",
        "Translate the following text into Chinese:\n"
        "Local inference engines can avoid repeated prompt prefix evaluation by pinning "
        "static system instructions in KV memory across incremental translation segments.",
    ),
]


def run_stream_case(endpoint: str, model: str, prompt: str, max_tokens: int, timeout: float):
    payload = {
        "model": model,
        "stream": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t = None
    chunks = 0
    text_parts = []
    usage = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and isinstance(obj["usage"], dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    text_parts.append(content)

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    out_text = "".join(text_parts)
    comp_tokens = usage.get("completion_tokens") if usage else chunks
    gen_sec = max(1e-6, t1 - (first_tok_t if first_tok_t is not None else t0))
    tok_s = (comp_tokens / gen_sec) if comp_tokens else 0.0
    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "tokens": comp_tokens,
        "decode_tok_s": round(tok_s, 2),
        "chars": len(out_text),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:18099/v1/chat/completions",
        help="Target /v1/chat/completions endpoint (default uses isolated test port 18099)",
    )
    parser.add_argument("--model", default="hy-mt2-1.8b-2bit")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    results = {}
    for name, prompt in DEFAULT_CASES:
        try:
            res = run_stream_case(args.endpoint, args.model, prompt, args.max_tokens, args.timeout)
            results[name] = res
            print(
                f"[{name}] ttft={res['ttft_ms']}ms total={res['total_ms']}ms "
                f"tokens={res['tokens']} decode={res['decode_tok_s']} tok/s"
            )
        except urllib.error.URLError as exc:
            print(f"[{name}] error: {exc}", file=sys.stderr)
            return 2

    print(json.dumps({"endpoint": args.endpoint, "cases": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
