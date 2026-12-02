# Dedicated Hy-MT2 Engine — HTTP API, Monitoring & Caching

This document describes the loopback HTTP surface of `shadowbar-hy-engine`
(`BUILD_DEDICATED_ENGINE=ON`). It is intentionally OpenAI-compatible so that
existing gateways (OneAPI / NewAPI / LiteLLM, etc.) and ShadowBar can talk to it
unchanged. Read this before modifying the server or wiring a gateway, so the
caching and monitoring semantics are not accidentally broken.

## Run

```bash
shadowbar-hy-engine --serve <model.gguf> \
  --cpu --isa bw --threads N --slots S --ctx C \
  --host 127.0.0.1 --port 18099
```

Key flags: `--cpu|--npu|--auto|--vulkan`, `--isa auto|vnni|bw|scalar`,
`--threads`, `--slots`, `--ctx`, `--host`, `--port`, `--cache on|off`,
`--idle-resident-sec`. CLI overrides `~/.config/shadowbar/hy-engine.conf`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness for load balancers. `{"status":"ok","backend":"cpu","npu_enabled":false}` |
| GET | `/status` (alias `/stats`) | **Read-only** status snapshot (see below). No params, no side effects. Non-GET -> 405. |
| GET | `/slots` | Per-slot busy flags: `[{"id":0,"is_processing":false}]` |
| GET | `/v1/models`, `/models` | OpenAI-style model list |
| GET | `/cache/stats` | Translation result cache counters |
| POST | `/cache/clear` | Clear the translation result cache |
| POST | `/v1/chat/completions` | OpenAI-compatible translation (stream & non-stream) |

## `/status` — read-only monitoring snapshot

`GET /status` returns process-level telemetry. Groups:

- `basic`: model_file, model_path, architecture, n_layers, n_embd, n_ff,
  n_head, n_head_kv, vocab_size, ctx_max, threads, slots_max, backend, isa, cpu_caps
- `runtime`: model_loaded, busy, slots_active, slots_max, waiting_queue, slots[]
- `workload`: requests_total, requests_inference, requests_errors,
  prompt_tokens_total, completion_tokens_total, cached_prefix_tokens_total,
  avg_prompt_tokens, avg_completion_tokens
- `speed`: avg_prefill_ms, avg_decode_ms, avg_tok_per_s, last{...}
- `cache`: entries, hits, misses, stores, evictions, hit_rate
- `system`: rss_mb, loadavg_1m/5m/15m, host_uptime_sec, cpu_count,
  mem_total_mb, mem_available_mb
- top-level: service, version, read_only, pid, time, uptime_sec

```bash
curl -s http://127.0.0.1:18099/status \
  | jq '{active:.runtime.slots_active, req:.workload.requests_total, tok_s:.speed.avg_tok_per_s, rss_mb:.system.rss_mb}'
```

> Counters are process-lifetime (reset on restart / model reload). This endpoint
> never mutates state; do not gate requests on it. Do not add input handling here.

## `/v1/chat/completions` — request & response

```json
{"model":"hy-mt2-1.8b-2bit",
 "messages":[{"role":"system","content":"...optional instruction..."},
             {"role":"user","content":"text to translate"}],
 "temperature":0.1,"top_p":0.8,"top_k":20,"seed":42,
 "max_tokens":256,"stream":false}
```

`model` is not validated; sampling fields are optional. `stream=true` emits SSE.

Response `usage` follows the **OpenAI standard** and reports prompt-prefix reuse:

```json
"usage": {
  "prompt_tokens": 35, "completion_tokens": 13, "total_tokens": 48,
  "prompt_tokens_details": { "cached_tokens": 21 }
}
```

`prompt_tokens_details.cached_tokens` = number of leading prompt tokens served
from the slot KV prefix cache (i.e. not re-prefilled). On a full exact-response
cache hit it equals `prompt_tokens`. This is the only cache field emitted — keep
it standard so gateways map it directly (no `cache_read_input_tokens` etc.).

## Caching model (important)

Two independent layers:

1. **Translation result cache** (`translation_cache.cpp`) — exact match on the
   whole `messages`; a hit returns the stored text immediately (sub-ms). TTL /
   LRU / optional on-disk persistence (`cache=true`, `cache_persist=true`).
2. **Slot KV prefix reuse (LCP)** (`http_server.cpp`) — on admission the engine
   computes the longest common token prefix between the incoming prompt and the
   slot's previous prompt and reuses that part of the KV cache
   (`GenerateStats::cached_prefix_tokens`). Surface as
   `usage.prompt_tokens_details.cached_tokens` and aggregated in `/status`.

Known limitation / roadmap: KV reuse is "last prompt per slot" only — it resets
on slot idle/unload and is not shared across slots or engine instances. Planned
upgrade: a **multi-prefix pinned KV cache** (prefix registry keyed by
system/instruction prefix, optional radix sharing of the common root, memory-
bounded LRU) so multiple apps / language-pairs each keep their prefix warm and
even the first request skips the shared prefix prefill. The
`cached_tokens` / `cached_prefix_tokens_total` metrics are unchanged by that
upgrade and can be used to measure its benefit.

## Deployment / gateway notes

- Front the engine with a gateway that load-balances across instances; use
  `GET /health` for upstream health checks and `GET /status` for dashboards.
- The engine has **no authentication**; bind it to loopback or a private LAN and
  keep the gateway as the only public entry point.
- Prefer `--slots 1` on small 2–3 vCPU hosts; each instance's KV grows with
  `slots x ctx`. Scale out with more instances rather than more slots when CPU-bound.
- A shared response cache at the gateway is recommended so repeated sentences do
  not hit any backend; combined with per-request `cached_tokens` this keeps
  accounting consistent across instances.
- Build must match the target glibc, or produce a **static** binary
  (`-DCMAKE_EXE_LINKER_FLAGS=-static`) for portability across distros.
