#!/usr/bin/env bash
set -u
BIN=/home/li/.local/share/shadowbar/bin/llama-server
MODEL=/home/li/.local/share/shadowbar/models/Hy-MT2-1.8B-2Bit.gguf
CP=18101; GP=18102
"$BIN" -m "$MODEL" -c 16384 -t 10 -ngl 0   -np 16 --host 127.0.0.1 --port $CP >/tmp/hyb_cpu.log 2>&1 &
P1=$!
"$BIN" -m "$MODEL" -c 16384 -t 8  -ngl 999 -np 16 --host 127.0.0.1 --port $GP >/tmp/hyb_gpu.log 2>&1 &
P2=$!
cleanup(){ kill $P1 $P2 2>/dev/null; wait $P1 $P2 2>/dev/null; }
trap cleanup EXIT
wait_health(){ for i in $(seq 1 150); do c=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null || true); [ "$c" = "200" ] && return 0; sleep 1; done; return 1; }
wait_health $CP || { echo "CPU-INSTANCE NOT READY"; tail -5 /tmp/hyb_cpu.log; exit 1; }
wait_health $GP || { echo "GPU-INSTANCE NOT READY"; tail -5 /tmp/hyb_gpu.log; exit 1; }
echo "BOTH_READY"
python3 benchmarks/stress.py --endpoint "http://127.0.0.1:$CP" --corpus benchmarks/corpus.json --mode chat --concurrency 8 --duration 30 --max-tokens 128 --label hyb_cpu >/tmp/hyb_cpu.res 2>&1 &
S1=$!
python3 benchmarks/stress.py --endpoint "http://127.0.0.1:$GP" --corpus benchmarks/corpus.json --mode chat --concurrency 8 --duration 30 --max-tokens 128 --label hyb_gpu >/tmp/hyb_gpu.res 2>&1 &
S2=$!
wait $S1 $S2
echo "===CPU_CLIENT==="; cat /tmp/hyb_cpu.res
echo "===GPU_CLIENT==="; cat /tmp/hyb_gpu.res
