#!/usr/bin/env python3
"""Start a translation server, run a concurrency sweep + stress with stress.py, save JSON."""
import argparse, json, os, signal, subprocess, sys, time, urllib.request

def health(ep, timeout=3):
    try:
        with urllib.request.urlopen(ep.rstrip('/') + '/health', timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--serve-cmd', required=True)
    ap.add_argument('--endpoint', required=True)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--mode', default='chat')
    ap.add_argument('--levels', default='1,4,8,16')
    ap.add_argument('--duration', type=float, default=15.0)
    ap.add_argument('--max-tokens', type=int, default=128)
    ap.add_argument('--stress-conc', type=int, default=32)
    ap.add_argument('--stress-dur', type=float, default=30.0)
    ap.add_argument('--load-timeout', type=int, default=180)
    ap.add_argument('--out', required=True)
    ap.add_argument('--log', required=True)
    a = ap.parse_args()

    levels = [int(x) for x in a.levels.split(',') if x.strip()]
    logf = open(a.log, 'w')
    print(f'[sweep] starting server: {a.serve_cmd}', flush=True)
    proc = subprocess.Popen(a.serve_cmd, shell=True, stdout=logf, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid)
    results = {'label': a.label, 'serve_cmd': a.serve_cmd, 'endpoint': a.endpoint,
               'mode': a.mode, 'max_tokens': a.max_tokens, 'levels': []}
    try:
        t0 = time.time(); ready = False
        while time.time() - t0 < a.load_timeout:
            if health(a.endpoint):
                ready = True; break
            if proc.poll() is not None:
                print('[sweep] server exited early', flush=True); break
            time.sleep(1)
        load_s = round(time.time() - t0, 1)
        results['load_s'] = load_s
        print(f'[sweep] ready={ready} load_s={load_s}', flush=True)
        if not ready:
            tail = open(a.log).read()[-1500:]
            print('[sweep] server log tail:\n' + tail, flush=True)
            raise SystemExit(3)

        run_list = [(c, a.duration, 'sweep') for c in levels] + [(a.stress_conc, a.stress_dur, 'stress')]
        for conc, dur, tag in run_list:
            cmd = [sys.executable, 'benchmarks/stress.py', '--endpoint', a.endpoint,
                   '--corpus', a.corpus, '--mode', a.mode, '--concurrency', str(conc),
                   '--duration', str(dur), '--max-tokens', str(a.max_tokens),
                   '--label', f'{a.label}_c{conc}', '--warmup', '2']
            out = subprocess.run(cmd, capture_output=True, text=True)
            line = [l for l in out.stdout.splitlines() if l.startswith('RESULT ')]
            if not line:
                print(f'[sweep] c={conc} FAILED: {out.stdout[-300:]} {out.stderr[-300:]}', flush=True)
                results['levels'].append({'concurrency': conc, 'tag': tag, 'error': 'client_failed'})
                continue
            rec = json.loads(line[-1][7:]); rec['tag'] = tag
            results['levels'].append(rec)
            print(f"[{a.label}] c={conc:<3} {tag:6} req/s={rec['req_per_s']:<7} tok/s={rec['tokens_per_s']:<8} "
                  f"ttft_p50={rec['ttft_p50_ms']:<7} lat_p50={rec['lat_p50_ms']:<8} lat_p99={rec['lat_p99_ms']:<8} err={rec['error_rate']}", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM); time.sleep(1)
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        logf.close()
    with open(a.out, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('[sweep] saved ' + a.out, flush=True)

if __name__ == '__main__':
    main()
