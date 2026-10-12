"""
bench_runtime — compare local runtimes for the Lattice assistant on this machine: load time, resident memory, time to first
token, prompt and generation speed. Prompts are the real first prompt of assistant requests on the `sales` sample, rendered
by lattice/crates/assistant's `ask --dump-prompt`, so the text is exactly what the app sends.

Both runtimes are driven over their OpenAI-compatible /v1/completions endpoint (greedy, streaming). Request 1 is cold (fresh
server); later requests share the system-prompt prefix, as in the app.

Usage: python scripts/bench_runtime.py --gguf lattice-e2b-Q4_K_M.gguf --ask <lattice>/target/release/examples/ask \
         --llama-server <llama.cpp>/llama-server [--mistralrs <mistral.rs>/mistralrs] [--threads 4] [--gpu] [--out r.json]
"""
import argparse, json, os, socket, subprocess, sys, time, urllib.request

REQUESTS = ["Make the header row bold and freeze it.", "Which region grew fastest from Q1 to Q4?",
            "Add a column H with each region's share of the grand total.", "How do I export this sheet to CSV from the command line?"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def complete(port, prompt, max_tokens, timeout=600):
    """Streams one completion; returns (ttft_s, total_s, prompt_tokens, completion_tokens, text)."""
    body = {"model": "default", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, ttft, chunks, text, usage = time.time(), None, 0, "", {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            usage = obj.get("usage") or usage
            for c in obj.get("choices") or []:
                if c.get("text"):
                    ttft = ttft if ttft is not None else time.time() - t0
                    chunks += 1
                    text += c["text"]
    total = time.time() - t0
    return ttft, total, usage.get("prompt_tokens"), usage.get("completion_tokens") or chunks, text


def tree_rss_mb(pid):
    rows = [l.split() for l in subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.splitlines()]
    kids, rss = {}, {}
    for p, pp, r in rows:
        kids.setdefault(int(pp), []).append(int(p))
        rss[int(p)] = int(r)
    todo, total = [pid], 0
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += kids.get(p, [])
    return total / 1024


def wait_ready(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            complete(port, "Hi", 1, timeout=30)
            return time.time() - t0
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server not ready")


def bench(name, cmd, env, port, prompts, max_tokens, log):
    print(f"== {name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    res = {"runtime": name, "cmd": cmd}
    try:
        res["load_s"] = round(wait_ready(port, proc), 2)
        res["rss_mb_loaded"] = round(tree_rss_mb(proc.pid))
        peak, runs = res["rss_mb_loaded"], []
        for i, p in enumerate(prompts):
            ttft, total, pt, ct, text = complete(port, p, max_tokens)
            peak = max(peak, tree_rss_mb(proc.pid))
            gen = (ct - 1) / (total - ttft) if ttft is not None and ct and ct > 1 and total > ttft else None
            runs.append({"request": REQUESTS[i], "cold": i == 0, "prompt_tokens": pt, "completion_tokens": ct,
                         "ttft_s": round(ttft, 2) if ttft is not None else None, "total_s": round(total, 2),
                         "gen_tok_s": round(gen, 1) if gen else None, "text": text[:300]})
            print(f"  {'cold' if i == 0 else 'warm'} prompt {pt} tok | first token {runs[-1]['ttft_s']}s | "
                  f"gen {runs[-1]['gen_tok_s']} tok/s ({ct} tok) | {text[:80]!r}", flush=True)
        res["runs"], res["rss_mb_peak"] = runs, round(peak)
        print(f"  load {res['load_s']}s | RSS {res['rss_mb_loaded']} MB loaded, {res['rss_mb_peak']} MB peak", flush=True)
    except Exception as e:
        res["error"] = str(e)
        print(f"  FAILED: {e}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ask", required=True, help="lattice target/release/examples/ask (renders the prompts)")
    ap.add_argument("--llama-server")
    ap.add_argument("--mistralrs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="offload to the GPU (Metal) instead of CPU-only")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gguf = os.path.abspath(os.path.expanduser(a.gguf))
    prompts = [subprocess.run([a.ask, "--dump-prompt", r], capture_output=True, text=True, check=True).stdout for r in REQUESTS]
    log = open((a.out or "bench_runtime") + ".server.log", "w")
    results = {"gguf": os.path.basename(gguf), "gguf_mb": round(os.path.getsize(gguf) / 2 ** 20), "threads": a.threads,
               "gpu": a.gpu, "max_tokens": a.max_tokens, "runtimes": []}
    if a.llama_server:
        port = free_port()
        cmd = [a.llama_server, "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "--ctx-size", "16384",
               "--n-gpu-layers", "99" if a.gpu else "0", "--parallel", "1", "--no-webui", "--threads", str(a.threads)]
        results["runtimes"].append(bench("llama.cpp", cmd, os.environ.copy(), port, prompts, a.max_tokens, log))
    if a.mistralrs:
        port = free_port()
        cmd = [a.mistralrs, "serve", "-p", str(port), "-m", os.path.dirname(gguf), "-f", os.path.basename(gguf), "--max-seqs", "1"]
        cmd += [] if a.gpu else ["--cpu"]
        env = dict(os.environ, RAYON_NUM_THREADS=str(a.threads))  # mistral.rs has no thread flag
        results["runtimes"].append(bench("mistral.rs", cmd, env, port, prompts, a.max_tokens, log))
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
