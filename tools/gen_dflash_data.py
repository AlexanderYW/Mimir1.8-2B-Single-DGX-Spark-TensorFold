#!/usr/bin/env python3
"""Generate on-policy training conversations for Mimir v1.8 DFlash2 from a running TensorFold server.

Generates replies directly from the target model (at ~260 tok/s across 4 streams on DGX Spark, free and
without spending Colab compute units), writing resumable JSONL suitable for colab/train_mimir_dflash2.ipynb.

Supported prompt inputs:
  1. --smoke                      Built-in Danish, English, and Python starter prompts (quick end-to-end test)
  2. --prompts-file PATH          Local .jsonl (keys: messages | prompt | instruction | text | conversations)
                                  or plain .txt (one prompt per line)
  3. --hf-dataset REPO            Hugging Face dataset (requires `pip install datasets`), e.g.:
                                    --hf-dataset HuggingFaceH4/ultrachat_200k --hf-split train_sft
                                    --hf-dataset teknium/OpenHermes-2.5 --hf-split train

Examples:
  # Quick smoke test against the running local server (port 8890)
  python3 tools/gen_dflash_data.py --smoke --out work/dflash_smoke.jsonl

  # Generate 30,000 on-policy trajectories from UltraChat across 8 concurrent streams
  python3 tools/gen_dflash_data.py \\
      --hf-dataset HuggingFaceH4/ultrachat_200k --hf-split train_sft \\
      --limit 30000 --workers 8 --max-tokens 512 \\
      --out work/dflash_ultrachat.jsonl

  # Mix in your own Danish / domain prompts (appends and skips already-generated IDs on resume)
  python3 tools/gen_dflash_data.py \\
      --prompts-file my_danish_prompts.jsonl --workers 4 --max-tokens 512 \\
      --out work/dflash_danish.jsonl

API_URL or PORT in the environment sets the default server URL; TENSORFOLD_API_KEY is sent when set.
"""
import argparse
import concurrent.futures as cf
import gc
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

SMOKE_PROMPTS = [
    ("da_explain", "Forklar kort hvordan et B-træ fungerer i en database, og hvornår man bruger det i stedet for en hash-tabel."),
    ("da_history", "Skriv en klar og saglig gennemgang på ca. 200 ord af grundlovsændringen i 1953 i Danmark."),
    ("da_email", "Skriv en kort, høflig e-mail til en kunde om at leveringen er forsinket med to hverdage, og tilbyd hjælp."),
    ("da_math", "En cykel koster 4.800 kr. efter 20% rabat. Hvad var den oprindelige pris? Vis mellemregningerne trin for trin."),
    ("da_code", "Skriv en Python-funktion der indlæser en CSV-fil og beregner gennemsnit, median og standardafvigelse for en given kolonne."),
    ("en_explain", "Explain speculative decoding in large language models and why block-parallel drafting can increase throughput."),
    ("en_code", "Write a clean Python implementation of an LRU cache using collections.OrderedDict with type annotations and unit tests."),
    ("en_sql", "Write a PostgreSQL query that computes a 7-day rolling average of daily revenue per region from an orders table."),
    ("en_debug", "Explain three common causes of NaN losses during BF16 neural network training in PyTorch and how to diagnose each one."),
    ("en_summary", "Compare TCP and UDP across reliability, ordering, congestion control, and typical real-world applications."),
    ("da_recipe", "Lav en ugentlig madplan for mandag til fredag med nemme, billige hverdagsretter og en samlet indkøbsliste."),
    ("en_algo", "Implement binary search and bisect_left in Python, then prove their O(log n) time complexity."),
]


def http_json(url, path, body=None, timeout=600):
    req = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    key = os.environ.get("TENSORFOLD_API_KEY")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def normalize_messages(item):
    """Convert common prompt schemas into an OpenAI chat messages list ending in a user turn."""
    if isinstance(item, str):
        text = item.strip()
        return [{"role": "user", "content": text}] if text else None

    if not isinstance(item, dict):
        return None

    # OpenAI / UltraChat format: {"messages": [{"role": ..., "content": ...}, ...]}
    if isinstance(item.get("messages"), list):
        msgs = []
        for m in item["messages"]:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if role in ("system", "user", "assistant") and isinstance(content, str) and content.strip():
                msgs.append({"role": role, "content": content.strip()})
        # Keep only up to the first user prompt (or last user turn if multi-turn prompt)
        # Drop trailing assistant turns so Mimir generates the reply on-policy.
        while msgs and msgs[-1]["role"] != "user":
            msgs.pop()
        return msgs if msgs else None

    # ShareGPT / OpenHermes format: {"conversations": [{"from": "human", "value": ...}]}
    if isinstance(item.get("conversations"), list):
        role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
        msgs = []
        for turn in item["conversations"]:
            if not isinstance(turn, dict):
                continue
            role = role_map.get(str(turn.get("from", turn.get("role", ""))).lower())
            val = turn.get("value", turn.get("content", ""))
            if role and isinstance(val, str) and val.strip():
                msgs.append({"role": role, "content": val.strip()})
        while msgs and msgs[-1]["role"] != "user":
            msgs.pop()
        return msgs if msgs else None

    # Single-turn instruction / prompt formats (prefer clean `instruction` over Alpaca's wrapped `prompt`)
    for key in ("instruction", "prompt", "question", "input", "text"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            extra_in = item.get("input") if key == "instruction" else None
            if isinstance(extra_in, str) and extra_in.strip():
                content = val.strip() + "\n\n" + extra_in.strip()
            else:
                content = val.strip()
            msgs = []
            sys_prompt = item.get("system")
            if isinstance(sys_prompt, str) and sys_prompt.strip():
                msgs.append({"role": "system", "content": sys_prompt.strip()})
            msgs.append({"role": "user", "content": content})
            return msgs

    return None


def prompt_hash(messages):
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def iter_prompts_from_file(path, source_label):
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".txt"):
            for i, line in enumerate(f):
                msgs = normalize_messages(line)
                if msgs:
                    yield f"{source_label}:{i}", msgs
        else:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = normalize_messages(obj)
                if msgs:
                    src = obj.get("source") or f"{source_label}:{i}"
                    yield str(src), msgs


def iter_prompts_from_hf(repo, config, split, streaming, prompt_field, single_turn):
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("`datasets` is required for --hf-dataset. Install with: pip install datasets")

    ds = load_dataset(repo, name=config, split=split, streaming=streaming)
    for i, row in enumerate(ds):
        if prompt_field:
            msgs = normalize_messages(row.get(prompt_field))
        else:
            msgs = normalize_messages(row)
        if not msgs:
            continue
        if single_turn:
            # Keep optional system prompt + first user turn for clean single-turn PrefixLM training
            kept = [m for m in msgs if m["role"] == "system"][:1]
            first_user = next((m for m in msgs if m["role"] == "user"), None)
            if not first_user:
                continue
            msgs = kept + [first_user]
        yield f"{repo}:{i}", msgs


def load_done_ids(out_path):
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec:
                    done.add(rec["id"])
            except json.JSONDecodeError:
                continue
    return done


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--url", default=os.environ.get("API_URL") or "http://127.0.0.1:%s" % os.environ.get("PORT", "8890"))
    ap.add_argument("--model", default=None, help="Served model ID (auto-detected from /v1/models when omitted)")
    ap.add_argument("--out", required=True, help="Output JSONL path (resumable; appends new records)")

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--smoke", action="store_true", help="Use built-in 12 Danish/English/code starter prompts")
    src.add_argument("--prompts-file", help="Path to local .jsonl or .txt prompt file")
    src.add_argument("--hf-dataset", help="Hugging Face dataset repo ID (e.g. HuggingFaceH4/ultrachat_200k)")

    ap.add_argument("--hf-config", default=None, help="Optional HF dataset config/subset name")
    ap.add_argument("--hf-split", default="train", help="HF dataset split (default: train)")
    ap.add_argument("--hf-streaming", action="store_true", help="Stream HF dataset without downloading the whole split")
    ap.add_argument("--prompt-field", default=None, help="Explicit column name in HF dataset")
    ap.add_argument("--multi-turn", action="store_true", help="Keep multi-turn history from HF datasets instead of first user turn")

    ap.add_argument("--limit", type=int, default=0, help="Max total prompts to process (0 = all)")
    ap.add_argument("--max-prompt-chars", type=int, default=8000, help="Skip prompts longer than this many characters")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per reply (default: 512)")
    ap.add_argument("--min-completion-tokens", type=int, default=16, help="Discard very short replies (< N tokens)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy on-policy)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Top-p when temperature > 0 (default: 1.0)")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent requests (match server --parallel, default: 4)")
    ap.add_argument("--timeout", type=int, default=600, help="Per-request HTTP timeout in seconds")
    a = ap.parse_args()

    url = a.url.rstrip("/")
    try:
        models_resp = http_json(url, "/v1/models", timeout=30)
        model_id = a.model or models_resp["data"][0]["id"]
    except Exception as e:
        raise SystemExit(f"Could not reach server at {url}/v1/models: {e}\nStart the server first with ./start.sh")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done_ids = load_done_ids(a.out)
    print(f"Server: {url} | model: {model_id} | workers: {a.workers} | resuming: {len(done_ids)} existing records")

    # Build candidate prompt list (deduplicated & skipping already completed IDs)
    if a.smoke:
        raw_iter = ((f"smoke:{name}", [{"role": "user", "content": text}]) for name, text in SMOKE_PROMPTS)
    elif a.prompts_file:
        raw_iter = iter_prompts_from_file(a.prompts_file, os.path.basename(a.prompts_file))
    else:
        raw_iter = iter_prompts_from_hf(
            a.hf_dataset, a.hf_config, a.hf_split, a.hf_streaming, a.prompt_field, single_turn=not a.multi_turn
        )

    pending = []
    seen = set(done_ids)
    skipped_long = 0
    try:
        for source, msgs in raw_iter:
            total_chars = sum(len(m["content"]) for m in msgs)
            if total_chars > a.max_prompt_chars:
                skipped_long += 1
                continue
            pid = prompt_hash(msgs)
            if pid in seen:
                continue
            seen.add(pid)
            pending.append((pid, source, msgs))
            if a.limit > 0 and len(done_ids) + len(pending) >= a.limit:
                break
    finally:
        if hasattr(raw_iter, "close"):
            raw_iter.close()
        del raw_iter
        gc.collect()

    if not pending:
        print(f"Nothing new to generate ({len(done_ids)} already in {a.out}, {skipped_long} skipped as too long).")
        return

    print(f"Queued {len(pending)} new prompts ({skipped_long} skipped > {a.max_prompt_chars} chars) -> {a.out}")

    write_lock = threading.Lock()
    stats = {"ok": 0, "short": 0, "err": 0, "prompt_toks": 0, "comp_toks": 0}
    t_start = time.time()
    last_log = [t_start]

    def run_one(item):
        pid, source, msgs = item
        body = {
            "model": model_id,
            "messages": msgs,
            "max_tokens": a.max_tokens,
            "temperature": a.temperature,
        }
        if a.temperature > 0:
            body["top_p"] = a.top_p
        for attempt in range(3):
            try:
                resp = http_json(url, "/v1/chat/completions", body, timeout=a.timeout)
                choice = resp["choices"][0]
                text = (choice["message"].get("content") or "").strip()
                usage = resp.get("usage") or {}
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                if not text or (ctok and ctok < a.min_completion_tokens):
                    return ("short", None, ptok, ctok)
                rec = {
                    "id": pid,
                    "source": source,
                    "messages": msgs,
                    "response": text,
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "temperature": a.temperature,
                }
                return ("ok", rec, ptok, ctok)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                if attempt == 2:
                    return ("err", f"{pid}: {e}", 0, 0)
                time.sleep(1.5 * (attempt + 1))
        return ("err", f"{pid}: unknown error", 0, 0)

    total_todo = len(pending)
    with open(a.out, "a", encoding="utf-8") as fout, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_one, item) for item in pending]
        try:
            for idx, fut in enumerate(cf.as_completed(futs), 1):
                status, payload, ptok, ctok = fut.result()
                with write_lock:
                    stats[status] += 1
                    stats["prompt_toks"] += ptok
                    stats["comp_toks"] += ctok
                    if status == "ok":
                        fout.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        fout.flush()
                    elif status == "err" and stats["err"] <= 10:
                        print(f"[warn] {payload}", file=sys.stderr)

                    now = time.time()
                    if idx == total_todo or now - last_log[0] >= 5.0:
                        dt = max(now - t_start, 1e-6)
                        tok_s = stats["comp_toks"] / dt
                        req_s = idx / dt
                        eta_s = (total_todo - idx) / max(req_s, 1e-6)
                        print(
                            f"[{idx}/{total_todo}] saved={stats['ok']} short={stats['short']} err={stats['err']} | "
                            f"{tok_s:.1f} gen tok/s | {stats['comp_toks']/1e6:.2f}M gen toks | ETA {eta_s/60:.1f}m",
                            flush=True,
                        )
                        last_log[0] = now
        except KeyboardInterrupt:
            print("\nInterrupted; all completed records have been flushed. Re-run the same command to resume.")
            for f in futs:
                f.cancel()

    dt = max(time.time() - t_start, 1e-6)
    print(
        f"Done in {dt/60:.1f}m: saved={stats['ok']} (total in file: {len(done_ids) + stats['ok']}), "
        f"gen_tokens={stats['comp_toks']:,}, avg_speed={stats['comp_toks']/dt:.1f} tok/s -> {a.out}"
    )


if __name__ == "__main__":
    main()
