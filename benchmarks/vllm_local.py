"""Latency and throughput of a local OpenAI-compatible server, plus indicative agent coverage.

  python benchmarks/vllm_local.py prompts              (loads the retrieval models, once)
  python benchmarks/vllm_local.py latency --label L --base-url U --model M   (HTTP only)
  python benchmarks/vllm_local.py agent --label L --base-url U --model M
  python benchmarks/vllm_local.py summary vllm mlx_lm

Each latency call adds one round to results/vllm_local_<label>.json.
"""
import argparse
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED = 42
QUESTIONS = 20
MAX_TOKENS = 200
TOP_K = 5
PROMPTS = ROOT / "benchmarks" / "prompts.local.json"
# Above this share of swap in use, timings are not treated as comparable.
SWAP_LIMIT = 0.8


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def build_prompts(retriever) -> list[str]:
    from regrag import config
    from regrag.generation.rag import build_prompt
    from regrag.ingestion.chunking import load_jsonl
    rows = random.Random(SEED).sample(load_jsonl(config.EVAL_DIR / "eval.jsonl"), QUESTIONS)
    return [
        build_prompt(r["question"], retriever.search(r["question"], k=TOP_K, config="C"))
        for r in rows]


def request_once(client: httpx.Client, model: str, user: str) -> dict:
    from regrag.generation.rag import SYSTEM
    # A unique first token sequence stops both servers from reusing a cached prefix.
    system = f"[{uuid.uuid4().hex}] {SYSTEM}"
    body = {
        "model": model, "temperature": 0.0, "seed": SEED, "max_tokens": MAX_TOKENS,
        "stream": True, "stream_options": {"include_usage": True},
        "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}]}
    start = time.perf_counter()
    first, usage = None, {}
    with client.stream("POST", "chat/completions", json=body) as reply:
        reply.raise_for_status()
        for line in reply.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            usage = data.get("usage") or usage
            choices = data.get("choices") or [{}]
            if first is None and choices[0].get("delta", {}).get("content"):
                first = time.perf_counter() - start
    return {
        "seconds": time.perf_counter() - start, "first_token_seconds": first,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"]}


def memory_state() -> dict:
    """Free memory, compressor and swap right now (macOS)."""
    stat = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", stat).group(1))
    pages = {k: int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", stat, re.M)}
    swap = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    total, used = (float(re.search(rf"{k} = ([\d.]+)M", swap).group(1))
                   for k in ("total", "used"))

    def gigabytes(*names: str) -> float:
        return round(sum(pages.get(n, 0) for n in names) * page / 1024**3, 2)

    return {
        "free_gb": gigabytes("Pages free", "Pages speculative"),
        "inactive_gb": gigabytes("Pages inactive"),
        "wired_gb": gigabytes("Pages wired down"),
        "compressed_gb": gigabytes("Pages occupied by compressor"),
        "swap_used_mb": used, "swap_total_mb": total}


def run_phase(
        client: httpx.Client,
        model: str,
        prompts: list[str],
        concurrency: int) -> dict:
    before = memory_state()
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda p: request_once(client, model, p), prompts))
    wall = time.perf_counter() - start
    seconds = [r["seconds"] for r in rows]
    first = [r["first_token_seconds"] for r in rows]
    output = sum(r["completion_tokens"] for r in rows)
    return {
        "concurrency": concurrency, "requests": len(rows), "memory_before": before,
        "latency_p50_s": round(percentile(seconds, 0.50), 3),
        "latency_p95_s": round(percentile(seconds, 0.95), 3),
        "first_token_p50_s": round(percentile(first, 0.50), 3),
        "tokens_per_second_per_request_p50": round(percentile(
            [r["completion_tokens"] / r["seconds"] for r in rows], 0.50), 1),
        "tokens_per_second_total": round(output / wall, 1),
        "completion_tokens": output,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "wall_seconds": round(wall, 1), "rows": rows}


def agent_coverage(retriever) -> dict:
    """Evidence coverage on the 8 scenarios: indicative only with a small model."""
    from regrag import config
    from regrag.agent.evaluate import coverage
    from regrag.agent.loop import make_agent
    from regrag.api.service import RagService
    from regrag.generation.backends import make_backend
    from regrag.ingestion.chunking import load_jsonl
    agent = make_agent(RagService(retriever, make_backend("openai"), "C"))
    values, errors = [], []
    for scenario in load_jsonl(config.EVAL_DIR / "agent_scenarios.jsonl"):
        try:
            result = agent.run(scenario["question"], max_steps=5)
            values.append(coverage(set(result["seen_units"]), set(scenario["gold_units"])))
        except Exception as exc:
            errors.append(type(exc).__name__)
    return {
        "agent": config.AGENT_IMPL, "scenarios": len(values), "errors": errors,
        "evidence_coverage": round(sum(values) / len(values), 3) if values else None,
        "per_scenario": values}


def result_path(label: str) -> Path:
    return ROOT / "results" / f"vllm_local_{label}.json"


def load_result(args: argparse.Namespace) -> dict:
    path = result_path(args.label)
    if path.exists():
        return json.loads(path.read_text())
    return {
        "label": args.label, "model": args.model, "server_version": args.server_version,
        "machine": f"{platform.machine()} macOS {platform.mac_ver()[0]}",
        "questions": QUESTIONS, "max_tokens": MAX_TOKENS, "temperature": 0.0,
        "seed": SEED, "rounds": [], "agent": None}


def save_result(result: dict) -> None:
    path = result_path(result["label"])
    path.write_text(json.dumps(result, indent=1))
    print(f"written {path}")


def set_environment(args: argparse.Namespace) -> None:
    """Must run before regrag.config is imported."""
    os.environ.update({
        "REGRAG_LLM_BACKEND": "openai", "REGRAG_LLM_BASE_URL": args.base_url,
        "REGRAG_LLM_MODEL_NAME": args.model, "REGRAG_AGENT": "langgraph"})


def latency(args: argparse.Namespace) -> None:
    prompts = json.loads(PROMPTS.read_text()) * args.repeats
    key = os.environ.get("REGRAG_LLM_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    url = args.base_url.rstrip("/") + "/"
    with httpx.Client(base_url=url, headers=headers, timeout=300) as client:
        request_once(client, args.model, prompts[0])
        phases = [run_phase(client, args.model, prompts, n) for n in (1, 4)]
    result = load_result(args)
    result["rounds"].append({"repeats": args.repeats, "phases": phases})
    save_result(result)
    for phase in phases:
        print({k: v for k, v in phase.items() if k != "rows"})


def agent(args: argparse.Namespace) -> None:
    set_environment(args)
    from regrag.evaluation.answer_eval import make_retriever
    result = load_result(args)
    result["agent"] = agent_coverage(make_retriever())
    save_result(result)
    print(result["agent"])


def spread(rounds: list[dict], index: int, key: str) -> list[float]:
    values = [r["phases"][index][key] for r in rounds]
    return [min(values), max(values)]


def compare(first: dict, second: dict) -> dict:
    """A gap counts only if the ranges over rounds do not overlap and swap stayed low."""
    pressured = any(
        p["memory_before"]["swap_used_mb"] > SWAP_LIMIT * p["memory_before"]["swap_total_mb"]
        for result in (first, second) for r in result["rounds"] for p in r["phases"])
    metrics = []
    for index, concurrency in enumerate((1, 4)):
        for key in ("latency_p50_s", "latency_p95_s", "tokens_per_second_total"):
            a, b = (spread(r["rounds"], index, key) for r in (first, second))
            separate = a[1] < b[0] or b[1] < a[0]
            metrics.append({
                "concurrency": concurrency, "metric": key, first["label"]: a,
                second["label"]: b, "ranges_overlap": not separate})
    return {
        "compared": [first["label"], second["label"]], "swap_above_limit": pressured,
        "conclusive": not pressured and not any(m["ranges_overlap"] for m in metrics),
        "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prompts")
    for name in ("latency", "agent"):
        command = sub.add_parser(name)
        command.add_argument("--label", required=True)
        command.add_argument("--base-url", required=True)
        command.add_argument("--model", required=True)
        command.add_argument("--server-version", default="")
        command.add_argument("--repeats", type=int, default=2)
    summary = sub.add_parser("summary")
    summary.add_argument("labels", nargs=2)
    args = parser.parse_args()
    if args.command == "prompts":
        from regrag.evaluation.answer_eval import make_retriever
        PROMPTS.write_text(json.dumps(build_prompts(make_retriever())))
        print(f"written {PROMPTS}")
    elif args.command == "latency":
        latency(args)
    elif args.command == "agent":
        agent(args)
    else:
        out = compare(*(json.loads(result_path(n).read_text()) for n in args.labels))
        name = "_".join(args.labels)
        save_result(out | {"label": f"summary_{name}"})
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
