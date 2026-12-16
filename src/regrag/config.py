"""Central configuration: paths, model names and environment overrides."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("REGRAG_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EVAL_DIR = DATA / "eval"
INDEX_DIR = DATA / "index"
RESULTS = ROOT / "results"
ADAPTER_DIR = ROOT / "models" / "rewriter_lora"

SEED = 42

EMBED_MODEL = os.environ.get("REGRAG_EMBED_MODEL", "intfloat/multilingual-e5-base")
RERANK_MODEL = os.environ.get("REGRAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
GEN_MODEL = os.environ.get("REGRAG_GEN_MODEL", "mlx-community/Qwen2.5-7B-Instruct-4bit")
JUDGE_MODEL = os.environ.get("REGRAG_JUDGE_MODEL", "mlx-community/Mistral-7B-Instruct-v0.3-4bit")
QUESTION_MODEL = os.environ.get("REGRAG_QUESTION_MODEL", "mlx-community/Qwen2.5-14B-Instruct-4bit")
REWRITER_BASE = os.environ.get("REGRAG_REWRITER_BASE", "mlx-community/Qwen2.5-1.5B-Instruct-bf16")

DEFAULT_CHUNKING = "article300"
DEFAULT_CONFIG = os.environ.get("REGRAG_CONFIG", "C")

# Backend selection: "mlx" (local Apple GPU), "openai" (any compatible HTTP API), "extractive"
LLM_BACKEND = os.environ.get("REGRAG_LLM_BACKEND", "extractive")
LLM_BASE_URL = os.environ.get("REGRAG_LLM_BASE_URL", "http://localhost:8080/v1")
LLM_API_KEY = os.environ.get("REGRAG_LLM_API_KEY", "")
LLM_MODEL_NAME = os.environ.get("REGRAG_LLM_MODEL_NAME", "qwen2.5-3b-instruct")

# Agent implementation: "legacy" (hand-written loop) or "langgraph" (needs an HTTP LLM)
AGENT_IMPL = os.environ.get("REGRAG_AGENT", "legacy")

LLM_TIMEOUT = float(os.environ.get("REGRAG_LLM_TIMEOUT", "60"))
REQUEST_TIMEOUT = float(os.environ.get("REGRAG_REQUEST_TIMEOUT", "240"))
# Candidates sent to the reranker; fewer is faster (see results/rerank_depth.json)
RERANK_DEPTH = int(os.environ.get("REGRAG_RERANK_DEPTH", "20"))

DOCS = {
    "dora": {
        "title": "DORA",
        "long_title": "Reglement (UE) 2022/2554 (DORA)",
        "file": "dora.xhtml",
        "kind": "eu"},
    "nis2": {
        "title": "NIS2",
        "long_title": "Directive (UE) 2022/2555 (NIS2)",
        "file": "nis2.xhtml",
        "kind": "eu"},
    "anssi": {
        "title": "ANSSI",
        "long_title": "ANSSI - Guide de l'homologation de securite (2025)",
        "file": "anssi_homologation_2025.pdf",
        "kind": "pdf"}}
