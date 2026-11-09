"""Config D (LoRA rewriter) and control D0 (same rewriter without adapter) on the eval set."""
import json
import time

from regrag import config
from regrag.evaluation.retrieval_eval import load_eval, per_question, write_main_tables
from regrag.lora.rewriter import Rewriter
from regrag.retrieval.embedders import SentenceEmbedder
from regrag.retrieval.index import load_index
from regrag.retrieval.rerank import CrossEncoderReranker
from regrag.retrieval.retriever import Retriever


def main() -> None:
    rows = load_eval()
    path = config.RESULTS / "retrieval_per_question.json"
    main_pq = json.loads(path.read_text())
    main_pq = {k: v for k, v in main_pq.items() if k in ("A", "B", "C")}
    embedder = SentenceEmbedder(config.EMBED_MODEL)
    reranker = CrossEncoderReranker(config.RERANK_MODEL)
    index = load_index(config.DEFAULT_CHUNKING)
    start = time.time()
    for name, adapter in (("D", str(config.ADAPTER_DIR)), ("D0", None)):
        rewriter = Rewriter(adapter=adapter)
        retriever = Retriever(index, embedder, reranker, rewriter)
        main_pq[name] = per_question(retriever, rows, "D")
        examples = [(r["question"], rewriter(r["question"])) for r in rows[:15]]
        (config.RESULTS / f"rewrites_{name}.json").write_text(
            json.dumps(examples, ensure_ascii=False, indent=1))
        print(f"{name} done {time.time() - start:.0f}s", flush=True)
        del rewriter
    write_main_tables(main_pq)


if __name__ == "__main__":
    main()
