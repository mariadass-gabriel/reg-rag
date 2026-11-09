# Summary (final)

## What works

- Ingestion of DORA, NIS2 (Publications Office XHTML) and the 2025 ANSSI guide (PDF) into 155
  citable units and 329 article-level chunks; sensitivity variants with 120/200-word windows.
- Retrieval configs A (dense), B (hybrid), C (hybrid + cross-encoder), D (C + LoRA rewriter),
  with recall@k, MRR, nDCG and bootstrap intervals; paired comparisons.
- Cited answers, refusal on weak context, FastAPI (`/health`, `/ask`, `/agent`), 30 passing
  unit tests, ruff + project style checker, Docker image (built, `/ask` checked), CI workflow.
- LoRA rewriter trained and evaluated with a leak check; 3-tool agent with logged traces.

## Key numbers (249 questions, 95% bootstrap CI)

| Config | recall@5 | MRR |
|---|---|---|
| A dense | 0.916 [0.880, 0.948] | 0.779 [0.737, 0.820] |
| B hybrid | 0.968 [0.944, 0.988] | 0.843 [0.808, 0.878] |
| C hybrid + reranker | 0.988 [0.972, 1.000] | 0.917 [0.889, 0.943] |
| D C + LoRA rewriter | 0.984 [0.968, 0.996] | 0.913 [0.884, 0.941] |

- C beats A on both metrics and B on MRR (significant); C vs B on recall@5 is not significant.
- D is not different from C, nor from the un-adapted rewriter D0 (null result).
- Answers (80 questions): correctness A 0.812 [0.738, 0.881] to C 0.856 [0.794, 0.912],
  paired difference +0.044 [-0.025, 0.112], not significant. The judge's faithfulness score
  (about 1.0) is not reported as a result: judge too lenient, not interpretable.
  Refusal on out-of-scope: 95% model alone, 100% with the score threshold.
- Agent vs RAG (8 scenarios): evidence coverage 0.94 vs 0.81, not significant.

## Scope reductions

Answer eval limited to 80 questions and configs A and C; B and D answers not generated;
reranker depth study cancelled; agent evaluated only by evidence coverage on 8 scenarios;
LoRA single run on 178 pairs; no cloud deployment (out of scope, covered by price-api).

## Limits

LLM-generated, not manually validated eval set; small corpus near ceiling at recall@10; small
quantized models as generator and judge (faithfulness score not interpretable); LoRA
overfits quickly with
this little data; agent answers not judged and one inspected answer was wrong; timings are
upper bounds; compose LLM profile not run; CI not yet run on GitHub (its lint and test
commands pass locally in a clean venv). See README "Limitations".

## What remains

- Optional: review `data/eval/to_review.jsonl` by hand and re-run `make eval`.
- Optional: push the repository to a remote so the CI workflow runs (no remote configured).
