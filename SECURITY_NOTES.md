## Security notes

Practices present in this repository, each with the file that shows it. The serving API is
ready for deployment but nothing runs on Cloud Run: none of this has been checked there.
Langfuse traces were tested against Langfuse Cloud (EU region, 2026-12-16): 3 agent requests
with content tracing off, then 3 more after a cost fix. Neither set contained 20 or more
consecutive characters of the questions, answers or corpus, nor the secret key. Error traces were
tested with an in-memory exporter only.

### Secrets

| Practice | Proof |
|---|---|
| `.env` and the local GCP values file are ignored by git | `.gitignore` |
| The example files hold no key values | `.env.example`, `scripts/gcp/env.example` |
| The image only copies `src` and data folders; `.env` is also excluded from the context | `docker/Dockerfile`, `.dockerignore` |
| On Cloud Run, keys come from Secret Manager, not from plain variables | `scripts/gcp/deploy.sh` |
| The setup script reads the LLM key from the terminal without writing it to disk | `scripts/gcp/setup.sh` |
| The pipeline reads the GCP key from a GitHub secret | `.github/workflows/ci.yml` |

### Roles and access

| Practice | Proof |
|---|---|
| Runtime account: `secretAccessor` on the LLM secret only | `scripts/gcp/setup.sh` |
| Deploy account: registry writer on one repository, `serviceAccountUser` on the runtime account, and `run.admin` on the project (broader than the rest) | `scripts/gcp/setup.sh` |
| The deploy script requests a service without unauthenticated access | `scripts/gcp/deploy.sh` |
| Workflow token is read-only | `.github/workflows/ci.yml` |
| Deployment needs an explicit variable (workflow) or confirmation (scripts) | `.github/workflows/ci.yml`, `scripts/gcp/deploy.sh`, `scripts/gcp/setup.sh` |

### Container

| Practice | Proof |
|---|---|
| Runs as a non-root user (uid 10001) | `docker/Dockerfile` |

### Inputs, errors and traces

| Practice | Proof |
|---|---|
| Request fields are bounded and validated | `src/regrag/api/schemas.py`, `tests/test_stream.py` |
| Upstream errors return a generic message | `src/regrag/api/stream.py`, `tests/test_stream.py` |
| Langfuse is off by default; text and error messages are masked | `src/regrag/obs.py`, `tests/test_obs.py` |
| The API writes question text to its local trace file only if `REGRAG_TRACE_CONTENT=1` | `src/regrag/agent/loop.py` |
| No question, document or answer text in Langfuse, request logs, `/metrics` or the API trace file without `REGRAG_TRACE_CONTENT=1` | `tests/test_obs.py` (`test_no_text_in_any_trace_without_opt_in`) |
| Dependencies are pinned to exact versions | `pyproject.toml`, `docker/requirements.txt` |

### Fixed during development: text leaking through error messages

The Langfuse mask covers inputs, outputs and metadata, not error messages. When the LLM server
raised an error whose message repeated the request, that text reached the trace in clear. It was
found by a test before any trace was sent to a real Langfuse. Errors are now reduced to their
type name unless content tracing is on (`safe_error` in `src/regrag/obs.py`). Proof:
`test_langfuse_error_messages_are_redacted` in `tests/test_obs.py`.

### Not in place

- No authentication or rate limiting in the application itself: access control relies on Cloud
  Run being private. `/metrics` is as open as the rest of the API.
- The pipeline uses a long-lived service account key, not Workload Identity Federation.
- No dependency, image or secret scanning.
- No protection against prompt injection in questions.
- `LANGSMITH_TRACING` must stay unset: LangSmith would receive unmasked text.
- A GCP budget sends alerts, it does not stop spending. The LLM spending cap has to be set at
  the provider.
