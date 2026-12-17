"""Style checker: ASCII only, 100 columns, double quotes, hugging closers, no trailing commas."""
import io
import re
import sys
import tokenize
from pathlib import Path

MAX_LEN = 100
ROOTS = ["src", "tests", "scripts", "benchmarks"]
SKIP_PARTS = {".venv", ".venv-vllm", ".venv-litellm", "data", "node_modules", "models", "ref"}
CLOSER_ONLY = re.compile(r"^\s*[\)\]\}][\)\]\}:,]*\s*$")
TRAILING_COMMA = re.compile(r",\s*$")


def check_python(path: Path) -> list[str]:
    problems = []
    text = path.read_text(encoding="utf8")
    lines = text.split("\n")
    for number, line in enumerate(lines, start=1):
        if not line.isascii():
            problems.append(f"{path}:{number}: non-ascii")
        if len(line) > MAX_LEN and "http" not in line:
            problems.append(f"{path}:{number}: line longer than {MAX_LEN}")
        if line.rstrip() != line:
            problems.append(f"{path}:{number}: trailing whitespace")
        if CLOSER_ONLY.match(line):
            problems.append(f"{path}:{number}: closing symbol alone on a line")
        if number < len(lines) and TRAILING_COMMA.search(line):
            nxt = lines[number].strip()
            if nxt[:1] in ")]}":
                problems.append(f"{path}:{number}: trailing comma before closer")
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING:
                body = tok.string.lstrip("rbfuRBFU")
                if body.startswith("'") and not body.startswith("'''") and '"' not in body:
                    problems.append(f"{path}:{tok.start[0]}: single-quoted string")
    except tokenize.TokenError as exc:
        problems.append(f"{path}: tokenize error {exc}")
    return problems


def check_text(path: Path) -> list[str]:
    problems = []
    for number, line in enumerate(path.read_text(encoding="utf8").split("\n"), start=1):
        if not line.isascii():
            problems.append(f"{path}:{number}: non-ascii")
        base64_blob = path.suffix == ".ipynb" and "image/png" in line
        exempt = line.lstrip().startswith("|") or "http" in line or base64_blob
        if len(line) > MAX_LEN and not exempt:
            problems.append(f"{path}:{number}: line longer than {MAX_LEN}")
    return problems


def main() -> int:
    problems: list[str] = []
    for root in ROOTS:
        for path in sorted(Path(root).rglob("*.py")):
            if not SKIP_PARTS & set(path.parts):
                problems.extend(check_python(path))
    for pattern in ("*.md", "Makefile", "*.toml", "*.yml", "*.yaml", "Dockerfile", "*.ipynb"):
        for path in sorted(Path(".").rglob(pattern)):
            if not SKIP_PARTS & set(path.parts) and ".git" not in path.parts:
                problems.extend(check_text(path))
    print("\n".join(problems[:60]))
    print(f"{len(problems)} style problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
