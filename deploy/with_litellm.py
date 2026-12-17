"""Run a command behind a LiteLLM proxy protected by a single-use master key.

  python deploy/with_litellm.py [--checks FILE] [--scan PATH ...] -- command args

The key exists only in memory and in the environment of the two child processes. The proxy gets
an otherwise empty environment and runs in a macOS sandbox that denies connections leaving the
machine; an audit hook records every address it tries to reach.
"""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:4000"
PYTHON = str(ROOT / ".venv-litellm" / "bin" / "python")
SANDBOX = [
    "/usr/bin/sandbox-exec", "-p",
    "(version 1)(allow default)(deny network-outbound)"
    "(allow network-outbound (remote ip \"localhost:*\"))"]
BOOT = """
import os, sys
log = open(os.environ["AUDIT_LOG"], "a", buffering=1)
def hook(event, args):
    if event in ("socket.connect", "socket.sendto"):
        log.write(f"{event} {args[-1]}\\n")
    elif event == "socket.getaddrinfo":
        log.write(f"{event} {args[0]}\\n")
sys.addaudithook(hook)
from litellm import run_server
sys.argv[0] = "litellm"
run_server()
"""
CONTROL = "import socket; socket.create_connection((\"1.1.1.1\", 443), timeout=5)"
LOOPBACK = re.compile(r"127\.0\.0\.1|localhost|::1|0\.0\.0\.0")


def proxy_env(key: str, home: str, audit: str) -> dict:
    return {
        "HOME": home, "PATH": "/usr/bin:/bin", "LITELLM_MODE": "PRODUCTION",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_MASTER_KEY": key,
        "AUDIT_LOG": audit}


def output_of(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout


def status(path: str) -> int:
    try:
        with urllib.request.urlopen(URL + path, timeout=5) as reply:
            return reply.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except OSError:
        return 0


def connections(pid: int) -> list[str]:
    lines = output_of("lsof", "-nP", "-a", "-p", str(pid), "-iTCP").splitlines()[1:]
    return [line.split()[8] for line in lines]


def initial_checks(pid: int) -> dict:
    words = output_of("ps", "eww", "-o", "command=", "-p", str(pid)).split()
    names = sorted({w.split("=")[0] for w in words if re.match(r"[A-Z_][A-Z0-9_]*=", w)})
    listening = output_of("lsof", "-nP", "-a", "-p", str(pid), "-iTCP", "-sTCP:LISTEN")
    control = subprocess.run([*SANDBOX, PYTHON, "-c", CONTROL], capture_output=True, text=True)
    return {
        "proxy_variable_names": names,
        "listening": sorted({line.split()[8] for line in listening.splitlines()[1:]}),
        "status_without_key": status("/v1/models"),
        "sandbox_blocks_external_connection": "PermissionError" in control.stderr
        or "Operation not permitted" in control.stderr}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", type=Path)
    parser.add_argument("--scan", type=Path, nargs="*", default=[])
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    key = f"sk-{secrets.token_urlsafe(32)}"
    work = Path(tempfile.mkdtemp(prefix="litellm_"))
    audit, log = work / "audit.log", work / "proxy.log"
    audit.touch()
    with log.open("w") as out:
        proxy = subprocess.Popen(
            [*SANDBOX, PYTHON, "-c", BOOT, "--config", "deploy/litellm_config.yaml",
             "--host", "127.0.0.1", "--port", "4000"],
            cwd=ROOT, env=proxy_env(key, str(work), str(audit)), stdout=out, stderr=out)
    try:
        for _ in range(90):
            if status("/health/liveliness") == 200 or proxy.poll() is not None:
                break
            time.sleep(2)
        if proxy.poll() is not None or status("/health/liveliness") != 200:
            print(log.read_text().replace(key, "<key>")[-2000:])
            return 1
        checks = initial_checks(proxy.pid)
        print(json.dumps(checks))
        child = subprocess.Popen(
            args.command, cwd=ROOT,
            env=os.environ | {"REGRAG_LLM_API_KEY": key, "LITELLM_MASTER_KEY": key})
        outside: set = set()
        while child.poll() is None:
            outside |= {
                c for c in connections(proxy.pid)
                if "->" in c and not LOOPBACK.search(c.split("->")[1])}
            time.sleep(5)
    finally:
        proxy.terminate()
        proxy.wait(timeout=30)
    attempts = sorted(set(audit.read_text().splitlines()))
    files = [log, audit, *[p for p in args.scan if p.is_file()]]
    checks |= {
        "addresses_tried": attempts,
        "addresses_tried_outside_loopback": [a for a in attempts if not LOOPBACK.search(a)],
        "sampled_connections_outside_loopback": sorted(outside),
        "files_scanned_for_key": len(files),
        "key_found_in_files": any(key in p.read_text(errors="ignore") for p in files)}
    print(json.dumps({k: v for k, v in checks.items() if k != "addresses_tried"}))
    if args.checks:
        args.checks.write_text(json.dumps(checks, indent=1))
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
