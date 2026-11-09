"""LoRA training with mlx-lm, one subprocess per epoch so progress is printed per epoch."""
import math
import re
import shutil
import subprocess
import sys
import time

from regrag import config
from regrag.ingestion.chunking import load_jsonl
from regrag.lora.data import LORA_DIR

EPOCHS = 3
BATCH = 4
LR = 1e-4
LAYERS = 8
ANSI = re.compile(r"\x1b\[[0-9;]*m")
VAL = re.compile(r"^\s*\d+\s+val\s+([0-9.]+)", re.M)
TRAIN = re.compile(r"^\s*\d+\s+([0-9.]+)\s+\S\s+\d+", re.M)


def run_epoch(epoch: int, iters: int) -> tuple[float | None, float | None]:
    cmd = [
        sys.executable, "-m", "mlx_lm.lora", "--model", config.REWRITER_BASE, "--train",
        "--data", str(LORA_DIR), "--adapter-path", str(config.ADAPTER_DIR),
        "--iters", str(iters), "--batch-size", str(BATCH), "--learning-rate", str(LR),
        "--num-layers", str(LAYERS), "--steps-per-report", "5", "--steps-per-eval", str(iters),
        "--val-batches", "-1", "--seed", str(config.SEED + epoch)]
    if epoch > 1:
        cmd += ["--resume-adapter-file", str(config.ADAPTER_DIR / "adapters.safetensors")]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = ANSI.sub("", proc.stdout + proc.stderr)
    trains = [float(x) for x in TRAIN.findall(out)]
    vals = [float(x) for x in VAL.findall(out)]
    return (trains[-1] if trains else None), (vals[-1] if vals else None)


def main() -> None:
    n_train = len(load_jsonl(LORA_DIR / "train.jsonl"))
    iters = math.ceil(n_train / BATCH)
    config.ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    best = (float("inf"), 0)
    adapter = config.ADAPTER_DIR / "adapters.safetensors"
    for epoch in range(1, EPOCHS + 1):
        train_loss, val_loss = run_epoch(epoch, iters)
        print(f"epoch {epoch}/{EPOCHS} train_loss={train_loss} val_loss={val_loss} "
              f"{time.time() - start:.0f}s", flush=True)
        shutil.copy(adapter, config.ADAPTER_DIR / f"epoch{epoch}.safetensors")
        if val_loss is not None and val_loss < best[0]:
            best = (val_loss, epoch)
    # keep the epoch with the lowest validation loss (never selected on the eval set)
    shutil.copy(config.ADAPTER_DIR / f"epoch{best[1]}.safetensors", adapter)
    print(f"selected epoch {best[1]} (val_loss={best[0]})")
    print(f"total training time {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
