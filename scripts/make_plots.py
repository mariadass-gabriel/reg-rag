"""Render result figures from results/*.csv."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("results")


def bar_with_ci(frame: pd.DataFrame, metrics: list[str], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    width = 0.8 / len(frame)
    for i, (_, row) in enumerate(frame.iterrows()):
        xs = [j + i * width for j in range(len(metrics))]
        ys = [row[m] for m in metrics]
        err = [[row[m] - row[f"{m}_lo"] for m in metrics],
               [row[f"{m}_hi"] - row[m] for m in metrics]]
        ax.bar(xs, ys, width, yerr=err, capsize=2, label=row["config"])
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(metrics))])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    main_table = pd.read_csv(RESULTS / "retrieval_main.csv")
    bar_with_ci(
        main_table, ["recall@1", "recall@5", "mrr"], RESULTS / "retrieval_configs.png",
        "Retrieval by configuration (95% bootstrap CI)")
    sens = pd.read_csv(RESULTS / "sensitivity_chunking.csv")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for config, group in sens.groupby("config"):
        ax.plot(group["chunking"], group["recall@5"], marker="o", label=config)
    ax.set_ylabel("recall@5")
    ax.set_title("Chunking sensitivity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "sensitivity_chunking.png", dpi=150)


if __name__ == "__main__":
    main()
