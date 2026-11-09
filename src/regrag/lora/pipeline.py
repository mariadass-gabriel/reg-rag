"""CLI: build synthetic data, train the LoRA rewriter, evaluate config D."""
from regrag.lora import data, train


def main() -> None:
    data.main()
    train.main()


if __name__ == "__main__":
    main()
