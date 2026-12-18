"""CLI scaffold for evaluating original and compressed models."""

import argparse

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an SVD-compressed model.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # TODO:
    # 1. Load baseline model and compressed architecture using the same revision.
    # 2. Rebuild SVDLinear modules and load the compressed state dict.
    # 3. Evaluate both models on exactly the same WikiText-2 token blocks.
    # 4. Add GSM8K/MMLU evaluation through lm-evaluation-harness or an
    #    equivalent pinned evaluation setup (not included in minimal requirements).
    # 5. Measure peak VRAM and latency with synchronized CUDA timing.
    # 6. Write a machine-readable JSON result and print a Markdown table.
    raise NotImplementedError("TODO: implement the evaluation pipeline.")


if __name__ == "__main__":
    main()
