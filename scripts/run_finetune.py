"""CLI scaffold for PEFT recovery fine-tuning."""

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PEFT recovery fine-tuning.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    output_dir = Path(config["finetuning"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # TODO:
    # 1. Load the original model and tokenizer with the configured precision.
    # 2. Rebuild SVDLinear modules by re-running compression with the same stats.
    # 3. Load the compressed state dict saved by run_compression.py.
    # 4. Attach LoRA or residual SVD adapters using src.recovery_peft.
    # 5. Prepare a causal-LM training dataset and run Trainer/Accelerate.
    # 6. Save adapter weights, tokenizer and a copy of the resolved config.
    raise NotImplementedError("TODO: implement the recovery fine-tuning pipeline.")


if __name__ == "__main__":
    main()
