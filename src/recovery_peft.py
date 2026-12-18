"""PEFT recovery stage for models compressed with activation-aware SVD.

The intended design is to freeze the SVD base factors and train small residual
adapters. For a weighted residual R = W S - U_r Sigma_r V_r^T, its leading
singular components can initialize an adapter that compensates for discarded
directions. A principal-component initialization is also exposed as an
alternative research baseline, but should not be added blindly on top of the
same principal directions in the frozen base.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn


def initialize_svd_adapter(
    compressed_model: nn.Module,
    calibration_stats: Dict[str, Any],
    adapter_rank: int = 8,
    initialization: str = "residual",
) -> nn.Module:
    """TODO: attach trainable low-rank residual adapters to SVDLinear modules.

    Suggested implementation:
    1. Iterate over src.svd_compress.SVDLinear instances.
    2. Recover the corresponding original layer statistics and retained
       singular subspace.
    3. For initialization='residual', initialize A/B from the leading
       singular vectors of the discarded weighted residual.
    4. For initialization='principal', use leading principal directions
       only as a controlled ablation, taking care not to double-count the
       frozen base contribution.
    5. Freeze the base down and up factors, keep adapter parameters trainable,
       and verify output dtype/device compatibility.

    Return the modified model. This function is deliberately a scaffold:
    residual reconstruction requires retaining or reloading the original
    weights, which the compression manifest alone does not contain.
    """
    if initialization not in {"residual", "principal"}:
        raise ValueError("initialization must be 'residual' or 'principal'.")
    if adapter_rank <= 0:
        raise ValueError("adapter_rank must be positive.")
    raise NotImplementedError(
        "TODO: implement residual/principal SVD adapter initialization."
    )


def prepare_lora_model(
    model: nn.Module,
    target_modules: Optional[list[str]] = None,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
) -> nn.Module:
    """TODO: wrap selected modules with PEFT LoRA adapters.

    Use peft.LoraConfig and peft.get_peft_model. Check that target module
    names refer to the intended projections and that the frozen SVD parameters
    are not unintentionally made trainable.
    """
    raise NotImplementedError("TODO: implement PEFT LoRA preparation.")


def train_recovery(
    model: nn.Module,
    tokenizer: Any,
    train_dataset: Any,
    output_dir: str,
    training_args: Dict[str, Any],
) -> None:
    """TODO: implement the supervised recovery fine-tuning loop.

    Use a causal language modeling objective, dynamic padding or fixed
    max-length blocks, gradient accumulation, mixed precision and periodic
    checkpoints. Save only adapter weights when using PEFT.
    """
    raise NotImplementedError("TODO: implement recovery fine-tuning.")
