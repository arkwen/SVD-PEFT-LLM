"""Collect per-layer activation statistics for weighted low-rank approximation.

For a linear layer y = W x + b, this module estimates C = E[x x^T].
A factor S satisfying C ~= S S^T is later used to compute the truncated SVD
of W S, which minimizes the layer-output reconstruction error on calibration
activations rather than the unweighted Frobenius error of W.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch import nn
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml


def _model_input_device(model: nn.Module) -> torch.device:
    """Return the input-embedding device for sharded HF models."""
    embeddings = model.get_input_embeddings()  # type: ignore[attr-defined]
    if embeddings is not None:
        return embeddings.weight.device
    return next(model.parameters()).device


class ActivationStatsCollector:
    """Accumulate E[x x^T] (or its diagonal) with forward hooks.

    Statistics are accumulated on CPU to keep the GPU working set small.
    In full mode, each layer owns a dense d_in x d_in Gram matrix, so this
    mode should only be used when host RAM is sufficient.
    """

    def __init__(
        self,
        model: nn.Module,
        covariance_mode: str = "diagonal",
        max_tokens_per_layer: int = 32768,
        eps: float = 1e-5,
    ) -> None:
        if covariance_mode not in {"diagonal", "full"}:
            raise ValueError("covariance_mode must be 'diagonal' or 'full'.")
        if max_tokens_per_layer <= 0:
            raise ValueError("max_tokens_per_layer must be positive.")

        self.model = model
        self.covariance_mode = covariance_mode
        self.max_tokens_per_layer = max_tokens_per_layer
        self.eps = eps
        self._handles: List[Any] = []
        self._accumulators: Dict[str, Dict[str, Any]] = {}

    def _make_hook(self, name: str, in_features: int) -> Any:
        def hook(_module: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return

            activations = inputs[0].detach()
            if activations.shape[-1] != in_features:
                return

            flat = activations.reshape(-1, in_features)
            state = self._accumulators[name]
            remaining = self.max_tokens_per_layer - int(state["count"])
            if remaining <= 0:
                return

            # Keep the activation tensor on its source device for the cheap
            # diagonal reduction; only the resulting feature vector is copied
            # to CPU. This avoids transferring billions of activation values.
            flat = flat[:remaining]
            if flat.numel() == 0:
                return
            token_count = flat.shape[0]

            if self.covariance_mode == "diagonal":
                partial_sum = torch.zeros(
                    in_features, dtype=torch.float32, device=flat.device
                )
                for chunk in flat.split(2048, dim=0):
                    partial_sum.add_(
                        chunk.to(dtype=torch.float32).square().sum(dim=0)
                    )
                state["sum_sq"].add_(partial_sum.to(device="cpu"))
            else:
                flat_cpu = flat.to(device="cpu", dtype=torch.float32)
                state["gram"].add_(flat_cpu.T @ flat_cpu)
            state["count"] += token_count

        return hook

    def register(self) -> None:
        """Attach a forward hook to every eligible nn.Linear module."""
        if self._handles:
            raise RuntimeError("Hooks have already been registered.")

        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not name:
                continue

            entry: Dict[str, Any] = {"count": 0}
            if self.covariance_mode == "diagonal":
                entry["sum_sq"] = torch.zeros(module.in_features, dtype=torch.float32)
            else:
                entry["gram"] = torch.zeros(
                    module.in_features, module.in_features, dtype=torch.float32
                )
            self._accumulators[name] = entry
            self._handles.append(
                module.register_forward_hook(self._make_hook(name, module.in_features))
            )

    def remove(self) -> None:
        """Remove all hooks, including when calibration exits with an exception."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def finalize(self) -> Dict[str, Any]:
        """Convert accumulated moments into diagonal or full covariance factors.

        The returned scales or factor represent S in C ~= S S^T.
        Full covariance uses Cholesky when possible and an eigen factorization
        as a numerically stable fallback.
        """
        layers: Dict[str, Dict[str, Any]] = {}

        for name, state in self._accumulators.items():
            count = int(state["count"])
            if count == 0:
                continue

            if self.covariance_mode == "diagonal":
                mean_square = state["sum_sq"] / count
                scales = torch.sqrt(mean_square.clamp_min(0.0) + self.eps)
                layers[name] = {
                    "factor_type": "diagonal",
                    "scales": scales.contiguous(),
                    "count": count,
                    "in_features": scales.numel(),
                }
                continue

            # Normalize the Gram matrix in-place to avoid a second dense copy.
            covariance = state["gram"]
            covariance.div_(count)
            covariance.diagonal().add_(self.eps)
            chol, info = torch.linalg.cholesky_ex(covariance)
            if int(info.max().item()) == 0:
                layers[name] = {
                    "factor_type": "cholesky",
                    "factor": chol.contiguous(),
                    "count": count,
                    "in_features": covariance.shape[0],
                }
            else:
                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                scales = eigenvalues.clamp_min(self.eps).sqrt()
                layers[name] = {
                    "factor_type": "eigh",
                    "basis": eigenvectors.contiguous(),
                    "scales": scales.contiguous(),
                    "count": count,
                    "in_features": covariance.shape[0],
                }

            # The factor is sufficient for compression; release the dense
            # Gram matrix so full-covariance mode does not retain both copies.
            del state["gram"]
            del covariance

        return {
            "metadata": {
                "covariance_mode": self.covariance_mode,
                "eps": self.eps,
                "num_layers": len(layers),
                "torch_version": torch.__version__,
            },
            "layers": layers,
        }


def _build_calibration_batches(
    tokenizer: Any,
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    num_samples: int,
    sequence_length: int,
    batch_size: int,
) -> Iterable[torch.Tensor]:
    """Yield contiguous token blocks from the selected text dataset."""
    if dataset_config:
        dataset = load_dataset(dataset_name, dataset_config, split=split)
    else:
        dataset = load_dataset(dataset_name, split=split)

    texts = [text for text in dataset["text"] if isinstance(text, str) and text.strip()]
    if not texts:
        raise ValueError("The calibration dataset contains no non-empty text.")

    joined_text = "\n\n".join(texts)
    token_ids = tokenizer(
        joined_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[0]

    available_blocks = token_ids.numel() // sequence_length
    blocks_to_use = min(num_samples, available_blocks)
    if blocks_to_use == 0:
        raise ValueError("Not enough tokens to create one calibration sequence.")

    blocks = token_ids[: blocks_to_use * sequence_length].view(
        blocks_to_use, sequence_length
    )
    for start in range(0, blocks_to_use, batch_size):
        yield blocks[start : start + batch_size]


def collect_activation_statistics(
    model: nn.Module,
    tokenizer: Any,
    output_path: str | Path,
    dataset_name: str = "wikitext",
    dataset_config: Optional[str] = "wikitext-2-raw-v1",
    split: str = "train",
    num_samples: int = 128,
    sequence_length: int = 256,
    batch_size: int = 1,
    covariance_mode: str = "diagonal",
    max_tokens_per_layer: int = 32768,
    eps: float = 1e-5,
) -> Dict[str, Any]:
    """Run calibration batches and save per-linear activation statistics."""
    if num_samples <= 0 or sequence_length <= 0 or batch_size <= 0:
        raise ValueError("num_samples, sequence_length and batch_size must be positive.")

    collector = ActivationStatsCollector(
        model=model,
        covariance_mode=covariance_mode,
        max_tokens_per_layer=max_tokens_per_layer,
        eps=eps,
    )
    was_training = model.training
    model.eval()
    collector.register()

    try:
        batches = _build_calibration_batches(
            tokenizer=tokenizer,
            dataset_name=dataset_name,
            dataset_config=dataset_config,
            split=split,
            num_samples=num_samples,
            sequence_length=sequence_length,
            batch_size=batch_size,
        )
        input_device = _model_input_device(model)
        with torch.inference_mode():
            for input_ids in tqdm(batches, desc="Collecting activation statistics"):
                input_ids = input_ids.to(input_device)
                attention_mask = torch.ones_like(input_ids)
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        collector.remove()
        model.train(was_training)

    result = collector.finalize()
    result["metadata"].update(
        {
            "dataset_name": dataset_name,
            "dataset_config": dataset_config,
            "split": split,
            "requested_sequences": num_samples,
            "sequence_length": sequence_length,
        }
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect LLM activation statistics.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_cfg = config["model"]
    calibration_cfg = config["calibration"]
    dtype = getattr(torch, model_cfg.get("torch_dtype", "float16"))

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        torch_dtype=dtype,
        device_map=model_cfg.get("device_map", "auto"),
        low_cpu_mem_usage=model_cfg.get("low_cpu_mem_usage", True),
    )

    collect_activation_statistics(
        model=model,
        tokenizer=tokenizer,
        output_path=calibration_cfg["stats_path"],
        dataset_name=calibration_cfg["dataset_name"],
        dataset_config=calibration_cfg.get("dataset_config"),
        split=calibration_cfg.get("split", "train"),
        num_samples=calibration_cfg.get("num_samples", 128),
        sequence_length=calibration_cfg.get("sequence_length", 256),
        batch_size=calibration_cfg.get("batch_size", 1),
        covariance_mode=calibration_cfg.get("covariance_mode", "diagonal"),
        max_tokens_per_layer=calibration_cfg.get("max_tokens_per_layer", 32768),
        eps=calibration_cfg.get("eps", 1e-5),
    )


if __name__ == "__main__":
    main()
