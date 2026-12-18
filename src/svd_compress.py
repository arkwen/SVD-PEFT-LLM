"""Activation-aware SVD factorization of torch.nn.Linear modules.

For each layer this module computes an SVD of W S, where S S^T approximates
the input activation second moment. The resulting factors A and B satisfy
W ~= B A with A = V_r^T S^{-1} and B = U_r Sigma_r.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from transformers import AutoModelForCausalLM
import yaml


class SVDLinear(nn.Module):
    """Two bias-free linear projections with an optional frozen original bias."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype)

        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(
                bias.detach().to(device=device, dtype=dtype).clone(),
                requires_grad=False,
            )

        self.down.weight.requires_grad_(False)
        self.up.weight.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply B(Ax) and then add the frozen bias from the source layer."""
        outputs = self.up(self.down(inputs))
        if self.bias is not None:
            outputs = outputs + self.bias
        return outputs

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bias={self.bias is not None}"
        )


def _select_rank(
    in_features: int,
    out_features: int,
    rank: Optional[int],
    target_compression_ratio: Optional[float],
    min_rank: int,
) -> int:
    """Choose r from an explicit rank or a parameter-count compression target."""
    max_rank = min(in_features, out_features)
    if rank is not None:
        selected = rank
    elif target_compression_ratio is not None:
        if target_compression_ratio <= 0:
            raise ValueError("target_compression_ratio must be positive.")
        selected = int(
            (in_features * out_features)
            / (target_compression_ratio * (in_features + out_features))
        )
    else:
        raise ValueError("Either rank or target_compression_ratio must be provided.")

    return max(1, min(max_rank, max(min_rank, selected)))


def _factorize_weight(
    weight: torch.Tensor,
    layer_stats: Dict[str, Any],
    rank: int,
    svd_device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return down/up weights using an FP32 SVD of the covariance-weighted W.

    weight has shape [out_features, in_features]. The returned matrices
    have shapes [rank, in_features] and [out_features, rank], respectively.
    The inverse of S is applied with elementwise division or triangular solve;
    no explicit matrix inverse is constructed.
    """
    work_device = torch.device(svd_device)
    w = weight.detach().to(device=work_device, dtype=torch.float32)
    factor_type = layer_stats["factor_type"]

    if factor_type == "diagonal":
        scales = layer_stats["scales"].to(
            device=work_device, dtype=torch.float32
        ).clamp_min(1e-8)
        weighted_weight = w * scales.unsqueeze(0)
        u, singular_values, vh = torch.linalg.svd(
            weighted_weight, full_matrices=False
        )
        down_weight = vh[:rank] / scales.unsqueeze(0)
        up_weight = u[:, :rank] * singular_values[:rank].unsqueeze(0)

    elif factor_type == "cholesky":
        # C = L L^T and S = L, hence weighted_weight = W L.
        factor = layer_stats["factor"].to(
            device=work_device, dtype=torch.float32
        )
        weighted_weight = w @ factor
        u, singular_values, vh = torch.linalg.svd(
            weighted_weight, full_matrices=False
        )
        v = vh[:rank].T.contiguous()
        # Solve L^T A^T = V_r, equivalent to A = V_r^T L^{-1}.
        down_transpose = torch.linalg.solve_triangular(
            factor.T.contiguous(), v, upper=True
        )
        down_weight = down_transpose.T
        up_weight = u[:, :rank] * singular_values[:rank].unsqueeze(0)

    elif factor_type == "eigh":
        # C = Q diag(s^2) Q^T and choose S = Q diag(s).
        basis = layer_stats["basis"].to(
            device=work_device, dtype=torch.float32
        )
        scales = layer_stats["scales"].to(
            device=work_device, dtype=torch.float32
        ).clamp_min(1e-8)
        weighted_weight = (w @ basis) * scales.unsqueeze(0)
        u, singular_values, vh = torch.linalg.svd(
            weighted_weight, full_matrices=False
        )
        down_weight = (vh[:rank] / scales.unsqueeze(0)) @ basis.T
        up_weight = u[:, :rank] * singular_values[:rank].unsqueeze(0)

    else:
        raise ValueError(f"Unknown factor_type in calibration stats: {factor_type}")

    return down_weight.contiguous(), up_weight.contiguous()


def _is_excluded(module_name: str, exclude_modules: Sequence[str]) -> bool:
    return any(
        module_name == pattern
        or module_name.endswith(f".{pattern}")
        or pattern in module_name
        for pattern in exclude_modules
    )


def compress_model(
    model: nn.Module,
    calibration_stats: Dict[str, Any],
    rank: Optional[int] = None,
    target_compression_ratio: Optional[float] = 4.0,
    min_rank: int = 8,
    exclude_modules: Sequence[str] = ("lm_head", "embed_tokens"),
    svd_device: str = "cpu",
) -> List[Dict[str, Any]]:
    """Replace eligible Linear layers in-place and return a compression manifest.

    Calibration statistics are keyed by the original named_modules paths.
    Layers without a matching statistics entry, excluded layers, and layers
    for which a lower-rank factorization cannot reduce parameter count are
    left untouched.
    """
    stats_by_name = calibration_stats.get("layers", {})
    manifest: List[Dict[str, Any]] = []

    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if name and isinstance(module, nn.Linear)
    ]

    for name, module in candidates:
        if _is_excluded(name, exclude_modules):
            continue
        if name not in stats_by_name:
            continue

        in_features = module.in_features
        out_features = module.out_features
        selected_rank = _select_rank(
            in_features=in_features,
            out_features=out_features,
            rank=rank,
            target_compression_ratio=target_compression_ratio,
            min_rank=min_rank,
        )

        original_parameters = in_features * out_features
        compressed_parameters = selected_rank * (in_features + out_features)
        if selected_rank >= min(in_features, out_features):
            continue
        if compressed_parameters >= original_parameters:
            continue

        down_weight, up_weight = _factorize_weight(
            weight=module.weight,
            layer_stats=stats_by_name[name],
            rank=selected_rank,
            svd_device=svd_device,
        )

        compressed = SVDLinear(
            in_features=in_features,
            out_features=out_features,
            rank=selected_rank,
            bias=module.bias,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        with torch.no_grad():
            compressed.down.weight.copy_(
                down_weight.to(
                    device=module.weight.device, dtype=module.weight.dtype
                )
            )
            compressed.up.weight.copy_(
                up_weight.to(
                    device=module.weight.device, dtype=module.weight.dtype
                )
            )

        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        parent._modules[child_name] = compressed

        manifest.append(
            {
                "module": name,
                "in_features": in_features,
                "out_features": out_features,
                "rank": selected_rank,
                "original_parameters": original_parameters,
                "compressed_parameters": compressed_parameters,
                "compression_ratio": original_parameters / compressed_parameters,
                "factor_type": stats_by_name[name]["factor_type"],
            }
        )

    return manifest


def load_calibration_stats(path: str | Path) -> Dict[str, Any]:
    """Load CPU calibration tensors saved by src.calibration."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Compatibility with PyTorch versions predating weights_only.
        return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress a causal LM with weighted SVD.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_cfg = config["model"]
    compression_cfg = config["compression"]
    calibration_cfg = config["calibration"]
    dtype = getattr(torch, model_cfg.get("torch_dtype", "float16"))

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        torch_dtype=dtype,
        device_map=model_cfg.get("device_map", "auto"),
        low_cpu_mem_usage=model_cfg.get("low_cpu_mem_usage", True),
    )
    stats = load_calibration_stats(calibration_cfg["stats_path"])

    manifest = compress_model(
        model=model,
        calibration_stats=stats,
        rank=compression_cfg.get("rank"),
        target_compression_ratio=compression_cfg.get("target_compression_ratio"),
        min_rank=compression_cfg.get("min_rank", 8),
        exclude_modules=compression_cfg.get("exclude_modules", []),
        svd_device=compression_cfg.get("svd_device", "cpu"),
    )

    state_path = Path(compression_cfg["compressed_state_path"])
    state_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), state_path)

    manifest_path = Path(compression_cfg["manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    original_total = sum(item["original_parameters"] for item in manifest)
    compressed_total = sum(item["compressed_parameters"] for item in manifest)
    print(f"Compressed layers: {len(manifest)}")
    if compressed_total:
        print(f"Parameter compression ratio (replaced weights): {original_total / compressed_total:.3f}x")
    print(f"State dict saved to: {state_path}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
