"""Evaluation utilities for compressed causal language models.

TODOs are intentionally explicit: evaluation must use identical tokenization,
sequence boundaries, precision and hardware settings for baseline and compressed
models to make latency/perplexity comparisons meaningful.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

import torch
from torch import nn


@torch.inference_mode()
def evaluate_perplexity(
    model: nn.Module,
    tokenizer: Any,
    texts: Iterable[str],
    sequence_length: int = 512,
    device: str | torch.device = "cuda",
) -> float:
    """TODO: compute token-weighted perplexity on a fixed text corpus.

    Concatenate or consistently block tokenized text, compute causal-LM loss
    with labels equal to input_ids, sum negative log-likelihood over valid
    tokens, and return exp(total_nll / token_count). Avoid averaging batch
    losses without weighting by the number of non-masked tokens.
    """
    raise NotImplementedError("TODO: implement WikiText-2 perplexity.")


@torch.inference_mode()
def measure_latency(
    model: nn.Module,
    input_ids: torch.Tensor,
    warmup_steps: int = 5,
    timed_steps: int = 30,
) -> Dict[str, float]:
    """TODO: benchmark autoregressive decode latency and throughput.

    Warm up first; synchronize CUDA before and after timed regions. Report
    milliseconds per generated token and tokens per second. Distinguish
    prefill latency from decode latency and keep batch size/context length fixed.
    """
    raise NotImplementedError("TODO: implement latency benchmark.")


def measure_peak_vram(model: nn.Module, run_callable: Any) -> float:
    """TODO: return peak allocated CUDA memory in MB for a supplied workload.

    Reset peak stats before the workload, synchronize CUDA, execute
    run_callable, then read torch.cuda.max_memory_allocated. Return NaN or
    raise a clear error when CUDA is unavailable.
    """
    raise NotImplementedError("TODO: implement peak VRAM measurement.")


def evaluate_benchmarks(
    model: nn.Module,
    tokenizer: Any,
    config: Dict[str, Any],
) -> Dict[str, float]:
    """TODO: orchestrate PPL, latency, and memory evaluation."""
    raise NotImplementedError("TODO: implement evaluation orchestration.")
