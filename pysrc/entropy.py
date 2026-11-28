import math

import torch
from torch import Tensor
from torch.nn import Module

from pysrc.quantization import Quantize

ENWIK9_TOKENS: int = 586_459_020
NATS_PER_WEIGHT_BIT: float = 2 * math.log(2) / ENWIK9_TOKENS


def quantized_weights(model: Module) -> list[tuple[Tensor, Quantize]]:
    pairs: list[tuple[Tensor, Quantize]] = []
    for module in model.modules():
        quantize = getattr(module, "quantize_weight", None)
        weight = getattr(module, "weight", None)
        if isinstance(quantize, Quantize) and weight is not None:
            pairs.append((weight, quantize))
    return pairs


def _scaled(weight: Tensor, quantize: Quantize) -> Tensor:
    blocks = quantize.reshape_input(weight).float()
    scale = quantize.scale.view(-1).to(quantize.quant.scale_dtype).float()
    return blocks / scale.view(1, -1, 1)


def soft_weight_bits(model: Module, temperature: float) -> Tensor:
    pairs = quantized_weights(model)
    qmin, qmax = pairs[0][1].quant.qmin, pairs[0][1].quant.qmax
    device = pairs[0][0].device
    levels = torch.arange(qmin, qmax + 1, device=device, dtype=torch.float32)
    counts = torch.zeros(len(levels), device=device)
    total = 0
    for weight, quantize in pairs:
        x = _scaled(weight, quantize).reshape(-1).clamp(qmin - 0.5, qmax + 0.5)
        logits = -((x.unsqueeze(-1) - levels) ** 2) / (2 * temperature**2)
        counts = counts + torch.softmax(logits, dim=-1).sum(0)
        total += x.numel()
    p = counts / total
    return -(p * torch.log2(p.clamp_min(1e-12))).sum() * total


@torch.no_grad()
def hard_weight_bits(model: Module) -> tuple[float, int]:
    pairs = quantized_weights(model)
    qmin, qmax = pairs[0][1].quant.qmin, pairs[0][1].quant.qmax
    counts = torch.zeros(qmax - qmin + 1, device=pairs[0][0].device)
    total = 0
    for weight, quantize in pairs:
        ints = _scaled(weight, quantize).round().clamp(qmin, qmax).long() - qmin
        counts += torch.bincount(ints.reshape(-1), minlength=len(counts)).float()
        total += ints.numel()
    p = counts / total
    bits_per_weight = float(-(p * torch.log2(p.clamp_min(1e-12))).sum())
    return bits_per_weight, total
