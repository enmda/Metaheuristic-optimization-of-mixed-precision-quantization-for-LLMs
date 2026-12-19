"""Simulated (fake) weight-only quantization with per-layer bit-widths."""

from __future__ import annotations

import torch
from torch import nn

from quantmh.eval import weight_bytes


@torch.no_grad()
def fake_quantize(w: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """Asymmetric group-wise RTN: quantize, then dequantize."""
    if bits >= 16:
        return w
    out_f, in_f = w.shape
    assert in_f % group_size == 0, f"in_features {in_f} not divisible by {group_size}"

    g = w.float().reshape(out_f, in_f // group_size, group_size)
    # include 0 in the range
    wmin = g.amin(dim=-1, keepdim=True).clamp(max=0)
    wmax = g.amax(dim=-1, keepdim=True).clamp(min=0)

    qmax = 2**bits - 1
    scale = (wmax - wmin).clamp(min=1e-8) / qmax
    zero = torch.round(-wmin / scale)

    q = torch.clamp(torch.round(g / scale) + zero, 0, qmax)  # integers in b bits
    return ((q - zero) * scale).reshape(out_f, in_f).to(w.dtype)


def group_units(layer_names) -> dict[str, list[str]]:
    """Group layers into units: 'L5.attn', 'L5.mlp', ..."""
    units: dict[str, list[str]] = {}
    for name in layer_names:
        parts = name.split(".")
        block = int(parts[parts.index("layers") + 1])
        kind = "attn" if "self_attn" in parts else "mlp"
        units.setdefault(f"L{block}.{kind}", []).append(name)
    return units


class MixedPrecisionQuantizer:
    """Applies {layer: bits} configs, always starting from the original weights."""

    def __init__(self, model: nn.Module, group_size: int = 128, skip=("lm_head",)):
        self.model = model
        self.group_size = group_size
        self.layers = {
            name: m for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and not any(s in name for s in skip)
        }
        # pinned memory: faster copies to GPU
        self.originals = {
            name: m.weight.detach().cpu().pin_memory() for name, m in self.layers.items()
        }
        linear_bytes = sum(w.numel() * w.element_size() for w in self.originals.values())
        self.other_bytes = weight_bytes(model) - linear_bytes  # embeddings, norms, biases
        self.current = {name: 16 for name in self.layers}  # bits now in the model
        self.units = group_units(self.layers)

    @property
    def names(self) -> list[str]:
        return list(self.layers)

    def uniform(self, bits: int) -> dict[str, int]:
        return {name: bits for name in self.layers}

    def expand(self, unit_config: dict[str, int]) -> dict[str, int]:
        """{unit: bits} (e.g. 'L5.mlp': 3) -> {layer_name: bits} for all layers."""
        return {layer: bits for unit, bits in unit_config.items()
                for layer in self.units[unit]}

    def unit_params(self, unit: str) -> int:
        return sum(self.originals[layer].numel() for layer in self.units[unit])

    @torch.no_grad()
    def apply(self, config: dict[str, int]) -> int:
        """Apply `config`, re-quantizing only changed layers. Returns how many."""
        changed = [n for n in self.layers if config[n] != self.current[n]]
        for name in changed:
            module = self.layers[name]
            w = self.originals[name].to(module.weight.device, non_blocking=True)
            module.weight.copy_(fake_quantize(w, config[name], self.group_size))
            self.current[name] = config[name]
        return len(changed)

    def restore(self) -> None:
        self.apply(self.uniform(16))

    def layer_bits(self, name: str, bits: int) -> int:
        """Storage bits for one layer: weights + per-group scale (fp16) and zero (b bits)."""
        n = self.originals[name].numel()
        if bits >= 16:
            return n * 16
        return n * bits + (n // self.group_size) * (16 + bits)

    def size_bytes(self, config: dict[str, int]) -> float:
        """Total model size if stored for real with this configuration."""
        q = sum(self.layer_bits(name, b) for name, b in config.items()) / 8
        return q + self.other_bytes

    def avg_bits(self, config: dict[str, int]) -> float:
        """Average storage bits per quantizable weight (incl. scale/zero overhead)."""
        total = sum(self.layer_bits(name, b) for name, b in config.items())
        return total / sum(w.numel() for w in self.originals.values())
