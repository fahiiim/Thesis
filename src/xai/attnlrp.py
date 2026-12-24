"""AttnLRP (Achtibat et al., "AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers",
ICML 2024) for models on the torchvision Swin V2 backbone, in the authors' efficient gradient x input form.

The rules are those of the authors' ``lxt`` package (efficient mode), re-implemented here because ``lxt`` 2.1
patches only HuggingFace and torchvision-ViT modules (not torchvision Swin V2) and requires transformers,
bitsandbytes and open_clip. Inside ``lrp_rules(model)`` a forward pass is unchanged; only its backward is
modified, so that (input x gradient) at the input equals the LRP relevance:

    LayerNorm, and the q/k normalisation of the V2 cosine attention    identity rule: normaliser detached
    GELU                                                                identity rule: backward = f(x) / x
    q k^T and attn @ v (bilinear)                                       uniform rule: q, k receive 1/4, v 1/2
    softmax, linear, convolution, additive biases                       epsilon-LRP = plain gradient x input

``mode="cp"`` gives CP-LRP inside attention instead (Ali et al., ICML 2022): the attention matrix is treated
as constant, so no relevance flows through q and k and v receives all of it.

The explained score is the target logit z_y, which LRP conserves (as in the AttnLRP paper), not the log-odds
score the gradient methods in ``src.xai.methods`` explain. The map is the positive part of the relevance summed
over input channels (positive relevance is evidence for the class).
"""

from __future__ import annotations

import contextlib
import math
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.autograd import Function
from torchvision.models import swin_transformer as tv_swin


class _IdentityRule(Function):
    """Element-wise non-linearity f: forward f(x), backward multiplies the incoming gradient by f(x) / x."""

    @staticmethod
    def forward(ctx, x: Tensor, fn) -> Tensor:
        y = fn(x)
        safe = torch.where(x >= 0, x + 1e-10, x - 1e-10)
        ctx.save_for_backward(y / safe)
        return y

    @staticmethod
    def backward(ctx, g: Tensor):
        (ratio,) = ctx.saved_tensors
        return g * ratio, None


class _DivideGradient(Function):
    """Identity forward; the gradient (relevance per unit input) is divided by ``factor`` on the way back."""

    @staticmethod
    def forward(ctx, x: Tensor, factor: float) -> Tensor:
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: Tensor):
        return g / ctx.factor, None


def identity_rule(x: Tensor, fn) -> Tensor:
    return _IdentityRule.apply(x, fn)


def divide_gradient(x: Tensor, factor: float) -> Tensor:
    return _DivideGradient.apply(x, factor)


def _layer_norm_forward(self: nn.LayerNorm, x: Tensor) -> Tensor:
    """LayerNorm with the standard deviation detached (identity rule on the normalisation)."""
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    y = (x - mean) / (var + self.eps).sqrt().detach()
    if self.weight is not None:
        y = y * self.weight
    if self.bias is not None:
        y = y + self.bias
    return y


def _gelu_forward(self: nn.GELU, x: Tensor) -> Tensor:
    return identity_rule(x, lambda t: F.gelu(t, approximate=self.approximate))


def _window_attention(
    input: Tensor, qkv_weight: Tensor, proj_weight: Tensor, relative_position_bias: Tensor,
    window_size: list[int], num_heads: int, shift_size: list[int], attention_dropout: float = 0.0,
    dropout: float = 0.0, qkv_bias: Optional[Tensor] = None, proj_bias: Optional[Tensor] = None,
    logit_scale: Optional[Tensor] = None, training: bool = True, *, mode: str = "attnlrp",
) -> Tensor:
    """torchvision 0.26 ``shifted_window_attention`` (BSD-3-Clause) with the LRP rules inserted; the forward
    output is identical (checked in tests/test_attnlrp.py)."""
    B, H, W, C = input.shape
    pad_r = (window_size[1] - W % window_size[1]) % window_size[1]
    pad_b = (window_size[0] - H % window_size[0]) % window_size[0]
    x = F.pad(input, (0, 0, 0, pad_r, 0, pad_b))
    _, pad_H, pad_W, _ = x.shape
    shift_size = shift_size.copy()
    if window_size[0] >= pad_H:
        shift_size[0] = 0
    if window_size[1] >= pad_W:
        shift_size[1] = 0
    if sum(shift_size) > 0:
        x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
    num_windows = (pad_H // window_size[0]) * (pad_W // window_size[1])
    x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)
    if logit_scale is not None and qkv_bias is not None:
        qkv_bias = qkv_bias.clone()
        length = qkv_bias.numel() // 3
        qkv_bias[length: 2 * length].zero_()
    qkv = F.linear(x, qkv_weight, qkv_bias)
    qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    if mode == "attnlrp":  # uniform rule on both bilinear products
        q, k, v = divide_gradient(q, 4.0), divide_gradient(k, 4.0), divide_gradient(v, 2.0)
    if logit_scale is not None:  # cosine attention; F.normalize with the norm detached (identity rule)
        qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12).detach()
        kn = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12).detach()
        attn = qn @ kn.transpose(-2, -1)
        attn = attn * torch.clamp(logit_scale, max=math.log(100.0)).exp()
    else:
        q = q * (C // num_heads) ** -0.5
        attn = q.matmul(k.transpose(-2, -1))
    attn = attn + relative_position_bias
    if sum(shift_size) > 0:
        attn_mask = x.new_zeros((pad_H, pad_W))
        h_slices = ((0, -window_size[0]), (-window_size[0], -shift_size[0]), (-shift_size[0], None))
        w_slices = ((0, -window_size[1]), (-window_size[1], -shift_size[1]), (-shift_size[1], None))
        count = 0
        for h in h_slices:
            for w in w_slices:
                attn_mask[h[0]: h[1], w[0]: w[1]] = count
                count += 1
        attn_mask = attn_mask.view(pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1])
        attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        attn = attn.view(x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1))
        attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, num_heads, x.size(1), x.size(1))
    attn = F.softmax(attn, dim=-1)
    if mode == "cp":  # CP-LRP: the attention matrix is a constant mixing of v
        attn = attn.detach()
    attn = F.dropout(attn, p=attention_dropout, training=training)
    x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
    x = F.linear(x, proj_weight, proj_bias)
    x = F.dropout(x, p=dropout, training=training)
    x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
    if sum(shift_size) > 0:
        x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
    return x[:, :H, :W, :].contiguous()


def is_swin(model: nn.Module) -> bool:
    from src.models.backbones import SwinV2B
    return isinstance(getattr(model, "backbone", None), SwinV2B)


@contextlib.contextmanager
def lrp_rules(model: nn.Module, mode: str = "attnlrp"):
    """Patch ``model`` (and torchvision's window attention) with the LRP backward rules; restore on exit."""
    if mode not in ("attnlrp", "cp"):
        raise ValueError(f"unknown mode {mode!r}")
    patched = []
    for m in model.modules():
        if type(m) is nn.LayerNorm:  # exact type: LayerNorm2d (ConvNeXt) permutes around its forward
            m.forward = types.MethodType(_layer_norm_forward, m)
            patched.append(m)
        elif type(m) is nn.GELU:
            m.forward = types.MethodType(_gelu_forward, m)
            patched.append(m)
    original = tv_swin.shifted_window_attention
    tv_swin.shifted_window_attention = lambda *a, **k: _window_attention(*a, mode=mode, **k)
    try:
        yield model
    finally:
        tv_swin.shifted_window_attention = original
        for m in patched:
            del m.forward  # the instance attribute shadowed the class method


def attnlrp_relevance(model: nn.Module, x: Tensor, target: Tensor, mode: str = "attnlrp") -> Tensor:
    """Signed input relevance (B, 3, H, W) of the target logit, computed in float32."""
    if not is_swin(model):
        raise ValueError("AttnLRP is implemented for the torchvision Swin V2 backbone only")
    with lrp_rules(model, mode), torch.enable_grad(), torch.autocast("cuda", enabled=False):
        xi = x.detach().float().requires_grad_(True)
        logits = model.forward_all(xi).logits.float()
        z = logits.gather(1, target[:, None].long()).sum()
        (g,) = torch.autograd.grad(z, xi)
    return xi.detach() * g
