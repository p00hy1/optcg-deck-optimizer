"""Exact PyTorch CUDA port of open-optcg's CompactScorer (COMPACT_VERSION = 10).

Supports:
- Loading `scorer-model.json` float16 packs exported by `open-optcg`
- Merging or keeping trainable specialist `scorer-adapter-*.json` LoRA weights
- Injecting fresh LoRA adapters targeting `blocks.*`, `policy*`, `value*`
- Exporting LoRA adapters back to `open-optcg` `compact-adapter` v1 JSON format
- Fast batched CUDA inference (bfloat16 autocast on GPU, fp32 on CPU)
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

COMPACT_VERSION = 10
V1_ZONES = 16
V2_ZONES = 24
V6_ZONES = 28
POOLED_ZONES = (16, 17)

TYPES = 11
BLOCK_TYPE = 4
COUNTER_TYPE = 5
COUNTER_EVENT_TYPE = 6
RESOLVE_EFFECT_TYPE = 8
RESOLVE_TRIGGER_TYPE = 9

KINDS = 13
V7_KINDS = 12
KIND_CONFIRM = 2
KIND_POSITION = 4
KIND_MODE = 7
KIND_CARD = 8
KIND_ORDER = 10
KIND_OTHER = 11
KIND_FACE_DOWN = 12

CARD_INDEX = 2
OPTION_INDEX = 5
OPTION_ROW_COLUMN = 22
PLAY_CARD_TYPE = 1
PLAY_PAYOFF_COLUMNS = (10, 11, 12, 13, 15, *range(28, 47))
_PLAY_PAYOFF_COLS_ARR = np.asarray(PLAY_PAYOFF_COLUMNS, dtype=np.intp)

V4_CARD_NUMBERS = 20
V5_CARD_NUMBERS = 27
V6_CARD_NUMBERS = 28
V8_CARD_NUMBERS = 37
V9_CARD_NUMBERS = 38

V3_OPTION_NUMBERS = 28
V4_OPTION_NUMBERS = 47
V8_OPTION_NUMBERS = 55
V9_OPTION_NUMBERS = 56
V10_OPTION_NUMBERS = 127

V2_GLOBAL_NUMBERS = 31
V4_GLOBAL_NUMBERS = 35
V6_GLOBAL_NUMBERS = 45
V9_GLOBAL_NUMBERS = 47

CARD_BUCKETS = tuple(range(8, 129, 8))
OPTION_BUCKETS = tuple(range(8, 129, 8))


def _fit_bucket(n: int, buckets: tuple[int, ...]) -> int:
    for size in buckets:
        if n <= size:
            return size
    return int(((n + 31) // 32) * 32)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def autocast_bfloat16_enabled(device: torch.device, use_amp: bool) -> bool:
    """Return True only when CUDA bfloat16 autocast is genuinely supported."""
    return bool(
        use_amp
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )


_COMPILE_WARNING_EMITTED = False
_COMPILE_FALLBACK_WARNING_EMITTED = False


def maybe_compile_model(
    model: CompactScorerPyTorch,
    device: torch.device,
    *,
    use_compile: bool = False,
) -> CompactScorerPyTorch:
    """Optionally wrap a CUDA model with `torch.compile`, falling back to eager safely."""
    global _COMPILE_WARNING_EMITTED
    if not use_compile or device.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        compiled = torch.compile(model, mode="default", dynamic=True)
        # Ensure attribute lookups used by score_decisions_batch remain accessible.
        _ = (compiled.globs, compiled.card_nums, compiled.opts)
        return compiled  # type: ignore[return-value]
    except (RuntimeError, TypeError, ValueError, OSError, AttributeError) as exc:
        if not _COMPILE_WARNING_EMITTED:
            _COMPILE_WARNING_EMITTED = True
            print(
                f"[model] torch.compile failed ({exc}); falling back to eager execution.",
                flush=True,
            )
        return model


class CompactLinear(nn.Module):
    """Linear layer matching MLX `Linear` with optional low-rank LoRA branch."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.lora_a: nn.Parameter | None = None
        self.lora_b: nn.Parameter | None = None
        self.lora_scale: float = 0.0

    def attach_lora(
        self,
        rank: int,
        alpha: float,
        *,
        init_a: torch.Tensor | None = None,
        init_b: torch.Tensor | None = None,
        scale: float | None = None,
        seed: int | None = None,
    ) -> None:
        device = self.weight.device
        dtype = self.weight.dtype
        if init_a is None:
            gen = torch.Generator(device="cpu")
            if seed is not None:
                gen.manual_seed(seed)
            a_cpu = torch.randn((rank, self.in_features), generator=gen, dtype=torch.float32) * (
                self.in_features ** -0.5
            )
            a_tensor = a_cpu.to(device=device, dtype=dtype)
        else:
            a_tensor = init_a.to(device=device, dtype=dtype)
        if init_b is None:
            b_tensor = torch.zeros((self.out_features, rank), device=device, dtype=dtype)
        else:
            b_tensor = init_b.to(device=device, dtype=dtype)
        self.lora_a = nn.Parameter(a_tensor)
        self.lora_b = nn.Parameter(b_tensor)
        self.lora_scale = float(alpha / rank) if scale is None else float(scale)

    def merge_lora_(self) -> None:
        if self.lora_a is not None and self.lora_b is not None:
            with torch.no_grad():
                self.weight.add_(self.lora_scale * (self.lora_b @ self.lora_a))
            self.lora_a = None
            self.lora_b = None
            self.lora_scale = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        if self.lora_a is not None and self.lora_b is not None:
            delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
            y = y + delta * self.lora_scale
        return y


class MLXSequentialMLP(nn.Module):
    """Matches MLX `nn.Sequential(Linear(inp, out), GELU(), Linear(out, out))` naming."""

    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            CompactLinear(inp, out),
            nn.GELU(),
            CompactLinear(out, out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CompactBlock(nn.Module):
    """Pre-norm Transformer block with optional Matchup AdaLN-Zero leader conditioning."""

    def __init__(self, d: int, heads: int, adaln: bool = False, adaln_dim: int | None = None) -> None:
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.norm1 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = CompactLinear(d, 3 * d)
        self.out = CompactLinear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=1e-5)
        # Match MLX Block.ff = Sequential(Linear(d, 4d), GELU(), Linear(4d, d))
        self.ff = _BlockFFN(d)
        in_dim = adaln_dim if adaln_dim is not None else d
        self.adaln = CompactLinear(in_dim, 4 * d) if adaln else None
        if self.adaln is not None:
            with torch.no_grad():
                self.adaln.weight.zero_()
                self.adaln.bias.zero_()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        leader_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, d = x.shape
        if self.adaln is not None and leader_cond is not None:
            cond = self.adaln(leader_cond.to(x.dtype)).unsqueeze(1)
            shift1, scale1, shift2, scale2 = torch.chunk(cond, 4, dim=-1)
            h1 = self.norm1(x) * (1.0 + scale1) + shift1
        else:
            shift2 = scale2 = None
            h1 = self.norm1(x)
        qkv = self.qkv(h1).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            scale=self.head_dim ** -0.5,
        )
        x = x + self.out(attended.transpose(1, 2).reshape(B, T, d))
        h2 = self.norm2(x)
        if shift2 is not None and scale2 is not None:
            h2 = h2 * (1.0 + scale2) + shift2
        return x + self.ff(h2)


class _BlockFFN(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            CompactLinear(d, 4 * d),
            nn.GELU(),
            CompactLinear(4 * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CompactScorerPyTorch(nn.Module):
    """Exact PyTorch equivalent of `daavoo/open-optcg/ml/sys1/compact.py:CompactScorer`."""

    def __init__(
        self,
        *,
        cards: int,
        d: int = 256,
        layers: int = 6,
        heads: int = 8,
        zones: int = V6_ZONES,
        globs: int = V9_GLOBAL_NUMBERS,
        opts: int = V10_OPTION_NUMBERS,
        card_nums: int = V9_CARD_NUMBERS,
        kinds: int = KINDS,
        leader_adaln: bool = False,
        opp_leader_adaln: bool = False,
    ) -> None:
        super().__init__()
        self.unknown = cards
        self.d = d
        self.layers_count = layers
        self.heads = heads
        self.zones = zones
        self.globs = globs
        self.opts = opts
        self.card_nums = card_nums
        self.kinds = kinds
        self.opp_leader_adaln = bool(opp_leader_adaln)
        self.leader_adaln = bool(leader_adaln) or self.opp_leader_adaln

        self.card = nn.Embedding(cards + 1, d)
        self.zone = nn.Embedding(zones, d)
        self.card_num = MLXSequentialMLP(card_nums, d)
        self.glob = MLXSequentialMLP(globs, d)
        self.type = nn.Embedding(TYPES, d)
        self.kind = nn.Embedding(kinds, d)
        self.option_num = MLXSequentialMLP(opts, d)
        self.option_card = CompactLinear(d, d)
        self.searched_card = CompactLinear(d, d)
        self.ptr1 = CompactLinear(d, d)
        self.ptr2 = CompactLinear(d, d)

        self.has_v10_ptrs = opts > V9_OPTION_NUMBERS
        self.v10_ptr1 = CompactLinear(d, d) if self.has_v10_ptrs else None
        self.v10_ptr2 = CompactLinear(d, d) if self.has_v10_ptrs else None
        self.v10_searched = CompactLinear(d, d) if self.has_v10_ptrs else None

        adaln_dim = 2 * d if self.opp_leader_adaln else d
        self.blocks = nn.ModuleList(
            [CompactBlock(d, heads, adaln=self.leader_adaln, adaln_dim=adaln_dim) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d, eps=1e-5)
        self.policy = MLXSequentialMLP(d, d)
        self.policy_out = CompactLinear(d, 1)
        self.value = MLXSequentialMLP(d, d)
        self.value_out = CompactLinear(d, 1)
        self.pooled = zones > V1_ZONES
        self.pool = CompactLinear(d, d) if self.pooled else None
        self.register_buffer("env_to_pack", None, persistent=False)

    def bind_env_card_rows(
        self,
        env_card_rows: dict[str, int],
        pack_cards: list[str],
    ) -> None:
        """Map environment card-row indices to pack card-table indices.

        Handles newer cards added to `compact-assets.json` after a model pack
        was exported, avoiding shifted indices across unrelated cards.
        """
        pack_index = {cid: i for i, cid in enumerate(pack_cards)}
        for cid, env_idx in env_card_rows.items():
            if int(env_idx) < 0:
                raise ValueError(f"Negative env card row index for {cid!r}: {env_idx}")
        size = (max((int(v) for v in env_card_rows.values()), default=-1) + 1) + 1  # sentinel slot
        table = torch.full((size,), self.unknown, dtype=torch.long, device=self.card.weight.device)
        for cid, env_idx in env_card_rows.items():
            table[int(env_idx)] = pack_index.get(cid, self.unknown)
        self.register_buffer("env_to_pack", table, persistent=False)

    def _card(self, rows: torch.Tensor) -> torch.Tensor:
        target_dev = self.card.weight.device
        if rows.device != target_dev:
            rows = rows.to(target_dev)
        table = self.env_to_pack
        if table is not None:
            if table.shape[0] == 0:
                r = torch.full_like(rows, self.unknown, dtype=torch.long, device=target_dev)
            else:
                if table.device != target_dev:
                    table = table.to(target_dev)
                sentinel = table.shape[0] - 1
                idx = torch.where(
                    (rows < 0) | (rows >= sentinel),
                    torch.full_like(rows, sentinel),
                    rows,
                ).long()
                r = table[idx]
        else:
            r = torch.where(
                (rows < 0) | (rows >= self.unknown),
                torch.full_like(rows, self.unknown),
                rows,
            ).long()
        return self.card(r)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        ci = batch["card_idx"]
        oi = batch["option_idx"]
        card_vec = self._card(ci[..., 0])
        opt_card_vec = self._card(oi[..., 4])
        searched_card_vec = self._card(oi[..., 5])

        zones_idx = torch.clamp(ci[..., 1], min=0, max=max(0, self.zones - 1)).long()
        cards = card_vec + self.zone(zones_idx) + self.card_num(batch["card_num"])
        B = cards.shape[0]

        leader_cond: torch.Tensor | None = None
        if self.leader_adaln:
            is_leader = batch["card_mask"] & (ci[..., 1] == 0)
            my_leader = (card_vec * is_leader.unsqueeze(-1).to(card_vec.dtype)).sum(dim=1)
            if self.opp_leader_adaln:
                is_opp_leader = batch["card_mask"] & (ci[..., 1] == 4)
                opp_leader = (card_vec * is_opp_leader.unsqueeze(-1).to(card_vec.dtype)).sum(dim=1)
                leader_cond = torch.cat([my_leader, opp_leader], dim=-1)
            else:
                leader_cond = my_leader

        max_card_idx = max(0, cards.shape[1] - 1)

        def pointed(ptr: torch.Tensor) -> torch.Tensor:
            idx = (
                torch.clamp(ptr, min=0, max=max_card_idx)
                .long()
                .unsqueeze(-1)
                .expand(-1, -1, cards.shape[-1])
            )
            gathered = torch.gather(cards, dim=1, index=idx)
            return gathered * (ptr >= 0).unsqueeze(-1).to(cards.dtype)

        has_row = (oi[..., 4] >= 0).unsqueeze(-1).to(cards.dtype)
        t = oi[..., 0]
        knd = oi[..., 1]
        if self.has_v10_ptrs:
            is_v10_p1 = (t == RESOLVE_TRIGGER_TYPE) | (
                (t == RESOLVE_EFFECT_TYPE)
                & ((knd == KIND_CONFIRM) | (knd == KIND_POSITION) | (knd == KIND_ORDER))
            )
            is_v10_p2 = (
                (t == BLOCK_TYPE)
                | (t == COUNTER_TYPE)
                | (t == COUNTER_EVENT_TYPE)
                | ((t == RESOLVE_EFFECT_TYPE) & (knd != KIND_CARD))
            )
            is_v10_searched = (
                (t != RESOLVE_EFFECT_TYPE) | (knd != KIND_CARD) | (oi[..., 2] >= 0)
            ) & (oi[..., 5] >= 0)
            neg1 = torch.full_like(oi[..., 2], -1)
            p1_v9 = torch.where(is_v10_p1, neg1, oi[..., 2])
            p1_v10 = torch.where(is_v10_p1, oi[..., 2], neg1)
            p2_v9 = torch.where(is_v10_p2, neg1, oi[..., 3])
            p2_v10 = torch.where(is_v10_p2, oi[..., 3], neg1)
            has_v9_searched = ((oi[..., 5] >= 0) & (~is_v10_searched)).unsqueeze(-1).to(cards.dtype)
            has_v10_searched = is_v10_searched.unsqueeze(-1).to(cards.dtype)
            options = (
                self._modules["type"](torch.clamp(t, min=0, max=TYPES - 1).long())
                + self.kind(torch.clamp(knd, min=0, max=max(0, self.kinds - 1)).long())
                + self.option_num(batch["option_num"])
                + self.ptr1(pointed(p1_v9))
                + self.ptr2(pointed(p2_v9))
                + self.option_card(opt_card_vec) * has_row
                + self.searched_card(searched_card_vec) * has_v9_searched
                + self.v10_ptr1(pointed(p1_v10)) * (p1_v10 >= 0).unsqueeze(-1).to(cards.dtype)
                + self.v10_ptr2(pointed(p2_v10)) * (p2_v10 >= 0).unsqueeze(-1).to(cards.dtype)
                + self.v10_searched(searched_card_vec) * has_v10_searched
            )
        else:
            has_searched = (oi[..., 5] >= 0).unsqueeze(-1).to(cards.dtype)
            options = (
                self._modules["type"](torch.clamp(t, min=0, max=TYPES - 1).long())
                + self.kind(torch.clamp(knd, min=0, max=max(0, self.kinds - 1)).long())
                + self.option_num(batch["option_num"])
                + self.ptr1(pointed(oi[..., 2]))
                + self.ptr2(pointed(oi[..., 3]))
                + self.option_card(opt_card_vec) * has_row
                + self.searched_card(searched_card_vec) * has_searched
            )

        glob = self.glob(batch["glob"]).unsqueeze(1)
        card_keep = batch["card_mask"]
        pools: list[torch.Tensor] = []
        pool_keep: list[torch.Tensor] = []
        if self.pooled and self.pool is not None:
            zone = ci[..., 1]
            for z in POOLED_ZONES:
                member = card_keep & (zone == z)
                pooled_vec = (cards * member.unsqueeze(-1).to(cards.dtype)).sum(dim=1)
                pools.append(self.pool(pooled_vec).unsqueeze(1))
                pool_keep.append(member.any(dim=1, keepdim=True))
                card_keep = card_keep & (zone != z)

        if self.pooled and "sequence" in batch:
            sequence = batch["sequence"]
            seq_idx = (
                torch.clamp(sequence, min=0, max=max_card_idx)
                .long()
                .unsqueeze(-1)
                .expand(-1, -1, cards.shape[-1])
            )
            tokens = torch.gather(cards, dim=1, index=seq_idx)
            card_keep = sequence >= 0
        else:
            tokens = cards

        S = tokens.shape[1]
        x = torch.cat([glob, tokens, *pools, options], dim=1)
        keep = torch.cat(
            [
                torch.ones((B, 1), dtype=torch.bool, device=x.device),
                card_keep,
                *pool_keep,
                batch["option_mask"],
            ],
            dim=1,
        )
        mask_val = -1e4 if x.dtype == torch.float16 else -1e9
        attn_mask = torch.where(
            keep,
            torch.zeros((), dtype=x.dtype, device=x.device),
            torch.full((), mask_val, dtype=x.dtype, device=x.device),
        )[:, None, None, :]
        for block in self.blocks:
            x = block(x, attn_mask, leader_cond)

        if self.norm.weight.dtype == torch.float32:
            x = self.norm(x.float())
        else:
            x = F.layer_norm(
                x.float(),
                (self.d,),
                self.norm.weight.float(),
                self.norm.bias.float(),
                self.norm.eps,
            )
        opt_start = 1 + S + len(pools)
        logits = self.policy_out(self.policy(x[:, opt_start:])).squeeze(-1)
        logits_mask_val = -1e4 if logits.dtype == torch.float16 else -1e9
        logits = torch.where(
            batch["option_mask"],
            logits,
            torch.full((), logits_mask_val, dtype=logits.dtype, device=logits.device),
        )
        values = torch.tanh(self.value_out(self.value(x[:, 0])).squeeze(-1))
        return logits, values


def lora_target(name: str) -> bool:
    """Exact layer filter matching `open-optcg` LoRA adapters."""
    return name.startswith(("blocks.", "policy", "value"))


def iter_compact_linears(model: nn.Module) -> list[tuple[str, CompactLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, CompactLinear)]


def add_lora_to_model(
    model: CompactScorerPyTorch,
    rank: int = 16,
    alpha: float = 32.0,
) -> list[str]:
    """Freeze all base weights and attach LoRA branches to `blocks.*`, `policy*`, `value*`."""
    for p in model.parameters():
        p.requires_grad = False
    names: list[str] = []
    for name, mod in iter_compact_linears(model):
        if lora_target(name):
            mod.attach_lora(rank=rank, alpha=alpha, seed=len(names))
            assert mod.lora_a is not None and mod.lora_b is not None
            mod.lora_a.requires_grad = True
            mod.lora_b.requires_grad = True
            names.append(name)
    return names


def merge_all_lora_(model: CompactScorerPyTorch) -> None:
    for _, mod in iter_compact_linears(model):
        mod.merge_lora_()


@dataclass
class LoadedPackMeta:
    cards: list[str]
    config: dict[str, Any]
    source: str
    compact_version: int
    play_payoff: bool


def _decode_pack_tensors(pack: dict[str, Any]) -> dict[str, np.ndarray]:
    blob = np.frombuffer(base64.b64decode(pack["data"]), dtype=np.float16)
    out: dict[str, np.ndarray] = {}
    for name, entry in pack["tensors"].items():
        offset = int(entry["offset"])
        shape = tuple(int(s) for s in entry["shape"])
        size = int(np.prod(shape))
        out[name] = blob[offset : offset + size].reshape(shape).astype(np.float32)
    return out


def _infer_dims_from_tensors(tensors: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "cards": int(cfg.get("cards", tensors["card.weight"].shape[0] - 1)),
        "d": int(cfg.get("d", tensors["card.weight"].shape[1])),
        "layers": int(cfg["layers"]),
        "heads": int(cfg["heads"]),
        "zones": int(tensors["zone.weight"].shape[0]),
        "globs": int(tensors["glob.layers.0.w"].shape[0]),
        "opts": int(tensors["option_num.layers.0.w"].shape[0]),
        "card_nums": int(tensors["card_num.layers.0.w"].shape[0]),
        "kinds": int(tensors["kind.weight"].shape[0]),
    }


def load_compact_pack(
    pack_path: str | Path,
    adapter_path: str | Path | None = None,
    *,
    device: str | torch.device = "auto",
    keep_lora_trainable: bool = False,
    env_card_rows: dict[str, int] | None = None,
) -> tuple[CompactScorerPyTorch, LoadedPackMeta]:
    """Load `scorer-model.json` and optional `scorer-adapter-*.json` into PyTorch."""
    dev = resolve_device(device)
    if dev.type == "cuda" and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    pack = json.loads(Path(pack_path).read_text(encoding="utf-8"))
    if pack.get("kind") not in ("compact", "compact-scorer"):
        raise ValueError(f"Expected compact pack, got kind={pack.get('kind')!r}")
    tensors = _decode_pack_tensors(pack)
    cfg = pack["config"]
    dims = _infer_dims_from_tensors(tensors, cfg)

    model = CompactScorerPyTorch(
        cards=dims["cards"],
        d=dims["d"],
        layers=dims["layers"],
        heads=dims["heads"],
        zones=dims["zones"],
        globs=dims["globs"],
        opts=dims["opts"],
        card_nums=dims["card_nums"],
        kinds=dims["kinds"],
        leader_adaln=bool(cfg.get("leaderAdaln", False)),
        opp_leader_adaln=bool(cfg.get("oppLeaderAdaln", False)),
    )

    state: dict[str, torch.Tensor] = {}
    for name, arr in tensors.items():
        if name.endswith(".w"):
            # Pack stores linear weights transposed as (in, out)
            state[f"{name[:-2]}.weight"] = torch.from_numpy(arr.T.copy())
        elif name.endswith(".b"):
            state[f"{name[:-2]}.bias"] = torch.from_numpy(arr.copy())
        else:
            state[name] = torch.from_numpy(arr.copy())

    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    play_payoff = bool(cfg.get("playPayoff", pack.get("playPayoff", False)))

    if adapter_path is not None:
        adapter = json.loads(Path(adapter_path).read_text(encoding="utf-8"))
        if adapter.get("kind") != "compact-adapter":
            raise ValueError(f"Expected compact-adapter, got kind={adapter.get('kind')!r}")
        if adapter.get("playPayoff"):
            play_payoff = True
        a_tensors = _decode_pack_tensors(adapter)
        modules_by_name = dict(iter_compact_linears(model))

        # Apply optional card table row overrides
        if "card.rows" in a_tensors and adapter.get("cardRows"):
            card_index = {c: i for i, c in enumerate(pack["cards"])}
            with torch.no_grad():
                for row_arr, cid in zip(a_tensors["card.rows"], adapter["cardRows"]):
                    if cid in card_index:
                        model.card.weight[card_index[cid]].copy_(torch.from_numpy(row_arr))

        if keep_lora_trainable:
            for p in model.parameters():
                p.requires_grad = False

        layer_prefixes = sorted(
            {n[:-2] for n in a_tensors if n.endswith(".a") and f"{n[:-2]}.b" in a_tensors}
        )
        for prefix in layer_prefixes:
            if prefix not in modules_by_name:
                raise KeyError(f"Adapter targets unknown layer {prefix!r}")
            mod = modules_by_name[prefix]
            # Adapter stores a:(in, rank) and b:(rank, out) WITH scale already multiplied into b!
            a_mat = torch.from_numpy(a_tensors[f"{prefix}.a"].T.copy())  # (rank, in)
            b_mat = torch.from_numpy(a_tensors[f"{prefix}.b"].T.copy())  # (out, rank)
            if keep_lora_trainable:
                mod.attach_lora(
                    rank=int(adapter["rank"]),
                    alpha=float(adapter["rank"]),
                    init_a=a_mat,
                    init_b=b_mat,
                    scale=1.0,
                )
                assert mod.lora_a is not None and mod.lora_b is not None
                mod.lora_a.requires_grad = True
                mod.lora_b.requires_grad = True
            else:
                with torch.no_grad():
                    mod.weight.add_(b_mat @ a_mat)

    model.to(dev)
    if env_card_rows is not None:
        model.bind_env_card_rows(env_card_rows, list(pack["cards"]))
    model.eval()
    meta = LoadedPackMeta(
        cards=list(pack["cards"]),
        config=dict(cfg),
        source=str(pack.get("source", "")),
        compact_version=int(pack.get("compactVersion", COMPACT_VERSION)),
        play_payoff=play_payoff,
    )
    return model, meta


def export_lora_adapter(
    model: CompactScorerPyTorch,
    base_meta: LoadedPackMeta,
    deck_id: str,
    leader: str,
    deck_cards: dict[str, int],
    out_path: str | Path,
    *,
    source: str = "optcg-deck-optimizer",
    scope: str | None = None,
) -> dict[str, Any]:
    """Export trainable LoRA branches to `open-optcg` `compact-adapter` v1 JSON format."""
    tensors: dict[str, np.ndarray] = {}
    rank: int | None = None
    for name, mod in iter_compact_linears(model):
        if mod.lora_a is None or mod.lora_b is None:
            continue
        if rank is None:
            rank = int(mod.lora_a.shape[0])
        a_np = mod.lora_a.detach().float().cpu().numpy().T  # (in, rank)
        b_np = (mod.lora_scale * mod.lora_b.detach().float().cpu().numpy()).T  # (rank, out)
        tensors[f"{name}.a"] = a_np
        tensors[f"{name}.b"] = b_np
    if rank is None or not tensors:
        raise ValueError("Model has no attached LoRA layers to export.")

    blob_parts: list[np.ndarray] = []
    entries: dict[str, dict[str, Any]] = {}
    offset = 0
    for name in sorted(tensors):
        val = tensors[name].astype(np.float16)
        entries[name] = {"offset": offset, "shape": [int(s) for s in val.shape]}
        blob_parts.append(val.ravel(order="C"))
        offset += int(val.size)
    raw_bytes = np.concatenate(blob_parts).tobytes() if blob_parts else b""

    payload: dict[str, Any] = {
        "kind": "compact-adapter",
        "version": 1,
        "deck": {
            "id": deck_id,
            "leader": leader,
            "cards": {k: int(v) for k, v in sorted(deck_cards.items()) if v > 0},
        },
        "base": base_meta.source,
        "source": source,
        "trainedOnPrintedText": True,
        "rank": rank,
        "tensors": entries,
        "data": base64.b64encode(raw_bytes).decode("ascii"),
    }
    if base_meta.play_payoff:
        payload["playPayoff"] = True
    if scope:
        payload["scope"] = scope

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(out)
    return payload


def _mask_play_payoff_inplace(opts: np.ndarray) -> None:
    if opts.shape[0] == 0:
        return
    play_rows = opts[:, 0] == PLAY_CARD_TYPE
    if np.any(play_rows):
        raw_cols = [OPTION_INDEX + c for c in PLAY_PAYOFF_COLUMNS if OPTION_INDEX + c < opts.shape[1]]
        opts[np.ix_(play_rows, raw_cols)] = 0.0


def collate_decisions(
    decisions: list[dict[str, Any]],
    *,
    device: torch.device,
    expected_globs: int,
    expected_card_nums: int,
    expected_opts: int,
    play_payoff: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack raw `compact` decision dicts from `NativeRustEnv` into padded PyTorch tensors.

    Crucially extracts `options[:, OPTION_INDEX + OPTION_ROW_COLUMN]` into
    `option_idx[..., 5]` and zeroes `option_num[..., OPTION_ROW_COLUMN]`.
    """
    B = len(decisions)
    parsed_cards: list[np.ndarray] = []
    parsed_own: list[np.ndarray] = []
    parsed_opts: list[np.ndarray] = []
    globs = np.zeros((B, expected_globs), dtype=np.float32)
    searched_col = OPTION_INDEX + OPTION_ROW_COLUMN
    use_two_zone_fast = len(POOLED_ZONES) == 2
    pz0 = POOLED_ZONES[0] if use_two_zone_fast else 0
    pz1 = POOLED_ZONES[1] if use_two_zone_fast else 0

    for b, d in enumerate(decisions):
        comp = d["compact"]
        g = np.asarray(comp["global"], dtype=np.float32)
        g_len = min(len(g), expected_globs)
        globs[b, :g_len] = g[:g_len]

        cards_raw = np.asarray(comp["cards"], dtype=np.float32)
        if cards_raw.size == 0:
            cards_raw = np.empty((0, CARD_INDEX + expected_card_nums), dtype=np.float32)
        elif cards_raw.ndim == 1:
            cards_raw = cards_raw.reshape(-1, CARD_INDEX + expected_card_nums)
        parsed_cards.append(cards_raw)
        if len(cards_raw):
            if use_two_zone_fast:
                z_col = cards_raw[:, 1]
                own = np.flatnonzero((z_col != pz0) & (z_col != pz1))
            else:
                own = np.flatnonzero(~np.isin(cards_raw[:, 1], POOLED_ZONES))
        else:
            own = np.empty((0,), dtype=np.int64)
        parsed_own.append(own)

        opts_raw = np.asarray(comp["options"], dtype=np.float32)
        if opts_raw.size == 0:
            opts_raw = np.empty((0, OPTION_INDEX + expected_opts), dtype=np.float32)
        elif opts_raw.ndim == 1:
            opts_raw = opts_raw.reshape(-1, OPTION_INDEX + expected_opts)
        parsed_opts.append(opts_raw)

    max_c = max((len(c) for c in parsed_cards), default=0)
    max_s = max((len(o) for o in parsed_own), default=0)
    max_k = max((len(o) for o in parsed_opts), default=1)
    C = _fit_bucket(max_c, CARD_BUCKETS)
    S = _fit_bucket(max_s, CARD_BUCKETS)
    K = _fit_bucket(max_k, OPTION_BUCKETS)

    card_idx = np.full((B, C, CARD_INDEX), -1, dtype=np.int32)
    card_num = np.zeros((B, C, expected_card_nums), dtype=np.float32)
    card_mask = np.zeros((B, C), dtype=bool)
    sequence = np.full((B, S), -1, dtype=np.int32)
    option_idx = np.full((B, K, 6), -1, dtype=np.int32)
    option_num = np.zeros((B, K, expected_opts), dtype=np.float32)
    option_mask = np.zeros((B, K), dtype=bool)

    for b in range(B):
        c_arr = parsed_cards[b]
        n_c = len(c_arr)
        if n_c:
            card_idx[b, :n_c] = c_arr[:, :CARD_INDEX]
            w_c = min(max(0, c_arr.shape[1] - CARD_INDEX), expected_card_nums)
            if w_c:
                card_num[b, :n_c, :w_c] = c_arr[:, CARD_INDEX : CARD_INDEX + w_c]
            card_mask[b, :n_c] = True
        own = parsed_own[b]
        if len(own):
            sequence[b, : len(own)] = own
        o_arr = parsed_opts[b]
        n_k = len(o_arr)
        if n_k:
            idx_cols = min(o_arr.shape[1], OPTION_INDEX)
            if idx_cols:
                option_idx[b, :n_k, :idx_cols] = o_arr[:, :idx_cols]
            if o_arr.shape[1] > searched_col:
                option_idx[b, :n_k, 5] = o_arr[:, searched_col]
            w_o = min(max(0, o_arr.shape[1] - OPTION_INDEX), expected_opts)
            if w_o:
                option_num[b, :n_k, :w_o] = o_arr[:, OPTION_INDEX : OPTION_INDEX + w_o]
                if w_o > OPTION_ROW_COLUMN:
                    option_num[b, :n_k, OPTION_ROW_COLUMN] = 0.0
                if not play_payoff:
                    play_rows = o_arr[:, 0] == PLAY_CARD_TYPE
                    if np.any(play_rows):
                        valid_cols = _PLAY_PAYOFF_COLS_ARR[_PLAY_PAYOFF_COLS_ARR < w_o]
                        if valid_cols.size:
                            sub_num = option_num[b, :n_k]
                            sub_num[np.ix_(play_rows, valid_cols)] = 0.0
            option_mask[b, :n_k] = True

    nb = device.type == "cuda"
    return {
        "glob": torch.from_numpy(globs).to(device, non_blocking=nb),
        "card_idx": torch.from_numpy(card_idx).to(device, non_blocking=nb),
        "card_num": torch.from_numpy(card_num).to(device, non_blocking=nb),
        "card_mask": torch.from_numpy(card_mask).to(device, non_blocking=nb),
        "sequence": torch.from_numpy(sequence).to(device, non_blocking=nb),
        "option_idx": torch.from_numpy(option_idx).to(device, non_blocking=nb),
        "option_num": torch.from_numpy(option_num).to(device, non_blocking=nb),
        "option_mask": torch.from_numpy(option_mask).to(device, non_blocking=nb),
    }


def score_decisions_batch(
    model: CompactScorerPyTorch,
    meta: LoadedPackMeta,
    decisions: list[dict[str, Any]],
    *,
    device: torch.device,
    chunk_size: int = 256,
    use_amp: bool | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Run batched forward pass returning per-decision probability arrays and value estimates."""
    global _COMPILE_FALLBACK_WARNING_EMITTED
    if not decisions:
        return [], np.empty((0,), dtype=np.float32)

    chunk_size = max(1, int(chunk_size))
    amp_enabled = (
        autocast_bfloat16_enabled(device, True)
        if use_amp is None
        else autocast_bfloat16_enabled(device, bool(use_amp))
    )

    # Sort by sequence+option length for tighter padding across chunks
    order = sorted(
        range(len(decisions)),
        key=lambda i: (
            len(decisions[i]["compact"]["options"]),
            len(decisions[i]["compact"]["cards"]),
        ),
    )
    probs_out: list[np.ndarray] = [np.empty((0,), dtype=np.float32)] * len(decisions)
    values_out = np.zeros((len(decisions),), dtype=np.float32)

    def _run_forward(
        active: CompactScorerPyTorch, batch_tensors: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if amp_enabled:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return active(batch_tensors)
        return active(batch_tensors)

    active_model = model
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(order), chunk_size):
                idxs = order[start : start + chunk_size]
                sub = [decisions[i] for i in idxs]
                batch = collate_decisions(
                    sub,
                    device=device,
                    expected_globs=active_model.globs,
                    expected_card_nums=active_model.card_nums,
                    expected_opts=active_model.opts,
                    play_payoff=meta.play_payoff,
                )
                try:
                    logits, values = _run_forward(active_model, batch)
                except (RuntimeError, TypeError, ValueError, OSError) as exc:
                    orig_mod = getattr(active_model, "_orig_mod", None)
                    if orig_mod is None:
                        raise
                    if not _COMPILE_FALLBACK_WARNING_EMITTED:
                        _COMPILE_FALLBACK_WARNING_EMITTED = True
                        print(
                            f"[model] compiled forward failed ({exc}); "
                            "falling back to eager _orig_mod.",
                            flush=True,
                        )
                    active_model = orig_mod
                    logits, values = _run_forward(active_model, batch)
                probs_t = F.softmax(logits.float(), dim=-1).cpu().numpy()
                vals_np = values.float().cpu().numpy()
                for row, orig_idx in enumerate(idxs):
                    n_opts = len(decisions[orig_idx]["compact"]["options"])
                    p = probs_t[row, :n_opts].astype(np.float32, copy=True)
                    if n_opts > 0:
                        s = float(p.sum())
                        if np.isfinite(s) and s > 0.0:
                            p = p / s
                        else:
                            p = np.full((n_opts,), 1.0 / n_opts, dtype=np.float32)
                    probs_out[orig_idx] = p
                    values_out[orig_idx] = float(vals_np[row])
    finally:
        if was_training:
            model.train()
    return probs_out, values_out
