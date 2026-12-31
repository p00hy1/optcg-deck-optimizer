"""Configuration dataclasses and YAML/JSON loaders for optcg-deck-optimizer."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRESETS_PATH = REPO_ROOT / "configs" / "presets.yaml"
DEFAULT_META_PATH = REPO_ROOT / "configs" / "meta_standard.yaml"
_SAFE_MODEL_RELEASE_RE = re.compile(r"^model-v\d+-ppo$")


def resolve_active_model_release(artifacts_dir: Path, requested: str | None = None) -> str:
    """Resolve active model release tag, preferring manifest.json when unset or default."""
    art = Path(artifacts_dir)
    req = requested.strip() if isinstance(requested, str) and requested.strip() else None
    if req is not None and req != "model-v74-ppo":
        return req

    manifest_rel: str | None = None
    manifest_path = art / "manifest.json"
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict):
            rel = raw.get("modelRelease")
            if isinstance(rel, str):
                rel_stripped = rel.strip()
                if _SAFE_MODEL_RELEASE_RE.fullmatch(rel_stripped):
                    manifest_rel = rel_stripped
                    if (art / "models" / rel_stripped / "scorer-model.json").is_file():
                        return rel_stripped

    if req is not None and (art / "models" / req / "scorer-model.json").is_file():
        return req

    if (
        manifest_rel is not None
        and not (art / "models" / "model-v74-ppo" / "scorer-model.json").is_file()
    ):
        return manifest_rel

    return "model-v74-ppo"


@dataclass
class MetaOpponent:
    """Single opponent entry in the Meta evaluation field."""

    id: str
    name: str
    leader: str
    weight: float
    cards: dict[str, int] | None = None
    is_mirror: bool = False
    variant_decks: list[dict[str, int]] | None = None
    variant_labels: list[str] | None = None
    blind_variant_decks: list[dict[str, int]] | None = None
    blind_variant_labels: list[str] | None = None


@dataclass
class ConstraintsConfig:
    """Optional user guardrails on top of official format legality rules."""

    locked_cards: dict[str, int] = field(default_factory=dict)
    banned_cards: list[str] = field(default_factory=list)
    min_2k_counters: int | None = None
    max_non_counters: int | None = None
    allowed_sets: list[str] = field(default_factory=list)
    max_set_number: int | None = None
    max_unique_cards: int | None = None
    min_copies_per_card: int | None = None

    def normalized(self) -> ConstraintsConfig:
        locked = {k.strip().upper(): int(v) for k, v in self.locked_cards.items() if int(v) > 0}
        banned = sorted({c.strip().upper() for c in self.banned_cards if c.strip()})
        allowed = sorted({s.strip().upper() for s in self.allowed_sets if s.strip()})
        max_uniq = int(self.max_unique_cards) if self.max_unique_cards and int(self.max_unique_cards) > 0 else None
        min_copies = (
            int(self.min_copies_per_card)
            if self.min_copies_per_card and int(self.min_copies_per_card) > 0
            else None
        )
        return ConstraintsConfig(
            locked_cards=locked,
            banned_cards=banned,
            min_2k_counters=self.min_2k_counters,
            max_non_counters=self.max_non_counters,
            allowed_sets=allowed,
            max_set_number=self.max_set_number,
            max_unique_cards=max_uniq,
            min_copies_per_card=min_copies,
        )


@dataclass
class PPOLoRAConfig:
    """Hyperparameters for Stage-2 PyTorch CUDA PPO + LoRA pilot fine-tuning."""

    rank: int = 16
    alpha: float = 32.0
    iterations: int = 12
    decisions_per_iter: int = 32768
    minibatch: int = 2048
    microbatch: int = 512
    lr: float = 3e-4
    lr_final: float = 2e-5
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 1.0
    lam: float = 0.95
    ppo_epochs: int = 3
    target_kl: float = 0.02
    max_grad_norm: float = 1.0
    eval_seeds: int = 48
    league_prob: float = 0.5
    top_decks_k: int = 5
    games_per_batch: int = 256
    pfsp_alpha: float = 0.5
    pfsp_power: float = 2.0
    opponent_greedy_prob: float = 0.7
    opponent_temperature: float = 0.4
    early_stop_patience: int = 4


@dataclass
class PresetConfig:
    """Resource/budget preset controlling search width, co-evolution, and validation."""

    name: str = "standard"
    description: str = ""
    screen_seeds: int = 4
    screen_top_k: int = 64
    population_size: int = 32
    elites: int = 6
    generations_stage1: int = 8
    generations_stage3: int = 6
    halving_seeds: list[int] = field(default_factory=lambda: [6, 16, 40])
    coevolution_cycles: int = 1
    ppo: PPOLoRAConfig = field(default_factory=PPOLoRAConfig)
    polish_max_steps: int = 20
    polish_seeds: int = 64
    heldout_seeds: int = 200
    ablation_seeds: int = 80
    ablation_top_n: int = 20
    trace_count: int = 10


@dataclass
class RunConfig:
    """Top-level configuration for a full optimization run."""

    leader: str
    preset: PresetConfig
    work_dir: Path
    artifacts_dir: Path
    meta_opponents: list[MetaOpponent]
    include_mirror: bool = True
    mirror_weight: float = 0.12
    seed: int = 42
    workers: int = 0  # 0 => auto-detect os.cpu_count()
    batch_size: int = 512
    device: str = "auto"
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)
    model_release: str = "model-v74-ppo"
    format_name: str = "standard"
    objective: str = "weighted"
    minimax_alpha: float = 0.25
    search_mode: str = "hybrid_bandit"
    cvar_k: int = 3
    consistency_penalty: float = 0.015
    multi_variant_opponents: bool = True
    train_variants_per_opp: int = 4
    blind_variants_per_opp: int = 3
    use_compile: bool = False
    resume_from: Path | None = None
    rerun_screening_on_deepen: bool = False
    counter_adapt_top_k: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["work_dir"] = str(self.work_dir)
        d["artifacts_dir"] = str(self.artifacts_dir)
        d["resume_from"] = str(self.resume_from) if self.resume_from is not None else None
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


@dataclass
class MultiLeaderConfig:
    """Top-level configuration for a multi-leader dynamic meta optimization run."""

    leaders: list[str]
    preset: PresetConfig
    work_dir: Path
    artifacts_dir: Path
    meta_opponents: list[MetaOpponent]
    dynamic_meta_rounds: int = 1
    include_mirror: bool = True
    mirror_weight: float = 0.12
    format_name: str = "standard"
    objective: str = "weighted"
    minimax_alpha: float = 0.25
    search_mode: str = "hybrid_bandit"
    seed: int = 42
    workers: int = 0
    batch_size: int = 512
    device: str = "auto"
    constraints: ConstraintsConfig = field(default_factory=ConstraintsConfig)
    model_release: str = "model-v74-ppo"
    cvar_k: int = 3
    consistency_penalty: float = 0.015
    multi_variant_opponents: bool = True
    train_variants_per_opp: int = 4
    blind_variants_per_opp: int = 3
    use_compile: bool = False
    resume_from: Path | None = None
    rerun_screening_on_deepen: bool = False
    counter_adapt_top_k: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["work_dir"] = str(self.work_dir)
        d["artifacts_dir"] = str(self.artifacts_dir)
        d["resume_from"] = str(self.resume_from) if self.resume_from is not None else None
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


def load_preset(name_or_path: str, presets_path: Path = DEFAULT_PRESETS_PATH) -> PresetConfig:
    raw_all = yaml.safe_load(presets_path.read_text(encoding="utf-8"))
    presets = raw_all.get("presets", {})
    if name_or_path not in presets:
        raise ValueError(f"Unknown preset '{name_or_path}'. Available: {sorted(presets.keys())}")
    data = dict(presets[name_or_path])
    ppo_data = dict(data.pop("ppo", {}))
    return PresetConfig(name=name_or_path, ppo=PPOLoRAConfig(**ppo_data), **data)


def _copy_variant_decks(raw: Any) -> list[dict[str, int]] | None:
    if not raw or not isinstance(raw, list):
        return None
    out: list[dict[str, int]] = []
    for entry in raw:
        if isinstance(entry, dict) and entry:
            cleaned = {str(k).upper(): int(v) for k, v in entry.items() if int(v) > 0}
            if cleaned:
                out.append(cleaned)
    return out or None


def _copy_variant_labels(raw: Any) -> list[str] | None:
    if not raw or not isinstance(raw, list):
        return None
    return [str(x) for x in raw]


def load_meta_opponents(meta_path: Path = DEFAULT_META_PATH) -> list[MetaOpponent]:
    raw = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    entries = raw.get("opponents", [])
    if not entries:
        raise ValueError(f"No opponents found in {meta_path}")
    opps: list[MetaOpponent] = []
    for item in entries:
        opps.append(
            MetaOpponent(
                id=str(item["id"]),
                name=str(item.get("name", item["id"])),
                leader=str(item["leader"]),
                weight=float(item["weight"]),
                cards=dict(item["cards"]) if item.get("cards") else None,
                is_mirror=bool(item.get("is_mirror", False)),
                variant_decks=_copy_variant_decks(item.get("variant_decks")),
                variant_labels=_copy_variant_labels(item.get("variant_labels")),
                blind_variant_decks=_copy_variant_decks(item.get("blind_variant_decks")),
                blind_variant_labels=_copy_variant_labels(item.get("blind_variant_labels")),
            )
        )
    if sum(o.weight for o in opps) <= 0:
        raise ValueError(f"Total opponent weight must be > 0 in {meta_path}")
    return opps


def normalize_weights(opponents: list[MetaOpponent]) -> list[MetaOpponent]:
    total = sum(o.weight for o in opponents)
    if total <= 0:
        raise ValueError("Total meta opponent weight must be > 0")
    return [
        MetaOpponent(
            id=o.id,
            name=o.name,
            leader=o.leader,
            weight=o.weight / total,
            cards=dict(o.cards) if o.cards is not None else None,
            is_mirror=o.is_mirror,
            variant_decks=[dict(d) for d in o.variant_decks] if o.variant_decks else None,
            variant_labels=list(o.variant_labels) if o.variant_labels else None,
            blind_variant_decks=[dict(d) for d in o.blind_variant_decks]
            if o.blind_variant_decks
            else None,
            blind_variant_labels=list(o.blind_variant_labels) if o.blind_variant_labels else None,
        )
        for o in opponents
    ]


def build_effective_meta(
    base_opponents: list[MetaOpponent],
    leader_id: str,
    include_mirror: bool,
    mirror_weight: float,
    mirror_cards: dict[str, int] | None,
) -> list[MetaOpponent]:
    """Combine weighted Meta opponents with optional Mirror Match opponent."""
    opps = [o for o in base_opponents if not o.is_mirror and o.weight > 0]
    non_self = [o for o in opps if o.leader.upper() != leader_id.upper() or o.cards is not None]
    if non_self:
        opps = non_self
    if include_mirror and mirror_cards and mirror_weight > 0:
        mw = min(max(mirror_weight, 0.01), 0.5)
        ext_norm = normalize_weights(opps)
        scaled = [
            MetaOpponent(
                id=o.id,
                name=o.name,
                leader=o.leader,
                weight=o.weight * (1.0 - mw),
                cards=dict(o.cards) if o.cards is not None else None,
                is_mirror=False,
                variant_decks=[dict(d) for d in o.variant_decks] if o.variant_decks else None,
                variant_labels=list(o.variant_labels) if o.variant_labels else None,
                blind_variant_decks=[dict(d) for d in o.blind_variant_decks]
                if o.blind_variant_decks
                else None,
                blind_variant_labels=list(o.blind_variant_labels)
                if o.blind_variant_labels
                else None,
            )
            for o in ext_norm
        ]
        scaled.append(
            MetaOpponent(
                id=f"MIRROR:{leader_id}",
                name=f"Mirror ({leader_id} Human List)",
                leader=leader_id,
                weight=mw,
                cards=dict(mirror_cards),
                is_mirror=True,
            )
        )
        return scaled
    return normalize_weights(opps)
