# `optcg-deck-optimizer` Design Specification

## Intent & Why
This project provides a reusable, Google Colab Pro/Pro+ (L4/A100 GPU) system that discovers the highest-win-rate 50-card One Piece Card Game (OPCG) decklist for any Standard-legal Leader using an AI pilot and high-throughput offline simulation. Rather than violating third-party web simulator terms (OPlayTCG explicitly prohibits bots, scraping, and training on site data), it builds on the MIT-licensed [`daavoo/open-optcg`](https://github.com/daavoo/open-optcg) engine and pretrained `model-v74-ppo` weights.

The first end-to-end validation target is **Saint Gunko (`OP18-060`, Purple/Black)**.

## Goals, Non-Goals & Anti-Goals
### Goals
- **General-purpose CLI & Colab tool**: Accept any Standard-legal Leader ID and optimize a 50-card decklist in Full Open Mode across the entire Standard-legal card pool matching the Leader's colors.
- **Official legality accuracy**: Enforce exact 50 cards, Standard rotation/banlist, `BANNED_PAIRS`, color match, Leader deckbuilding restrictions (`deckTypeRestriction`, `deckEventCostLimit`, `deckCostLimit`), and per-card `copyLimit` (including cards allowing >4 copies, such as `OP18-093` at 5 copies in `OP18-060`).
- **Meta-weighted objective with Mirror**: Optimize weighted win rate against built-in Top 8–12 Standard tournament Meta decks (editable YAML/JSON), with Mirror Match enabled by default (~12% weight against the Leader's existing human tournament list when available).
- **2-Stage Alternating Co-evolution on PyTorch CUDA**:
  1. Stage 1 fast screening and GA search using `model-v74-ppo` (+ target Leader specialist adapter if available).
  2. Stage 2 PyTorch CUDA PPO + LoRA fine-tuning on the target Leader's top discovered builds.
  3. Stage 3 refined search with the upgraded LoRA pilot (`deep` preset repeats cycles).
- **Rigorous statistical discipline**: Paired-seed + seat-swapped evaluation (`seedKey = leader_id`), Successive Halving, `> 2 SE` gate for greedy coordinate polish, and held-out unseen-seed final validation.
- **Crash-resilient Colab Drive workflow**: Atomic checkpointing (`.tmp` + `os.replace`) and artifact caching in Google Drive so disconnects never corrupt progress and subsequent sessions skip Rust compilation.
- **All 5 output deliverables**:
  1. Simulator-ready 50-card text decklist + held-out win rate and 95% CI.
  2. Matchup win-rate matrix split by going 1st vs going 2nd (CSV + Markdown).
  3. Per-card attribution report (paired ablation ΔWR ± SE, Opening Hand WR, Drawn WR, Played WR, Play Rate).
  4. Visual charts (evolution WR curve, card-slot heatmap, human vs AI diff chart).
  5. Representative match trace files compatible with Open OPTCG web replay import.

### Non-Goals
- No browser automation, scraping, or interaction with OPlayTCG or online PvP ladders.
- No hard-coded counter/curve heuristics enforced by default (optional user guardrails `locked_cards`, `banned_cards`, `min_2k_counters`, `max_non_counters` are supported).
- No bundled copyrighted card artwork or printed card text in the repository.

### Anti-Goals (Failure Modes to Avoid)
- Silently diverging PyTorch vs Rust model logits/argmax (prevented by strict parity tests including `*.w` transpose, adapter scaling, `OPTION_ROW_COLUMN = 22` zeroing, and `playPayoff` masking).
- Overfitting decklists to training seeds or weak unadapted opponents.
- Hard-coding a copy limit of 4 instead of reading per-card `copyLimit`.
- Overwriting Colab's preinstalled CUDA PyTorch when installing Python deps.

## Constraints
- Underlying engine: `daavoo/open-optcg` pinned at commit `597680d663c42df35d95c61cc68e5aa30b0cf77c`.
- Pretrained model release: `model-v74-ppo` (`scorer-model.json` + 19 specialist `scorer-adapter-*.json`, `COMPACT_VERSION = 10`).
- Target hardware: Google Colab Pro/Pro+ (L4 / A100 GPU) with Google Drive mount; CPU fallback for local/VM unit tests.
- Repository: Public GitHub repo `p00hy1/optcg-deck-optimizer`, MIT license.

## Approaches Considered
1. **Browser/online simulator bot (OPlayTCG)** — Rejected: explicitly banned by OPlayTCG Terms §5 and orders of magnitude too slow for search/RL.
2. **Pretrained `v74` only, fixed-pool tuning** — Rejected: fails when full-open search discovers off-meta synergies the frozen pilot does not understand, and restricts discovery to a manually chosen pool.
3. **Full scratch PPO training per candidate deck** — Rejected: computationally prohibitive even on A100 GPUs.
4. **Chosen: Rust native engine (patched for inline dynamic decks) + PyTorch CUDA `CompactScorer` port + 2-Stage PPO/LoRA Co-evolution + Hybrid Full-Open Search** — Combines native multi-threaded Rust game stepping with fast GPU batched inference/LoRA training, strict paired-seed variance reduction, and automatic Drive caching.

## Architecture Overview
- `patches/open_optcg_dynamic_decks.patch`: Extends `ResetSpec` in `rust/native-env/src/lib.rs` with optional `p1Deck` / `p2Deck` inline `DeckAsset` payloads.
- `scripts/export_legality_catalog.ts`: Extracts exact card metadata, Standard legality, banlist, `BANNED_PAIRS`, `copyLimit`, and community/meta decklists from `open-optcg`.
- `scripts/setup_engine.py`: Downloads/builds/caches pinned engine artifacts and `model-v74-ppo` assets.
- `src/optcg_opt/config.py`: Run, Meta, Constraint, and Preset config dataclasses (`quick`, `standard`, `deep`).
- `src/optcg_opt/legality.py`: `CardCatalog`, `Deck`, `DeckValidator`, sim-text I/O, and legal random deck sampling.
- `src/optcg_opt/env.py`: Standalone `ctypes` wrapper around `libopen_optcg_native.so` with dynamic inline deck support and paired-seed spec builder.
- `src/optcg_opt/model.py`: Exact PyTorch CUDA `CompactScorer` + LoRA loader/injector/exporter + batched multi-adapter inference.
- `src/optcg_opt/evaluator.py`: GPU-batched paired-seed Meta/Mirror evaluator tracking going 1st/2nd stats, per-card game appearance logs, and replay traces.
- `src/optcg_opt/analysis.py`: Paired difference stats, ablation ΔWR analyzer, card attribution aggregator, and human-list diff analyzer.
- `src/optcg_opt/search.py`: Phase 1 full-pool screening + Phase 2 paired-seed GA with Successive Halving + Phase 3 greedy coordinate polish (`> 2 SE` gate) + held-out validation.
- `src/optcg_opt/ppo_lora.py`: On-policy PyTorch CUDA PPO + LoRA fine-tuner with league opponents, regression guard, and `open-optcg`-compatible adapter export.
- `src/optcg_opt/coevolution.py`: Checkpoint/resume orchestrator linking Stage 1, Stage 2, Stage 3, polish, validation, attribution, and reporting.
- `src/optcg_opt/reporting.py`: Generates all 5 deliverables (text decklist, summary, CSV matrices, high-DPI Matplotlib charts, Open OPTCG replay traces).
- `src/optcg_opt/cli.py`: `optcg-opt` CLI entrypoint.
- `notebooks/OPTCG_Deck_Optimizer_Colab.ipynb`: One-click interactive Colab notebook with `#@param` forms, Drive caching, auto-resume, and rich inline result viewer.

## What Is Left to the Builder
- Exact tuned default counts for `quick`/`standard`/`deep` presets (keeping `quick` feasible for fast testing, `standard` ~2–4h on L4/A100, `deep` ~6–12h).
- Exact Meta opponent weights derived from `open-optcg` tournament shelf decks and specialist adapters (editable in `configs/meta_standard.yaml`).
- Exact chart styling and notebook layout.
