# optcg-deck-optimizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/p00hy1/optcg-deck-optimizer/blob/main/notebooks/OPTCG_Deck_Optimizer_Colab.ipynb)

A general-purpose, Google Colab Pro/Pro+ (L4 / A100) AI optimizer that discovers the highest-win-rate **50-card One Piece Card Game (OPCG) decklist** for any Standard- or Extra-format Leader using:

- **MIT-licensed [`daavoo/open-optcg`](https://github.com/daavoo/open-optcg)** (pinned at commit `597680d663c42df35d95c61cc68e5aa30b0cf77c`) with a patched multi-threaded **Rust rules engine** (`libopen_optcg_native.so`) supporting dynamic inline `p1Deck` / `p2Deck` payloads.
- **Exact PyTorch CUDA port** of `model-v74-ppo` (`COMPACT_VERSION = 10`, 6-layer Matchup AdaLN-Zero Transformer + 19 specialist LoRA adapters), verified **100% greedy action-by-action parity** against Rust (including card-row remapping across newly added cards).
- **2-Stage Alternating Co-evolution & Hybrid Bandit Search (`hybrid_bandit`)**:
  1. **Stage 1**: Multi-round **UCB1 / successive-elimination bandit screening** (`--search-mode hybrid_bandit`, or classic single-pass screening via `classic`) + paired-seed Genetic Algorithm with Successive Halving, **MAP-Elites** niche preservation, and **synergy package mutations** (2–4 copy trait swaps).
  2. **Objectives**: Optimize weighted Meta win rate (`--objective weighted`) or worst-matchup-aware blend (`--objective minimax_blend --minimax-alpha 0.25`).
  3. **Stage 2**: On-policy PyTorch CUDA **PPO + LoRA** pilot fine-tuning over top discovered builds (with league opponents, LRU specialist VRAM offload, & regression guard, exportable back to `open-optcg` `compact-adapter` JSON).
  4. **Stage 3**: Refined GA search with the upgraded LoRA pilot (`deep` preset runs 2 co-evolution cycles), followed by paired statistical greedy coordinate copy polish (`> 2 SE` gate for `weighted`; objective + worst-matchup/paired `z >= 1.5` gate for `minimax_blend`) and **held-out unseen-seed validation**.
- **Standard & Extra Format Legality + Set Caps**: Enforces 50 cards, Standard Block rotation (skipped in `--format extra`, which auto-selects `configs/meta_extra.yaml`), official banlist, `BANNED_PAIRS`, Leader restrictions, and per-card `copyLimit` (e.g., `OP18-093` Sleeptids allows up to 50 copies in `OP18-060` Saint Gunko). Optional user guardrails: `locked_cards`, `banned_cards`, `allowed_sets`, `max_set_number`, `min_2k_counters`, `max_non_counters`.
- **Multi-Leader Dynamic Meta (`run-multi`)**: Optimizes multiple Leaders in isolated per-Leader checkpoint folders, optionally feeds newly discovered champion lists back into subsequent `--dynamic-meta-rounds`, and computes a symmetric **Cross-Leader Head-to-Head Matrix** using each champion's specialist/promoted pilot.
- **Crash-Resilient Google Drive Workflow**: Atomic `.tmp` + `os.replace` checkpoints and Drive-cached compiled Rust artifacts so subsequent Colab sessions boot quickly and auto-resume.

> **Disclaimer**: Unofficial fan tooling. Does not scrape, automate, or connect to OPlayTCG or any third-party online PvP ladder. Contains zero copyrighted card artwork or printed card text.

## Quick Start (Google Colab Pro / Pro+)

1. Click **Open In Colab** above.
2. Select **L4** or **A100** GPU (`Runtime → Change runtime type`).
3. Run cells 1–3, then run **Cell 3B** to open **OPTCG Deck Studio** (zero-dependency interactive Web UI right inside Colab for picking Leaders, tuning Meta weights, inspecting the legal card pool, launching/stopping runs, monitoring progress live, and browsing results/replays). Alternatively, skip Cell 3B and run Cells 4–6 for headless form-based runs.

## Output Deliverables (`<work_dir>/reports/` & `<work_dir>/`)

1. **`dashboard.html`** & **`multi_leader_dashboard.html`** — Zero-CDN, 100% offline self-contained interactive HTML dashboards (theme toggle, 1-click Copy Decklist, sortable Matchup & Attribution tables, inline SVG charts, Multi-Leader leaderboard & Cross-Leader H2H heatmap).
2. **`champion_deck.txt`**, **`summary.md`**, **`summary.json`** — Simulator-ready 50-card import decklist, held-out weighted Meta WR & 95% CI, and paired delta vs human tournament baseline (plus `multi_leader_summary.json` / `.md` for multi-leader runs).
3. **`matchup_matrix.csv`** — Per-opponent win rate split by Going 1st (P1) vs Going 2nd (P2).
4. **`card_attribution.csv`** — Paired ablation ΔWR ± SE (cutting 1 copy) plus Opening Hand WR, Drawn WR, Played WR, and Play Rate.
5. **Visual Charts** — `evolution_curve.png`, `card_slot_heatmap.png`, `human_vs_ai_diff.png`.
6. **`replays/*.jsonl`** — Representative win/loss traces formatted in Open OPTCG v2 JSONL (with `p1CustomDeck` / `p2CustomDeck`) ready to load in https://daavoo.github.io/open-optcg/#replay.

## Presets (`configs/presets.yaml`)

| Preset | Typical Time (Colab L4/A100) | Description |
| --- | --- | --- |
| `quick` | ~15–30 min | Fast validation & prototyping (1 co-evolution cycle) |
| `standard` | ~2–4 hours | Full search + 1 PPO/LoRA co-evolution cycle |
| `deep` | ~6–12 hours | Wide population + 2 PPO/LoRA co-evolution cycles + 400 held-out seeds |

## Local CLI & Web UI Usage

```bash
# 1. Build/cache patched Rust engine + model-v74-ppo
python scripts/setup_engine.py --cache-dir .cache/artifacts

# 2. Launch the interactive OPTCG Deck Studio Web UI (zero extra deps)
optcg-opt ui --artifacts-dir .cache/artifacts --runs-dir runs --port 7860

# 3. Verify PyTorch <-> Rust parity
optcg-opt parity-check --artifacts-dir .cache/artifacts --leader OP18-060

# 4. Validate a decklist
optcg-opt validate-deck --artifacts-dir .cache/artifacts --deck-file my_deck.txt

# 5. Run single-leader optimization (auto-resumes from --work-dir)
optcg-opt run --leader OP18-060 --preset standard \
  --format standard --search-mode hybrid_bandit \
  --objective minimax_blend --minimax-alpha 0.25 \
  --artifacts-dir .cache/artifacts --work-dir runs/op18_060

# 6. Run multi-leader dynamic meta optimization (Extra format + set cap)
optcg-opt run-multi --leaders OP18-060,OP18-021,OP13-004 \
  --dynamic-meta-rounds 2 --format extra --max-set-number 18 \
  --preset quick --artifacts-dir .cache/artifacts --work-dir runs/multi_extra
```

## License

Code in this repository is licensed under the MIT License. One Piece Card Game trademarks, card names, and game mechanics belong to their respective owners.
