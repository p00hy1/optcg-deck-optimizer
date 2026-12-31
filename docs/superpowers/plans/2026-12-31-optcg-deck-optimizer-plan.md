# `optcg-deck-optimizer` Implementation Plan

> **For agentic workers:** Executing inline step-by-step per the approved execution plan.

**Goal:** Build and verify a reusable Colab Pro/Pro+ AI OPCG optimal decklist optimizer backed by patched `daavoo/open-optcg` (Rust native engine) and a parity-verified PyTorch CUDA port of `model-v74-ppo`, validated end-to-end on `OP18-060` (Saint Gunko).

**Tech Stack:** Python 3.12, PyTorch, NumPy, SciPy, PyYAML, Matplotlib, Pandas, Rust (`open-optcg-native`), TypeScript/Node (`tsx`/`pnpm`), pytest, nbformat.

**Spec:** `docs/superpowers/specs/2026-12-31-optcg-deck-optimizer-design.md`

## Steps
1. Workspace bootstrap, repo scaffold, venv install, design & plan docs.
2. Pin `daavoo/open-optcg` (`597680d663c42df35d95c61cc68e5aa30b0cf77c`), create `patches/open_optcg_dynamic_decks.patch`, `scripts/export_legality_catalog.ts`, and `scripts/setup_engine.py`; build and download `model-v74-ppo`.
3. Implement `configs/meta_standard.yaml`, `configs/presets.yaml`, `src/optcg_opt/config.py`, and `src/optcg_opt/legality.py`; pass `tests/test_legality.py`.
4. Implement `src/optcg_opt/env.py`; pass `tests/test_env_dynamic_decks.py`.
5. Implement `src/optcg_opt/model.py`; pass `tests/test_model_parity.py` (PyTorch vs Rust parity + adapter export round-trip).
6. Implement `src/optcg_opt/evaluator.py` and `src/optcg_opt/analysis.py`.
7. Implement `src/optcg_opt/search.py`; pass `tests/test_search_and_stats.py`.
8. Implement `src/optcg_opt/ppo_lora.py` and `src/optcg_opt/coevolution.py`; pass `tests/test_ppo_lora.py`.
9. Implement `src/optcg_opt/reporting.py`, `src/optcg_opt/cli.py`, `notebooks/OPTCG_Deck_Optimizer_Colab.ipynb`, and `README.md`.
10. Run full `pytest -v`, real tiny-budget end-to-end verification on `OP18-060`, commit clean git history, and push public GitHub repo `p00hy1/optcg-deck-optimizer`.
