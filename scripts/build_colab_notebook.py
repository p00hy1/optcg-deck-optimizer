"""Generate notebooks/OPTCG_Deck_Optimizer_Colab.ipynb cleanly with nbformat."""

from pathlib import Path

import nbformat as nbf

REPO_URL = "https://github.com/p00hy1/optcg-deck-optimizer.git"
OUT_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "OPTCG_Deck_Optimizer_Colab.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "accelerator": "GPU",
    "colab": {
        "gpuType": "L4",
        "provenance": [],
    },
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
    },
}

cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        """# OPCG AI Optimal Decklist Optimizer (Colab Pro / Pro+)

找出任意標準賽制領航（預設驗證：**聖軍子 Saint Gunko `OP18-060`**）在主流 Meta 環境中的最高勝率 50 張構築：

- **底層引擎**：MIT 開源 [`daavoo/open-optcg`](https://github.com/daavoo/open-optcg)（原生多執行緒 Rust 規則引擎，支援動態 50 張自訂牌表）
- **AI 駕駛**：`model-v74-ppo` 移植至 **PyTorch CUDA**（通過 100% 動作一致性驗證）＋ **兩階段 PPO/LoRA 共演化**
- **Google Drive 快取與斷點續跑**：首次編譯 Rust 後自動快取至 Drive，後續開機 30 秒內即可續跑！

> 建議執行環境：Colab **L4** 或 **A100** GPU（`執行階段 → 變更執行階段類型 → GPU`）。"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 1. 檢查 GPU 並掛載 Google Drive
import os
import subprocess
import torch

print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    res = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print(res.stdout.strip())
else:
    print("WARNING: No CUDA GPU detected. Running on CPU will be much slower.")

DRIVE_ROOT = "/content/drive/MyDrive/optcg_deck_optimizer" #@param {type:"string"}
MOUNT_DRIVE = True #@param {type:"boolean"}

if MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

os.makedirs(DRIVE_ROOT, exist_ok=True)
CACHE_DIR = os.path.join(DRIVE_ROOT, "cache", "artifacts")
print("Google Drive root:", DRIVE_ROOT)
print("Artifacts cache:", CACHE_DIR)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 2. 下載 / 更新 optcg-deck-optimizer（保留 Colab CUDA PyTorch）
import os
import subprocess

REPO_DIR = "/content/optcg-deck-optimizer"
REPO_URL = "https://github.com/p00hy1/optcg-deck-optimizer.git"

if not os.path.exists(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)

# Install lightweight deps WITHOUT overwriting Colab's preinstalled CUDA torch
subprocess.run(
    ["pip", "install", "-q", "numpy", "scipy", "pyyaml", "matplotlib", "pandas", "requests"],
    check=True,
)
subprocess.run(
    ["pip", "install", "-q", "--no-deps", "-e", REPO_DIR],
    check=True,
)
print("Repository ready at:", REPO_DIR)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 3. 建立 / 讀取快取的 Rust 規則引擎與 model-v74-ppo 模型
import os
import shutil
import subprocess

MANIFEST_PATH = os.path.join(CACHE_DIR, "manifest.json")
if not os.path.isfile(MANIFEST_PATH):
    print("首次執行：安裝 Rust + Node/pnpm 並編譯原生引擎（完成後會快取至 Google Drive）...")
    if shutil.which("cargo") is None:
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
            shell=True,
            check=True,
        )
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]

    if shutil.which("node") is None:
        subprocess.run(
            "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs",
            shell=True,
            check=True,
        )
    if shutil.which("pnpm") is None:
        subprocess.run(["npm", "install", "-g", "pnpm"], check=True)
else:
    print("偵測到 Google Drive 快取，直接沿用已編譯引擎與模型！")

subprocess.run(
    [
        "python3",
        os.path.join(REPO_DIR, "scripts", "setup_engine.py"),
        "--cache-dir",
        CACHE_DIR,
    ],
    check=True,
)
print("Engine & model cache verified:", CACHE_DIR)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 4. 搜尋設定（修改領航、預設檔位、內戰權重與選配護欄）
import json
import os

LEADER_ID = "OP18-060" #@param {type:"string"}
PRESET = "standard" #@param ["quick", "standard", "deep"]
INCLUDE_MIRROR = True #@param {type:"boolean"}
MIRROR_WEIGHT = 0.12 #@param {type:"slider", min:0.0, max:0.35, step:0.01}
SEED = 42 #@param {type:"integer"}
RUN_NAME = "op18_060_standard_v1" #@param {type:"string"}
BATCH_SIZE = 256 #@param {type:"integer"}

# Optional guardrails (leave empty for pure official Standard legality)
LOCKED_CARDS = "" #@param {type:"string"}
BANNED_CARDS = "" #@param {type:"string"}
MIN_2K_COUNTERS = 0 #@param {type:"integer"}
MAX_NON_COUNTERS = 0 #@param {type:"integer"}

# Optional custom Meta weights JSON (leave empty to use configs/meta_standard.yaml)
CUSTOM_META_JSON = "" #@param {type:"string"}

WORK_DIR = os.path.join(DRIVE_ROOT, "runs", RUN_NAME)
os.makedirs(WORK_DIR, exist_ok=True)

META_CONFIG_PATH = os.path.join(REPO_DIR, "configs", "meta_standard.yaml")
if CUSTOM_META_JSON.strip():
    custom_meta = json.loads(CUSTOM_META_JSON)
    META_CONFIG_PATH = os.path.join(WORK_DIR, "custom_meta.json")
    import yaml
    with open(META_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(custom_meta, f, allow_unicode=True)

print("Leader:", LEADER_ID, "| Preset:", PRESET, "| Mirror:", INCLUDE_MIRROR, f"({MIRROR_WEIGHT:.0%})")
print("Work dir (auto-checkpoints):", WORK_DIR)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 5. 啟動 / 自動斷點續跑 共演化構築搜尋
import os
import subprocess
import sys

cmd = [
    sys.executable,
    "-m",
    "optcg_opt.cli",
    "run",
    "--leader",
    LEADER_ID.strip().upper(),
    "--preset",
    PRESET,
    "--work-dir",
    WORK_DIR,
    "--artifacts-dir",
    CACHE_DIR,
    "--meta-config",
    META_CONFIG_PATH,
    "--mirror-weight",
    str(MIRROR_WEIGHT),
    "--seed",
    str(SEED),
    "--batch-size",
    str(BATCH_SIZE),
    "--device",
    "auto",
]
if not INCLUDE_MIRROR:
    cmd.append("--no-mirror")
if LOCKED_CARDS.strip():
    cmd += ["--locked-cards", LOCKED_CARDS.strip()]
if BANNED_CARDS.strip():
    cmd += ["--banned-cards", BANNED_CARDS.strip()]
if MIN_2K_COUNTERS > 0:
    cmd += ["--min-2k-counters", str(MIN_2K_COUNTERS)]
if MAX_NON_COUNTERS > 0:
    cmd += ["--max-non-counters", str(MAX_NON_COUNTERS)]

print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 6. 檢視最優構築、對局勝率表、單卡歸因、圖表與回放檔
import json
import os
import pandas as pd
from IPython.display import Image, Markdown, display

REPORTS_DIR = os.path.join(WORK_DIR, "reports")
with open(os.path.join(REPORTS_DIR, "summary.json"), encoding="utf-8") as f:
    summary = json.load(f)

val = summary["validation"]["champion"]
print(f"=== {summary['leader_name']} ({summary['leader']}) — Champion {summary['champion_id']} ===")
print(
    f"Held-out Weighted Meta WR: {val['weighted_wr']*100:.2f}% "
    f"(±{val['weighted_se']*100:.2f}% SE, 95% CI: [{val['ci95_low']*100:.2f}%, {val['ci95_high']*100:.2f}%], n={val['total_games']})"
)
vs_h = summary["validation"].get("vs_human_paired")
if vs_h:
    print(
        f"vs Human Baseline: paired Δ = {vs_h['delta_wr']*100:+.2f}% "
        f"(±{vs_h['se']*100:.2f}% SE, z={vs_h['z_score']:.2f}, n_pairs={vs_h['n_pairs']})"
    )

print("\\n--- 可直接匯入模擬器的 50 張牌表 ---")
with open(os.path.join(REPORTS_DIR, "champion_deck.txt"), encoding="utf-8") as f:
    print(f.read())

display(Markdown("### 對局勝率矩陣（拆分先攻 P1 / 後攻 P2）"))
display(pd.read_csv(os.path.join(REPORTS_DIR, "matchup_matrix.csv")))

display(Markdown("### 單卡效益歸因（移除 ΔWR / 起手 / 抽到 / 打出勝率）"))
display(pd.read_csv(os.path.join(REPORTS_DIR, "card_attribution.csv")))

display(Markdown("### 演化與差異視覺化圖表"))
for png in ("evolution_curve.png", "card_slot_heatmap.png", "human_vs_ai_diff.png"):
    p = os.path.join(REPORTS_DIR, png)
    if os.path.isfile(p):
        display(Image(filename=p))

replays_dir = os.path.join(REPORTS_DIR, "replays")
print("\\n=== 代表性對局回放檔（可拖入 https://daavoo.github.io/open-optcg/#replay 重播）===")
for fn in sorted(os.listdir(replays_dir)):
    print(" ", os.path.join(replays_dir, fn))"""
    )
)

nb.cells = cells
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.validate(nb)
nbf.write(nb, OUT_PATH)
print(f"Generated valid Colab notebook -> {OUT_PATH} ({len(nb.cells)} cells)")
