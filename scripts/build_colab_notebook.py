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

找出任意標準（Standard）或擴展（Extra）賽制領航（預設驗證：**聖軍子 Saint Gunko `OP18-060`**）在主流 Meta 環境中的最高勝率 50 張構築，亦支援**多領航動態 Meta 共演化**：

- **底層引擎**：MIT 開源 [`daavoo/open-optcg`](https://github.com/daavoo/open-optcg)（原生多執行緒 Rust 規則引擎，支援動態 50 張自訂牌表）
- **AI 駕駛與進階搜尋**：`model-v74-ppo` 移植至 **PyTorch CUDA**（100% 動作一致性驗證）＋ **`hybrid_bandit`（UCB1 篩選 / MAP-Elites / 特性套牌突變）** ＋ **`robust_core` 目標** ＋ **兩階段 PPO/LoRA 共演化**
- **離線互動報表**：自動產出零 CDN、可直接下載分享的 `dashboard.html`（單領航）或 `multi_leader_dashboard.html`（多領航排行榜 + 交叉對戰熱力圖）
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
import importlib
import os
import subprocess
import sys

REPO_DIR = "/content/optcg-deck-optimizer"
REPO_URL = "https://github.com/p00hy1/optcg-deck-optimizer.git"

if not os.path.exists(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)

# Install lightweight deps WITHOUT overwriting Colab's preinstalled CUDA torch
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "numpy", "scipy", "pyyaml", "matplotlib", "pandas", "requests"],
    check=True,
)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO_DIR],
    check=True,
)

# Live IPython kernels do not reload PEP 660 editable .pth hooks until restart.
SRC_DIR = os.path.join(REPO_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
importlib.invalidate_caches()
import optcg_opt  # noqa: E402

print("Repository ready at:", REPO_DIR)
print("Imported optcg_opt from:", optcg_opt.__file__)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 3. 建立 / 讀取快取的 Rust 規則引擎與 model-v74-ppo 模型
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

_cargo_bin = os.path.expanduser("~/.cargo/bin")
if os.path.isdir(_cargo_bin):
    _path_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    if _cargo_bin not in _path_parts:
        os.environ["PATH"] = os.pathsep.join([_cargo_bin, *_path_parts])

_setup_path = os.path.join(REPO_DIR, "scripts", "setup_engine.py")
_spec = importlib.util.spec_from_file_location("setup_engine", _setup_path)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"無法載入 setup_engine.py：{_setup_path}")
setup_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup_engine)

_expected_meta = {
    "pinnedSha": setup_engine.PINNED_SHA,
    "patchSha256": setup_engine.sha256_file(setup_engine.PATCH_PATH),
    "compactAssetsScriptSha256": setup_engine.sha256_file(setup_engine.COMPACT_ASSETS_SCRIPT),
    "catalogScriptSha256": setup_engine.sha256_file(setup_engine.CATALOG_SCRIPT),
    "modelRelease": setup_engine.MODEL_RELEASE_TAG,
}
_cache_path = Path(CACHE_DIR)
_cache_valid = (
    setup_engine.is_cache_valid(_cache_path, _expected_meta)
    or setup_engine.is_synced_cache_valid(_cache_path, _expected_meta)
)
if not _cache_valid:
    print("快取尚未建立或版本不符：安裝 Rust + Node/pnpm 並編譯原生引擎（完成後會快取至 Google Drive）...")
    if shutil.which("cargo") is None:
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
            shell=True,
            check=True,
        )
    if os.path.isdir(_cargo_bin):
        _path_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
        if _cargo_bin not in _path_parts:
            os.environ["PATH"] = os.pathsep.join([_cargo_bin, *_path_parts])

    if shutil.which("node") is None:
        subprocess.run(
            "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs",
            shell=True,
            check=True,
        )
    if shutil.which("pnpm") is None:
        subprocess.run(["npm", "install", "-g", "pnpm"], check=True)
else:
    print("偵測到有效的 Google Drive 快取，直接沿用已編譯引擎與模型！")

subprocess.run(
    [
        sys.executable,
        _setup_path,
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
        """#@title 3B. 一鍵啟動互動式 Web UI 操作介面（推薦，免改程式碼）
import importlib
import os
import sys

OPEN_WEB_UI = True #@param {type:"boolean"}
UI_PORT = 7860 #@param {type:"integer"}
UI_HEIGHT = 920 #@param {type:"integer"}
OPEN_IN_NEW_TAB = False #@param {type:"boolean"}

if OPEN_WEB_UI:
    _repo_dir = globals().get("REPO_DIR", "/content/optcg-deck-optimizer")
    _src_dir = os.path.join(_repo_dir, "src")
    if not os.path.isdir(_src_dir):
        raise RuntimeError(
            "找不到 optcg-deck-optimizer 原始碼（" + _src_dir + "）。請先依序執行 Cell 1 → Cell 2 → Cell 3，再啟動 Cell 3B。"
        )
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    _prev_ui_mod = sys.modules.get("optcg_opt.ui_server")
    _candidate_srvs = [
        getattr(_prev_ui_mod, "_ACTIVE_COLAB_SERVER", None) if _prev_ui_mod is not None else None,
        getattr(sys, "_optcg_active_colab_server", None),
        globals().get("ui_server"),
    ]
    _seen_srv_ids = set()
    for _prev_srv in _candidate_srvs:
        if _prev_srv is None or id(_prev_srv) in _seen_srv_ids:
            continue
        _seen_srv_ids.add(id(_prev_srv))
        _prev_ctx = getattr(_prev_srv, "ui_context", None)
        if _prev_ctx is not None:
            try:
                _prev_sync = getattr(_prev_ctx, "upstream_sync", None)
                if _prev_sync is not None and _prev_sync.status().get("status") == "running":
                    print("WARNING: 上游安全同步仍在背景執行中，重啟 Web UI 可能中斷狀態輪詢。")
            except (AttributeError, RuntimeError, OSError):
                pass
            try:
                _prev_rm = getattr(_prev_ctx, "run_manager", None)
                if _prev_rm is not None:
                    _prev_rm.stop()
            except (AttributeError, RuntimeError, OSError):
                pass
        try:
            _prev_srv.shutdown()
        except (AttributeError, RuntimeError, OSError):
            pass
        try:
            _prev_srv.server_close()
        except (AttributeError, RuntimeError, OSError):
            pass
    if _prev_ui_mod is not None:
        try:
            _prev_ui_mod._ACTIVE_COLAB_SERVER = None
        except AttributeError:
            pass
    sys._optcg_active_colab_server = None
    for _mod_name in list(sys.modules):
        if _mod_name == "optcg_opt" or _mod_name.startswith("optcg_opt."):
            sys.modules.pop(_mod_name, None)
    sys.modules.pop("setup_engine", None)
    importlib.invalidate_caches()

    _drive_root = globals().get("DRIVE_ROOT", "/content/drive/MyDrive/optcg_deck_optimizer")
    _cache_dir = globals().get("CACHE_DIR", os.path.join(_drive_root, "cache", "artifacts"))
    if not os.path.isfile(os.path.join(_cache_dir, "legality-catalog.json")):
        raise RuntimeError(
            "找不到快取資產 legality-catalog.json（" + _cache_dir + "）。請先依序執行 Cell 1 → Cell 2 → Cell 3 完成建置與下載，再啟動 Cell 3B。"
        )

    from optcg_opt.ui_server import launch_colab_ui

    os.makedirs(os.path.join(_drive_root, "runs"), exist_ok=True)
    ui_server = launch_colab_ui(
        artifacts_dir=_cache_dir,
        runs_dir=os.path.join(_drive_root, "runs"),
        port=UI_PORT,
        height=UI_HEIGHT,
        open_in_window=OPEN_IN_NEW_TAB,
    )
    print("提示：若想用表單無人值守批次執行，也可直接跳過此格執行下方 Cell 4–6。")"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 4. 搜尋設定（單/多領航、賽制、目標函數、搜尋模式與選配護欄）
import json
import os
import re
import time

MODE = "single" #@param ["single", "multi"]
LEADER_ID = "OP18-060" #@param {type:"string"}
LEADERS = "OP09-042,OP17-039,OP18-021,OP18-060" #@param {type:"string"}
DYNAMIC_META_ROUNDS = 1 #@param {type:"integer"}

PRESET = "standard" #@param ["quick", "standard", "deep"]
FORMAT = "standard" #@param ["standard", "extra"]
OBJECTIVE = "robust_core" #@param ["robust_core", "weighted", "minimax_blend"]
MINIMAX_ALPHA = 0.25 #@param {type:"slider", min:0.0, max:1.0, step:0.05}
SEARCH_MODE = "hybrid_bandit" #@param ["hybrid_bandit", "classic"]

INCLUDE_MIRROR = True #@param {type:"boolean"}
MIRROR_WEIGHT = 0.12 #@param {type:"slider", min:0.0, max:0.35, step:0.01}
SEED = 42 #@param {type:"integer"}
RUN_NAME = "" #@param {type:"string"}
BATCH_SIZE = 512 #@param {type:"integer"}

# Optional guardrails (leave empty / 0 for default format legality)
LOCKED_CARDS = "" #@param {type:"string"}
BANNED_CARDS = "" #@param {type:"string"}
ALLOWED_SETS = "" #@param {type:"string"}
MAX_SET_NUMBER = 0 #@param {type:"integer"}
MIN_2K_COUNTERS = 0 #@param {type:"integer"}
MAX_NON_COUNTERS = 0 #@param {type:"integer"}
MAX_UNIQUE_CARDS = 0 #@param {type:"integer"}
MIN_COPIES_PER_CARD = 0 #@param {type:"integer"}
USE_COMPILE = False #@param {type:"boolean"}
RESUME_FROM_RUN = "" #@param {type:"string"}
RERUN_SCREENING = False #@param {type:"boolean"}
COUNTER_ADAPT_TOP_K = 0 #@param {type:"integer"}

# Optional custom Meta weights JSON (leave empty to auto-select meta_standard.yaml or meta_extra.yaml)
CUSTOM_META_JSON = "" #@param {type:"string"}

if not RUN_NAME.strip() or RUN_NAME.strip().lower() == "auto":
    _tag = "multi" if MODE == "multi" else LEADER_ID.strip().lower().replace("-", "_")
    RUN_NAME = f"{_tag}_{PRESET}_{time.strftime('%Y%m%d_%H%M%S')}"
RUN_NAME = re.sub(r"[^A-Za-z0-9._-]+", "_", RUN_NAME.strip())
RUN_NAME = re.sub(r"\\.{2,}", "_", RUN_NAME).strip("._-")[:80]
if not RUN_NAME:
    RUN_NAME = f"run_{time.strftime('%Y%m%d_%H%M%S')}"

WORK_DIR = os.path.join(DRIVE_ROOT, "runs", RUN_NAME)
os.makedirs(WORK_DIR, exist_ok=True)

DEFAULT_META_FILE = "meta_extra.yaml" if FORMAT == "extra" else "meta_standard.yaml"
META_CONFIG_PATH = os.path.join(REPO_DIR, "configs", DEFAULT_META_FILE)
if CUSTOM_META_JSON.strip():
    custom_meta = json.loads(CUSTOM_META_JSON)
    if isinstance(custom_meta, list):
        custom_meta = {"opponents": custom_meta}
    META_CONFIG_PATH = os.path.join(WORK_DIR, "custom_meta.yaml")
    import yaml
    with open(META_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(custom_meta, f, allow_unicode=True)

print(
    f"Mode: {MODE} | Format: {FORMAT} | Search: {SEARCH_MODE} | Objective: {OBJECTIVE} (α={MINIMAX_ALPHA:.2f})"
)
print(
    f"Target: {LEADER_ID if MODE == 'single' else LEADERS} | Preset: {PRESET} | Mirror: {INCLUDE_MIRROR} ({MIRROR_WEIGHT:.0%})"
)
print("Meta config:", META_CONFIG_PATH)
print("Work dir (auto-checkpoints):", WORK_DIR)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 5. 啟動 / 自動斷點續跑 共演化構築搜尋
import os
import subprocess
import sys

if MODE == "multi":
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "optcg_opt.cli",
        "run-multi",
        "--leaders",
        LEADERS.strip().upper(),
        "--dynamic-meta-rounds",
        str(max(1, int(DYNAMIC_META_ROUNDS))),
    ]
else:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "optcg_opt.cli",
        "run",
        "--leader",
        LEADER_ID.strip().upper(),
    ]

cmd += [
    "--preset",
    PRESET,
    "--format",
    FORMAT,
    "--objective",
    OBJECTIVE,
    "--minimax-alpha",
    str(MINIMAX_ALPHA),
    "--search-mode",
    SEARCH_MODE,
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
if ALLOWED_SETS.strip():
    cmd += ["--allowed-sets", ALLOWED_SETS.strip()]
if MAX_SET_NUMBER > 0:
    cmd += ["--max-set-number", str(MAX_SET_NUMBER)]
if MIN_2K_COUNTERS > 0:
    cmd += ["--min-2k-counters", str(MIN_2K_COUNTERS)]
if MAX_NON_COUNTERS > 0:
    cmd += ["--max-non-counters", str(MAX_NON_COUNTERS)]
if MAX_UNIQUE_CARDS > 0:
    cmd += ["--max-unique-cards", str(MAX_UNIQUE_CARDS)]
if MIN_COPIES_PER_CARD > 0:
    cmd += ["--min-copies-per-card", str(MIN_COPIES_PER_CARD)]
if USE_COMPILE:
    cmd.append("--use-compile")
if RESUME_FROM_RUN.strip():
    _rf = RESUME_FROM_RUN.strip()
    _resume_path = _rf if os.path.isabs(_rf) else os.path.join(DRIVE_ROOT, "runs", _rf)
    cmd += ["--resume-from", _resume_path]
if RERUN_SCREENING:
    cmd.append("--rerun-screening")
if COUNTER_ADAPT_TOP_K > 0:
    cmd += ["--counter-adapt-top-k", str(COUNTER_ADAPT_TOP_K)]

_env = dict(os.environ)
_env["PYTHONUNBUFFERED"] = "1"
_src_dir = os.path.join(REPO_DIR, "src")
_pp = [p for p in _env.get("PYTHONPATH", "").split(os.pathsep) if p]
if _src_dir not in _pp:
    _env["PYTHONPATH"] = os.pathsep.join([_src_dir, *_pp])

print("Running:", " ".join(cmd), flush=True)
_proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=_env,
)
try:
    assert _proc.stdout is not None
    for _line in _proc.stdout:
        print(_line, end="", flush=True)
except KeyboardInterrupt:
    print("\\n[interrupt] Stopping subprocess cleanly...", flush=True)
    _proc.terminate()
    try:
        _proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _proc.kill()
        _proc.wait(timeout=2)
    raise
_rc = _proc.wait()
if _rc != 0:
    raise subprocess.CalledProcessError(_rc, cmd)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """#@title 6. 檢視互動 HTML Dashboard、最優構築、統計表與下載連結
import html
import json
import os
import pandas as pd
from IPython.display import HTML, Image, Markdown, display

PREVIEW_INLINE_DASHBOARD = True #@param {type:"boolean"}
DOWNLOAD_DASHBOARD = False #@param {type:"boolean"}

if MODE == "multi":
    dash_path = os.path.join(WORK_DIR, "multi_leader_dashboard.html")
    summary_path = os.path.join(WORK_DIR, "multi_leader_summary.json")
    with open(summary_path, encoding="utf-8") as f:
        multi_summary = json.load(f)

    display(Markdown("### 多領航排行榜"))
    rows = [
        {
            "Leader": r["leader"],
            "Name": r["leader_name"],
            "Champion": r["champion_id"],
            "Held-out WR": f"{r['heldout_wr']*100:.2f}%" if r.get("heldout_wr") is not None else "—",
            "vs Human Δ": f"{r['vs_human_delta']*100:+.2f}%" if r.get("vs_human_delta") is not None else "—",
            "Dashboard": r.get("dashboard_rel_path") or "—",
        }
        for r in multi_summary.get("leaders", [])
    ]
    display(pd.DataFrame(rows))
    print("Multi-leader dashboard saved at:", dash_path)
else:
    REPORTS_DIR = os.path.join(WORK_DIR, "reports")
    dash_path = os.path.join(REPORTS_DIR, "dashboard.html")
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
    if os.path.isdir(replays_dir):
        for fn in sorted(os.listdir(replays_dir)):
            print(" ", os.path.join(replays_dir, fn))
    else:
        print("  （無回放檔案）")
    print("Interactive offline dashboard saved at:", dash_path)

if os.path.isfile(dash_path) and PREVIEW_INLINE_DASHBOARD:
    with open(dash_path, encoding="utf-8") as f:
        dash_html = f.read()
    escaped = html.escape(dash_html, quote=True)
    display(Markdown("### 互動式離線報表預覽（零 CDN）"))
    display(
        HTML(
            f'<iframe srcdoc="{escaped}" width="100%" height="780" '
            'style="border:1px solid #334155;border-radius:10px;background:#0f172a;"></iframe>'
        )
    )

if os.path.isfile(dash_path) and DOWNLOAD_DASHBOARD:
    try:
        from google.colab import files
        files.download(dash_path)
    except ImportError:
        print("Non-Colab environment; open the file directly from:", dash_path)"""
    )
)

nb.cells = cells
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.validate(nb)
nbf.write(nb, OUT_PATH)
print(f"Generated valid Colab notebook -> {OUT_PATH} ({len(nb.cells)} cells)")
