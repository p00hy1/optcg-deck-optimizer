"""Zero-dependency interactive Web UI server for optcg-deck-optimizer.

Works natively inside Google Colab Pro/Pro+ (via
`google.colab.output.serve_kernel_port_as_iframe` / `serve_kernel_port_as_window`)
and locally via `optcg-opt ui`. Uses only the Python standard library.
"""

from __future__ import annotations

import errno
import json
import math
import mimetypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import torch
import yaml

from .analysis import compare_run_summaries
from .config import (
    DEFAULT_META_PATH,
    DEFAULT_PRESETS_PATH,
    ConstraintsConfig,
    resolve_active_model_release,
)
from .legality import CardCatalog, Deck, DeckValidator
from .live_progress import compute_deck_diff, parse_replay_timeline
from .opponent_pool import select_leader_variants
from .search import sanitize_json_value
from .upstream_sync import check_upstream_status, safe_sync_upstream, validate_sync_targets

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ASSETS_DIR = Path(__file__).resolve().parent / "ui_assets"
DEFAULT_EXTRA_META_PATH = REPO_ROOT / "configs" / "meta_extra.yaml"

_ALLOWED_ASSETS = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}
_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,160}\.jsonl$")
_SAFE_LEADER_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{1,20}$")
_SAFE_DEVICE_RE = re.compile(r"^(auto|cpu|cuda(:\d+)?)$")
_SAFE_CARD_ID_RE = re.compile(r"^[A-Z0-9]+-[A-Z0-9]+$")
_SAFE_SET_CODE_RE = re.compile(r"^[A-Z0-9]{1,10}$")
_CYCLE_FILE_RE = re.compile(r"_c(\d+)\.json$")

_ACTIVE_COLAB_SERVER: ThreadingHTTPServer | None = None


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body exceeds the configured byte limit."""


class _UnsupportedMediaTypeError(ValueError):
    """Raised when a non-empty POST request does not declare JSON Content-Type."""


def _is_safe_run_name(name: str) -> bool:
    return bool(_SAFE_RUN_NAME_RE.fullmatch(name)) and ".." not in name


def _cycle_num(path: Path) -> int:
    m = _CYCLE_FILE_RE.search(path.name)
    return int(m.group(1)) if m else -1


def _finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise TypeError(f"Invalid float for {name}: boolean not allowed.")
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite float for {name}: {val!r}")
    return parsed


def _strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise TypeError(f"Invalid integer for {name}: boolean not allowed.")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"Non-finite number for {name}: {val!r}")
    return int(val)


def _safe_child_path(base_dir: Path, *parts: str) -> Path | None:
    base_resolved = base_dir.resolve()
    try:
        candidate = base_resolved.joinpath(*parts).resolve()
    except OSError:
        return None
    if candidate == base_resolved or not candidate.is_relative_to(base_resolved):
        return None
    return candidate


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _format_locked_arg(locked: dict[str, int] | str) -> str:
    if isinstance(locked, str):
        return locked.strip()
    items = [f"{str(k).strip().upper()}:{int(v)}" for k, v in sorted(locked.items()) if int(v) > 0]
    return ",".join(items)


def _format_csv_arg(values: list[str] | str) -> str:
    if isinstance(values, str):
        return ",".join(p.strip().upper() for p in values.split(",") if p.strip())
    return ",".join(sorted({str(v).strip().upper() for v in values if str(v).strip()}))


def _validate_card_id(raw: Any, label: str) -> str:
    cid = str(raw).strip().upper()
    if not _SAFE_CARD_ID_RE.fullmatch(cid):
        raise ValueError(f"Invalid {label} card ID: {raw!r}")
    return cid


def _validate_set_code(raw: Any) -> str:
    code = str(raw).strip().upper()
    if not _SAFE_SET_CODE_RE.fullmatch(code):
        raise ValueError(f"Invalid set code: {raw!r}")
    return code


def _parse_constraints_payload(raw: Any) -> ConstraintsConfig:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError("constraints must be an object.")
    locked_raw = raw.get("locked_cards")
    locked: dict[str, int] = {}
    if locked_raw is None:
        pass
    elif isinstance(locked_raw, dict):
        for k, v in locked_raw.items():
            cid = _validate_card_id(k, "locked_cards")
            qty = _strict_int(v, f"locked_cards[{cid}]")
            if qty < 0:
                raise ValueError(f"Negative locked quantity for {cid}: {qty}")
            if qty > 0:
                locked[cid] = qty
    elif isinstance(locked_raw, str):
        for part in locked_raw.split(","):
            item = part.strip()
            if not item:
                continue
            if ":" in item:
                raw_cid, qs = item.split(":", 1)
                cid = _validate_card_id(raw_cid, "locked_cards")
                qty = _strict_int(qs.strip(), f"locked_cards[{cid}]")
                if qty < 0:
                    raise ValueError(f"Negative locked quantity for {cid}: {qty}")
                if qty > 0:
                    locked[cid] = qty
            else:
                locked[_validate_card_id(item, "locked_cards")] = 1
    else:
        raise TypeError("locked_cards must be an object or comma-separated string.")

    banned_raw = raw.get("banned_cards")
    if banned_raw is None:
        banned: list[str] = []
    elif isinstance(banned_raw, str):
        banned = [_validate_card_id(p, "banned_cards") for p in banned_raw.split(",") if p.strip()]
    elif isinstance(banned_raw, list):
        banned = [_validate_card_id(p, "banned_cards") for p in banned_raw if str(p).strip()]
    else:
        raise TypeError("banned_cards must be a list or comma-separated string.")

    allowed_raw = raw.get("allowed_sets")
    if allowed_raw is None:
        allowed: list[str] = []
    elif isinstance(allowed_raw, str):
        allowed = [_validate_set_code(p) for p in allowed_raw.split(",") if p.strip()]
    elif isinstance(allowed_raw, list):
        allowed = [_validate_set_code(p) for p in allowed_raw if str(p).strip()]
    else:
        raise TypeError("allowed_sets must be a list or comma-separated string.")

    def _opt_pos_int(val: Any, name: str) -> int | None:
        if val in (None, "", 0, "0"):
            return None
        parsed = _strict_int(val, name)
        if parsed < 0:
            raise ValueError(f"Negative value for {name}: {parsed}")
        return parsed if parsed > 0 else None

    return ConstraintsConfig(
        locked_cards=locked,
        banned_cards=banned,
        allowed_sets=allowed,
        max_set_number=_opt_pos_int(raw.get("max_set_number"), "max_set_number"),
        min_2k_counters=_opt_pos_int(raw.get("min_2k_counters"), "min_2k_counters"),
        max_non_counters=_opt_pos_int(raw.get("max_non_counters"), "max_non_counters"),
        max_unique_cards=_opt_pos_int(raw.get("max_unique_cards"), "max_unique_cards"),
        min_copies_per_card=_opt_pos_int(raw.get("min_copies_per_card"), "min_copies_per_card"),
    ).normalized()


class RunManager:
    """Thread-safe manager for at most one active `optcg_opt.cli` subprocess."""

    def __init__(self, artifacts_dir: Path, runs_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir.resolve()
        self.runs_dir = runs_dir.resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._log_thread: threading.Thread | None = None
        self._logs: deque[str] = deque(maxlen=200)
        self._state: dict[str, Any] = {
            "status": "idle",
            "run_name": None,
            "mode": None,
            "work_dir": None,
            "started_at": None,
            "ended_at": None,
            "exit_code": None,
            "cmd": [],
            "error": None,
        }

    def _build_command(
        self, payload: dict[str, Any], work_dir: Path, *, write_meta: bool = True
    ) -> tuple[list[str], str]:
        mode = str(payload.get("mode") or "single").strip().lower()
        if mode not in ("single", "multi"):
            raise ValueError(f"Unsupported mode: {mode}")

        preset = str(payload.get("preset") or "standard").strip().lower()
        if preset not in ("quick", "standard", "deep"):
            raise ValueError(f"Unsupported preset: {preset}")

        fmt = str(payload.get("format_name") or payload.get("format") or "standard").strip().lower()
        if fmt not in ("standard", "extra"):
            raise ValueError(f"Unsupported format: {fmt}")

        objective = str(payload.get("objective") or "robust_core").strip().lower()
        if objective not in ("weighted", "minimax_blend", "robust_core"):
            raise ValueError(f"Unsupported objective: {objective}")

        search_mode = str(payload.get("search_mode") or "hybrid_bandit").strip().lower()
        if search_mode not in ("hybrid_bandit", "classic"):
            raise ValueError(f"Unsupported search_mode: {search_mode}")

        device = str(payload.get("device") or "auto").strip().lower()
        if not _SAFE_DEVICE_RE.fullmatch(device):
            raise ValueError(f"Invalid device: {device!r}")

        minimax_alpha = max(0.0, min(1.0, _finite_float(payload.get("minimax_alpha", 0.25), "minimax_alpha")))
        cvar_k = max(1, _strict_int(payload.get("cvar_k", 3), "cvar_k"))
        consistency_penalty = max(0.0, _finite_float(payload.get("consistency_penalty", 0.015), "consistency_penalty"))
        mirror_weight = max(0.0, min(0.5, _finite_float(payload.get("mirror_weight", 0.12), "mirror_weight")))
        include_mirror = bool(payload.get("include_mirror", True))
        seed = _strict_int(payload.get("seed", 42), "seed")
        batch_size = max(8, _strict_int(payload.get("batch_size", 512), "batch_size"))
        dynamic_meta_rounds = max(1, _strict_int(payload.get("dynamic_meta_rounds", 1), "dynamic_meta_rounds"))
        counter_adapt_top_k = max(0, _strict_int(payload.get("counter_adapt_top_k") or 0, "counter_adapt_top_k"))
        resume_from_run = str(payload.get("resume_from_run") or "").strip()

        leader = ""
        leaders: list[str] = []
        if mode == "multi":
            raw_leaders = payload.get("leaders")
            if raw_leaders is None:
                leaders = []
            elif isinstance(raw_leaders, str):
                leaders = [p.strip().upper() for p in raw_leaders.split(",") if p.strip()]
            elif isinstance(raw_leaders, list):
                leaders = [str(p).strip().upper() for p in raw_leaders if str(p).strip()]
            else:
                raise TypeError("leaders must be a list or comma-separated string.")
            if not leaders:
                raise ValueError("Multi mode requires at least one leader ID.")
            for lid in leaders:
                if not _SAFE_LEADER_RE.fullmatch(lid):
                    raise ValueError(f"Invalid leader ID: {lid!r}")
        else:
            leader = str(payload.get("leader") or "").strip().upper()
            if not leader:
                raise ValueError("Single mode requires a leader ID.")
            if not _SAFE_LEADER_RE.fullmatch(leader):
                raise ValueError(f"Invalid leader ID: {leader!r}")

        resume_path: Path | None = None
        if resume_from_run:
            if mode == "multi":
                raise ValueError("resume_from_run is not supported in multi mode.")
            if not _is_safe_run_name(resume_from_run):
                raise ValueError("Invalid resume_from_run name.")
            resume_path = _safe_child_path(self.runs_dir, resume_from_run)
            if resume_path is None or not resume_path.is_dir():
                raise ValueError(f"resume_from_run directory not found: {resume_from_run}")
            if resume_path.resolve() == work_dir.resolve():
                raise ValueError("resume_from_run cannot point to the same work_dir as run_name.")
            prior_leader: str | None = None
            for rel in (
                ("run_config.json",),
                ("reports", "summary.json"),
                ("checkpoints", "pipeline_state.json"),
            ):
                meta_path_cand = _safe_child_path(resume_path, *rel)
                if meta_path_cand is None:
                    continue
                meta_data = _load_json_safe(meta_path_cand)
                if isinstance(meta_data, dict) and meta_data.get("leader"):
                    prior_leader = str(meta_data["leader"]).strip().upper()
                    break
            if prior_leader is not None and prior_leader != leader:
                raise ValueError(
                    f"resume_from_run leader mismatch: prior run is {prior_leader}, requested {leader}."
                )

        # Validate custom meta opponents before creating work_dir or writing YAML
        custom_opps = payload.get("custom_meta_opponents")
        cleaned_opps: list[dict[str, Any]] = []
        if custom_opps is not None and not isinstance(custom_opps, list):
            raise TypeError("custom_meta_opponents must be a list.")
        if isinstance(custom_opps, list) and custom_opps:
            for item in custom_opps:
                if not isinstance(item, dict):
                    raise TypeError("Each custom_meta_opponents entry must be an object.")
                opp_id = str(item.get("id") or "").strip()
                opp_leader = str(item.get("leader") or "").strip().upper()
                weight = _finite_float(item.get("weight", 0.0), "custom_meta_opponents.weight")
                if not opp_id or not opp_leader or weight <= 0:
                    continue
                if not _SAFE_LEADER_RE.fullmatch(opp_leader):
                    raise ValueError(f"Invalid opponent leader ID: {opp_leader!r}")
                entry: dict[str, Any] = {
                    "id": opp_id,
                    "name": str(item.get("name") or opp_id),
                    "leader": opp_leader,
                    "weight": weight,
                }
                raw_cards = item.get("cards")
                if raw_cards is not None:
                    if not isinstance(raw_cards, dict):
                        raise TypeError("custom_meta_opponents.cards must be an object.")
                    cards_clean: dict[str, int] = {}
                    for k, v in raw_cards.items():
                        cid = _validate_card_id(k, "custom_meta_opponents.cards")
                        qty = _strict_int(v, f"custom_meta_opponents.cards[{cid}]")
                        if qty < 0:
                            raise ValueError(f"Negative card count for {cid}: {qty}")
                        if qty > 0:
                            cards_clean[cid] = qty
                    if cards_clean:
                        entry["cards"] = cards_clean
                for v_key in ("variant_decks", "blind_variant_decks"):
                    raw_variants = item.get(v_key)
                    if raw_variants is None:
                        continue
                    if not isinstance(raw_variants, list):
                        raise TypeError(f"custom_meta_opponents.{v_key} must be a list.")
                    clean_variants: list[dict[str, int]] = []
                    for vd in raw_variants:
                        if not isinstance(vd, dict):
                            raise TypeError(f"Each entry in {v_key} must be an object.")
                        vd_clean: dict[str, int] = {}
                        for k, v in vd.items():
                            cid = _validate_card_id(k, v_key)
                            qty = _strict_int(v, f"{v_key}[{cid}]")
                            if qty < 0:
                                raise ValueError(f"Negative card count for {cid}: {qty}")
                            if qty > 0:
                                vd_clean[cid] = qty
                        if vd_clean:
                            clean_variants.append(vd_clean)
                    if clean_variants:
                        entry[v_key] = clean_variants
                for l_key in ("variant_labels", "blind_variant_labels"):
                    raw_labels = item.get(l_key)
                    if raw_labels is None:
                        continue
                    if not isinstance(raw_labels, list):
                        raise TypeError(f"custom_meta_opponents.{l_key} must be a list.")
                    if raw_labels:
                        entry[l_key] = [str(lbl) for lbl in raw_labels]
                cleaned_opps.append(entry)

        constraints = _parse_constraints_payload(payload.get("constraints"))

        cmd = [sys.executable, "-u", "-m", "optcg_opt.cli"]
        if mode == "multi":
            cmd += [
                "run-multi",
                "--leaders",
                ",".join(leaders),
                "--dynamic-meta-rounds",
                str(dynamic_meta_rounds),
            ]
        else:
            cmd += ["run", "--leader", leader]

        meta_path: Path | None = None
        if cleaned_opps and write_meta:
            work_dir.mkdir(parents=True, exist_ok=True)
            meta_path = work_dir / "ui_custom_meta.yaml"
            meta_path.write_text(
                yaml.safe_dump({"opponents": cleaned_opps}, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

        cmd += [
            "--preset",
            preset,
            "--format",
            fmt,
            "--objective",
            objective,
            "--minimax-alpha",
            str(minimax_alpha),
            "--cvar-k",
            str(cvar_k),
            "--consistency-penalty",
            str(consistency_penalty),
            "--search-mode",
            search_mode,
            "--work-dir",
            str(work_dir),
            "--artifacts-dir",
            str(self.artifacts_dir),
            "--mirror-weight",
            str(mirror_weight),
            "--seed",
            str(seed),
            "--batch-size",
            str(batch_size),
            "--device",
            device,
        ]
        if meta_path is not None:
            cmd += ["--meta-config", str(meta_path)]
        if not include_mirror:
            cmd.append("--no-mirror")
        if payload.get("multi_variant_opponents") is False:
            cmd.append("--no-multi-variant")
        if bool(payload.get("use_compile", False)):
            cmd.append("--use-compile")
        if bool(payload.get("rerun_screening", False)):
            cmd.append("--rerun-screening")
        if counter_adapt_top_k > 0:
            cmd += ["--counter-adapt-top-k", str(counter_adapt_top_k)]
        if resume_path is not None:
            cmd += ["--resume-from", str(resume_path)]

        if constraints.locked_cards:
            cmd += ["--locked-cards", _format_locked_arg(constraints.locked_cards)]
        if constraints.banned_cards:
            cmd += ["--banned-cards", _format_csv_arg(constraints.banned_cards)]
        if constraints.allowed_sets:
            cmd += ["--allowed-sets", _format_csv_arg(constraints.allowed_sets)]
        if constraints.max_set_number is not None:
            cmd += ["--max-set-number", str(constraints.max_set_number)]
        if constraints.min_2k_counters is not None:
            cmd += ["--min-2k-counters", str(constraints.min_2k_counters)]
        if constraints.max_non_counters is not None:
            cmd += ["--max-non-counters", str(constraints.max_non_counters)]
        if constraints.max_unique_cards is not None and constraints.max_unique_cards > 0:
            cmd += ["--max-unique-cards", str(constraints.max_unique_cards)]
        if constraints.min_copies_per_card is not None and constraints.min_copies_per_card > 1:
            cmd += ["--min-copies-per-card", str(constraints.min_copies_per_card)]

        return cmd, mode

    def _stream_logs(self, proc: subprocess.Popen[str], log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("a", encoding="utf-8") as lf:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    line = raw.rstrip("\r\n")
                    lf.write(line + "\n")
                    lf.flush()
                    with self._lock:
                        if self._proc is proc:
                            self._logs.append(line)
        except OSError:
            pass
        finally:
            rc = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._state["exit_code"] = rc
                    self._state["ended_at"] = time.time()
                    if self._state["status"] == "stopping":
                        self._state["status"] = "stopped"
                    else:
                        self._state["status"] = "succeeded" if rc == 0 else "failed"
                    self._proc = None

    def start(
        self,
        payload: dict[str, Any],
        *,
        cmd_override: list[str] | None = None,
    ) -> dict[str, Any]:
        run_name = str(payload.get("run_name") or "").strip()
        if not run_name or run_name.lower() == "auto":
            mode_tag = str(payload.get("mode") or "single").strip().lower()
            preset_tag = re.sub(
                r"[^A-Za-z0-9._-]+", "_", str(payload.get("preset") or "standard").strip().lower()
            ).strip("._-") or "standard"
            raw_tag = "multi" if mode_tag == "multi" else str(payload.get("leader") or "run").strip().lower().replace("-", "_")
            leader_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_tag).strip("._-") or "run"
            base_name = f"{leader_tag}_{preset_tag}_{time.strftime('%Y%m%d_%H%M%S')}"
            run_name = base_name
            suffix = 2
            while (self.runs_dir / run_name).exists():
                run_name = f"{base_name}_{suffix}"
                suffix += 1
        if not _is_safe_run_name(run_name):
            raise ValueError("run_name may contain only letters, digits, '.', '_', '-' (no '..').")

        work_dir = _safe_child_path(self.runs_dir, run_name)
        if work_dir is None:
            raise ValueError("Invalid run_name path.")

        with self._lock:
            if (
                (self._proc is not None and self._proc.poll() is None)
                or self._state["status"] in ("running", "stopping")
                or (self._log_thread is not None and self._log_thread.is_alive())
            ):
                raise RuntimeError("An optimization run is already in progress. Stop it before starting a new one.")

            validated_cmd, validated_mode = self._build_command(
                payload, work_dir, write_meta=(cmd_override is None)
            )
            if cmd_override is not None:
                cmd = list(cmd_override)
                mode = validated_mode
            else:
                cmd, mode = validated_cmd, validated_mode

            work_dir.mkdir(parents=True, exist_ok=True)
            self._logs.clear()
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            src_dir = str(REPO_ROOT / "src")
            existing_pp = env.get("PYTHONPATH", "")
            pp_parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
            if src_dir not in pp_parts:
                env["PYTHONPATH"] = os.pathsep.join([src_dir, *pp_parts])
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
                env=env,
            )
            self._proc = proc
            self._state = {
                "status": "running",
                "run_name": run_name,
                "mode": mode,
                "work_dir": str(work_dir),
                "started_at": time.time(),
                "ended_at": None,
                "exit_code": None,
                "cmd": cmd,
                "error": None,
            }
            log_path = work_dir / "ui_run.log"
            t = threading.Thread(target=self._stream_logs, args=(proc, log_path), daemon=True)
            self._log_thread = t
            t.start()

        return self.status()

    def stop(self, timeout_s: float = 5.0) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            log_thread = self._log_thread
            if proc is None or proc.poll() is not None:
                return dict(self._state, logs=list(self._logs), stages=[], history=[], live=None)
            self._state["status"] = "stopping"
            pgid = None
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = None

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except OSError:
            pass

        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

        if log_thread is not None:
            log_thread.join(timeout=2.0)
        return self.status()

    def _fallback_leading_deck(self, ckpt_dir: Path) -> dict[str, Any] | None:
        polish = _load_json_safe(ckpt_dir / "polish.json")
        if polish and isinstance(polish.get("champion"), dict):
            ch = polish["champion"]
            if ch.get("leader") and isinstance(ch.get("cards"), dict):
                return {
                    "deck_id": f"{ch['leader']}-polish",
                    "leader": str(ch["leader"]),
                    "stage": "polish",
                    "gen": len(polish.get("log") or []),
                    "weighted_wr": None,
                    "weighted_se": None,
                    "score": None,
                    "total_games": None,
                    "cards": dict(ch["cards"]),
                    "per_matchup": [],
                }
        ga_candidates: list[Path] = sorted(ckpt_dir.glob("stage3_ga_c*.json"), key=_cycle_num, reverse=True)
        if (ckpt_dir / "stage1_ga.json").is_file():
            ga_candidates.append(ckpt_dir / "stage1_ga.json")
        for p in ga_candidates:
            data = _load_json_safe(p)
            if not data or not isinstance(data.get("best_deck"), dict):
                continue
            bd = data["best_deck"]
            if not bd.get("leader") or not isinstance(bd.get("cards"), dict):
                continue
            hist = data.get("history") or []
            last_h = hist[-1] if hist else {}
            return {
                "deck_id": str(last_h.get("best_deck_id") or f"{bd['leader']}-ga"),
                "leader": str(bd["leader"]),
                "stage": str(data.get("stage") or p.stem),
                "gen": int(data.get("completed_generations") or 0),
                "weighted_wr": data.get("best_wr"),
                "weighted_se": last_h.get("best_se"),
                "score": data.get("best_score"),
                "total_games": None,
                "cards": dict(bd["cards"]),
                "per_matchup": list(data.get("best_per_matchup") or []),
            }
        return None

    def _inspect_checkpoints(
        self, work_dir_str: str | None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
        if not work_dir_str:
            return [], [], None
        work_dir = Path(work_dir_str)
        ckpt_dir = work_dir / "checkpoints"
        history: list[dict[str, Any]] = []

        if ckpt_dir.is_dir():
            s1_ga = _load_json_safe(ckpt_dir / "stage1_ga.json")
            if s1_ga and isinstance(s1_ga.get("history"), list):
                history.extend(s1_ga["history"])
            for p in sorted(ckpt_dir.glob("stage3_ga_c*.json"), key=_cycle_num):
                s3_ga = _load_json_safe(p)
                if s3_ga and isinstance(s3_ga.get("history"), list):
                    history.extend(s3_ga["history"])
            live = _load_json_safe(ckpt_dir / "live_status.json")
            if live is None:
                fb_deck = self._fallback_leading_deck(ckpt_dir)
                if fb_deck is not None:
                    live = {
                        "leader": fb_deck["leader"],
                        "stage_id": fb_deck["stage"],
                        "stage_label": fb_deck["stage"],
                        "stage_games_done": 0,
                        "stage_games_total": None,
                        "stage_pct": None,
                        "games_per_sec": 0.0,
                        "stage_eta_s": None,
                        "total_games_done": 0,
                        "detail": "由既有 Checkpoint 推斷當前領先構築",
                        "leading_deck": fb_deck,
                        "live_replays": [],
                        "finished": False,
                    }
            elif live.get("leading_deck") is None:
                fb_deck = self._fallback_leading_deck(ckpt_dir)
                if fb_deck is not None:
                    live = dict(live, leading_deck=fb_deck)

            active_stage_id = str((live or {}).get("stage_id") or "")
            if active_stage_id.startswith("stage3_ga"):
                active_stage_id = "stage3_ga"
            stages = [
                {"id": "stage1_screening", "label": "Stage 1 快篩", "done": (ckpt_dir / "stage1_screening.json").is_file()},
                {"id": "stage1_ga", "label": "Stage 1 演化", "done": (ckpt_dir / "stage1_ga.json").is_file()},
                {"id": "stage2_ppo", "label": "Stage 2 PPO LoRA", "done": any(ckpt_dir.glob("stage2_ppo_c*.json"))},
                {"id": "stage3_ga", "label": "Stage 3 精搜演化", "done": any(ckpt_dir.glob("stage3_ga_c*.json"))},
                {"id": "polish", "label": "貪婪微調 (>2 SE)", "done": (ckpt_dir / "polish.json").is_file()},
                {"id": "heldout_validation", "label": "獨立種子驗證", "done": (ckpt_dir / "heldout_validation.json").is_file()},
                {"id": "attribution", "label": "單卡歸因與報表", "done": (ckpt_dir / "attribution.json").is_file() and (work_dir / "reports" / "summary.json").is_file()},
            ]
            live_unfinished = isinstance(live, dict) and not bool(live.get("finished"))
            for sg in stages:
                if live_unfinished and sg["id"] == active_stage_id:
                    sg["active"] = True
                    sg["done"] = False
                else:
                    sg["active"] = (not sg["done"]) and (sg["id"] == active_stage_id)
            return stages, history, live

        # Multi-leader fallback progress
        live_candidates: list[tuple[float, Path]] = []
        work_resolved = work_dir.resolve()
        for pattern in ("rounds/*/leaders/*/checkpoints/live_status.json", "leaders/*/checkpoints/live_status.json"):
            for p in work_dir.glob(pattern):
                try:
                    resolved = p.resolve()
                except OSError:
                    continue
                if resolved.is_relative_to(work_resolved) and resolved.is_file():
                    try:
                        live_candidates.append((resolved.stat().st_mtime, resolved))
                    except OSError:
                        pass
        live_multi: dict[str, Any] | None = None
        if live_candidates:
            live_candidates.sort(key=lambda pair: -pair[0])
            best_p = live_candidates[0][1]
            loaded = _load_json_safe(best_p)
            if loaded is not None:
                active_leader = best_p.parent.parent.name
                live_multi = dict(loaded, active_leader=active_leader)

        multi_state = _load_json_safe(work_dir / "multi_state.json")
        multi_summary = _load_json_safe(work_dir / "multi_leader_summary.json")
        if multi_state or multi_summary:
            completed_rounds = int((multi_state or {}).get("completed_rounds", 0))
            total_rounds = max(1, int((multi_state or {}).get("total_rounds") or 1))
            rounds_done = completed_rounds >= total_rounds
            stages = [
                {
                    "id": "multi_rounds",
                    "label": f"動態 Meta 輪次 ({completed_rounds}/{total_rounds})",
                    "done": rounds_done,
                    "active": not rounds_done,
                },
                {
                    "id": "multi_h2h",
                    "label": "跨領航對戰矩陣",
                    "done": multi_summary is not None,
                    "active": rounds_done and multi_summary is None,
                },
                {
                    "id": "multi_dashboard",
                    "label": "多領航儀表板",
                    "done": (work_dir / "multi_leader_dashboard.html").is_file(),
                    "active": multi_summary is not None and not (work_dir / "multi_leader_dashboard.html").is_file(),
                },
            ]
            return stages, history, live_multi
        return [], history, live_multi

    def status(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            logs = list(self._logs)
        started = snap.get("started_at")
        ended = snap.get("ended_at")
        if started is not None:
            snap["elapsed_s"] = max(0.0, (ended if ended is not None else time.time()) - started)
        else:
            snap["elapsed_s"] = 0.0
        stages, history, live = self._inspect_checkpoints(snap.get("work_dir"))
        snap["stages"] = stages
        snap["history"] = history
        snap["live"] = live
        snap["logs"] = logs
        return snap


class UpstreamSyncManager:
    """Thread-safe background manager for at most one active upstream sync."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "status": "idle",
            "result": None,
            "started_at": None,
            "ended_at": None,
            "error": None,
        }

    def start(
        self,
        artifacts_dir: Path,
        open_optcg_dir: Path,
        *,
        target_sha: str | None = None,
        target_model_release: str | None = None,
        on_success: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        clean_sha, clean_rel = validate_sync_targets(target_sha, target_model_release)
        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("Upstream sync is already in progress.")
            self._state = {
                "status": "running",
                "result": None,
                "started_at": time.time(),
                "ended_at": None,
                "error": None,
            }
            snap = dict(self._state)

        def _worker() -> None:
            try:
                res = safe_sync_upstream(
                    artifacts_dir,
                    open_optcg_dir,
                    target_sha=clean_sha,
                    target_model_release=clean_rel,
                )
                reload_err: str | None = None
                if res.get("ok") and on_success is not None:
                    try:
                        on_success()
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        json.JSONDecodeError,
                    ) as exc:
                        reload_err = str(exc)
                with self._lock:
                    self._state["result"] = res
                    self._state["ended_at"] = time.time()
                    if res.get("ok") and reload_err is None:
                        self._state["status"] = "succeeded"
                        self._state["error"] = None
                    elif reload_err is not None:
                        self._state["status"] = "failed"
                        self._state["error"] = f"Artifacts synced but reload failed: {reload_err}"
                    else:
                        self._state["status"] = "failed"
                        self._state["error"] = str(res.get("error") or "Upstream sync failed.")
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                json.JSONDecodeError,
                subprocess.SubprocessError,
            ) as exc:  # pragma: no cover - defensive guard
                with self._lock:
                    self._state["status"] = "failed"
                    self._state["error"] = str(exc)
                    self._state["result"] = {"ok": False, "error": str(exc), "rolled_back": True}
                    self._state["ended_at"] = time.time()
            finally:
                with self._lock:
                    if self._state["status"] == "running":
                        self._state["status"] = "failed"
                        self._state["error"] = (
                            self._state["error"] or "Unexpected error during upstream sync."
                        )
                        self._state["result"] = self._state["result"] or {
                            "ok": False,
                            "error": self._state["error"],
                            "rolled_back": False,
                        }
                        self._state["ended_at"] = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return snap

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)


class UIContext:
    """Shared state and cached read-only catalog for the UI HTTP server."""

    def __init__(
        self,
        artifacts_dir: Path,
        runs_dir: Path,
        *,
        run_cmd_factory: Any = None,
    ) -> None:
        self.artifacts_dir = artifacts_dir.resolve()
        self.runs_dir = runs_dir.resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._ctx_lock = threading.RLock()
        self.catalog: CardCatalog
        self.assets_decks: dict[str, Any]
        self.model_release: str
        self.models_dir: Path
        self.reload_artifacts()
        self.run_manager = RunManager(self.artifacts_dir, self.runs_dir)
        self.upstream_sync = UpstreamSyncManager()
        self._run_cmd_factory = run_cmd_factory

    def reload_artifacts(self) -> None:
        """Reload legality catalog, compact assets, and active model release from disk."""
        catalog_path = self.artifacts_dir / "legality-catalog.json"
        if not catalog_path.is_file():
            raise FileNotFoundError(f"Missing legality catalog at {catalog_path}")
        catalog = CardCatalog.from_json(catalog_path)
        assets_data = _load_json_safe(self.artifacts_dir / "compact-assets.json")
        raw_decks = (assets_data or {}).get("decks")
        assets_decks: dict[str, Any] = raw_decks if isinstance(raw_decks, dict) else {}
        model_release = resolve_active_model_release(self.artifacts_dir)
        models_dir = self.artifacts_dir / "models" / model_release
        with self._ctx_lock:
            self.catalog = catalog
            self.assets_decks = assets_decks
            self.model_release = model_release
            self.models_dir = models_dir

    def _snapshot_artifacts(self) -> tuple[CardCatalog, dict[str, Any], str, Path]:
        with self._ctx_lock:
            return self.catalog, self.assets_decks, self.model_release, self.models_dir

    def has_specialist(self, leader_id: str) -> bool:
        lid = leader_id.strip().lower()
        if not lid:
            return False
        _, _, _, models_dir = self._snapshot_artifacts()
        return (models_dir / f"scorer-adapter-{lid}.json").is_file()

    def _enrich_leading_deck(self, ld: dict[str, Any]) -> dict[str, Any]:
        catalog, _, _, _ = self._snapshot_artifacts()
        leader = str(ld.get("leader") or "").upper()
        cards_raw = ld.get("cards") if isinstance(ld.get("cards"), dict) else {}
        cards = {str(k).upper(): int(v) for k, v in cards_raw.items() if int(v) > 0}
        card_rows: list[dict[str, Any]] = []
        for cid, qty in sorted(cards.items()):
            info = catalog.cards.get(cid)
            card_rows.append(
                {
                    "card_id": cid,
                    "name": info.name if info is not None else cid,
                    "qty": qty,
                    "cost": info.cost if info is not None else None,
                    "counter": info.counter if info is not None else None,
                    "category": info.category if info is not None else "",
                }
            )
        card_rows.sort(key=lambda r: (r["cost"] if r["cost"] is not None else 99, r["card_id"]))
        out = dict(ld)
        out["card_rows"] = card_rows
        if not out.get("sim_text") and leader and cards:
            out["sim_text"] = Deck(leader=leader, cards=cards).to_sim_text()
        if not isinstance(out.get("diff_vs_human"), dict) and leader and cards:
            human = catalog.default_community_deck(leader)
            out["diff_vs_human"] = compute_deck_diff(Deck(leader=leader, cards=cards), human, catalog)
        return out

    def run_status_payload(self) -> dict[str, Any]:
        snap = self.run_manager.status()
        live = snap.get("live")
        if isinstance(live, dict):
            live_copy = dict(live)
            if snap.get("run_name"):
                live_copy["run_name"] = snap["run_name"]
            ld = live_copy.get("leading_deck")
            if isinstance(ld, dict):
                live_copy["leading_deck"] = self._enrich_leading_deck(ld)
            snap["live"] = live_copy
        return snap

    def resolve_replay_path(
        self,
        run_name: str,
        filename: str,
        *,
        scope: str = "final",
        leader: str | None = None,
    ) -> Path | None:
        if not _is_safe_run_name(run_name) or not _SAFE_FILENAME_RE.fullmatch(filename) or ".." in filename:
            return None
        if scope not in ("live", "final"):
            return None
        run_dir = _safe_child_path(self.runs_dir, run_name)
        if run_dir is None or not run_dir.is_dir():
            return None
        if scope == "final":
            candidate = _safe_child_path(run_dir, "reports", "replays", filename)
            return candidate if candidate is not None and candidate.is_file() else None

        leader_clean = leader.strip().upper() if leader else ""
        if leader_clean:
            if not _SAFE_LEADER_RE.fullmatch(leader_clean):
                return None
            direct = _safe_child_path(run_dir, "leaders", leader_clean, "checkpoints", "live_replays", filename)
            if direct is not None and direct.is_file():
                return direct
            rounds_dir = _safe_child_path(run_dir, "rounds")
            if rounds_dir is not None and rounds_dir.is_dir():
                round_matches = sorted(
                    rounds_dir.glob(f"*/leaders/{leader_clean}/checkpoints/live_replays/{filename}"),
                    reverse=True,
                )
                for m in round_matches:
                    try:
                        rel_parts = m.relative_to(run_dir).parts
                    except ValueError:
                        continue
                    resolved = _safe_child_path(run_dir, *rel_parts)
                    if resolved is not None and resolved.is_file():
                        return resolved
            return None

        single = _safe_child_path(run_dir, "checkpoints", "live_replays", filename)
        if single is not None and single.is_file():
            return single
        # Fallback scan if leader wasn't passed for a multi-leader run
        matches: list[tuple[float, Path]] = []
        for pattern in (
            "rounds/*/leaders/*/checkpoints/live_replays",
            "leaders/*/checkpoints/live_replays",
        ):
            for d in run_dir.glob(pattern):
                try:
                    rel_parts = d.relative_to(run_dir).parts
                except ValueError:
                    continue
                cand = _safe_child_path(run_dir, *rel_parts, filename)
                if cand is not None and cand.is_file():
                    try:
                        matches.append((cand.stat().st_mtime, cand))
                    except OSError:
                        pass
        if matches:
            matches.sort(key=lambda pair: -pair[0])
            return matches[0][1]
        return None

    def bootstrap_payload(self) -> dict[str, Any]:
        catalog, _, model_release, models_dir = self._snapshot_artifacts()
        leaders: list[dict[str, Any]] = []
        for card in sorted(catalog.cards.values(), key=lambda c: c.card_number):
            if card.category != "leader":
                continue
            if card.card_number.startswith("FIX-") or "Fixture" in card.types:
                continue
            ad_path = models_dir / f"scorer-adapter-{card.card_number.lower()}.json"
            default_deck = catalog.default_community_deck(card.card_number)
            leaders.append(
                {
                    "cardNumber": card.card_number,
                    "name": card.name,
                    "colors": list(card.colors),
                    "types": list(card.types),
                    "standardLegal": card.standard_legal,
                    "banned": card.banned,
                    "hasAdapter": ad_path.is_file(),
                    "hasCommunityDeck": default_deck is not None,
                    "defaultDeck": dict(default_deck.cards) if default_deck is not None else {},
                }
            )

        def _load_meta(path: Path) -> list[dict[str, Any]]:
            if not path.is_file():
                return []
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            out: list[dict[str, Any]] = []
            for entry in raw.get("opponents") or []:
                if not isinstance(entry, dict):
                    continue
                item = dict(entry)
                lid = str(item.get("leader") or "").strip().lower()
                item["hasSpecialist"] = bool(lid) and (models_dir / f"scorer-adapter-{lid}.json").is_file()
                out.append(item)
            return out

        manifest = _load_json_safe(self.artifacts_dir / "manifest.json") or {}
        presets_raw = yaml.safe_load(DEFAULT_PRESETS_PATH.read_text(encoding="utf-8")) or {}
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        return {
            "leaders": leaders,
            "meta": {
                "standard": _load_meta(DEFAULT_META_PATH),
                "extra": _load_meta(DEFAULT_EXTRA_META_PATH),
            },
            "presets": presets_raw.get("presets", {}),
            "device": {"cuda": cuda_ok, "name": gpu_name},
            "upstream": {
                "current_sha": str(manifest["pinnedSha"]) if manifest.get("pinnedSha") else None,
                "current_model_release": str(manifest["modelRelease"]) if manifest.get("modelRelease") else model_release,
            },
            "runsDir": str(self.runs_dir),
            "artifactsDir": str(self.artifacts_dir),
        }

    def opponent_variants_payload(self, leader_id: str, fmt: str = "standard") -> dict[str, Any]:
        catalog, _, _, models_dir = self._snapshot_artifacts()
        leader = leader_id.strip().upper()
        if not leader or not _SAFE_LEADER_RE.fullmatch(leader):
            raise ValueError(f"Invalid leader ID: {leader_id}")
        fmt_norm = fmt.strip().lower()
        if fmt_norm not in ("standard", "extra"):
            raise ValueError(f"Unsupported format: {fmt}")
        data = select_leader_variants(catalog, leader)
        data["format"] = fmt_norm
        data["has_specialist"] = (models_dir / f"scorer-adapter-{leader.lower()}.json").is_file()
        return data

    def parse_opponent_deck_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        catalog, _, _, models_dir = self._snapshot_artifacts()
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("Deck text must not be empty.")
        fmt_norm = str(payload.get("format") or payload.get("format_name") or "standard").strip().lower()
        if fmt_norm not in ("standard", "extra"):
            raise ValueError(f"Unsupported format: {fmt_norm}")
        deck = Deck.from_sim_text(text)
        validator = DeckValidator(catalog, format_name=fmt_norm)
        errors = validator.validate(deck)
        leader_info = catalog.cards.get(deck.leader)
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "leader": deck.leader,
            "leader_name": leader_info.name if leader_info is not None else deck.leader,
            "cards": dict(deck.cards),
            "total_cards": deck.total_cards(),
            "has_specialist": (models_dir / f"scorer-adapter-{deck.leader.lower()}.json").is_file(),
        }

    def _load_run_summary_for_compare(self, run_name: str) -> dict[str, Any] | None:
        run_dir = _safe_child_path(self.runs_dir, run_name)
        if run_dir is None or not run_dir.is_dir():
            return None
        for rel in (("reports", "summary.json"), ("checkpoints", "final_summary.json")):
            cand = _safe_child_path(run_dir, *rel)
            if cand is None:
                continue
            data = _load_json_safe(cand)
            if data is not None:
                return data
        return None

    def compare_runs_payload(self, run_a: str, run_b: str) -> dict[str, Any] | None:
        if not _is_safe_run_name(run_a) or not _is_safe_run_name(run_b):
            raise ValueError("Invalid run name.")
        sum_a = self._load_run_summary_for_compare(run_a)
        sum_b = self._load_run_summary_for_compare(run_b)
        if sum_a is None or sum_b is None:
            return None
        catalog, _, _, _ = self._snapshot_artifacts()
        res = compare_run_summaries(sum_a, sum_b, catalog)
        res["run_a"] = run_a
        res["run_b"] = run_b
        return res

    def pool_payload(
        self,
        leader_id: str,
        fmt: str = "standard",
        allowed_sets: list[str] | None = None,
        max_set_number: int | None = None,
    ) -> dict[str, Any]:
        catalog, _, _, _ = self._snapshot_artifacts()
        leader = leader_id.strip().upper()
        fmt_norm = fmt.strip().lower()
        if fmt_norm not in ("standard", "extra"):
            raise ValueError(f"Unsupported format: {fmt}")
        constraints = ConstraintsConfig(
            allowed_sets=allowed_sets or [],
            max_set_number=max_set_number,
        )
        validator = DeckValidator(catalog, constraints=constraints, format_name=fmt_norm)
        cards = validator.legal_pool(leader)
        default_deck = catalog.default_community_deck(leader)
        return {
            "leader": leader,
            "format": fmt_norm,
            "count": len(cards),
            "defaultDeck": dict(default_deck.cards) if default_deck is not None else {},
            "cards": [
                {
                    "cardNumber": c.card_number,
                    "name": c.name,
                    "category": c.category,
                    "cost": c.cost,
                    "power": c.power,
                    "counter": c.counter,
                    "colors": list(c.colors),
                    "types": list(c.types),
                    "keywords": list(c.keywords),
                    "hasTrigger": c.has_trigger,
                    "copyLimit": c.copy_limit,
                    "standardLegal": c.standard_legal,
                }
                for c in cards
            ],
        }

    def validate_deck_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        catalog, _, _, _ = self._snapshot_artifacts()
        leader = str(payload.get("leader") or "").strip().upper()
        fmt = str(payload.get("format") or payload.get("format_name") or "standard").strip().lower()
        if fmt not in ("standard", "extra"):
            raise ValueError(f"Unsupported format: {fmt}")
        raw_cards = payload.get("cards") or {}
        if not isinstance(raw_cards, dict):
            raise TypeError("cards must be an object mapping card ID to quantity.")
        cards = {
            str(k).strip().upper(): _strict_int(v, f"cards[{k}]")
            for k, v in raw_cards.items()
            if _strict_int(v, f"cards[{k}]") > 0
        }
        constraints = _parse_constraints_payload(payload.get("constraints"))
        validator = DeckValidator(catalog, constraints=constraints, format_name=fmt)
        deck = Deck(leader=leader, cards=cards)
        errors = validator.validate(deck)
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "profile": catalog.deck_profile(deck),
            "simText": deck.to_sim_text(),
        }

    def list_runs_payload(self) -> list[dict[str, Any]]:
        if not self.runs_dir.is_dir():
            return []
        runs_resolved = self.runs_dir.resolve()
        entries: list[tuple[float, dict[str, Any]]] = []
        for child in self.runs_dir.iterdir():
            if child.is_symlink() or not child.is_dir() or not _is_safe_run_name(child.name):
                continue
            try:
                child_resolved = child.resolve()
                if not child_resolved.is_relative_to(runs_resolved):
                    continue
                mtime = child_resolved.stat().st_mtime
            except OSError:
                continue
            single_sum_path = _safe_child_path(child_resolved, "reports", "summary.json")
            multi_sum_path = _safe_child_path(child_resolved, "multi_leader_summary.json")
            run_cfg_path = _safe_child_path(child_resolved, "run_config.json")
            multi_cfg_path = _safe_child_path(child_resolved, "multi_leader_config.json")
            single_sum = _load_json_safe(single_sum_path) if single_sum_path is not None else None
            multi_sum = _load_json_safe(multi_sum_path) if multi_sum_path is not None else None
            run_cfg = _load_json_safe(run_cfg_path) if run_cfg_path is not None else None
            has_multi_cfg = multi_cfg_path is not None and multi_cfg_path.is_file()
            multi_cfg = _load_json_safe(multi_cfg_path) if has_multi_cfg else None
            if single_sum is None and multi_sum is None and run_cfg is None and not has_multi_cfg:
                continue
            if multi_sum is not None:
                multi_dash = _safe_child_path(child_resolved, "multi_leader_dashboard.html")
                info: dict[str, Any] = {
                    "run_name": child.name,
                    "mode": "multi",
                    "leaders": [x.get("leader") for x in multi_sum.get("leaders", [])],
                    "preset": multi_sum.get("preset"),
                    "format_name": multi_sum.get("format_name", "standard"),
                    "objective": multi_sum.get("objective", "weighted"),
                    "has_summary": True,
                    "has_dashboard": multi_dash is not None and multi_dash.is_file(),
                    "mtime": mtime,
                }
            elif single_sum is not None:
                champ_val = (single_sum.get("validation") or {}).get("champion") or {}
                single_dash = _safe_child_path(child_resolved, "reports", "dashboard.html")
                info = {
                    "run_name": child.name,
                    "mode": "single",
                    "leader": single_sum.get("leader"),
                    "leader_name": single_sum.get("leader_name"),
                    "preset": single_sum.get("preset"),
                    "format_name": single_sum.get("format_name", "standard"),
                    "objective": single_sum.get("objective", "weighted"),
                    "heldout_wr": champ_val.get("weighted_wr"),
                    "has_summary": True,
                    "has_dashboard": single_dash is not None and single_dash.is_file(),
                    "mtime": mtime,
                }
            elif has_multi_cfg:
                preset_raw = (multi_cfg or {}).get("preset")
                preset_name = preset_raw.get("name") if isinstance(preset_raw, dict) else preset_raw
                info = {
                    "run_name": child.name,
                    "mode": "multi",
                    "leaders": list((multi_cfg or {}).get("leaders") or []),
                    "preset": preset_name,
                    "format_name": (multi_cfg or {}).get("format_name", "standard"),
                    "objective": (multi_cfg or {}).get("objective", "weighted"),
                    "has_summary": False,
                    "has_dashboard": False,
                    "mtime": mtime,
                }
            else:
                info = {
                    "run_name": child.name,
                    "mode": "single",
                    "leader": (run_cfg or {}).get("leader"),
                    "preset": ((run_cfg or {}).get("preset") or {}).get("name"),
                    "format_name": (run_cfg or {}).get("format_name", "standard"),
                    "objective": (run_cfg or {}).get("objective", "weighted"),
                    "heldout_wr": None,
                    "has_summary": False,
                    "has_dashboard": False,
                    "mtime": mtime,
                }
            entries.append((mtime, info))
        entries.sort(key=lambda pair: -pair[0])
        return [info for _, info in entries]

    def run_summary_payload(self, run_name: str) -> dict[str, Any] | None:
        if not _is_safe_run_name(run_name):
            return None
        run_dir = _safe_child_path(self.runs_dir, run_name)
        if run_dir is None or not run_dir.is_dir():
            return None

        multi_sum_path = _safe_child_path(run_dir, "multi_leader_summary.json")
        multi_sum = _load_json_safe(multi_sum_path) if multi_sum_path is not None else None
        if multi_sum is not None:
            multi_dash_path = _safe_child_path(run_dir, "multi_leader_dashboard.html")
            return {
                "run_name": run_name,
                "mode": "multi",
                "summary": multi_sum,
                "has_dashboard": multi_dash_path is not None and multi_dash_path.is_file(),
            }

        single_sum_path = _safe_child_path(run_dir, "reports", "summary.json")
        single_sum = _load_json_safe(single_sum_path) if single_sum_path is not None else None
        if single_sum is not None:
            deck_txt_path = _safe_child_path(run_dir, "reports", "champion_deck.txt")
            deck_txt = ""
            if deck_txt_path is not None and deck_txt_path.is_file():
                try:
                    deck_txt = deck_txt_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    deck_txt = ""
            replays_dir = _safe_child_path(run_dir, "reports", "replays")
            replay_files: list[str] = []
            if replays_dir is not None and replays_dir.is_dir():
                try:
                    for p in replays_dir.iterdir():
                        if p.is_symlink() or not p.is_file() or p.suffix != ".jsonl":
                            continue
                        safe_p = _safe_child_path(run_dir, "reports", "replays", p.name)
                        if safe_p is not None and safe_p.is_file():
                            replay_files.append(p.name)
                except OSError:
                    replay_files = []
                replay_files.sort()
            single_dash_path = _safe_child_path(run_dir, "reports", "dashboard.html")
            return {
                "run_name": run_name,
                "mode": "single",
                "summary": single_sum,
                "champion_deck_text": deck_txt,
                "replay_files": replay_files,
                "has_dashboard": single_dash_path is not None and single_dash_path.is_file(),
            }
        return None


def _make_handler(ctx: UIContext) -> type[BaseHTTPRequestHandler]:
    class OptcgUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy per-poll HTTP access logs in Colab output
            return

        def _send_json(self, code: int, payload: Any) -> None:
            safe_payload = sanitize_json_value(payload)
            body = json.dumps(safe_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, content_type: str, data: bytes, download_name: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or not str(raw_len).strip():
                length = 0
            else:
                try:
                    length = int(str(raw_len).strip())
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header.") from exc
            if length < 0:
                raise ValueError("Negative Content-Length header.")
            if length > 2 * 1024 * 1024:
                raise _PayloadTooLargeError("Request body too large.")
            if length > 0:
                ct_raw = (self.headers.get("Content-Type") or "").strip().lower()
                media_type = ct_raw.split(";", 1)[0].strip()
                if media_type != "application/json":
                    raise _UnsupportedMediaTypeError("Content-Type must be application/json.")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise TypeError("Expected JSON object body.")
            return data

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                idx = _safe_child_path(UI_ASSETS_DIR, "index.html")
                if idx is None or not idx.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Index asset missing."})
                    return
                try:
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", idx.read_bytes())
                except OSError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path.startswith("/assets/"):
                name = path[len("/assets/") :]
                ctype = _ALLOWED_ASSETS.get(name)
                if not ctype:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found."})
                    return
                asset_path = _safe_child_path(UI_ASSETS_DIR, name)
                if asset_path is None or not asset_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset missing."})
                    return
                try:
                    self._send_bytes(HTTPStatus.OK, ctype, asset_path.read_bytes())
                except OSError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path == "/api/bootstrap":
                self._send_json(HTTPStatus.OK, ctx.bootstrap_payload())
                return

            if path == "/api/pool":
                leader = (qs.get("leader") or [""])[0]
                if not leader:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing leader query param."})
                    return
                fmt = (qs.get("format") or ["standard"])[0]
                allowed_raw = (qs.get("allowed_sets") or [""])[0]
                allowed = [p.strip().upper() for p in allowed_raw.split(",") if p.strip()]
                max_set_raw = (qs.get("max_set_number") or [""])[0].strip()
                try:
                    if max_set_raw:
                        if not (max_set_raw.isascii() and max_set_raw.isdigit()):
                            raise ValueError(f"Invalid max_set_number: {max_set_raw!r}")
                        parsed_max_set = int(max_set_raw)
                        max_set = parsed_max_set if parsed_max_set > 0 else None
                    else:
                        max_set = None
                    self._send_json(HTTPStatus.OK, ctx.pool_payload(leader, fmt, allowed, max_set))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/opponents/variants":
                leader = (qs.get("leader") or [""])[0]
                fmt = (qs.get("format") or ["standard"])[0]
                if not leader:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing leader query param."})
                    return
                try:
                    self._send_json(HTTPStatus.OK, ctx.opponent_variants_payload(leader, fmt))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/upstream/status":
                self._send_json(HTTPStatus.OK, check_upstream_status(ctx.artifacts_dir))
                return

            if path == "/api/upstream/sync-status":
                self._send_json(HTTPStatus.OK, ctx.upstream_sync.status())
                return

            if path == "/api/runs/status":
                self._send_json(HTTPStatus.OK, ctx.run_status_payload())
                return

            if path == "/api/runs/list":
                self._send_json(HTTPStatus.OK, {"runs": ctx.list_runs_payload()})
                return

            if path == "/api/runs/compare":
                run_a = (qs.get("run_a") or [""])[0].strip()
                run_b = (qs.get("run_b") or [""])[0].strip()
                if not run_a or not run_b:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing run_a or run_b query param."})
                    return
                try:
                    cmp_data = ctx.compare_runs_payload(run_a, run_b)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if cmp_data is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "One or both run summaries were not found."})
                    return
                self._send_json(HTTPStatus.OK, cmp_data)
                return

            # /api/runs/<run_name>/summary | /dashboard | /leaders/<LID>/reports/dashboard.html | /replays/<file> | /live-replays/<file> | /replay-timeline
            if path.startswith("/api/runs/"):
                rest = path[len("/api/runs/") :].split("/")
                if len(rest) == 2 and rest[1] == "summary":
                    run_name = rest[0]
                    if not _is_safe_run_name(run_name):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run name."})
                        return
                    payload = ctx.run_summary_payload(run_name)
                    if payload is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run summary not found."})
                        return
                    self._send_json(HTTPStatus.OK, payload)
                    return

                if len(rest) == 2 and rest[1] == "dashboard":
                    run_name = rest[0]
                    if not _is_safe_run_name(run_name):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run name."})
                        return
                    run_dir = _safe_child_path(ctx.runs_dir, run_name)
                    if run_dir is None or not run_dir.is_dir():
                        self._send_json(HTTPStatus.BAD_REQUEST if run_dir is None else HTTPStatus.NOT_FOUND, {"error": "Dashboard HTML not found."})
                        return
                    for rel in (
                        ("multi_leader_dashboard.html",),
                        ("reports", "dashboard.html"),
                    ):
                        candidate = _safe_child_path(run_dir, *rel)
                        if candidate is not None and candidate.is_file():
                            try:
                                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", candidate.read_bytes())
                            except OSError as exc:
                                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                            return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Dashboard HTML not found."})
                    return

                if (
                    len(rest) == 5
                    and rest[1] == "leaders"
                    and rest[3] == "reports"
                    and rest[4] == "dashboard.html"
                ):
                    run_name, leader_id = rest[0], rest[2]
                    if not _is_safe_run_name(run_name) or not _SAFE_LEADER_RE.fullmatch(leader_id.upper()):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid leader dashboard path."})
                        return
                    run_dir = _safe_child_path(ctx.runs_dir, run_name)
                    if run_dir is None:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid path."})
                        return
                    candidate = _safe_child_path(run_dir, "leaders", leader_id, "reports", "dashboard.html")
                    if candidate is None or not candidate.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Leader dashboard HTML not found."})
                        return
                    try:
                        self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", candidate.read_bytes())
                    except OSError as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return

                if len(rest) == 2 and rest[1] == "replay-timeline":
                    run_name = rest[0]
                    scope = (qs.get("scope") or ["final"])[0].strip().lower()
                    filename = (qs.get("file") or [""])[0].strip()
                    leader_opt = (qs.get("leader") or [""])[0].strip() or None
                    if (
                        not _is_safe_run_name(run_name)
                        or scope not in ("live", "final")
                        or not _SAFE_FILENAME_RE.fullmatch(filename)
                        or ".." in filename
                        or (leader_opt is not None and not _SAFE_LEADER_RE.fullmatch(leader_opt.upper()))
                    ):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid replay timeline query."})
                        return
                    replay_path = ctx.resolve_replay_path(run_name, filename, scope=scope, leader=leader_opt)
                    if replay_path is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Replay file not found."})
                        return
                    try:
                        replay_text = replay_path.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError) as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                        return
                    catalog, assets_decks, _, _ = ctx._snapshot_artifacts()
                    timeline = parse_replay_timeline(replay_text, catalog, assets_decks)
                    self._send_json(HTTPStatus.OK, timeline)
                    return

                if len(rest) == 3 and rest[1] == "live-replays":
                    run_name, filename = rest[0], rest[2]
                    leader_opt = (qs.get("leader") or [""])[0].strip() or None
                    if (
                        not _is_safe_run_name(run_name)
                        or not _SAFE_FILENAME_RE.fullmatch(filename)
                        or ".." in filename
                        or (leader_opt is not None and not _SAFE_LEADER_RE.fullmatch(leader_opt.upper()))
                    ):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid live replay path."})
                        return
                    replay_path = ctx.resolve_replay_path(run_name, filename, scope="live", leader=leader_opt)
                    if replay_path is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Live replay file not found."})
                        return
                    ctype = mimetypes.guess_type(filename)[0] or "application/x-ndjson"
                    try:
                        self._send_bytes(HTTPStatus.OK, ctype, replay_path.read_bytes(), download_name=filename)
                    except OSError as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return

                if len(rest) == 3 and rest[1] == "replays":
                    run_name, filename = rest[0], rest[2]
                    if not _is_safe_run_name(run_name) or not _SAFE_FILENAME_RE.fullmatch(filename) or ".." in filename:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid replay path."})
                        return
                    replay_path = ctx.resolve_replay_path(run_name, filename, scope="final")
                    if replay_path is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Replay file not found."})
                        return
                    ctype = mimetypes.guess_type(filename)[0] or "application/x-ndjson"
                    try:
                        self._send_bytes(HTTPStatus.OK, ctype, replay_path.read_bytes(), download_name=filename)
                    except OSError as exc:
                        self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return

                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid runs endpoint."})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                body = self._read_json_body()
            except _UnsupportedMediaTypeError as exc:
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": str(exc)})
                return
            except _PayloadTooLargeError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                return
            except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/validate-deck":
                try:
                    self._send_json(HTTPStatus.OK, ctx.validate_deck_payload(body))
                except (ValueError, TypeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/opponents/parse-deck":
                try:
                    self._send_json(HTTPStatus.OK, ctx.parse_opponent_deck_payload(body))
                except (ValueError, TypeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/upstream/sync":
                def _opt_sync_arg(val: Any) -> Any:
                    if val is None:
                        return None
                    if isinstance(val, str):
                        stripped = val.strip()
                        return stripped if stripped else None
                    return val

                try:
                    target_sha, target_rel = validate_sync_targets(
                        _opt_sync_arg(body.get("target_sha")),
                        _opt_sync_arg(body.get("target_model_release")),
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return

                try:
                    with ctx._ctx_lock:
                        if ctx.run_manager.status()["status"] in ("running", "stopping"):
                            raise RuntimeError(
                                "Cannot sync upstream while an optimization run is active."
                            )
                        st = ctx.upstream_sync.start(
                            ctx.artifacts_dir,
                            REPO_ROOT / ".cache" / "open-optcg",
                            target_sha=target_sha,
                            target_model_release=target_rel,
                            on_success=ctx.reload_artifacts,
                        )
                    self._send_json(HTTPStatus.ACCEPTED, st)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except RuntimeError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return

            if path == "/api/runs/start":
                try:
                    with ctx._ctx_lock:
                        if ctx.upstream_sync.status()["status"] == "running":
                            raise RuntimeError(
                                "Cannot start an optimization run while upstream sync is running."
                            )
                        cmd_override = ctx._run_cmd_factory(body) if ctx._run_cmd_factory else None
                        st = ctx.run_manager.start(body, cmd_override=cmd_override)
                    self._send_json(HTTPStatus.ACCEPTED, st)
                except (ValueError, TypeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except RuntimeError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return

            if path == "/api/runs/stop":
                self._send_json(HTTPStatus.OK, ctx.run_manager.stop())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    return OptcgUIHandler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_ui_server(
    artifacts_dir: str | Path,
    runs_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    run_cmd_factory: Any = None,
) -> ThreadingHTTPServer:
    """Create a configured stdlib ThreadingHTTPServer serving the OPTCG Deck Optimizer UI."""
    ctx = UIContext(Path(artifacts_dir), Path(runs_dir), run_cmd_factory=run_cmd_factory)
    handler = _make_handler(ctx)
    server = _ReusableThreadingHTTPServer((host, int(port)), handler)
    server.daemon_threads = True
    server.ui_context = ctx  # type: ignore[attr-defined]
    return server


def _shutdown_colab_server(srv: Any) -> None:
    """Safely stop any run manager and close a prior Colab UI server."""
    ctx = getattr(srv, "ui_context", None)
    if ctx is not None:
        rm = getattr(ctx, "run_manager", None)
        if rm is not None:
            try:
                rm.stop()
            except (OSError, RuntimeError, AttributeError):
                pass
    try:
        srv.shutdown()
    except (OSError, RuntimeError, AttributeError):
        pass
    try:
        srv.server_close()
    except (OSError, RuntimeError, AttributeError):
        pass


def launch_colab_ui(
    artifacts_dir: str | Path,
    runs_dir: str | Path,
    *,
    port: int = 7860,
    height: int = 920,
    open_in_window: bool = False,
) -> ThreadingHTTPServer:
    """Start the UI server in a background thread and display it inside Google Colab."""
    global _ACTIVE_COLAB_SERVER
    seen_ids: set[int] = set()
    for srv in (_ACTIVE_COLAB_SERVER, getattr(sys, "_optcg_active_colab_server", None)):
        if srv is None or id(srv) in seen_ids:
            continue
        seen_ids.add(id(srv))
        _shutdown_colab_server(srv)
    _ACTIVE_COLAB_SERVER = None
    sys._optcg_active_colab_server = None  # type: ignore[attr-defined]

    requested_port = int(port)
    candidate_ports: list[int] = [requested_port]
    if requested_port != 0:
        candidate_ports.extend(range(requested_port + 1, min(requested_port + 21, 65536)))
        candidate_ports.append(0)

    server: ThreadingHTTPServer | None = None
    last_exc: OSError | None = None
    for cand_port in candidate_ports:
        try:
            server = create_ui_server(artifacts_dir, runs_dir, host="127.0.0.1", port=cand_port)
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or cand_port == 0:
                raise
            last_exc = exc
    if server is None:
        if last_exc is not None:
            raise last_exc
        raise OSError(errno.EADDRINUSE, f"Unable to bind Web UI port starting from {requested_port}")

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _ACTIVE_COLAB_SERVER = server
    sys._optcg_active_colab_server = server  # type: ignore[attr-defined]

    actual_port = int(server.server_address[1])
    if requested_port != 0 and actual_port != requested_port:
        print(
            f"[ui] Port {requested_port} is already in use; started Web UI on port {actual_port}.",
            flush=True,
        )
    try:
        from google.colab import output  # type: ignore[import-not-found]

        if open_in_window:
            output.serve_kernel_port_as_window(actual_port)
        else:
            output.serve_kernel_port_as_iframe(actual_port, height=str(height))
    except ImportError:
        print(f"OPTCG Deck Studio running at http://127.0.0.1:{actual_port}")
    return server
