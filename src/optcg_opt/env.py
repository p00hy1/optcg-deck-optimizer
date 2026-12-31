"""Standalone ctypes wrapper for patched `libopen_optcg_native.so`.

Supports dynamic inline `p1Deck` / `p2Deck` payloads in `ResetSpec` without
modifying `compact-assets.json` or reloading the engine pool, and requires zero
MLX dependency.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
from pathlib import Path
from typing import Any, Self

import numpy as np

from .legality import Deck

_FLAG_DONE = 1 << 0
_FLAG_HAS_TRUNCATED = 1 << 1
_FLAG_TRUNCATED = 1 << 2
_FLAG_HAS_COMPACT = 1 << 3
_FLAG_HAS_PRIV = 1 << 4
_SEAT_NAMES = (None, "p1", "p2")


class _CResultEntry(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("turn", ctypes.c_uint32),
        ("seat", ctypes.c_uint8),
        ("winner", ctypes.c_uint8),
        ("starting", ctypes.c_uint8),
        ("capped", ctypes.c_uint8),
        ("g_off", ctypes.c_uint32),
        ("g_len", ctypes.c_uint32),
        ("c_off", ctypes.c_uint32),
        ("c_count", ctypes.c_uint32),
        ("c_w", ctypes.c_uint32),
        ("o_off", ctypes.c_uint32),
        ("o_count", ctypes.c_uint32),
        ("o_w", ctypes.c_uint32),
        ("p_off", ctypes.c_uint32),
        ("p_len", ctypes.c_uint32),
        ("p1_off", ctypes.c_uint32),
        ("p1_len", ctypes.c_uint32),
        ("p2_off", ctypes.c_uint32),
        ("p2_len", ctypes.c_uint32),
        ("err_off", ctypes.c_uint32),
        ("err_len", ctypes.c_uint32),
        ("trace_off", ctypes.c_uint32),
        ("trace_len", ctypes.c_uint32),
        ("snap_off", ctypes.c_uint32),
        ("snap_len", ctypes.c_uint32),
        ("next_idx", ctypes.c_int32),
    ]


assert ctypes.sizeof(_CResultEntry) == 104, f"Unexpected _CResultEntry size: {ctypes.sizeof(_CResultEntry)}"


def _bind_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.optcg_env_new.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_char_p,
        ctypes.c_uint8,
    ]
    lib.optcg_env_new.restype = ctypes.c_void_p

    lib.optcg_env_free.argtypes = [ctypes.c_void_p]
    lib.optcg_env_free.restype = None

    lib.optcg_env_load_scorer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.optcg_env_load_scorer.restype = ctypes.c_uint32

    lib.optcg_env_drop_scorer.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.optcg_env_drop_scorer.restype = ctypes.c_uint8

    lib.optcg_env_reset.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.optcg_env_reset.restype = ctypes.c_void_p

    lib.optcg_env_step.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.optcg_env_step.restype = ctypes.c_void_p

    lib.optcg_env_step_fast.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.optcg_env_step_fast.restype = ctypes.c_void_p

    lib.optcg_result_entries_ptr.argtypes = [ctypes.c_void_p]
    lib.optcg_result_entries_ptr.restype = ctypes.POINTER(_CResultEntry)

    lib.optcg_result_entries_len.argtypes = [ctypes.c_void_p]
    lib.optcg_result_entries_len.restype = ctypes.c_size_t

    lib.optcg_result_top_len.argtypes = [ctypes.c_void_p]
    lib.optcg_result_top_len.restype = ctypes.c_size_t

    lib.optcg_result_str_ptr.argtypes = [ctypes.c_void_p]
    lib.optcg_result_str_ptr.restype = ctypes.POINTER(ctypes.c_uint8)

    lib.optcg_result_str_len.argtypes = [ctypes.c_void_p]
    lib.optcg_result_str_len.restype = ctypes.c_size_t

    lib.optcg_result_batch_err_len.argtypes = [ctypes.c_void_p]
    lib.optcg_result_batch_err_len.restype = ctypes.c_size_t

    lib.optcg_result_f32_ptr.argtypes = [ctypes.c_void_p]
    lib.optcg_result_f32_ptr.restype = ctypes.POINTER(ctypes.c_float)

    lib.optcg_result_f32_len.argtypes = [ctypes.c_void_p]
    lib.optcg_result_f32_len.restype = ctypes.c_size_t

    lib.optcg_result_free.argtypes = [ctypes.c_void_p]
    lib.optcg_result_free.restype = None
    return lib


def _safe_seat(val: int) -> str | None:
    return _SEAT_NAMES[val] if 0 <= val < len(_SEAT_NAMES) else None


def _read_json_bytes(value: str | Path | dict[str, Any]) -> bytes:
    if isinstance(value, dict):
        return json.dumps(value).encode("utf-8")
    if isinstance(value, Path):
        return value.read_bytes()
    if "\n" not in value and not value.lstrip().startswith("{") and len(value) <= 4096:
        p = Path(value)
        if p.is_file():
            return p.read_bytes()
    return value.encode("utf-8")


def _decode_c_entry(
    entries: Any,
    entries_len: int,
    idx: int,
    str_buf: bytes,
    blob: np.ndarray | None,
) -> dict[str, Any]:
    e = entries[idx]
    flags = int(e.flags)
    out: dict[str, Any] = {
        "id": int(e.id),
        "done": bool(flags & _FLAG_DONE),
        "turn": int(e.turn),
    }
    seat = _safe_seat(int(e.seat))
    if seat is not None:
        out["seat"] = seat
    winner = _safe_seat(int(e.winner))
    if winner is not None:
        out["winner"] = winner
    starting = _safe_seat(int(e.starting))
    if starting is not None:
        out["starting"] = starting
    if flags & _FLAG_HAS_TRUNCATED:
        out["truncated"] = bool(flags & _FLAG_TRUNCATED)
    capped = _safe_seat(int(e.capped))
    if capped is not None:
        out["capped"] = capped
    if e.p1_len:
        out["p1"] = str_buf[e.p1_off : e.p1_off + e.p1_len].decode("utf-8", errors="replace")
    if e.p2_len:
        out["p2"] = str_buf[e.p2_off : e.p2_off + e.p2_len].decode("utf-8", errors="replace")
    if e.err_len:
        out["error"] = str_buf[e.err_off : e.err_off + e.err_len].decode("utf-8", errors="replace")
    if e.trace_len:
        out["trace"] = json.loads(str_buf[e.trace_off : e.trace_off + e.trace_len].decode("utf-8"))
    if e.snap_len:
        out["snapshot"] = json.loads(str_buf[e.snap_off : e.snap_off + e.snap_len].decode("utf-8"))
    if blob is not None and (flags & _FLAG_HAS_COMPACT):
        blob_len = len(blob)
        g_off, g_len = int(e.g_off), int(e.g_len)
        c_off, c_count, c_w = int(e.c_off), int(e.c_count), int(e.c_w)
        o_off, o_count, o_w = int(e.o_off), int(e.o_count), int(e.o_w)
        if (
            g_off + g_len > blob_len
            or c_off + c_count * c_w > blob_len
            or o_off + o_count * o_w > blob_len
        ):
            raise RuntimeError(f"Rust env compact tensor slice out of bounds (blob_len={blob_len})")
        out["compact"] = {
            "global": blob[g_off : g_off + g_len],
            "cards": blob[c_off : c_off + c_count * c_w].reshape(c_count, c_w),
            "options": blob[o_off : o_off + o_count * o_w].reshape(o_count, o_w),
        }
    if blob is not None and (flags & _FLAG_HAS_PRIV):
        p_off, p_len = int(e.p_off), int(e.p_len)
        if p_off + p_len > len(blob):
            raise RuntimeError(f"Rust env privileged slice out of bounds (blob_len={len(blob)})")
        out["privileged"] = blob[p_off : p_off + p_len]
    next_idx = int(e.next_idx)
    if 0 <= next_idx < entries_len:
        out["next"] = _decode_c_entry(entries, entries_len, next_idx, str_buf, blob)
    elif next_idx >= entries_len:
        raise RuntimeError(f"Rust env next_idx out of bounds: {next_idx} >= {entries_len}")
    return out


class NativeRustEnv:
    """Multi-threaded native Rust OPCG simulator pool with inline dynamic decks."""

    def __init__(
        self,
        lib_path: str | Path,
        bundle_path: str | Path,
        assets_path: str | Path,
        workers: int = 0,
        features: str = "",
        include_privileged: bool = False,
        include_snapshots: bool = False,
    ) -> None:
        self._env: Any = None
        self._lib: Any = None
        self.lib_path = Path(lib_path)
        self.bundle_path = Path(bundle_path)
        self.assets_path = Path(assets_path)
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"Missing native Rust library: {self.lib_path}")
        if not self.bundle_path.is_file():
            raise FileNotFoundError(f"Missing mechanics bundle: {self.bundle_path}")
        if not self.assets_path.is_file():
            raise FileNotFoundError(f"Missing compact assets: {self.assets_path}")

        n_threads = workers if workers > 0 else max(1, (os.cpu_count() or 2))
        self._lib = _bind_lib(self.lib_path)
        self._env = self._lib.optcg_env_new(
            str(self.bundle_path).encode("utf-8"),
            str(self.assets_path).encode("utf-8"),
            int(n_threads),
            1 if include_privileged else 0,
            features.encode("utf-8"),
            1 if include_snapshots else 0,
        )
        if not self._env:
            raise RuntimeError(
                f"Failed to create Rust env pool (lib={self.lib_path}, bundle={self.bundle_path})"
            )
        self._assets_cache: dict[str, Any] | None = None

    def _require_env(self) -> Any:
        if not self._env:
            raise RuntimeError("NativeRustEnv is closed.")
        return self._env

    def assets(self) -> dict[str, Any]:
        if self._assets_cache is None:
            self._assets_cache = json.loads(self.assets_path.read_text(encoding="utf-8"))
        return self._assets_cache

    def card_row_to_id(self) -> list[str]:
        rows: dict[str, int] = self.assets()["cardRows"]
        if not rows:
            return []
        size = max(int(idx) for idx in rows.values()) + 1
        inv = [""] * size
        for card_id, idx in rows.items():
            idx_i = int(idx)
            if idx_i < 0:
                raise ValueError(f"Negative card row index for {card_id!r}: {idx_i}")
            inv[idx_i] = card_id
        return inv

    def _unpack_result(self, res_ptr: int) -> list[dict[str, Any]]:
        if not res_ptr:
            raise RuntimeError("Rust env returned null result handle.")
        try:
            str_len = int(self._lib.optcg_result_str_len(res_ptr))
            if str_len > 0:
                str_ptr = self._lib.optcg_result_str_ptr(res_ptr)
                if not str_ptr:
                    raise RuntimeError("Rust env returned null string buffer pointer.")
                str_buf = ctypes.string_at(str_ptr, str_len)
            else:
                str_buf = b""
            batch_err_len = int(self._lib.optcg_result_batch_err_len(res_ptr))
            if batch_err_len > 0:
                raise RuntimeError(str_buf[:batch_err_len].decode("utf-8", errors="replace"))
            f32_len = int(self._lib.optcg_result_f32_len(res_ptr))
            blob: np.ndarray | None = None
            if f32_len > 0:
                f32_ptr = self._lib.optcg_result_f32_ptr(res_ptr)
                if not f32_ptr:
                    raise RuntimeError("Rust env returned null float buffer pointer.")
                blob = np.ctypeslib.as_array(f32_ptr, shape=(f32_len,)).copy()
            top_len = int(self._lib.optcg_result_top_len(res_ptr))
            if top_len == 0:
                return []
            entries_len = int(self._lib.optcg_result_entries_len(res_ptr))
            entries_ptr = self._lib.optcg_result_entries_ptr(res_ptr)
            if not entries_ptr:
                raise RuntimeError("Rust env returned null entries buffer pointer.")
            if top_len > entries_len:
                raise RuntimeError(
                    f"Rust env top_len exceeds entries_len: {top_len} > {entries_len}"
                )
            return [_decode_c_entry(entries_ptr, entries_len, i, str_buf, blob) for i in range(top_len)]
        finally:
            self._lib.optcg_result_free(res_ptr)

    def reset(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not specs:
            return []
        env_ptr = self._require_env()
        raw = json.dumps(specs).encode("utf-8")
        res = self._lib.optcg_env_reset(env_ptr, raw, len(raw))
        return self._unpack_result(res)

    def step_fast(self, actions: dict[int, int]) -> list[dict[str, Any]]:
        if not actions:
            return []
        env_ptr = self._require_env()
        items = list(actions.items())
        count = len(items)
        ids = np.fromiter((int(k) for k, _ in items), dtype=np.uint64, count=count)
        acts = np.fromiter((int(v) for _, v in items), dtype=np.uint32, count=count)
        res = self._lib.optcg_env_step_fast(
            env_ptr,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            count,
        )
        return self._unpack_result(res)

    def step_with_next(
        self,
        actions: dict[int, int],
        nexts: dict[int, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not actions:
            return []
        if not nexts:
            return self.step_fast(actions)
        env_ptr = self._require_env()
        entries = []
        for game_id, action_idx in actions.items():
            item: dict[str, Any] = {"id": int(game_id), "action": int(action_idx)}
            if game_id in nexts:
                item["next"] = nexts[game_id]
            entries.append(item)
        raw = json.dumps(entries).encode("utf-8")
        res = self._lib.optcg_env_step(env_ptr, raw, len(raw))
        return self._unpack_result(res)

    def load_scorer(
        self,
        pack: str | Path | dict[str, Any],
        adapter: str | Path | dict[str, Any] | None = None,
    ) -> int:
        env_ptr = self._require_env()
        pack_bytes = _read_json_bytes(pack)
        if adapter is None:
            adapter_bytes = None
            adapter_len = 0
        else:
            adapter_bytes = _read_json_bytes(adapter)
            adapter_len = len(adapter_bytes)
        scorer_id = int(
            self._lib.optcg_env_load_scorer(
                env_ptr, pack_bytes, len(pack_bytes), adapter_bytes, adapter_len
            )
        )
        if scorer_id == 0:
            raise RuntimeError("Rust optcg_env_load_scorer failed")
        return scorer_id

    def drop_scorer(self, scorer_id: int) -> bool:
        env_ptr = self._require_env()
        return bool(self._lib.optcg_env_drop_scorer(env_ptr, int(scorer_id)))

    def close(self) -> None:
        env_ptr = getattr(self, "_env", None)
        lib = getattr(self, "_lib", None)
        self._env = None
        if env_ptr and lib is not None:
            lib.optcg_env_free(env_ptr)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(OSError, AttributeError, ctypes.ArgumentError):
            self.close()


def make_paired_specs(
    candidate_deck: Deck,
    opponent: Deck | str,
    seeds: list[str],
    *,
    opponent_id: str | None = None,
    start_slot_id: int = 1,
    p1_frozen: int | dict[str, Any] | None = None,
    p2_frozen: int | dict[str, Any] | None = None,
    record: bool = False,
) -> list[dict[str, Any]]:
    """Build seat-swapped, starting-player-balanced paired game specs.

    Uses `seedKey = candidate_deck.leader` on the candidate's inline `DeckAsset`
    so every variant of the same Leader sees identical opponent shuffles & draws
    on the same game seed (cancelling opponent draw variance in paired tests).
    """
    cand_id = candidate_deck.short_id()
    cand_asset = candidate_deck.to_deck_asset(seed_key=candidate_deck.leader)

    if isinstance(opponent, Deck):
        opp_label = opponent_id or opponent.short_id()
        opp_asset: dict[str, Any] | None = opponent.to_deck_asset(seed_key=f"opp-{opp_label}")
    else:
        opp_label = opponent_id or opponent
        opp_asset = None

    specs: list[dict[str, Any]] = []
    slot_id = start_slot_id
    for seed in seeds:
        for cand_seat in ("p1", "p2"):
            # Force balanced going-1st / going-2nd games:
            # When candidate is p1, startingPlayer="p1" (going 1st);
            # When candidate is p2, startingPlayer="p2" (going 1st)?
            # Wait: swapping BOTH seat AND startingPlayer tests both orderings cleanly:
            # pairing ("p1", "p1") -> cand goes 1st; ("p2", "p2") -> cand goes 1st too.
            # Instead, alternate starting_player per seed index or emit exact 2-seat swap
            # with fixed startingPlayer="p1" so cand plays going-1st (p1) AND going-2nd (p2)!
            starting = "p1"
            spec: dict[str, Any] = {
                "id": slot_id,
                "seed": seed,
                "startingPlayer": starting,
                "record": record,
            }
            if cand_seat == "p1":
                spec["p1"] = cand_id
                spec["p1Deck"] = cand_asset
                spec["p2"] = opp_label
                if opp_asset is not None:
                    spec["p2Deck"] = opp_asset
            else:
                spec["p1"] = opp_label
                if opp_asset is not None:
                    spec["p1Deck"] = opp_asset
                spec["p2"] = cand_id
                spec["p2Deck"] = cand_asset

            if p1_frozen is not None or p2_frozen is not None:
                frozen: dict[str, Any] = {}
                if p1_frozen is not None:
                    frozen["p1"] = p1_frozen
                if p2_frozen is not None:
                    frozen["p2"] = p2_frozen
                spec["frozen"] = frozen

            specs.append(spec)
            slot_id += 1
    return specs
