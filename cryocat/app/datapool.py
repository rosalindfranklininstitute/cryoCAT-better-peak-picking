"""Data pool — server-side payload store and pure state reducers.

Mirrors the motl pool (pool.py) for heterogeneous loaded data:
DataFrames, numpy arrays, dicts, and volumes.  Browser stores carry only
lightweight DataEntry handles; actual objects live in _payloads (server-side).

IDs are "data_1", "data_2", … using DATA_POOL_NEXT_ID counter; never reused.

Bridging to the motl pool viewer
----------------------------------
set_view_df_direct() writes a table into pool._payloads under the reserved
key "dp-view" so pool.get_rows("dp-view") works and the existing tablegrid
component can display it without changes.  Call clear_view_df() when nothing
is selected.

Table pool (non-motl tables)
-----------------------------
A second, simpler store (``_table_payloads``) holds DataFrames for non-motl
table components (NN analysis, tango twist, tango descriptors).  These refs
carry ``data_id`` values with the ``"tab_"`` prefix so they are distinct from
the file-pool ``"data-N"`` ids.  Use ``insert`` / ``resolve_df`` /
``resolve_n_rows`` / ``id_column_for`` for this lighter API.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


# ── Server-side payload store ─────────────────────────────────────────────────
# Process-local; clears on hot-reload / restart.  Keyed by data_id.

_payloads: dict[str, Any] = {}
_private_counter: list[int] = [0]
# motl_id or data_id whose rows the dp-view bridge (pool._payloads["dp-view"]) holds.
_view_source: list[str | None] = [None]


def clear_payloads() -> None:
    """Drop all server-side payloads: entries, page tables and their copies (new session, tests)."""
    _payloads.clear()
    _table_payloads.clear()
    _copies.clear()
    _view_source[0] = None


def store_private(df: "pd.DataFrame", namespace: str) -> str:
    """Store *df* server-side under a private key; not registered anywhere.

    Returns the key, which ``get_payload()`` accepts.  Each call generates a
    unique key so the surface view's Input fires even when the same source is
    re-intersected.
    """
    _private_counter[0] += 1
    key = f"_{namespace}_{_private_counter[0]}"
    _payloads[key] = df
    return key


# ── Exception ─────────────────────────────────────────────────────────────────

class DataPayloadMissing(Exception):
    """Raised when the server-side payload for a data_id is absent.

    Includes data_id, label, and source_path in the message so the user knows
    which file to reload.
    """


# ── Handle dataclass ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DataEntry:
    """Lightweight, JSON-round-trip-safe handle for one data pool entry.

    All fields survive serialisation through a dcc.Store; no large arrays are
    stored here.
    """
    data_id:     str
    label:       str
    kind:        str               # "dataframe" | "array" | "volume" | "dict"
    reader:      str               # GuiEntry key used to load the entry
    source_path: str               # original file path
    n_rows:      int | None        # row count (DataFrame / 2D-array / dict keys)
    columns:     list[str] | None  # every column name
    shape:       tuple | None      # array / volume shape
    dtype:       str | None        # array dtype string
    id_column:   str | None = None                   # identity column name (for row-level edit operations)
    motl_links:  dict[str, list[str]] | None = None  # role → list of motl ids


# ── Pool state ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DataPoolState:
    """Immutable snapshot of the two browser-side data pool stores.

    ``registry``      — ``{ data_id: asdict(DataEntry) }``  (always clean; no sentinel)
    ``next_id``       — monotone counter; never reused.
    ``kind_counters`` — per-kind insertion counters; ``{"nn": 2, "desc": 1}`` means
                        two NN entries and one descriptor entry have been created.
                        Stored in the DATA_POOL_NEXT_ID store payload as
                        ``{"n": next_id, "kc": kind_counters}`` so DATA_POOL_REGISTRY
                        contains only real entries and never needs stripping.
    """
    registry:      dict
    next_id:       int
    kind_counters: dict = field(default_factory=dict)

    @classmethod
    def from_stores(cls, registry, next_id) -> DataPoolState:
        """Construct from store values.  Accepts ``None`` for empty state.

        ``next_id`` may be a plain ``int`` (initial/legacy value) or a dict
        ``{"n": int, "kc": dict}`` (written by ``to_stores``).
        ``registry`` is always clean — no sentinel stripping needed.
        """
        if isinstance(next_id, dict):
            nid = int(next_id.get("n", 0))
            kind_counters = dict(next_id.get("kc", None) or {})
        else:
            nid = int(next_id or 0)
            kind_counters = {}
        return cls(
            registry=dict(registry or {}),
            next_id=nid,
            kind_counters=kind_counters,
        )

    def to_stores(self) -> tuple:
        """Return ``(registry, next_id_payload)`` for unpacking into Dash Outputs.

        ``registry`` is the clean entry dict (no sentinel).
        ``next_id_payload`` is ``{"n": next_id, "kc": kind_counters}`` — both
        counters travel together in the DATA_POOL_NEXT_ID store so
        DATA_POOL_REGISTRY cannot be contaminated under any circumstance.
        """
        return self.registry, {"n": self.next_id, "kc": self.kind_counters}


def clean_registry(raw: dict | None) -> dict:
    """Return a copy of *raw*.

    ``__kind_counters__`` is no longer embedded in DATA_POOL_REGISTRY —
    kind_counters now lives inside the DATA_POOL_NEXT_ID store payload.
    A raw read of the registry cannot contain the sentinel under any
    circumstance, so this function is now an identity copy kept only for
    API stability.  All existing call sites remain correct.
    """
    if not raw:
        return {}
    return dict(raw)


# ── Kind detection ────────────────────────────────────────────────────────────

def _detect_kind(payload: Any) -> str:
    """Infer the data kind from the payload's Python type."""
    if isinstance(payload, pd.DataFrame):
        return "dataframe"
    if isinstance(payload, np.ndarray):
        return "volume" if payload.ndim == 3 else "array"
    if isinstance(payload, dict):
        return "dict"
    # Fallback: treat as dataframe so the pool viewer can try to display it.
    return "dataframe"


# ── Entry factory ─────────────────────────────────────────────────────────────

def _make_entry(
    payload: Any,
    data_id: str,
    label: str,
    reader_key: str,
    source_path: str,
    motl_links: dict[str, list[str]] | None = None,
) -> DataEntry:
    """Build a DataEntry handle from a payload.  Pure function; no side effects."""
    kind: str = _detect_kind(payload)
    n_rows:  int | None       = None
    columns: list[str] | None = None
    shape:   tuple | None     = None
    dtype:   str | None       = None

    if kind == "dataframe":
        df: pd.DataFrame = payload if isinstance(payload, pd.DataFrame) else pd.DataFrame(payload)
        n_rows  = len(df)
        columns = list(df.columns)
        shape   = tuple(df.shape)

    elif kind in ("volume", "array"):
        arr: np.ndarray = payload
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
        if arr.ndim == 1:
            n_rows = len(arr)
        elif arr.ndim == 2:
            n_rows  = arr.shape[0]
            columns = [f"col_{i}" for i in range(arr.shape[1])]

    elif kind == "dict":
        n_rows = len(payload)

    return DataEntry(
        data_id=data_id,
        label=label,
        kind=kind,
        reader=reader_key,
        source_path=source_path,
        n_rows=n_rows,
        columns=columns,
        shape=shape,
        dtype=dtype,
        motl_links=motl_links,
    )


# ── Pure reducers ─────────────────────────────────────────────────────────────

def insert_entry(
    state: DataPoolState,
    payload: Any,
    *,
    label: str,
    reader: str,
    source_path: str,
    motl_links: dict[str, list[str]] | None = None,
    data_id: str | None = None,
    entry_kind: str | None = None,
) -> tuple[DataPoolState, str]:
    """Store *payload* server-side; return (new_state, data_id).

    ID resolution order:
    1. *data_id* provided → used as-is (legacy / explicit override).
    2. *entry_kind* provided → ``f"{entry_kind}_{counter}"`` where *counter* is
       the per-kind count (1-based, never reused).  Example: first ``"nn"`` entry
       gets ``"nn_1"`` regardless of how many other entries exist.
    3. Neither → ``f"data_{state.next_id + 1}"`` (global fallback).

    The generic ``next_id`` counter increments unconditionally so future
    ``data_N`` ids stay unique even when *entry_kind* is used.
    """
    kind_counters = dict(state.kind_counters)
    if data_id is None:
        if entry_kind is not None:
            count = kind_counters.get(entry_kind, 0) + 1
            kind_counters[entry_kind] = count
            data_id = f"{entry_kind}_{count}"
        else:
            data_id = f"data_{state.next_id + 1}"
    _payloads[data_id] = payload
    entry = _make_entry(payload, data_id, label, reader, source_path, motl_links)
    return DataPoolState(
        registry={**state.registry, data_id: asdict(entry)},
        next_id=state.next_id + 1,
        kind_counters=kind_counters,
    ), data_id


def remove_entry(state: DataPoolState, data_id: str) -> DataPoolState:
    """Remove an entry from stores and drop its server-side payload.

    Also removes the console names bound to the payload and the dp-view
    bridge when it shows this entry.  A table-pool copy made from the entry
    (:func:`set_copy`) is added as a new entry with reader ``"copy"``.
    No-op if *data_id* is not in the registry.
    """
    if data_id not in state.registry:
        return state
    from cryocat.app.console.vars import unregister_console_value
    payload = _payloads.pop(data_id, None)
    if payload is not None:
        unregister_console_value(payload)
    clear_view_df(data_id)
    state = DataPoolState(
        registry={k: v for k, v in state.registry.items() if k != data_id},
        next_id=state.next_id,
        kind_counters=state.kind_counters,
    )
    # The page's copy of a removed original becomes its own entry: its "(copy)"
    # label, its data and motl links, no link to the original.  The copy map is
    # left as it is, so every callback removing the same entry from the same
    # stores returns the same registry.
    copy_ref = copy_of(data_id)
    copy_df = resolve_df(copy_ref) if copy_ref else None
    if copy_df is not None:
        state, _ = insert_entry(
            state, copy_df.copy(),
            label=copy_ref.get("label", ""), reader="copy", source_path="",
            motl_links=copy_ref.get("motl_links"),
        )
    return state


def drop_motl_links(state: DataPoolState, motl_id: str) -> DataPoolState:
    """Remove *motl_id* from the ``motl_links`` of every entry.

    The entries stay.  A role left with no ids is dropped, and an entry left
    with no roles gets ``motl_links=None``, so it shows as having no source.
    """
    registry = {}
    for data_id, entry in state.registry.items():
        links = entry.get("motl_links")
        if links:
            kept = {}
            for role, mids in links.items():
                mids = [m for m in (mids if isinstance(mids, list) else [mids]) if m != motl_id]
                if mids:
                    kept[role] = mids
            entry = {**entry, "motl_links": kept or None}
        registry[data_id] = entry
    return DataPoolState(registry=registry, next_id=state.next_id, kind_counters=state.kind_counters)


def replace_entry(state: DataPoolState, data_id: str, payload: Any) -> DataPoolState:
    """Replace an entry's payload in-place, re-deriving all computed fields.

    The entry keeps its label, reader, source_path, motl_links, and id_column.
    ``next_id`` is unchanged so existing slot assignments referencing *data_id*
    are unaffected.  No-op if *data_id* is not in the registry.
    """
    if data_id not in state.registry:
        return state
    old = state.registry[data_id]
    _payloads[data_id] = payload
    entry = _make_entry(
        payload, data_id,
        old["label"], old["reader"], old.get("source_path", ""),
        old.get("motl_links"),
    )
    entry_dict = asdict(entry)
    entry_dict["id_column"] = old.get("id_column")
    return DataPoolState(
        registry={**state.registry, data_id: entry_dict},
        next_id=state.next_id,
        kind_counters=state.kind_counters,
    )



def get_payload(data_id: str, state: DataPoolState | None = None) -> Any:
    """Return the server-side payload for *data_id*.

    Parameters
    ----------
    data_id:
        Pool entry id (e.g. ``"data_3"``).
    state:
        Optional :class:`DataPoolState`; used only to include ``label`` and
        ``source_path`` in the error message when the payload has been evicted.

    Raises
    ------
    DataPayloadMissing
        If the payload is not in the server-side store.
    """
    payload = _payloads.get(data_id)
    if payload is None:
        label = ""
        source_path = ""
        if state is not None:
            entry_dict = state.registry.get(data_id, {})
            label = entry_dict.get("label", "")
            source_path = entry_dict.get("source_path", "")
        msg = (
            f"Payload for {data_id!r} (label={label!r}, source={source_path!r}) "
            f"is no longer in memory — the app may have restarted; reload the file."
        )
        raise DataPayloadMissing(msg)
    return payload


# ── Pool viewer bridge ────────────────────────────────────────────────────────

def as_table(payload: Any) -> pd.DataFrame | None:
    """Return *payload* as a table, or ``None`` when it is not tabular.

    * DataFrame-kind payloads are returned as DataFrames.
    * A 2D ndarray becomes a DataFrame with one column per array column,
      named ``col_0`` … ``col_N``.
    * Volumes, dicts and 1D arrays are not tabular.
    """
    kind = _detect_kind(payload)
    if kind == "dataframe":
        return payload if isinstance(payload, pd.DataFrame) else pd.DataFrame(payload)
    if kind == "array" and payload.ndim == 2:
        return pd.DataFrame(payload, columns=[f"col_{i}" for i in range(payload.shape[1])])
    return None


def clear_view_df(source_id: str | None = None) -> None:
    """Remove the dp-view bridge entry from pool._payloads.

    Call when no data pool entry is selected so the tablegrid is empty.  With
    *source_id*, the bridge is removed only when it shows that source's rows
    (used when the source itself is removed).
    """
    from cryocat.app.pool import _payloads as _pool_payloads
    if source_id is not None and _view_source[0] != source_id:
        return
    _pool_payloads.pop("dp-view", None)
    _view_source[0] = None


def set_view_df_direct(df: pd.DataFrame, source_id: str | None) -> None:
    """Bridge *df* directly into pool._payloads['dp-view'] for working-copy display.

    Used by the working-copy path in tableeditor so the tablegrid can show the
    working copy without creating a data pool entry.  *source_id* is the
    motl_id or data_id whose rows *df* holds.
    """
    from cryocat.app.pool import _payloads as _pool_payloads, PoolPayload
    _pool_payloads["dp-view"] = PoolPayload(rows=df.copy(), extra=None)
    _view_source[0] = source_id


def replace_payload(
    state: "DataPoolState",
    data_id: str,
    df: pd.DataFrame,
) -> "DataPoolState":
    """Replace the DataFrame payload for an existing data pool entry.

    Updates n_rows and columns in the registry handle; leaves all other
    metadata (label, reader, source_path, etc.) unchanged.  No-op if
    *data_id* is not in the registry.
    """
    if data_id not in state.registry:
        return state
    _payloads[data_id] = df.copy()
    old = dict(state.registry[data_id])
    old["n_rows"] = len(df)
    old["columns"] = list(df.columns)
    return DataPoolState(
        registry={**state.registry, data_id: old},
        next_id=state.next_id,
        kind_counters=state.kind_counters,
    )


# ── Table pool (non-motl tables) ──────────────────────────────────────────────
# Simpler store for NN analysis, tango twist, and tango descriptor DataFrames.
# IDs use the "table_N" format; file-pool uses "data_N".
# The ref that flows through dcc.Store is:
#   {"table_id": "table_1", "n_rows": N, "id_column": str|None, "label": str}

_table_payloads: dict[str, pd.DataFrame] = {}
_table_counter: list[int] = [0]

# NN and TANGO pages: data_id of a data-pool original → the table-pool ref of
# the page's independent copy of it (shown in the page's slot for that entry).
_copies: dict[str, dict] = {}


def set_copy(data_id: str, ref: dict) -> None:
    """Record the table-pool *ref* as the page's copy of data-pool entry *data_id*."""
    _copies[data_id] = ref


def copy_of(data_id: str | None) -> dict | None:
    """The table-pool ref of the copy of data-pool entry *data_id*, or ``None``."""
    return _copies.get(data_id) if data_id else None


def copy_owner(ref: dict | None) -> str | None:
    """The data-pool entry whose copy is the table-pool *ref*, or ``None``."""
    table_id = ref.get("table_id") if isinstance(ref, dict) else None
    if not table_id:
        return None
    return next((did for did, copy in _copies.items() if (copy or {}).get("table_id") == table_id), None)


def discard_copy(data_id: str) -> None:
    """Forget the copy of *data_id* and drop its table-pool data.

    For a result that is overwritten (a recomputed TANGO twist): the old copy
    goes with the old result instead of becoming its own entry when the
    result is removed.
    """
    ref = _copies.pop(data_id, None)
    if ref is not None:
        _table_payloads.pop(ref.get("table_id"), None)


def insert(
    df: pd.DataFrame,
    *,
    label: str,
    id_column: str | None,
    source: str = "",
    motl_links: dict[str, list[str]] | None = None,
) -> dict:
    """Store *df* and return a ref dict for dcc.Store."""
    _table_counter[0] += 1
    table_id = f"table_{_table_counter[0]}"
    _table_payloads[table_id] = df.copy()
    return {
        "table_id": table_id,
        "n_rows": len(df),
        "id_column": id_column,
        "label": label,
        "source": source,
        "motl_links": motl_links,
    }


def resolve_df(ref: dict | None) -> pd.DataFrame | None:
    """Return the DataFrame for a table-pool ref, or ``None``."""
    if not isinstance(ref, dict):
        if ref is not None:
            print(
                f"[datapool.resolve_df] WARN: expected dict ref, got {type(ref).__name__}: "
                f"{repr(ref)[:120]} — store was likely overwritten with raw records"
            )
        return None
    table_id = ref.get("table_id")
    if not table_id:
        return None
    return _table_payloads.get(table_id)


def resolve_payload_df(ref: dict | None) -> pd.DataFrame | None:
    """Return the DataFrame for a data-pool ref ``{"data_id": "data_N"}``, or ``None``."""
    if not isinstance(ref, dict):
        return None
    data_id = ref.get("data_id")
    if not data_id:
        return None
    payload = _payloads.get(data_id)
    if not isinstance(payload, pd.DataFrame):
        return None
    return payload


def resolve_n_rows(ref: dict | None) -> int:
    """Return the row count recorded in *ref*, or 0."""
    if not isinstance(ref, dict):
        return 0
    return ref.get("n_rows", 0)


def id_column_for(ref: dict | None) -> str | None:
    """Return the identity column embedded in *ref*, or ``None``."""
    if not isinstance(ref, dict):
        return None
    return ref.get("id_column")


def replace_df(ref: dict | None, df: pd.DataFrame) -> dict | None:
    """Update the DataFrame for an existing table-pool ref in place.

    Mutates ``_table_payloads`` so that subsequent ``resolve_df`` calls
    return the new DataFrame.  Returns a new ref dict (same table_id,
    updated n_rows) so the dcc.Store value changes and dependent callbacks
    fire.  Returns ``None`` if *ref* is not a valid table-pool ref.
    """
    if not isinstance(ref, dict):
        return None
    table_id = ref.get("table_id")
    if not table_id or table_id not in _table_payloads:
        return None
    _table_payloads[table_id] = df.copy()
    return {**ref, "n_rows": len(df)}
