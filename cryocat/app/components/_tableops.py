"""Pure DataFrame operations for the table editor (W1).

Dash-free and directly testable.  Every function returns a **new** DataFrame;
inputs are never modified.  The operations are pandas calls, so a recorded
operation needs nothing from cryocat.app to run again.

eval limitations (W7)
---------------------
``pandas.DataFrame.eval`` supports arithmetic, comparison, and boolean
expressions over column names.  It cannot express string methods, custom UDFs,
or multi-step pipelines — those belong in the console instead.
"""
from __future__ import annotations

import pandas as pd


# ── Constants ──────────────────────────────────────────────────────────────────

CAST_DTYPES: list[str] = ["int32", "int64", "float32", "float64", "str", "bool"]
MERGE_HOW:   list[str] = ["inner", "left", "right", "outer"]


# ── Operations ─────────────────────────────────────────────────────────────────
# Each operation makes its data calls through *run* (see
# :func:`~cryocat.app.apputils.run_recorded`), as pandas calls on its inputs, so a
# recorded operation reads as pandas in the session script.  Without *run* the
# calls are made directly.  The last call takes *final*: the script name the
# result is bound to and the check it must pass (``assign_to``, ``check``).

def _call(run, fn, kwargs: dict, **final):
    """Make one call of an operation, through *run* when given."""
    if run is None:
        return fn(**kwargs)
    return run(fn, kwargs, **{k: v for k, v in final.items() if v is not None})


def derive_column(df: pd.DataFrame, name: str, expression: str, *, run=None, **final) -> pd.DataFrame:
    """Return *df* with a new (or replaced) column *name* = ``df.eval(expression)``.

    Raises
    ------
    ValueError
        When *expression* is invalid.
    """
    if not name or not name.strip():
        raise ValueError("Column name must not be empty.")
    try:
        values = _call(run, df.eval, {"expr": expression})
    except Exception as exc:
        raise ValueError(f"Cannot evaluate expression {expression!r}: {exc}") from None
    return _call(run, df.assign, {name: values}, **final)


def rename_columns(df: pd.DataFrame, mapping: dict[str, str], *, run=None, **final) -> pd.DataFrame:
    """Return *df* with columns renamed according to *mapping*.

    Keys absent from *df.columns* are silently ignored.
    """
    return _call(run, df.rename, {"columns": mapping}, **final)


def drop_columns(df: pd.DataFrame, columns: list[str], *, run=None, **final) -> pd.DataFrame:
    """Return *df* with *columns* removed.

    Columns absent from *df* are silently ignored.
    """
    to_drop = [c for c in columns if c in df.columns]
    return _call(run, df.drop, {"columns": to_drop}, **final)


def reorder_columns(df: pd.DataFrame, order: list[str], *, run=None, **final) -> pd.DataFrame:
    """Return *df* with columns in *order*, remaining columns appended.

    Entries in *order* absent from *df.columns* are silently ignored.
    """
    present = [c for c in order if c in df.columns]
    rest = [c for c in df.columns if c not in set(present)]
    return _call(run, df.reindex, {"columns": present + rest}, **final)


def cast_column(df: pd.DataFrame, column: str, dtype: str, *, run=None, **final) -> pd.DataFrame:
    """Return *df* with *column* cast to *dtype*.

    Raises
    ------
    ValueError
        When *column* is absent or the cast fails.
    """
    if column not in df.columns:
        raise ValueError(f"Column {column!r} is not in the DataFrame.")
    try:
        return _call(run, df.astype, {"dtype": {column: dtype}}, **final)
    except Exception as exc:
        raise ValueError(f"Cannot cast column {column!r} to {dtype!r}: {exc}") from None


def merge_tables(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: list[str],
    how: str,
    *,
    run=None,
    **final,
) -> pd.DataFrame:
    """Return the pandas merge of *left* and *right* on key columns *on*."""
    return _call(run, left.merge, {"right": right, "on": on, "how": how}, **final)


def positional_merge(left: pd.DataFrame, right: pd.DataFrame, *, run=None, **final) -> pd.DataFrame:
    """Join two tables side-by-side by row order (no key columns).

    Raises
    ------
    ValueError
        When row counts differ, or when there are overlapping column names
        that cannot be resolved (both would rename to the same _right suffix).
    """
    if len(left) != len(right):
        raise ValueError(
            f"Positional merge requires equal row counts "
            f"(left has {len(left):,}, right has {len(right):,})."
        )
    left_r = _call(run, left.reset_index, {"drop": True})
    right_r = _call(run, right.reset_index, {"drop": True})
    clashes = set(left_r.columns) & set(right_r.columns)
    if clashes:
        all_cols = set(left_r.columns) | set(right_r.columns)
        rename_map: dict[str, str] = {}
        for c in clashes:
            candidate = f"{c}_right"
            n = 1
            while candidate in all_cols or candidate in rename_map.values():
                candidate = f"{c}_right_{n}"
                n += 1
            rename_map[c] = candidate
            all_cols.add(candidate)
        right_r = _call(run, right_r.rename, {"columns": rename_map})
    return _call(run, pd.concat, {"objs": [left_r, right_r], "axis": 1}, **final)


def assign_column(df: pd.DataFrame, src_col: str, dst_col: str, *, run=None, **final) -> pd.DataFrame:
    """Return *df* with column *src_col* copied into column *dst_col* (new or replaced).

    Raises
    ------
    ValueError
        When *src_col* is absent from *df*.
    """
    if src_col not in df.columns:
        raise ValueError(f"Column {src_col!r} is not in the DataFrame.")
    return _call(run, df.assign, {dst_col: _call(run, df.get, {"key": src_col})}, **final)


def assign_matched(
    left: pd.DataFrame,
    right: pd.DataFrame,
    pairs: list[tuple[str, str]],
    left_key: str | None = None,
    right_key: str | None = None,
    fill_value=float("nan"),
    *,
    run=None,
    **final,
) -> pd.DataFrame:
    """Write columns of *right* into *left*, each row of *left* taking the values of its matching row.

    Parameters
    ----------
    pairs
        ``(column of right, column of left)`` pairs; each column of *right* is
        written into its column of *left* (new or replaced).
    left_key, right_key
        A row of *left* matches the row of *right* whose *right_key* equals its
        *left_key*.  Both ``None``: rows match by position, and both tables need
        the same number of rows.
    fill_value
        Value written into the rows of *left* with no matching row.

    Raises
    ------
    ValueError
        When a column is missing, only one key is given, or row counts differ
        for matching by position.
    """
    missing = [c for c, _ in pairs if c not in right.columns]
    if missing:
        raise ValueError(f"The source table has no column {', '.join(map(repr, missing))}.")
    if left_key is None and right_key is None:
        if len(left) != len(right):
            raise ValueError(
                f"Matching by row position needs equal row counts "
                f"(the table has {len(right):,} rows, the target {len(left):,})."
            )
        values = {dst: _call(run, _call(run, right.get, {"key": src}).to_numpy, {}) for src, dst in pairs}
        return _call(run, left.assign, values, **final)
    if left_key is None or right_key is None:
        raise ValueError("Give both match columns, or neither to match by row position.")
    if left_key not in left.columns:
        raise ValueError(f"The target has no column {left_key!r}.")
    if right_key not in right.columns:
        raise ValueError(f"The source table has no column {right_key!r}.")
    by_key = _call(run, right.dropna, {"subset": [right_key]})
    by_key = _call(run, by_key.drop_duplicates, {"subset": [right_key]})
    # The match column stays a column too, so it can also be written into *left*.
    by_key = _call(run, by_key.set_index, {"keys": right_key, "drop": False})
    keys = _call(run, left.get, {"key": left_key})
    matched = _call(run, keys.isin, {"values": _call(run, by_key.get, {"key": right_key})})
    values = {
        dst: _call(run, _call(run, keys.map, {"arg": _call(run, by_key.get, {"key": src})}).where,
                   {"cond": matched, "other": fill_value})
        for src, dst in pairs
    }
    return _call(run, left.assign, values, **final)


def sort_rows(df: pd.DataFrame, column: str, ascending: bool = True, *, run=None, **final) -> pd.DataFrame:
    """Return *df* sorted by *column* with index reset.

    Raises
    ------
    ValueError
        When *column* is absent from *df*.
    """
    if column not in df.columns:
        raise ValueError(f"Column {column!r} is not in the DataFrame.")
    return _call(run, df.sort_values, {"by": column, "ascending": ascending, "ignore_index": True}, **final)


def concat_tables(
    frames: list[pd.DataFrame],
    labels: list[str],
    label_column: str = "source",
    *,
    run=None,
    **final,
) -> pd.DataFrame:
    """Stack *frames*, tagging each row with its entry in *labels*.

    *label_column* carries the source label.  Columns absent in some frames
    become NaN (W3).
    """
    tagged = [_call(run, df.assign, {label_column: lbl}) for df, lbl in zip(frames, labels)]
    return _call(run, pd.concat, {"objs": tagged, "ignore_index": True}, **final)


# ── Schema check ───────────────────────────────────────────────────────────────

def satisfies_motl_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Return ``(ok, missing_columns)`` against the 20-column motl schema.

    Lazily imports ``Motl.motl_columns`` so this module stays light at import.
    """
    from cryocat.core.cryomotl import Motl
    required: list[str] = list(Motl.motl_columns)
    missing = [c for c in required if c not in df.columns]
    return not missing, missing


# ── Reporting helpers ──────────────────────────────────────────────────────────

def merge_pre_report(
    left: pd.DataFrame, right: pd.DataFrame, on: list[str]
) -> dict:
    """Stats before a merge — for user preview (W2).

    Returns a dict: ``left_n``, ``right_n``, ``matching_keys``,
    ``left_unique_keys``, ``right_unique_keys``.
    """
    valid_on = [c for c in on if c in left.columns and c in right.columns]
    left_n, right_n = len(left), len(right)
    if not valid_on:
        return {
            "left_n": left_n, "right_n": right_n,
            "matching_keys": 0, "left_unique_keys": 0, "right_unique_keys": 0,
        }
    if len(valid_on) == 1:
        c = valid_on[0]
        lk = set(left[c].dropna().tolist())
        rk = set(right[c].dropna().tolist())
    else:
        lk = set(map(tuple, left[valid_on].dropna().values.tolist()))
        rk = set(map(tuple, right[valid_on].dropna().values.tolist()))
    return {
        "left_n": left_n,
        "right_n": right_n,
        "matching_keys": len(lk & rk),
        "left_unique_keys": left.drop_duplicates(subset=valid_on).shape[0],
        "right_unique_keys": right.drop_duplicates(subset=valid_on).shape[0],
    }


def merge_post_report(left_n: int, right_n: int, result_n: int, how: str) -> str:
    """Human-readable summary of row-count change after a merge (W2)."""
    msg = (
        f"Left: {left_n:,} rows · right: {right_n:,} rows → result: {result_n:,} rows."
    )
    if how == "inner" and result_n < min(left_n, right_n):
        dropped = min(left_n, right_n) - result_n
        msg += f"  {dropped:,} row(s) had no match and were dropped."
    elif result_n > max(left_n, right_n):
        extra = result_n - max(left_n, right_n)
        msg += f"  {extra:,} extra row(s) — check for non-unique keys."
    return msg


def concat_nan_report(result: pd.DataFrame, n_frames: int) -> str:
    """Report NaN values introduced by column-set mismatch after concat (W3)."""
    total_nan = int(result.isnull().sum().sum())
    if total_nan == 0:
        return f"Concatenated {n_frames} table(s); no missing values introduced."
    return (
        f"Concatenated {n_frames} table(s); "
        f"{total_nan:,} NaN value(s) from mismatched column sets."
    )


def parse_rename_pairs(text: str) -> dict[str, str]:
    """Parse "old=new\\n..." text into a mapping dict.  Pure."""
    result: dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if "=" in line:
            old, _, new = line.partition("=")
            old, new = old.strip(), new.strip()
            if old and new:
                result[old] = new
    return result


def suggested_label(source_label: str, operation: str) -> str:
    """Derive a default result label from the source label and operation name."""
    suffix = {
        "derive": "derived", "rename": "renamed", "drop": "dropped",
        "reorder": "reordered", "cast": "cast", "sort": "sorted",
        "merge": "merged", "concat": "concat",
    }.get(operation, operation)
    return f"{source_label}_{suffix}"
