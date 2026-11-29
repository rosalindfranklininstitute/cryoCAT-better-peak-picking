"""AG Grid with infinite row model — server-side sort, filter, and selection.

The grid never receives the full DataFrame. On each scroll or filter event
AG Grid sends getRowsRequest; the _rows callback applies sort + filter to the
server-side pool entry and returns one 1000-row block via getRowsResponse.

Pure functions (apply_sort_model, apply_filter_model, slice_block,
resolve_select_all_ids) are testable without Dash. Block serialisation goes
through pool.block_to_records so the T3 AST guard is not triggered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dash import ALL, Input, Output, State, ctx, exceptions, html, dcc, no_update
import dash_ag_grid as dag

from cryocat.app import ids, pool as _pool
from cryocat.app.pool import _CACHE_BLOCK_SIZE, block_to_records

CACHE_BLOCK_SIZE = _CACHE_BLOCK_SIZE  # re-exported so test can import from here

_BASE_GRID_OPTIONS = {"cacheBlockSize": CACHE_BLOCK_SIZE, "maxBlocksInCache": 20, "rowSelection": {"mode": "multiRow"}}


# ── Pure functions ─────────────────────────────────────────────────────────────


def apply_sort_model(df: pd.DataFrame, sort_model: list[dict]) -> pd.DataFrame:
    """Apply AG Grid sortModel to *df*.  Pure, stable sort.

    *sort_model* is ``[{"colId": col, "sort": "asc"|"desc"}, ...]`` in priority order.
    """
    if not sort_model:
        return df
    cols = [s["colId"] for s in sort_model]
    asc = [s.get("sort", "asc") == "asc" for s in sort_model]
    return df.sort_values(cols, ascending=asc, kind="stable")


def _apply_single_condition(series: pd.Series, spec: dict) -> pd.Series:
    """Apply one atomic AG Grid filter condition; return boolean mask."""
    ftype = spec.get("filterType", "number")
    op = spec.get("type", "equals")
    val = spec.get("filter")
    val2 = spec.get("filterTo")
    if ftype == "number":
        if op == "equals" and val is not None:
            return series == val
        if op == "notEqual" and val is not None:
            return series != val
        if op == "greaterThan" and val is not None:
            return series > val
        if op == "greaterThanOrEqual" and val is not None:
            return series >= val
        if op == "lessThan" and val is not None:
            return series < val
        if op == "lessThanOrEqual" and val is not None:
            return series <= val
        if op == "inRange" and val is not None and val2 is not None:
            return series.between(val, val2)
        if op == "blank":
            return series.isna()
        if op == "notBlank":
            return series.notna()
    elif ftype == "text":
        s = series.astype(str)
        if op == "contains" and val:
            return s.str.contains(str(val), case=False, na=False)
        if op == "notContains" and val:
            return ~s.str.contains(str(val), case=False, na=False)
        if op == "equals" and val is not None:
            return s.str.lower() == str(val).lower()
        if op == "notEqual" and val is not None:
            return s.str.lower() != str(val).lower()
        if op == "startsWith" and val:
            return s.str.lower().str.startswith(str(val).lower())
        if op == "endsWith" and val:
            return s.str.lower().str.endswith(str(val).lower())
        if op == "blank":
            return series.isna() | (s.str.strip() == "")
        if op == "notBlank":
            return series.notna() & (s.str.strip() != "")
    # Unrecognised condition — pass all rows through rather than silently dropping them
    return pd.Series(True, index=series.index)


def apply_filter_model(
    df: pd.DataFrame,
    filter_model: dict,
    slider_filters: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Apply AG Grid filterModel plus slider range filters to *df*.  Pure.

    Both sources combine with logical AND.  Recognised filterModel types:
    - ``"number"`` with ops ``equals``, ``notEqual``, ``greaterThan``,
      ``greaterThanOrEqual``, ``lessThan``, ``lessThanOrEqual``, ``inRange``,
      ``blank``, ``notBlank``
    - ``"text"`` with ops ``contains``, ``notContains``, ``equals``,
      ``notEqual``, ``startsWith``, ``endsWith``, ``blank``, ``notBlank``
    - ``"set"`` with ``values`` list (matched as strings)
    - Combined conditions via ``"operator": "AND"|"OR"`` + ``"conditions"`` list

    Columns prefixed with ``_`` are ignored (internal grid markers).
    """
    for col, spec in (filter_model or {}).items():
        if col not in df.columns or col.startswith("_"):
            continue
        ftype = spec.get("filterType", "number")
        if ftype == "set":
            values = spec.get("values")
            if values is not None:
                str_values = {str(v) for v in values}
                df = df[df[col].astype(str).isin(str_values)]
        elif "conditions" in spec:
            operator = spec.get("operator", "AND")
            masks = [_apply_single_condition(df[col], c) for c in spec["conditions"]]
            if masks:
                combined = masks[0]
                for m in masks[1:]:
                    combined = (combined & m) if operator == "AND" else (combined | m)
                df = df[combined]
        else:
            df = df[_apply_single_condition(df[col], spec)]
    for col, (lo, hi) in (slider_filters or {}).items():
        if col in df.columns:
            df = df[df[col].between(lo, hi)]
    return df


_QUERY_NUMBER_OPS = {
    "equals": "==", "notEqual": "!=", "greaterThan": ">",
    "greaterThanOrEqual": ">=", "lessThan": "<", "lessThanOrEqual": "<=",
}


def _condition_query(col: str, spec: dict) -> str | None:
    """One number condition of a filterModel as a pandas query expression; None for any other kind."""
    if spec.get("filterType", "number") != "number":
        return None
    op, val, val2 = spec.get("type", "equals"), spec.get("filter"), spec.get("filterTo")
    name = f"`{col}`"
    if op in _QUERY_NUMBER_OPS and val is not None:
        return f"{name} {_QUERY_NUMBER_OPS[op]} {val!r}"
    if op == "inRange" and val is not None and val2 is not None:
        return f"{val!r} <= {name} <= {val2!r}"
    if op == "blank":
        return f"{name}.isna()"
    if op == "notBlank":
        return f"{name}.notna()"
    return None


def filter_query(
    df: pd.DataFrame,
    filter_model: dict,
    slider_filters: dict[str, tuple[float, float]],
    id_column: str | None,
) -> str | None:
    """A pandas ``DataFrame.query`` expression that keeps the rows :func:`apply_filter_model` keeps.

    Number and set conditions and slider ranges are written as they are; a filter
    with any other condition is written as the row identities it keeps (the
    identity column, chosen as in :func:`selected_rows_for_ids`).  None when the
    filter keeps every row, or when the rows cannot be named by a column.
    """
    parts: list[str] = []
    expressible = True
    for col, spec in (filter_model or {}).items():
        if col not in df.columns or col.startswith("_"):
            continue
        if spec.get("filterType") == "set":
            if spec.get("values") is not None:
                parts.append(f"`{col}`.astype('str') in {[str(v) for v in spec['values']]!r}")
            continue
        conditions = spec.get("conditions") or [spec]
        terms = [_condition_query(col, c) for c in conditions]
        if None in terms:
            expressible = False
            break
        joiner = " and " if spec.get("operator", "AND") == "AND" else " or "
        parts.append("(" + joiner.join(terms) + ")")
    for col, (lo, hi) in (slider_filters or {}).items():
        if col in df.columns:
            parts.append(f"{lo!r} <= `{col}` <= {hi!r}")
    kept = apply_filter_model(df, filter_model, slider_filters)
    if len(kept) == len(df):
        return None
    if expressible and parts:
        expr = " and ".join(parts)
        if df.query(expr).index.equals(kept.index):
            return expr
    key = _identity_column(df, id_column)
    return f"`{key}` in {list(kept[key])!r}" if key else None


def slice_block(df: pd.DataFrame, start_row: int, end_row: int) -> pd.DataFrame:
    """Return ``df.iloc[start_row:end_row]``.  No error if end_row > len(df)."""
    return df.iloc[start_row:end_row]


def rows_response(
    request: dict | None,
    df: pd.DataFrame | None,
    n_rows_hint: int = 0,
    *,
    slider_filters: dict | None = None,
) -> dict:
    """Pure getRowsResponse handler.  Never raises.

    When df is absent and n_rows_hint > 0, return that count so the grid does
    not see rowCount=0 while the pool payload is temporarily missing (hot-reload).
    n_rows_hint comes from the pool registry; it is 0 when no motl is loaded.
    """
    if request is None:
        return {"rowData": [], "rowCount": n_rows_hint}
    if df is None:
        return {"rowData": [], "rowCount": n_rows_hint}
    filter_model = request.get("filterModel") or {}
    sort_model = request.get("sortModel") or []
    start_row = request.get("startRow", 0)
    end_row = request.get("endRow", CACHE_BLOCK_SIZE)
    filtered = apply_filter_model(df, filter_model, slider_filters or {})
    sorted_df = apply_sort_model(filtered, sort_model)
    block = slice_block(sorted_df, start_row, end_row)
    records = block_to_records(block, max_rows=CACHE_BLOCK_SIZE)
    # Inject stable row identity so selection callbacks can recover the original
    # df.index value even after sorting or filtering.  AG Grid ignores this field
    # in column display (no matching columnDef) but returns it in selectedRows.
    for rec, idx in zip(records, block.index):
        rec["__rowid__"] = idx
    return {
        "rowData": records,
        "rowCount": len(filtered),
    }


def resolve_select_all_ids(
    df: pd.DataFrame,
    filter_model: dict,
    slider_filters: dict[str, tuple[float, float]],
    *,
    id_column: str | None = None,
) -> list:
    """Return identity-column values for all rows that pass the current filters.

    Uses *id_column* when given; probes common identity columns otherwise;
    falls back to the integer row index when none is found.
    """
    filtered = apply_filter_model(df, filter_model, slider_filters)
    key = _identity_column(filtered, id_column)
    if key:
        return filtered[key].tolist()
    # Fall back to the df.index values — these are stable under filtering and
    # sorting because Pandas preserves index labels through df[mask]/sort_values.
    return filtered.index.tolist()


def _identity_column(df: pd.DataFrame, id_column: str | None) -> str | None:
    """The column whose values identify rows of *df*: *id_column*, else a common one, else ``None``."""
    for candidate in (id_column, "subtomo_id", "qp_id", "qp_subtomo_id"):
        if candidate and candidate in df.columns:
            return candidate
    return None


def selection_ids(selected_rows: list[dict] | None, id_column: str | None) -> list:
    """The identities of the grid's ``selectedRows``: the inverse of :func:`selected_rows_for_ids`.

    *id_column*, else a common identity column of the rows, else ``__rowid__``
    (the df index).
    """
    if not selected_rows:
        return []
    id_col = id_column
    if not id_col:
        first = selected_rows[0] or {}
        for candidate in ("subtomo_id", "qp_id", "qp_subtomo_id"):
            if candidate in first:
                id_col = candidate
                break
    if not id_col:
        return [row["__rowid__"] for row in selected_rows if "__rowid__" in row]
    return [row[id_col] for row in selected_rows if id_col in row]


def selected_rows_for_ids(df: pd.DataFrame, ids: list, *, id_column: str | None = None) -> list[dict]:
    """The grid's ``selectedRows`` for the rows of *df* whose identity is in *ids*.

    Each row holds only the fields the grids' ``getRowId`` reads: ``__rowid__``
    (the df index, as :func:`rows_response` sends it) and the identity column
    (chosen as in :func:`resolve_select_all_ids`; *ids* are df index values
    when there is none).
    """
    key = _identity_column(df, id_column)
    wanted = set(ids)
    hit = df[key].isin(wanted) if key else df.index.isin(wanted)
    rows = df.loc[hit]
    if key:
        return [{"__rowid__": idx, key: val} for idx, val in zip(rows.index, rows[key])]
    return [{"__rowid__": idx} for idx in rows.index]


def resolve_filtered_ids(
    df: pd.DataFrame,
    filter_model: dict,
    slider_filters: dict[str, tuple[float, float]],
) -> list:
    """Return *subtomo_id* values for every row passing all current filters.

    Raises ``ValueError`` if the DataFrame has no *subtomo_id* column — the
    caller must check before inserting a subset into the pool.
    """
    if "subtomo_id" not in df.columns:
        raise ValueError("resolve_filtered_ids: DataFrame has no 'subtomo_id' column.")
    filtered = apply_filter_model(df, filter_model, slider_filters)
    return filtered["subtomo_id"].tolist()


def subset_motl_rows(
    df: pd.DataFrame,
    ids: list,
    *,
    store_column: str | None = None,
    values: dict | None = None,
) -> pd.DataFrame:
    """Return rows where *subtomo_id* is in *ids*, original order, no duplicates.

    Parameters
    ----------
    df:
        Source DataFrame — must contain *subtomo_id*.
    ids:
        Sequence of subtomo_id values to keep.
    store_column:
        Optional column name to write per-row values into.
    values:
        Mapping ``{subtomo_id: value}`` written to *store_column* when set.

    Raises ``ValueError`` if the DataFrame has no *subtomo_id* column.
    """
    if "subtomo_id" not in df.columns:
        raise ValueError("subset_motl_rows: DataFrame has no 'subtomo_id' column.")
    id_set = set(ids)
    result = df[df["subtomo_id"].isin(id_set)].copy()
    if store_column is not None and values:
        result[store_column] = result["subtomo_id"].map(values)
    return result


# ── Layout helpers ─────────────────────────────────────────────────────────────


_DEFAULT_COL_DEF = {
    "sortable": True,
    "filter": True,
    "editable": False,
    "resizable": True,
    "flex": 1,  # share available width equally between columns
    "minWidth": 90,  # never narrower — the grid scrolls instead
}

_GRID_STYLE = {"height": "300px", "width": "100%"}

# Range filters keep their end points, as Series.between does when the filters are applied.
_NUMBER_FILTER_PARAMS = {"inRangeInclusive": True}

# The motl table sends all rows to the browser up to this count; above it, it
# switches to the infinite row model and fetches one block at a time.
# Measured with IF1 compression: 150 000 rows → 52 MB, 200 000 rows → ~70 MB,
# 240 000+ rows → 83+ MB which starts causing noticeable browser lag.
_MOTL_TABLE_MAX_ROWS = 200_000


def _build_motl_col_defs() -> list[dict]:
    from cryocat.core.cryomotl import Motl

    return [
        {
            "field": col,
            "headerName": col,
            "headerTooltip": col,
            "filter": "agNumberColumnFilter",
            "filterParams": _NUMBER_FILTER_PARAMS,
            "floatingFilter": False,
            "valueFormatter": {"function": "(params.value != null) ? params.value.toFixed(3) : ''"},
        }
        for col in Motl.motl_columns
    ]


# All 20 motl columns are float64 — built once at import time from Motl.motl_columns.
MOTL_COL_DEFS: list[dict] = _build_motl_col_defs()


def _motl_precision_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display-only copy of *df* with per-column precision reduction.

    The stored payload is never touched — only the copy passed to ``to_dict("records")``
    is affected.  No per-row decisions are made: the classification (integer / decimals /
    significant figures) is determined once per column from vectorised stats.

    Rule (applied to every float column):
    - all values whole (arr % 1 == 0) → ``int64``; exact, no rounding artefact
    - otherwise, find the column's smallest non-zero |value|:
        - ``min_abs < 0.001`` → **significant figures** (4 sig figs); enough decimal places
          so that even the tiniest non-zero value in the column is not rounded to zero.
          Cut-off of 0.001: at 3 fixed decimals, 0.0009 rounds to 0.000, so any column
          whose smallest value is below 0.001 would lose information.
        - ``min_abs ≥ 0.001`` → **3 decimal places**; adequate for coordinates, angles,
          and CCC scores in the normal range.
    """
    _SAMPLE = 1_000  # rows checked before any full-array work
    cols: dict = {}
    for col in df.columns:
        arr = df[col].to_numpy()
        # Opt-1: integer-dtype column → nothing to test.
        if arr.dtype.kind in ("i", "u"):
            cols[col] = arr
            continue
        if arr.dtype.kind != "f":
            cols[col] = arr
            continue
        # Opt-2: sample the raw slice first — no isfinite pass yet.
        # nan % 1 is nan, nan != 0 is True, so a NaN in the sample routes the
        # column to the float path immediately, which is the safe outcome.
        sample = arr[:_SAMPLE]
        if (sample % 1 != 0).any():
            # Non-integer column confirmed without touching the full array.
            # Now one O(n) pass for min_abs (isfinite needed for correctness).
            nz = arr[np.isfinite(arr) & (arr != 0)]
            min_abs = float(np.abs(nz).min()) if len(nz) > 0 else 1.0
            if min_abs < 0.001:
                min_mag = int(np.floor(np.log10(min_abs)))
                n_dec = max(0, min(6, 3 - min_mag))
                cols[col] = np.round(arr, n_dec)
            else:
                cols[col] = np.round(arr, 3)
        else:
            # Sample is all integral — run isfinite + full check.
            finite = arr[np.isfinite(arr)]
            if len(finite) == 0 or bool(np.all(finite % 1 == 0)):
                # Keep as float if any NaN/Inf present (int64 cannot represent NaN).
                cols[col] = arr.astype(np.int64) if len(finite) == len(arr) else arr
            else:
                nz = finite[finite != 0]
                min_abs = float(np.abs(nz).min()) if len(nz) > 0 else 1.0
                if min_abs < 0.001:
                    min_mag = int(np.floor(np.log10(min_abs)))
                    n_dec = max(0, min(6, 3 - min_mag))
                    cols[col] = np.round(arr, n_dec)
                else:
                    cols[col] = np.round(arr, 3)
    return pd.DataFrame(cols, index=df.index)


def col_defs_from_df(df: pd.DataFrame) -> list[dict]:
    """Build AG Grid columnDefs from a DataFrame.  Pure."""
    col_defs = []
    for col in df.columns:
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        is_float = pd.api.types.is_float_dtype(df[col])
        col_def = {
            "field": col,
            "headerName": col,
            "headerTooltip": col,
            "filter": "agNumberColumnFilter" if is_numeric else True,
            "floatingFilter": False,
        }
        if is_numeric:
            col_def["filterParams"] = _NUMBER_FILTER_PARAMS
        if is_float:
            col_def["valueFormatter"] = {"function": "(params.value != null) ? params.value.toFixed(3) : ''"}
        col_defs.append(col_def)
    return col_defs


def get_grid_container(prefix: str, *, motl_table: bool = False) -> html.Div:
    """Container holding the grid (built once) and a hidden sink for the purge callback."""
    children: list = [
        html.Div(id=f"{prefix}-purge-sink", style={"display": "none"}),
        dcc.Store(id=f"{prefix}-slider-filters-store", data={}),
        dcc.Store(id=f"{prefix}-col-ref-store"),
        dcc.Store(id=f"{prefix}-row-count-store"),
        dcc.Store(id=f"{prefix}-rows-request-store"),
    ]
    if motl_table:
        # The two row models need a fresh grid each: changing rowModelType on a
        # mounted grid has no effect, so the motl table moves between two slots.
        children.append(html.Div(get_grid(prefix, motl_table=True), id=f"{prefix}-grid-slot"))
        children.append(html.Div(id=f"{prefix}-grid-slot-large"))
    else:
        children.append(get_grid(prefix))
    return html.Div(children, id=f"{prefix}-grid-container")


def get_grid(prefix: str, *, motl_table: bool = False, n_rows: int = 0) -> dag.AgGrid:
    """Return a static AgGrid.

    When *motl_table=True*, returns a client-side row model grid with static
    MOTL_COL_DEFS already set, or, when *n_rows* is above
    ``_MOTL_TABLE_MAX_ROWS``, an infinite-scroll grid with those columns.
    Otherwise returns the standard infinite-scroll grid with empty columnDefs.

    Used both by get_grid_container() and by unit tests that register callbacks
    without a real data load.
    """
    if motl_table and n_rows > _MOTL_TABLE_MAX_ROWS:
        return dag.AgGrid(
            id=f"{prefix}-grid",
            columnDefs=MOTL_COL_DEFS,
            rowModelType="infinite",
            dashGridOptions={**_BASE_GRID_OPTIONS, "infiniteInitialRowCount": n_rows},
            getRowId="params.data.__rowid__.toString()",
            defaultColDef=_DEFAULT_COL_DEF,
            style=_GRID_STYLE,
            className="ag-theme-balham",
        )
    if motl_table:
        return dag.AgGrid(
            id=f"{prefix}-grid",
            columnDefs=MOTL_COL_DEFS,
            rowData=[],
            dashGridOptions={
                "rowSelection": {"mode": "multiRow"},
            },
            getRowId="params.data.subtomo_id.toString()",
            defaultColDef=_DEFAULT_COL_DEF,
            style=_GRID_STYLE,
            className="ag-theme-balham",
        )
    return dag.AgGrid(
        id=f"{prefix}-grid",
        columnDefs=[],
        rowModelType="infinite",
        dashGridOptions={
            "cacheBlockSize": CACHE_BLOCK_SIZE,
            "maxBlocksInCache": 20,
        },
        # Rows carry their df index as __rowid__ (rows_response), so selectedRows
        # can name rows by it.
        getRowId="params.data.__rowid__.toString()",
        defaultColDef=_DEFAULT_COL_DEF,
        style=_GRID_STYLE,
        className="ag-theme-balham",
    )


# ── Callbacks ──────────────────────────────────────────────────────────────────


def register_tablegrid_callbacks(
    app,
    prefix: str,
    *,
    resolve_df,
    resolve_n_rows,
    tabs_id: str | None = None,
    tab_value: str | None = None,
    data_pool: bool = False,
    motl_table: bool = False,
) -> None:
    """Register grid callbacks for *prefix*.

    When *motl_table=True*, uses the client-side row model: columnDefs are
    already set at layout time (MOTL_COL_DEFS) so the _cols callback is
    skipped; a single _set_rows callback pushes all rows to rowData whenever
    the data store changes.  Above ``_MOTL_TABLE_MAX_ROWS`` rows, _set_rows
    mounts an infinite-scroll grid instead, which _rows serves block by block.

    When *motl_table=False* (default), uses the infinite scroll model: _cols
    sets columnDefs when data loads, purgeInfiniteCache fires on column changes,
    and _rows answers each getRowsRequest block.

    Parameters
    ----------
    resolve_df:
        ``(ref) -> pd.DataFrame | None`` — resolves the store reference.
    resolve_n_rows:
        Accepted for API compatibility; not used.
    tabs_id, tab_value:
        Accepted for API compatibility; not used.
    motl_table:
        When True, enables client-side row model with static MOTL_COL_DEFS.
    """

    if motl_table:
        # Client-side row model: all rows pushed once on data load; AG Grid
        # filters/sorts entirely in-browser.  Slider filters are translated to
        # filterModel inRange conditions via a clientside callback so slider
        # interaction costs zero server round-trips.
        @app.callback(
            Output(f"{prefix}-grid", "rowData"),
            Output(f"{prefix}-row-count-store", "data"),
            Output(f"{prefix}-grid-slot", "children"),
            Output(f"{prefix}-grid-slot-large", "children"),
            Output(f"{prefix}-col-ref-store", "data"),
            Input(f"{prefix}-global-data-store", "data"),
            State(f"{prefix}-grid-slot-large", "children"),
            prevent_initial_call=True,
        )
        def _set_rows(ref, large_grid):
            df = resolve_df(ref) if ref else None
            rc = None
            if df is not None:
                id_col = _pool.get_id_column(ref)
                rc = {"total": len(df), "filtered": len(df), "has_id_col": bool(id_col and id_col in df.columns)}
            if df is not None and len(df) > _MOTL_TABLE_MAX_ROWS:
                if large_grid:
                    # Same grid, new rows: the col-ref change purges its block cache.
                    return no_update, rc, no_update, no_update, {"ref": ref}
                return no_update, rc, None, get_grid(prefix, motl_table=True, n_rows=len(df)), no_update
            records = [] if df is None else _motl_precision_df(df).to_dict("records")
            if large_grid:
                grid = get_grid(prefix, motl_table=True)
                grid.rowData = records
                return no_update, rc, grid, None, no_update
            return records, rc, no_update, no_update, no_update

        # Translate slider-filters-store → AG Grid filterModel as inRange conditions.
        # Previous slider columns tracked in window._cryocat_slider_cols[prefix] so
        # that clearing a slider removes its inRange condition from the filterModel.
        app.clientside_callback(
            f"""function(sliderFilters, currentFM) {{
                var fm = Object.assign({{}}, currentFM || {{}});
                window._cryocat_slider_cols = window._cryocat_slider_cols || {{}};
                var prev = window._cryocat_slider_cols["{prefix}"] || [];
                var newCols = Object.keys(sliderFilters || {{}});
                prev.forEach(function(col) {{
                    if (newCols.indexOf(col) < 0) delete fm[col];
                }});
                window._cryocat_slider_cols["{prefix}"] = newCols;
                Object.entries(sliderFilters || {{}}).forEach(function(kv) {{
                    fm[kv[0]] = {{filterType: "number", type: "inRange",
                                  filter: kv[1][0], filterTo: kv[1][1]}};
                }});
                return fm;
            }}""",
            Output(f"{prefix}-grid", "filterModel"),
            Input(f"{prefix}-slider-filters-store", "data"),
            State(f"{prefix}-grid", "filterModel"),
            prevent_initial_call=True,
        )

        # After any filter change, ask the AG Grid API for the actual displayed row
        # count and write it back to row-count-store so the button label is correct.
        # The infinite grid of a large motl gets its count from _rows instead.
        app.clientside_callback(
            f"""
            async function(filterModel, rowCounts) {{
                var rc = rowCounts || {{}};
                if (rc.total === undefined || rc.total === null) {{
                    return window.dash_clientside.no_update;
                }}
                try {{
                    var api = await window.dash_ag_grid.getApiAsync("{prefix}-grid");
                    if (!api || api.getGridOption("rowModelType") === "infinite") {{
                        return window.dash_clientside.no_update;
                    }}
                    var count = api.getDisplayedRowCount();
                    if (count === rc.filtered) return window.dash_clientside.no_update;
                    return {{total: rc.total, filtered: count, has_id_col: !!rc.has_id_col}};
                }} catch(e) {{
                    return window.dash_clientside.no_update;
                }}
            }}
            """,
            Output(f"{prefix}-row-count-store", "data", allow_duplicate=True),
            Input(f"{prefix}-grid", "filterModel"),
            State(f"{prefix}-row-count-store", "data"),
            prevent_initial_call=True,
        )

        # Shared callbacks registered below.

    if not motl_table:
        _col_inputs = [Input(f"{prefix}-global-data-store", "data")]
        if data_pool:
            _col_inputs.append(Input(ids.DATA_POOL_REVS, "data"))

        @app.callback(
            Output(f"{prefix}-grid", "columnDefs"),
            Output(f"{prefix}-grid", "dashGridOptions"),
            Output(f"{prefix}-col-ref-store", "data"),
            *_col_inputs,
            State(f"{prefix}-col-ref-store", "data"),
            prevent_initial_call=True,
        )
        def _cols(*cb_args):
            if data_pool:
                ref, revs_data, stored = cb_args
            else:
                ref, stored = cb_args
                revs_data = {}
            stored = stored or {}
            prev_ref = stored.get("ref")
            prev_fields = stored.get("fields", [])
            prev_rev = stored.get("rev", -1)

            if ctx.triggered_id == ids.DATA_POOL_REVS:
                ref = prev_ref
                if not ref:
                    raise exceptions.PreventUpdate
                data_id = ref.get("data_id") if isinstance(ref, dict) else None
                if data_id is None:
                    raise exceptions.PreventUpdate
                live_rev = (revs_data or {}).get(data_id, 0)
                if live_rev == prev_rev:
                    raise exceptions.PreventUpdate
            else:
                if ref == prev_ref:
                    raise exceptions.PreventUpdate

            def _live_rev(r):
                did = r.get("data_id") if isinstance(r, dict) else None
                return (revs_data or {}).get(did, 0) if did else 0

            df = resolve_df(ref)
            if df is None:
                if ref is not None:
                    new_stored = {"ref": ref, "fields": [], "rev": _live_rev(ref)}
                    return (
                        [],
                        {
                            **_BASE_GRID_OPTIONS,
                            "overlayNoRowsTemplate": (
                                "<span style='padding:8px;color:var(--bs-warning,orange)'>"
                                "Table reference is stale — this can happen after a server "
                                "restart or an interrupted save. Please reload the data."
                                "</span>"
                            ),
                        },
                        new_stored,
                    )
                return no_update, no_update, {"ref": None, "fields": [], "rev": -1}
            new_cols = col_defs_from_df(df)
            new_fields = [c["field"] for c in new_cols]
            new_stored = {"ref": ref, "fields": new_fields, "rev": _live_rev(ref)}
            new_options = {**_BASE_GRID_OPTIONS, "infiniteInitialRowCount": len(df)}
            if new_fields == prev_fields:
                return no_update, no_update, new_stored
            return new_cols, new_options, new_stored

    # Infinite-model callbacks: every grid of a non-motl table, and the motl
    # table's grid above _MOTL_TABLE_MAX_ROWS rows.  A client-side grid never
    # sends getRowsRequest and is not purged.
    _purge = (
        f'window.dash_ag_grid.getApiAsync("{prefix}-grid")'
        '.then(function(a){if(a&&a.getGridOption("rowModelType")==="infinite")a.purgeInfiniteCache()});'
        "return window.dash_clientside.no_update;}"
    )
    app.clientside_callback(
        "function(c){if(c===undefined||c===null)return window.dash_clientside.no_update;" + _purge,
        Output(f"{prefix}-purge-sink", "children"),
        Input(f"{prefix}-col-ref-store", "data"),
    )

    app.clientside_callback(
        "function(f){" + _purge,
        Output(f"{prefix}-purge-sink", "children", allow_duplicate=True),
        Input(f"{prefix}-slider-filters-store", "data"),
        prevent_initial_call=True,
    )

    # Gate: passes getRowsRequest to rows-request-store only when ref is set.
    # When ref is absent, responds with empty data in-browser — no server call.
    # The gate is the only writer of rows-request-store: a second writer resetting it
    # makes Dash drop a pending _rows result, which leaves the grid loading for good.
    app.clientside_callback(
        """
        function(req, ref) {
            if (!req) return [window.dash_clientside.no_update, window.dash_clientside.no_update];
            if (!ref) return [window.dash_clientside.no_update, {"rowData": [], "rowCount": 0}];
            return [req, window.dash_clientside.no_update];
        }
        """,
        Output(f"{prefix}-rows-request-store", "data", allow_duplicate=True),
        Output(f"{prefix}-grid", "getRowsResponse", allow_duplicate=True),
        Input(f"{prefix}-grid", "getRowsRequest"),
        State(f"{prefix}-global-data-store", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output(f"{prefix}-grid", "getRowsResponse", allow_duplicate=True),
        Output(f"{prefix}-row-count-store", "data", allow_duplicate=True),
        Input(f"{prefix}-rows-request-store", "data"),
        State(f"{prefix}-global-data-store", "data"),
        State(f"{prefix}-slider-filters-store", "data"),
        prevent_initial_call=True,
    )
    def _rows(request, ref, slider_filters):
        if not ref or request is None:
            return no_update, no_update
        df = resolve_df(ref)
        if df is None:
            return no_update, no_update
        resp = rows_response(request, df, len(df), slider_filters=slider_filters)
        id_col = _pool.get_id_column(ref)
        rc = {"total": len(df), "filtered": resp["rowCount"], "has_id_col": bool(id_col and id_col in df.columns)}
        return resp, rc

    @app.callback(
        Output(f"{prefix}-selection-ids-store", "data", allow_duplicate=True),
        Input(f"{prefix}-grid", "selectedRows"),
        State(f"{prefix}-global-data-store", "data"),
        prevent_initial_call=True,
    )
    def _track_grid_selection(selected_rows, ref):
        return selection_ids(selected_rows, _pool.get_id_column(ref))

    app.clientside_callback(
        f"""
        function(n) {{
            if (!n) return window.dash_clientside.no_update;
            dash_ag_grid.getApiAsync("{prefix}-grid").then(function(api) {{
                if (api) api.selectAllFiltered();
            }});
            return window.dash_clientside.no_update;
        }}
        """,
        Output(f"{prefix}-selection-ids-store", "data", allow_duplicate=True),
        Input(f"{prefix}-select-all-btn", "n_clicks"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        f"""
        function(n) {{
            if (!n) return window.dash_clientside.no_update;
            dash_ag_grid.getApiAsync("{prefix}-grid").then(function(api) {{
                if (api) api.deselectAll();
            }});
            return window.dash_clientside.no_update;
        }}
        """,
        Output(f"{prefix}-selection-ids-store", "data", allow_duplicate=True),
        Input(f"{prefix}-clear-selection-btn", "n_clicks"),
        prevent_initial_call=True,
    )

    # Select inverse is registered once, in tableedit.register_tableedit_callbacks,
    # over every filtered row (the infinite model holds only part of them).

    @app.callback(
        Output(f"{prefix}-grid", "filterModel", allow_duplicate=True),
        Output(f"{prefix}-slider-filters-store", "data", allow_duplicate=True),
        Output({"type": f"{prefix}-filter-slider", "column": ALL}, "value", allow_duplicate=True),
        Input(f"{prefix}-clear-filters-btn", "n_clicks"),
        State({"type": f"{prefix}-filter-slider", "column": ALL}, "min"),
        State({"type": f"{prefix}-filter-slider", "column": ALL}, "max"),
        prevent_initial_call=True,
    )
    def _clear_filters(n_clicks, mins, maxs):
        if not n_clicks:
            raise exceptions.PreventUpdate
        return {}, {}, [[lo, hi] for lo, hi in zip(mins, maxs)]

    app.clientside_callback(
        """
        function(ids) {
            var empty = !ids || ids.length === 0;
            return [empty, empty];
        }
        """,
        Output(f"{prefix}-remove-rows-btn", "disabled"),
        Output(f"{prefix}-clear-selection-btn", "disabled"),
        Input(f"{prefix}-selection-ids-store", "data"),
    )

    _motl_js = "true" if motl_table else "false"
    app.clientside_callback(
        f"""
        function(filterModel, sliderFilters) {{
            var fm = filterModel || {{}};
            var sf = {_motl_js} ? {{}} : (sliderFilters || {{}});
            var hasFilter = Object.values(fm).filter(function(v) {{ return v; }}).length > 0
                          || Object.keys(sf).length > 0;
            return [!hasFilter, !hasFilter];
        }}
        """,
        Output(f"{prefix}-apply-btn", "disabled"),
        Output(f"{prefix}-clear-filters-btn", "disabled"),
        Input(f"{prefix}-grid", "filterModel"),
        Input(f"{prefix}-slider-filters-store", "data"),
    )


    app.clientside_callback(
        f"""
        function(filterModel, sliderFilters, rowCounts, ref) {{
            if (!ref) return "";
            var fm = filterModel || {{}};
            var sf = {_motl_js} ? {{}} : (sliderFilters || {{}});
            var active = Object.values(fm).filter(function(v) {{ return v; }}).length
                        + Object.keys(sf).length;
            var rc = rowCounts || {{}};
            var total = rc.total;
            if (total === undefined || total === null) {{
                return active ? (active + " active filter" + (active !== 1 ? "s" : "")) : "";
            }}
            if (active === 0) return total.toLocaleString() + " rows";
            var filtered = rc.filtered;
            if (filtered !== undefined && filtered !== null) {{
                return filtered.toLocaleString() + " rows filtered (of " + total.toLocaleString() + ")";
            }}
            return active + " active filter" + (active !== 1 ? "s" : "");
        }}
        """,
        Output(f"{prefix}-active-filter-count", "children"),
        Input(f"{prefix}-grid", "filterModel"),
        Input(f"{prefix}-slider-filters-store", "data"),
        Input(f"{prefix}-row-count-store", "data"),
        State(f"{prefix}-global-data-store", "data"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        f"""
        function(filterModel, sliderFilters, rowCounts, ref) {{
            if (!ref) return ["Create from filtered", true, {{}}];
            var rc = rowCounts || {{}};
            if (!rc.has_id_col) return ["Create from filtered", true, {{}}];
            var sf = {_motl_js} ? {{}} : (sliderFilters || {{}});
            var active = Object.values(filterModel || {{}}).filter(function(v) {{ return v; }}).length
                        + Object.keys(sf).length;
            var total = rc.total || 0;
            var filtered = (rc.filtered !== undefined && rc.filtered !== null) ? rc.filtered : total;
            var n = active ? filtered : total;
            return ["Create from filtered (" + n.toLocaleString() + ")", n === 0, {{}}];
        }}
        """,
        Output(f"{prefix}-pool-from-filtered-btn", "children"),
        Output(f"{prefix}-pool-from-filtered-btn", "disabled"),
        Output(f"{prefix}-pool-from-filtered-btn", "style"),
        Input(f"{prefix}-grid", "filterModel"),
        Input(f"{prefix}-slider-filters-store", "data"),
        Input(f"{prefix}-row-count-store", "data"),
        State(f"{prefix}-global-data-store", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output(f"{prefix}-pool-from-selected-btn", "children"),
        Output(f"{prefix}-pool-from-selected-btn", "disabled"),
        Output(f"{prefix}-pool-from-selected-btn", "style"),
        Input(f"{prefix}-selection-ids-store", "data"),
        State(f"{prefix}-global-data-store", "data"),
        prevent_initial_call=True,
    )
    def _update_selected_btn(selected_ids, ref):
        df = resolve_df(ref)
        if df is None:
            return "Create from selected", True, {}
        id_col = _pool.get_id_column(ref)
        if not id_col or id_col not in df.columns:
            return "Create from selected", True, {}
        n = len(selected_ids or [])
        return f"Create from selected ({n:,})", n == 0, {}

    @app.callback(
        Output(ids.POOL_REGISTRY, "data", allow_duplicate=True),
        Output(ids.POOL_META, "data", allow_duplicate=True),
        Output(ids.POOL_NEXT_ID, "data", allow_duplicate=True),
        Output(f"{prefix}-global-data-store", "data", allow_duplicate=True),
        Input(f"{prefix}-pool-from-filtered-btn", "n_clicks"),
        State(f"{prefix}-global-data-store", "data"),
        State(f"{prefix}-grid", "filterModel"),
        State(f"{prefix}-slider-filters-store", "data"),
        State(ids.POOL_REGISTRY, "data"),
        State(ids.POOL_META, "data"),
        State(ids.POOL_NEXT_ID, "data"),
        prevent_initial_call=True,
    )
    def _create_from_filtered(n_clicks, ref, filter_model, slider_filters, registry, pool_meta, next_id):
        if not n_clicks:
            raise exceptions.PreventUpdate
        df = resolve_df(ref)
        if df is None:
            raise exceptions.PreventUpdate
        effective_slider = {} if motl_table else (slider_filters or {})
        filtered_df = apply_filter_model(df, filter_model or {}, effective_slider)
        if filtered_df.empty:
            raise exceptions.PreventUpdate
        active_filters = sum(1 for v in (filter_model or {}).values() if v) + len(effective_slider)
        label = f"{_pool.get_entry_label(ref, registry)} {'filtered' if active_filters else 'subset'}"
        return _pool.create_pool_entry(ref, filtered_df, registry, pool_meta, next_id, label=label)

    @app.callback(
        Output(ids.POOL_REGISTRY, "data", allow_duplicate=True),
        Output(ids.POOL_META, "data", allow_duplicate=True),
        Output(ids.POOL_NEXT_ID, "data", allow_duplicate=True),
        Output(f"{prefix}-global-data-store", "data", allow_duplicate=True),
        Input(f"{prefix}-pool-from-selected-btn", "n_clicks"),
        State(f"{prefix}-selection-ids-store", "data"),
        State(f"{prefix}-global-data-store", "data"),
        State(ids.POOL_REGISTRY, "data"),
        State(ids.POOL_META, "data"),
        State(ids.POOL_NEXT_ID, "data"),
        prevent_initial_call=True,
    )
    def _create_from_selected(n_clicks, selected_ids, ref, registry, pool_meta, next_id):
        if not n_clicks or not selected_ids:
            raise exceptions.PreventUpdate
        df = resolve_df(ref)
        if df is None:
            raise exceptions.PreventUpdate
        id_col = _pool.get_id_column(ref)
        if not id_col or id_col not in df.columns:
            raise exceptions.PreventUpdate
        id_set = set(selected_ids)
        subset_df = df[df[id_col].isin(id_set)]
        if subset_df.empty:
            raise exceptions.PreventUpdate
        label = f"{_pool.get_entry_label(ref, registry)} selection"
        return _pool.create_pool_entry(ref, subset_df, registry, pool_meta, next_id, label=label)

    @app.callback(
        Output(f"{prefix}-selection-count", "children"),
        Input(f"{prefix}-selection-ids-store", "data"),
        State(f"{prefix}-global-data-store", "data"),
        prevent_initial_call=True,
    )
    def _update_selection_count(ids_list, ref):
        n_sel = len(ids_list or [])
        if n_sel == 0:
            return ""
        df = resolve_df(ref)
        if df is not None:
            total = len(df)
            if n_sel < total:
                return f"{n_sel:,} rows selected (of {total:,})"
        return f"{n_sel:,} rows selected"
