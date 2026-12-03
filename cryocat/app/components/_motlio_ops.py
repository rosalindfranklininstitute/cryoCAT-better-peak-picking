"""Pure-function helpers for loading and saving motls in the motl editor.

Phase 10 (Z5): dcc.Upload and base64/tempfile helpers removed; files are
loaded directly from server-side paths.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from cryocat.core.cryomotl import Motl, motl_extra_table, motl_read_parameters, relion_version_to_type
from cryocat.app.apputils import RELION_WRITE_OPTICS_DEFAULT


# ── Motl load ─────────────────────────────────────────────────────────────────

def load_motl_from_path(
    path: str,
    motl_type: str,
    rln_version: float | None,
    rln_pixelsize: float | None,
    rln_binning: float | None,
    rln_tomoformat: str | None,
    rln_subtomoformat: str | None,
    rln_tomos: str | None,
) -> tuple:
    """Load a Motl from a server-side *path*.

    Returns (table_data, extra_data, relion_optics, relion_tomos, motl_type, relion_params);
    *table_data* is the motl's DataFrame and *relion_tomos* the tomogram table of a
    RELION 5 motl (or ``None``); the others are JSON-ready.

    For Relion 5 the tomogram STAR content (``rln_tomos``) is still supplied
    as a string from the tomos-store and written to a temp file, because
    ``Motl.load`` requires a file path for ``input_tomograms``.
    """
    from cryocat.app.components.filesystem import resolve_input

    resolved, err = resolve_input(path)
    if err:
        raise ValueError(f"Cannot resolve path {path!r}: {err}")

    extra_data = None
    relion_optics = None
    relion_tomos_out = None
    relion_params = None

    if motl_type != "relion":
        motl = Motl.load(resolved, motl_type)
        table = motl_extra_table(motl)
        if table is not None:
            extra_data = table.to_dict("records")
    else:
        actual_type = relion_version_to_type(rln_version) if rln_version else "relion"
        # Pass each set value the reader of this Relion type takes (see motl_read_parameters).
        accepted = motl_read_parameters(actual_type)
        rln_kwargs = {
            kw: val
            for kw, val in (
                ("version", rln_version),
                ("pixel_size", rln_pixelsize),
                ("binning", rln_binning),
                ("tomo_format", rln_tomoformat),
                ("subtomo_format", rln_subtomoformat),
            )
            if val and kw in accepted
        }

        tomo_tmp_path = None
        if "input_tomograms" in accepted and rln_tomos:
            suffix = os.path.splitext(resolved)[-1] or ".star"
            tomo_tmp = tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix, mode="w", encoding="utf-8", newline="\n"
            )
            tomo_tmp.write(rln_tomos)
            tomo_tmp.close()
            tomo_tmp_path = tomo_tmp.name
            rln_kwargs["input_tomograms"] = tomo_tmp_path

        try:
            motl = Motl.load(resolved, actual_type, **rln_kwargs)
        finally:
            if tomo_tmp_path and os.path.exists(tomo_tmp_path):
                os.remove(tomo_tmp_path)

        motl_type = actual_type
        extra_data = motl_extra_table(motl).to_dict("records")
        relion_optics = motl.optics_data.to_dict("records") if motl.optics_data is not None else None

        if actual_type in ("relion5", "relion5_1") and hasattr(motl, "tomo_df"):
            relion_tomos_out = motl.tomo_df

        relion_params = {
            "version": rln_version,
            "pixel_size": np.asarray(getattr(motl, "pixel_size", None)).tolist(),
            "binning": np.asarray(getattr(motl, "binning", None)).tolist(),
            "tomo_format": rln_tomoformat or "",
            "subtomo_format": rln_subtomoformat or "",
        }
    table_data = motl.df.fillna(0.0)
    return table_data, extra_data, relion_optics, relion_tomos_out, motl_type, relion_params


# ── Motl save helpers ─────────────────────────────────────────────────────────

def validate_save(motl_type: str, path: str, rln_kwargs: dict) -> list[str]:
    """Return user-visible validation messages; empty list means OK.

    Checks that are now done UP FRONT instead of failing half-way through save.
    """
    msgs: list[str] = []
    if not path:
        msgs.append("Specify an output filename.")
    if not motl_type:
        msgs.append("Select an output type.")
    if motl_type == "relion":
        version = rln_kwargs.get("rln_version")
        if version == 5.0 and not rln_kwargs.get("rln_tomos"):
            msgs.append("Relion 5.0 save requires a tomogram file.")
    return msgs


def save_kwargs_from_store(rln_state: dict | None, rln_tomos_orig) -> dict:
    """Assemble save_motl kwargs from the rln-value store and inherited tomos.

    *rln_tomos_orig* is the id of the motl whose tomogram table is inherited
    (see :func:`cryocat.app.pool.get_tomos`), or ``None``.
    """
    from cryocat.app.pool import get_tomos

    rln = rln_state or {}
    if isinstance(rln_tomos_orig, str):
        tomos = get_tomos(rln_tomos_orig)
        rln_tomos_orig = tomos.to_dict("records") if tomos is not None else None
    return {
        "rln_tomos": rln.get("tomos") or rln_tomos_orig,
        "rln_binning": rln.get("binning"),
        "rln_pixel_size": rln.get("pixel_size"),
        "rln_tomo_format": rln.get("tomo_format"),
        "rln_subtomo_format": rln.get("subtomo_format"),
        "rln_version": rln.get("version"),
        "rln_use_original": rln.get("use_original", False),
        "rln_write_optics": rln.get("write_optics", RELION_WRITE_OPTICS_DEFAULT),
    }


def load_kwargs_from_store(rln_value: dict | None) -> dict:
    """Unpack rln-value store into load_motl_from_path keyword args."""
    rln = rln_value or {}
    return {
        "rln_version": rln.get("version"),
        "rln_pixelsize": rln.get("pixel_size"),
        "rln_binning": rln.get("binning"),
        "rln_tomoformat": rln.get("tomo_format"),
        "rln_subtomoformat": rln.get("subtomo_format"),
    }
