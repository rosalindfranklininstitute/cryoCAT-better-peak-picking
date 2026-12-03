"""Tests for the Surfaces page wiring: LOAD_OPS / OPERATIONS registries,
has_curvatures flag, and the surfaceview vertex-field helper.

The page itself is exercised in the live Dash app; here we cover the pure
helpers and registry interactions, per guideline §2.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from cryocat.app.suite.pages import passembly
from cryocat.app.components import surface_registry as sr
from cryocat.app.components.surfaceview import (
    _vertex_field, _mesh_traces, _build_figure, COLOR_BY_OPTIONS,
)
from cryocat.analysis.assembly import PleomorphicAssembly
from cryocat.core.surface import Mesh, OrientedPointCloud


@pytest.fixture(autouse=True)
def _reset_registry():
    sr.registry.clear()
    yield
    sr.registry.clear()


@pytest.fixture
def tiny_mesh_psurf():
    """A 4-vertex tetrahedron mesh wrapped as PleomorphicAssembly."""
    m = Mesh()
    m.vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float
    )
    m.faces = np.array(
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32
    )
    return PleomorphicAssembly(m)


# ── Registry layout ──────────────────────────────────────────────────────────

def test_load_ops_includes_vtp_loader():
    """The VTP loader moved into LOAD_OPS during the Loading/Operations split."""
    assert "mesh_vtp" in passembly.LOAD_OPS


def test_operations_includes_phase_2a_mesh_ops():
    """The 4 Phase-2a mesh-only ops are registered in OPERATIONS."""
    for op_id in ("Mesh.cleanup_mesh", "Mesh.smooth", "Mesh.compute_curvatures",
                  "Mesh.get_surface_area"):
        assert op_id in passembly.OPERATIONS, f"missing op: {op_id}"


def test_compute_curvatures_marked_field_source():
    """The op's kind drives the runtime branch that flips has_curvatures."""
    assert passembly.OPERATIONS["Mesh.compute_curvatures"]["kind"] == "field-source"


def test_surface_area_marked_scalar():
    """Scalar kind reports the result to the op status instead of the pool."""
    assert passembly.OPERATIONS["Mesh.get_surface_area"]["kind"] == "scalar"


def test_smooth_marked_inplace():
    """smooth returns None / mutates the mesh; kind reflects that."""
    assert passembly.OPERATIONS["Mesh.smooth"]["kind"] == "unary-inplace"


def test_mesh_only_helper_rejects_point_cloud(tiny_mesh_psurf):
    """The _mesh_only gate returns None for non-mesh surfaces."""
    assert passembly._mesh_only(tiny_mesh_psurf) is tiny_mesh_psurf.surface
    opc = OrientedPointCloud()
    opc.vertices = np.zeros((1, 3))
    opc.normals = np.array([[0, 0, 1.0]])
    assert passembly._mesh_only(PleomorphicAssembly(opc)) is None
    assert passembly._mesh_only(None) is None


def test_compute_curvatures_method_for_returns_none_on_point_cloud():
    """The mesh-only op binds to None when the selected surface is a cloud."""
    opc = OrientedPointCloud()
    opc.vertices = np.zeros((1, 3))
    opc.normals = np.array([[0, 0, 1.0]])
    bound = passembly.OPERATIONS["Mesh.compute_curvatures"]["method_for"](
        PleomorphicAssembly(opc)
    )
    assert bound is None


# ── has_curvatures handle flag ───────────────────────────────────────────────

def test_make_handle_no_curvatures_by_default(tiny_mesh_psurf):
    h = sr.make_handle(tiny_mesh_psurf, label="x")
    assert h["has_curvatures"] is False


def test_make_handle_flips_when_curvatures_present(tiny_mesh_psurf):
    """Populating _mean_curvature manually mimics what compute_curvatures does."""
    tiny_mesh_psurf.surface._mean_curvature = np.zeros(4)
    tiny_mesh_psurf.surface._gaussian_curvature = np.zeros(4)
    tiny_mesh_psurf.surface._principal_curvatures = np.zeros((4, 2))
    h = sr.make_handle(tiny_mesh_psurf, label="curved")
    assert h["has_curvatures"] is True


def test_make_handle_point_cloud_never_has_curvatures():
    opc = OrientedPointCloud()
    opc.vertices = np.zeros((3, 3))
    opc.normals = np.array([[0, 0, 1.0]] * 3)
    h = sr.make_handle(PleomorphicAssembly(opc), label="cloud")
    assert h["has_curvatures"] is False


# ── surfaceview color-by helpers ─────────────────────────────────────────────

def test_color_by_options_have_expected_values():
    """Field names must match plot_vtp_mesh(color_by=...) for parity."""
    values = {opt["value"] for opt in COLOR_BY_OPTIONS}
    assert {
        "none", "mean_curvature", "gaussian_curvature",
        "k1", "k2", "curvature_anisotropy", "hit_counts",
    } == values


def test_vertex_field_returns_none_without_curvatures(tiny_mesh_psurf):
    """No fields populated -> no intensity available -> None."""
    assert _vertex_field(tiny_mesh_psurf, "mean_curvature") is None


def test_vertex_field_returns_none_for_point_cloud():
    opc = OrientedPointCloud()
    opc.vertices = np.zeros((3, 3))
    opc.normals = np.array([[0, 0, 1.0]] * 3)
    assert _vertex_field(PleomorphicAssembly(opc), "mean_curvature") is None


def test_vertex_field_returns_none_when_color_by_is_none(tiny_mesh_psurf):
    tiny_mesh_psurf.surface._mean_curvature = np.arange(4, dtype=float)
    tiny_mesh_psurf.surface._principal_curvatures = np.zeros((4, 2))
    assert _vertex_field(tiny_mesh_psurf, "none") is None


def test_vertex_field_returns_mean_curvature_array(tiny_mesh_psurf):
    """mean_curvature getter is forwarded through the facade."""
    tiny_mesh_psurf.surface._mean_curvature = np.arange(4, dtype=float)
    tiny_mesh_psurf.surface._principal_curvatures = np.column_stack(
        [np.arange(4, dtype=float), np.arange(4, dtype=float) * 0.5]
    )
    tiny_mesh_psurf.surface._gaussian_curvature = (
        tiny_mesh_psurf.surface._principal_curvatures[:, 0]
        * tiny_mesh_psurf.surface._principal_curvatures[:, 1]
    )
    out = _vertex_field(tiny_mesh_psurf, "mean_curvature")
    assert out is not None
    assert out.shape == (4,)
    assert np.allclose(out, np.arange(4, dtype=float))


def test_vertex_field_k1_and_k2_pull_from_principal_curvatures(tiny_mesh_psurf):
    tiny_mesh_psurf.surface._mean_curvature = np.zeros(4)
    tiny_mesh_psurf.surface._principal_curvatures = np.column_stack(
        [np.arange(4, dtype=float), -np.arange(4, dtype=float)]
    )
    tiny_mesh_psurf.surface._gaussian_curvature = np.zeros(4)
    np.testing.assert_array_equal(
        _vertex_field(tiny_mesh_psurf, "k1"), np.arange(4, dtype=float)
    )
    np.testing.assert_array_equal(
        _vertex_field(tiny_mesh_psurf, "k2"), -np.arange(4, dtype=float)
    )


def test_vertex_field_anisotropy_equals_assembly_getter(tiny_mesh_psurf):
    tiny_mesh_psurf.surface._mean_curvature = np.zeros(4)
    tiny_mesh_psurf.surface._principal_curvatures = np.column_stack(
        [np.array([1.0, 2.0, 3.0, 0.0]), np.array([1.0, -2.0, 0.0, 0.0])]
    )
    tiny_mesh_psurf.surface._gaussian_curvature = np.zeros(4)
    out = _vertex_field(tiny_mesh_psurf, "curvature_anisotropy")
    assert out is not None
    np.testing.assert_array_equal(out, tiny_mesh_psurf.get_curvature_anisotropy())


# ── _mesh_traces intensity passthrough ───────────────────────────────────────

def test_mesh_traces_flat_color_without_intensity(tiny_mesh_psurf):
    traces, _notice = _mesh_traces(tiny_mesh_psurf, color="#abcdef", name="x", selected=True)
    assert len(traces) == 1
    assert traces[0].color == "#abcdef"
    assert traces[0].intensity is None


def test_mesh_traces_uses_intensity_when_provided(tiny_mesh_psurf):
    intensity = np.array([0.1, 0.2, 0.3, 0.4])
    traces, _notice = _mesh_traces(
        tiny_mesh_psurf, color="#abcdef", name="x", selected=True,
        intensity=intensity,
    )
    assert len(traces) == 1
    np.testing.assert_array_equal(traces[0].intensity, intensity)
    assert traces[0].intensitymode == "vertex"
    assert traces[0].cmin is not None and traces[0].cmax is not None


def test_mesh_traces_falls_back_to_flat_when_intensity_shape_mismatched(tiny_mesh_psurf):
    """Wrong-length intensity arrays must not be silently accepted."""
    traces, _notice = _mesh_traces(
        tiny_mesh_psurf, color="#abcdef", name="x", selected=False,
        intensity=np.array([0.1, 0.2]),  # mesh has 4 vertices
    )
    assert traces[0].color == "#abcdef"
    assert traces[0].intensity is None


# ── End-to-end build_figure with handles and color_by ────────────────────────

def test_build_figure_applies_color_by_only_to_selected_curvatured_mesh(tiny_mesh_psurf):
    tiny_mesh_psurf.surface._mean_curvature = np.arange(4, dtype=float)
    tiny_mesh_psurf.surface._principal_curvatures = np.zeros((4, 2))
    tiny_mesh_psurf.surface._gaussian_curvature = np.zeros(4)
    sid = sr.registry.add(tiny_mesh_psurf)
    handle = sr.make_handle(tiny_mesh_psurf, label="curved")
    fig, _notice = _build_figure(
        handles={sid: handle},
        selected_id=sid,
        gs=None,
        color_by="mean_curvature",
    )
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert trace.intensity is not None
    assert trace.intensitymode == "vertex"


def test_build_figure_skips_color_by_when_no_curvatures(tiny_mesh_psurf):
    sid = sr.registry.add(tiny_mesh_psurf)  # no curvatures populated
    handle = sr.make_handle(tiny_mesh_psurf, label="bare")
    fig, _notice = _build_figure(
        handles={sid: handle},
        selected_id=sid,
        gs=None,
        color_by="mean_curvature",
    )
    assert fig.data[0].intensity is None


# ── Phase 2b: backend signature tightenings ──────────────────────────────────

def test_extract_region_signature_drops_var_kwargs():
    """extract_region no longer takes **kwargs; preserve_curvatures is explicit."""
    sig = inspect.signature(PleomorphicAssembly.extract_region)
    assert "preserve_curvatures" in sig.parameters
    assert not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def test_extract_region_element_is_literal():
    """element annotation is the inline Literal of the three valid values."""
    sig = inspect.signature(PleomorphicAssembly.extract_region)
    ann = sig.parameters["element"].annotation
    assert "Literal" in str(ann) or "triangles" in str(ann)


def test_intersection_data_surface_seeds_is_literal():
    sig = inspect.signature(PleomorphicAssembly.intersection_data)
    assert "Literal" in str(sig.parameters["surface_seeds"].annotation)
    assert "Literal" in str(sig.parameters["surface_element"].annotation)


def test_ray_intersections_target_orientation_is_literal_or_callable():
    sig = inspect.signature(PleomorphicAssembly.ray_intersections)
    ann = str(sig.parameters["target_orientation"].annotation)
    assert "Literal" in ann
    assert "Callable" in ann


def test_extract_region_triangle_path(tiny_mesh_psurf):
    """End-to-end: extract the first triangle as a 3-vertex submesh."""
    sub = tiny_mesh_psurf.extract_region(
        np.array([0]), element="triangles"
    )
    assert sub.is_mesh
    assert len(sub.surface.faces) == 1


def test_extract_region_rejects_unknown_element(tiny_mesh_psurf):
    with pytest.raises((ValueError, TypeError)):
        tiny_mesh_psurf.extract_region(np.array([0]), element="bogus")


# ── Phase 2b: helpers ────────────────────────────────────────────────────────

from cryocat.app.suite.pages._passembly_intersect import (
    motl_from_rows,
    subset_motl_rows,
    hits_summary_dataframe,
)


def _toy_motl_rows(n=4):
    """Minimal pool-rows shape (the columns cryomotl.Motl expects)."""
    rows = []
    for i in range(n):
        rows.append({
            "score": 1.0, "geom1": 0.0, "geom2": 0.0,
            "subtomo_id": i + 1, "tomo_id": 1, "object_id": 1,
            "subtomo_mean": 0.0,
            "x": float(i), "y": 0.0, "z": 0.0,
            "shift_x": 0.0, "shift_y": 0.0, "shift_z": 0.0,
            "geom3": 0.0, "geom4": 0.0, "geom5": 0.0,
            "phi": 0.0, "psi": 0.0, "theta": 0.0,
            "class": 1,
        })
    return rows


def test_motl_from_rows_empty_raises():
    with pytest.raises(ValueError):
        motl_from_rows([])


def test_subset_motl_rows_keeps_order_and_dedupes():
    rows = _toy_motl_rows(n=5)
    out = subset_motl_rows(rows, [3, 1, 1, 3, 7])  # 7 out of range, 1 & 3 dup
    assert [r["subtomo_id"] for r in out] == [4, 2]  # order = first occurrence


def test_subset_motl_rows_empty_input_yields_empty():
    rows = _toy_motl_rows(n=3)
    assert subset_motl_rows(rows, []) == []


def test_hits_summary_dataframe_returns_region_summary_when_present():
    rs = pd.DataFrame({"region": ["a", "b"], "n_hits": [3, 7]})
    out = hits_summary_dataframe({"region_summary": rs})
    assert isinstance(out, pd.DataFrame)
    assert list(out["n_hits"]) == [3, 7]


def test_hits_summary_dataframe_falls_back_to_hits_overview():
    hits = pd.DataFrame({"distance": [1.0, 2.0, 3.0]})
    out = hits_summary_dataframe({"hits": hits, "region_summary": None})
    assert "n_hits" in out.columns
    assert int(out.iloc[0]["n_hits"]) == 3


def test_hits_summary_dataframe_no_data_returns_empty_frame():
    out = hits_summary_dataframe({})
    assert isinstance(out, pd.DataFrame)
    assert out.empty


# ── Phase 2b: result-to-store snapshot helper ─────────────────────────────────

from cryocat.app.suite.pages import passembly as ps


def test_result_to_store_serialises_dataframes_to_records():
    snap = ps._result_to_store(
        {
            "hits": pd.DataFrame({"source_id": [0, 1], "distance_nm": [0.5, 1.5]}),
            "region_summary": pd.DataFrame({"region": ["x"], "n_hits": [2]}),
            "regions": {"x": np.array([0, 1, 2])},
        },
        particle_ids_seen=[0, 1],
    )
    assert snap["hits_records"] == [
        {"source_id": 0, "distance_nm": 0.5},
        {"source_id": 1, "distance_nm": 1.5},
    ]
    assert snap["region_summary_records"][0]["n_hits"] == 2
    assert snap["regions"]["x"] == [0, 1, 2]
    assert snap["hit_source_ids"] == [0, 1]


# ── Phase 3: ParametricAssembly rename + type tightening ──────────────────────

from cryocat.analysis.assembly import ParametricAssembly
from cryocat.app.components import parametric_registry as pr


def test_parametric_surface_renames_feature_id_to_column_name():
    """Constructor + classmethods now expose column_name, not feature_id."""
    sig_init = inspect.signature(ParametricAssembly.__init__)
    sig_from_motl = inspect.signature(ParametricAssembly.from_motl)
    sig_from_csv = inspect.signature(ParametricAssembly.from_csv)
    for sig in (sig_init, sig_from_motl, sig_from_csv):
        assert "column_name" in sig.parameters
        assert "feature_id" not in sig.parameters


def test_parametric_surface_stores_column_name_attribute():
    """Instance attribute renamed from feature_id to column_name."""

    class _FakeQM:
        dict = {}

    p = ParametricAssembly(_FakeQM(), column_name="object_id")
    assert hasattr(p, "column_name")
    assert p.column_name == "object_id"
    assert not hasattr(p, "feature_id")


def test_compute_point_surface_distance_uses_store_column_name():
    sig = inspect.signature(ParametricAssembly.compute_point_surface_distance)
    assert "store_column_name" in sig.parameters
    assert "store_id" not in sig.parameters


def test_compute_normals_angle_uses_store_column_name():
    sig = inspect.signature(ParametricAssembly.compute_normals_angle)
    assert "store_column_name" in sig.parameters
    assert "store_id" not in sig.parameters


def test_surface_type_annotation_is_analytic_surface_type_name():
    """surface_type is AnalyticSurfaceTypeName = Literal['ellipsoid', 'tube']."""
    import typing
    from cryocat.analysis import assembly

    sig = inspect.signature(ParametricAssembly.from_motl)
    assert sig.parameters["surface_type"].annotation == "AnalyticSurfaceTypeName"
    assert typing.get_origin(assembly.AnalyticSurfaceTypeName) is typing.Literal
    assert typing.get_args(assembly.AnalyticSurfaceTypeName) == ("ellipsoid", "tube")


# ── Phase 3: parametric_registry ─────────────────────────────────────────────


class _StubPSurf:
    """Stand-in ParametricAssembly-like object for registry tests."""

    def __init__(self, n_surfaces=3, column_name="object_id"):
        self.column_name = column_name

        class _Q:
            dict = {(1, i): None for i in range(n_surfaces)}

        self.surfaces = _Q()


def test_make_handle_reflects_surfaces_dict():
    s = _StubPSurf(n_surfaces=7, column_name="tomo_id")
    h = pr.make_handle(s, source="csv:/tmp/x.csv")
    assert h["n_surfaces"] == 7
    assert h["column_name"] == "tomo_id"
    assert h["surface_type"] == "ellipsoid"


# ── Phase 3: page-side helpers ───────────────────────────────────────────────


def test_motl_from_pool_rows_round_trip():
    """The Motl-rebuild helper reads from the pool and returns None on miss."""
    from cryocat.app import pool
    from cryocat.core.cryomotl import Motl
    import pandas as pd
    df = pd.DataFrame([{c: 0.0 for c in Motl.motl_columns} for _ in range(3)])
    pool._payloads["m1"] = pool.PoolPayload(rows=df, extra=None)
    try:
        motl = ps._motl_from_pool_rows("m1")
        assert motl is not None
        assert len(motl.df) == 3
        # None id and missing pool entry both return None
        assert ps._motl_from_pool_rows(None) is None
        assert ps._motl_from_pool_rows("does-not-exist") is None
    finally:
        pool._payloads.pop("m1", None)


def test_parametric_ops_table_keys_and_kinds():
    """Every parametric op in OPERATIONS has the structural fields the dispatcher uses."""
    expected = {
        "param_distance", "param_assign_distance", "param_assign_intersection",
        "param_normal_angle", "param_clean_normals",
        "param_clean_radius", "param_assign_mask", "param_oversample_spherical",
        "param_write_out",
    }
    parametric_ops = {
        op_id: op for op_id, op in ps.OPERATIONS.items()
        if op.get("category") == "parametric"
    }
    assert set(parametric_ops) == expected
    for op_id, op in parametric_ops.items():
        for key in ("label", "method_name", "needs_active_fit",
                    "result_kind", "extra_pickers"):
            assert key in op, f"{op_id} missing {key}"


def test_band_assign_and_surface_oversampling_need_active_fit():
    """assign_affiliation_band_based + create_surface_oversampling run on the active fit.

    Neither takes an object motl; oversampling takes no input motl either.
    """
    assign, oversample = ps.OPERATIONS["param_assign_mask"], ps.OPERATIONS["param_oversample_spherical"]
    assert assign["method_name"] == "assign_affiliation_band_based"
    assert oversample["method_name"] == "create_surface_oversampling"
    for op in (assign, oversample):
        assert op["needs_active_fit"] is True
        assert op["extra_pickers"] == []
    assert oversample["needs_input_motl"] is False


@pytest.mark.slow
def test_passembly_page_loads_in_browser(dash_duo, suite_app, monkeypatch):
    """The Surfaces page loads, its main components render, and the console shows no errors."""
    from cryocat.app.suite.pages import passembly
    from tests.app.conftest import main_component_ids, open_suite_page

    errors = open_suite_page(dash_duo, suite_app, "surfaces", monkeypatch)
    missing = [cid for cid in main_component_ids(passembly.layout) if not dash_duo.find_elements(cid, attribute="ID")]
    assert not missing, f"components not rendered: {missing}"
    assert not errors, f"browser errors: {errors}"


# ── Operations dropdown: source types ─────────────────────────────────────────

# Every operation's label starts with the source type(s) it is for.
_SOURCE_TAGS = ("[Mesh]", "[Mesh/OPC]", "[OPC→Mesh]", "[Parametric]", "[Mesh/Parametric]")


def test_every_operation_label_names_its_source_type():
    untagged = [op["label"] for op in ps.OPERATIONS.values() if not op["label"].startswith(_SOURCE_TAGS)]
    assert not untagged, f"operations whose label names no source type: {untagged}"


def test_parametric_operations_are_labelled_parametric():
    for op_id, op in ps.OPERATIONS.items():
        if op.get("category") == "parametric":
            assert op["label"].startswith("[Parametric]"), op_id


# ── Surface oversampling: fields of the fitted surface type ───────────────────


def _fit(*surfaces):
    from cryocat.analysis.assembly import ParametricAssembly
    from cryocat.core.surface import AnalyticSurfacesM

    return ParametricAssembly(surfaces=AnalyticSurfacesM({(1, i): s for i, s in enumerate(surfaces, 1)}))


def _ellipsoid():
    from cryocat.core.surface import Ellipsoid

    eye = np.eye(3)
    return Ellipsoid(center=np.zeros(3), radii=np.array([5.0, 4.0, 3.0]), e_vec1=eye[0], e_vec2=eye[1], e_vec3=eye[2])


def _tube():
    from cryocat.core.surface import Tube

    return Tube(center=np.zeros(3), axis_direction=np.array([0.0, 0.0, 1.0]), radius=3.0, centerline_length=10.0)


def _oversampling_form_params(psurf) -> set[str]:
    """The params of the Surface oversampling form while *psurf* is the active fit."""
    import dash

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    ps.register_callbacks(app)
    render = next(
        e["callback"].__wrapped__ for e in app.callback_map.values()
        if getattr(getattr(e.get("callback"), "__wrapped__", None), "__name__", "") == "_render_op_form"
    )
    pr.registry.clear()
    pr.registry.add(psurf)
    try:
        form = render("param_oversample_spherical", None, None, {})[0]
    finally:
        pr.registry.clear()
    found: set[str] = set()

    def walk(node):
        if node is None or isinstance(node, (str, int, float)):
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                walk(child)
            return
        if isinstance(getattr(node, "id", None), dict) and "param" in node.id:
            found.add(node.id["param"])
        walk(getattr(node, "children", None))

    walk(form)
    return found


def _forwarded(params: set[str]) -> set[str]:
    return {p for p in params if p.startswith("oversample_kwargs.")}


def test_oversampling_form_shows_the_ellipsoid_fields_for_an_ellipsoid():
    assert _forwarded(_oversampling_form_params(_fit(_ellipsoid()))) == {
        "oversample_kwargs.spacing", "oversample_kwargs.angular_step", "oversample_kwargs.cap_angle",
    }


def test_oversampling_form_shows_the_tube_fields_for_a_tube():
    assert _forwarded(_oversampling_form_params(_fit(_tube()))) == {"oversample_kwargs.spacing"}


def test_oversampling_form_has_no_surface_fields_for_mixed_types():
    assert _forwarded(_oversampling_form_params(_fit(_ellipsoid(), _tube()))) == set()


# ── Particle–surface ray cast: one entry for a mesh and a parametric fit ──────

_INTERSECTION_COLUMNS = ["d1", "d2", *[f"{n}_{a}" for n in ("hit_points", "hit_points_2") for a in "xyz"]]


def _page_callback(name: str):
    """The undecorated callback *name* of the Surfaces page."""
    import dash

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    ps.register_callbacks(app)
    return next(
        e["callback"].__wrapped__ for e in app.callback_map.values()
        if getattr(getattr(e.get("callback"), "__wrapped__", None), "__name__", "") == name
    )


def _ray_cast_run(
    selected_id: str | None,
    direction: str,
    source: str | None = None,
    positions: list[list[float]] = [[0.0, 0.0, 20.0], [20.0, 20.0, 20.0]],
    mode: str = "ray",
    stores: tuple = ({}, 1, {}, {}),
) -> tuple:
    """Run the ray-cast entry on a pool motl of particles at *positions*; return the run callback's outputs.

    The particles have zero angles, so their normal is +z. By default they sit at z=20
    (its ray along -z meets a sphere of radius 5 at the origin 15 and 25 voxels away)
    and at (20, 20, 20) (a miss).  *stores* are the data-pool registry and next id,
    the result sections and the per-object results the run starts from.
    """
    dp_registry, dp_next_id, results_store, obj_results_store = stores
    from cryocat.app import pool
    from tests.app.conftest import make_motl_rows

    rows = pd.DataFrame(make_motl_rows(len(positions)))
    rows["object_id"] = 1.0
    rows[["x", "y", "z"]] = positions
    pool._payloads["m1"] = pool.PoolPayload(rows=rows, extra=None)
    return _page_callback("_run_operation")(
        1, "intersection", [], [], {selected_id: {}} if selected_id else {}, selected_id,
        None,
        "m1", direction, True, "normal",
        30.0, 0.0, 0.0,
        False, mode, source,
        None,
        {}, {}, 1,
        dp_registry, dp_next_id,
        results_store, obj_results_store,
    )


from cryocat.app.components.resultsslot import slot_df

# Outputs of the run callback: the status text, the data-pool registry and next id, the
# per-object results table and result sections.
_STATUS, _DP_REGISTRY, _DP_NEXT_ID, _OBJ_RESULTS, _SECTIONS = 4, 5, 6, 7, 8


def _ray_cast_table(selected_id: str | None, direction: str, source: str | None = None, **kwargs) -> tuple[str, list[dict]]:
    """The object the ray cast filed its results under, and its results-table records."""
    out = _ray_cast_run(selected_id, direction, source, **kwargs)
    assert isinstance(out[_OBJ_RESULTS], dict), out[_STATUS]
    (owner, slot), = out[_OBJ_RESULTS].items()
    return owner, slot_df(slot).to_dict("records")


def _sphere_mesh():
    import open3d as o3d

    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=5.0, resolution=30)
    mesh = Mesh()
    mesh.vertices = np.asarray(sphere.vertices)
    mesh.faces = np.asarray(sphere.triangles)
    return PleomorphicAssembly(mesh)


def _sphere_fit():
    from cryocat.core.surface import Ellipsoid

    eye = np.eye(3)
    return _fit(Ellipsoid(center=np.zeros(3), radii=np.full(3, 5.0), e_vec1=eye[0], e_vec2=eye[1], e_vec3=eye[2]))


def _point_cloud():
    opc = OrientedPointCloud()
    opc.vertices = np.zeros((3, 3))
    opc.normals = np.array([[0, 0, 1.0]] * 3)
    return PleomorphicAssembly(opc)


def test_ray_cast_entry_gives_the_same_intersection_columns_on_a_mesh_and_a_parametric_fit():
    # "forward" casts against the particle normal (+z) for both sources.
    mesh_id = sr.registry.add(_sphere_mesh())
    _, mesh_records = _ray_cast_table(mesh_id, "forward")

    pr.registry.clear()
    pr.registry.add(_sphere_fit())
    opc_id = sr.registry.add(_point_cloud())
    try:
        _, fit_records = _ray_cast_table(opc_id, "forward")
    finally:
        pr.registry.clear()

    def intersection_columns(records):
        return [c for c in records[0] if c in _INTERSECTION_COLUMNS + ["hit"]]

    assert intersection_columns(mesh_records) == intersection_columns(fit_records) == _INTERSECTION_COLUMNS + ["hit"]
    assert [r["hit"] for r in mesh_records] == [r["hit"] for r in fit_records] == [True, False]
    assert mesh_records[0]["d1"] == pytest.approx(15.0, abs=0.1)
    assert fit_records[0]["d1"] == pytest.approx(15.0)
    assert fit_records[0]["d2"] == pytest.approx(25.0)


def test_each_ray_cast_table_starts_with_the_shared_columns():
    mesh_id = sr.registry.add(_sphere_mesh())
    _, mesh_records = _ray_cast_table(mesh_id, "reverse")
    pr.registry.clear()
    pr.registry.add(_sphere_fit())
    try:
        _, fit_records = _ray_cast_table(None, "forward")
    finally:
        pr.registry.clear()
    for records in (mesh_records, fit_records):
        assert list(records[0])[: len(_INTERSECTION_COLUMNS)] == _INTERSECTION_COLUMNS
    assert {"primitive_ids", "primitive_normals_x"} <= set(mesh_records[0])
    assert {"subtomo_id", "object_id"} <= set(fit_records[0])


def test_ray_cast_form_asks_for_the_source_only_when_both_are_there():
    source_and_owner = _page_callback("_isect_source_and_owner")
    mesh_id = sr.registry.add(_sphere_mesh())
    pr.registry.clear()
    try:
        assert source_and_owner("intersection", mesh_id, None, None)[0] == {"display": "none"}
        pr.registry.add(_sphere_fit())
        assert source_and_owner("intersection", mesh_id, {}, None)[0] == {"display": "block"}
        assert source_and_owner("intersection", None, {}, None)[0] == {"display": "none"}
        # With both there and none picked, the run asks for the source.
        assert "Pick the source" in _ray_cast_run(mesh_id, "forward")[_STATUS]
        owner, records = _ray_cast_table(mesh_id, "forward", source="parametric")
        assert owner == pr.registry.keys()[0] and records[0]["subtomo_id"] == 1.0
    finally:
        pr.registry.clear()


def test_ray_cast_direction_starts_at_each_methods_default():
    source_and_owner = _page_callback("_isect_source_and_owner")
    mesh_id = sr.registry.add(_sphere_mesh())
    pr.registry.clear()
    pr.registry.add(_sphere_fit())
    try:
        assert source_and_owner("intersection", mesh_id, {}, "mesh")[1] == "forward"
        assert source_and_owner("intersection", mesh_id, {}, "parametric")[1] == "both"
        assert source_and_owner("intersection", None, {}, None)[1] == "both"
    finally:
        pr.registry.clear()


def test_parametric_ray_cast_with_no_surface_selected_shows_its_results():
    pr.registry.clear()
    pr.registry.add(_sphere_fit())
    try:
        fit_key = pr.registry.keys()[0]
        out = _ray_cast_run(None, "both")
        assert slot_df(out[_OBJ_RESULTS][fit_key]).iloc[0]["d1"] == pytest.approx(15.0)
        assert out[_SECTIONS][fit_key][0]["kind"] == "intersection"
        # The results panel shows the active fit's results while no surface is selected.
        assert _page_callback("_isect_source_and_owner")("intersection", None, {}, None)[2] == fit_key
    finally:
        pr.registry.clear()


def test_ray_cast_directions_give_the_same_signs_on_a_mesh_and_a_parametric_fit():
    # Above, at and below the sphere's centre, on its axis.
    positions = [[0.0, 0.0, 20.0], [0.0, 0.0, 0.0], [0.0, 0.0, -20.0]]
    mesh_id = sr.registry.add(_sphere_mesh())
    pr.registry.clear()
    pr.registry.add(_sphere_fit())
    try:
        for direction in ("forward", "reverse", "both"):
            tables = [
                pd.DataFrame(_ray_cast_table(mesh_id, direction, source, positions=positions)[1])[["d1", "d2"]].astype(float)
                for source in ("mesh", "parametric")
            ]
            mesh, fit = (np.sign(t.values) for t in tables)
            assert np.array_equal(mesh, fit, equal_nan=True), direction
            np.testing.assert_allclose(tables[0].values, tables[1].values, atol=0.1, equal_nan=True)
    finally:
        pr.registry.clear()
    # "both" counts positive against the normal: from below the sphere both crossings are behind.
    assert (fit == [[1, 1], [1, -1], [-1, -1]]).all()


def test_ray_cast_mesh_default_is_against_the_normal():
    assert ps._DIRECTION_DEFAULTS["mesh"] == "forward"
    mesh_id = sr.registry.add(_sphere_mesh())
    _, records = _ray_cast_table(mesh_id, ps._DIRECTION_DEFAULTS["mesh"])
    # The particle at z=20 has its normal along +z; its ray goes down to the top of the sphere.
    assert records[0]["hit_points_z"] == pytest.approx(5.0, abs=0.05)


def test_refusals_show_in_the_status_line_and_leave_the_registry_unchanged():
    from dash import no_update

    run = _page_callback("_run_operation")
    no_op = run(1, None, [], [], {}, None, None, None, "forward", True, "normal",
                None, 0.0, 0.0, False, "ray", None, None, {}, {}, 1, {}, 1, {}, {})
    no_source = _ray_cast_run(None, "forward")
    for out, text in ((no_op, "Pick an operation first."), (no_source, "Select a mesh surface or load a parametric fit first.")):
        assert len(out) == 9
        assert out[_STATUS] == text
        assert all(value is no_update for i, value in enumerate(out) if i != _STATUS)


# ── Results are kept and passed on in full ────────────────────────────────────

_N_LARGE = 500


@pytest.fixture
def large_fit_result():
    """A ray cast of 500 particles on the parametric fit, all of them hitting the sphere from z=20.

    Yields the run callback's outputs and the results slot filed under the active fit.
    """
    rng = np.random.default_rng(0)
    positions = [[x, y, 20.0] for x, y in rng.uniform(-3, 3, (_N_LARGE, 2))]
    pr.registry.clear()
    pr.registry.add(_sphere_fit())
    try:
        out = _ray_cast_run(None, "forward", positions=positions)
        yield out, out[_OBJ_RESULTS][pr.registry.keys()[0]]
    finally:
        pr.registry.clear()


def test_ray_cast_result_is_one_data_pool_entry_with_all_rows(large_fit_result):
    from cryocat.app import datapool

    out, slot = large_fit_result
    assert out[_DP_REGISTRY][slot["data_id"]]["n_rows"] == _N_LARGE
    assert len(datapool._payloads[slot["data_id"]]) == _N_LARGE
    assert slot_df(slot)["hit"].all()

    mesh_id = sr.registry.add(_sphere_mesh())
    mesh_out = _ray_cast_run(mesh_id, "forward", source="mesh", positions=[[0.0, 0.0, 20.0]] * _N_LARGE)
    mesh_slot = mesh_out[_OBJ_RESULTS][mesh_id]
    assert mesh_out[_DP_REGISTRY][mesh_slot["data_id"]]["n_rows"] == _N_LARGE
    assert len(slot_df(mesh_slot)) == _N_LARGE


def test_save_csv_writes_all_rows(large_fit_result, tmp_path):
    import dash

    _, slot = large_fit_result
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    ps.register_callbacks(app)
    save = next(
        e["callback"].__wrapped__ for key, e in app.callback_map.items()
        if "surfaces-df-slot-csv-status-label" in key
    )
    path = tmp_path / "results.csv"
    save(1, str(path), slot)
    assert len(pd.read_csv(path)) == _N_LARGE


def test_send_to_editor_gets_all_rows(large_fit_result):
    from cryocat.app import datapool

    out, slot = large_fit_result
    registry, _, status = _page_callback("_send_to_editor")(1, slot, "sent", out[_DP_REGISTRY], out[_DP_NEXT_ID])
    (sent_id,) = set(registry) - set(out[_DP_REGISTRY])
    assert registry[sent_id]["label"] == "sent" and registry[sent_id]["n_rows"] == _N_LARGE
    assert len(datapool._payloads[sent_id]) == _N_LARGE
    assert sent_id in status


def test_table_to_motl_writes_into_every_particle(large_fit_result):
    from contextvars import copy_context
    from dash._callback_context import context_value
    from dash._utils import AttributeDict
    from cryocat.app import pool

    _, slot = large_fit_result
    act = _page_callback("_act")
    registry = {"m1": {"label": "m1"}}

    def write():
        context_value.set(AttributeDict(triggered_inputs=[{"prop_id": "surfaces-ttm-ttm-write-btn.n_clicks", "value": 1}]))
        return act(
            1, None, "m1",
            ["d1"], ["geom1"],
            "all", None, "subtomo_id", "subtomo_id", "NaN",
            slot,
            registry, {}, 1,
        )

    status = copy_context().run(write)[0]
    written = pool.get_rows("m1").set_index("subtomo_id")["geom1"]
    expected = slot_df(slot).set_index("subtomo_id")["d1"]
    assert len(written) == _N_LARGE and written.notna().all(), status
    np.testing.assert_allclose(written.loc[expected.index].to_numpy(), expected.to_numpy(), err_msg=status)


def test_results_table_shows_rows_beyond_200(large_fit_result):
    _, slot = large_fit_result
    header, table = _page_callback("_update_display")(slot)
    body = table.children.children[1]
    assert len(body.children) == _N_LARGE
    assert header.children.endswith(f"{_N_LARGE} rows")


def test_a_rerun_replaces_its_own_entry_and_another_operation_adds_its_own():
    mesh_id = sr.registry.add(_sphere_mesh())

    def run(mode, stores):
        out = _ray_cast_run(mesh_id, "forward", mode=mode, stores=stores)
        return out, (out[_DP_REGISTRY], out[_DP_NEXT_ID], out[_SECTIONS], out[_OBJ_RESULTS])

    first, stores = run("ray", ({}, 1, {}, {}))
    (ray_id,) = first[_DP_REGISTRY]
    rerun, stores = run("ray", stores)
    assert set(rerun[_DP_REGISTRY]) == {ray_id}
    assert rerun[_OBJ_RESULTS][mesh_id]["data_id"] == ray_id
    closest, stores = run("distance", stores)
    (closest_id,) = set(closest[_DP_REGISTRY]) - {ray_id}
    assert closest[_OBJ_RESULTS][mesh_id]["data_id"] == closest_id
    again, _ = run("ray", stores)
    assert set(again[_DP_REGISTRY]) == {ray_id, closest_id}
    # Both are bound in the console under the session script's name, results_surf.
    from cryocat.app.console.execute import _CONSOLE_LOCALS
    assert "results_surf" in _CONSOLE_LOCALS


# ── Workflow: load the cropped membrane, ray cast, save; then a parametric fit ─


@pytest.mark.slow
def test_membrane_ray_cast_results_and_parametric_fit_in_browser(dash_duo, suite_app, monkeypatch, tmp_path):
    """Load coat 67's cropped membrane with its pixel size and ray cast coat 67's triskelia against it.

    The results table shows every particle, with distances, and Save CSV writes every row to the chosen file.
    Then a parametric fit of the same particles is loaded and the ray cast runs on it once
    the source is picked.
    """
    from pathlib import Path

    from cryocat.app import pool
    from cryocat.core import cryomotl
    from tests.app.conftest import (
        choose, click, component_props, element_text, export_and_replay, form_field_id, navigate, open_suite_page,
        set_props, wait_for,
    )

    import cryocat.app.provenance as prov
    from cryocat.app import session

    # A fresh session, so the exported script holds this workflow only.
    session.close_session()
    prov.clear()
    session.start_session(log_dir=tmp_path)

    clathrin = Path(__file__).resolve().parents[1] / "test_data" / "assembly" / "clathrin"
    blocks = cryomotl.Motl.load(str(clathrin / "triskelion.em")).df
    coat = blocks[blocks["object_id"] == 67].reset_index(drop=True)
    motl_path = tmp_path / "coat_67.em"
    cryomotl.Motl(coat).write_out(str(motl_path))

    open_suite_page(dash_duo, suite_app, "editor", monkeypatch)
    motls_before = set(pool._payloads)
    set_props(dash_duo, {"type": "path-input", "owner": "me-load-motl-path"}, value=str(motl_path))
    click(dash_duo, "me-load-motl-load-btn")
    (motl_id,) = wait_for(lambda: set(pool._payloads) - motls_before - {"dp-view"}, message="the motl never loaded")

    navigate(dash_duo, "surfaces")
    choose(dash_duo, "surfaces-load-select", "mesh_vtp")
    set_props(dash_duo, form_field_id(dash_duo, "surfaces-load-param", "input_path"),
              value=str(clathrin / "seg_obj_67.0_cropped.vtp"))
    set_props(dash_duo, "surfaces-load-pixel-size", value=0.784)
    click(dash_duo, "surfaces-load-run-btn")
    wait_for(lambda: "Pixel size set to 0.784" in element_text(dash_duo, "surfaces-load-status"),
             message=f"mesh not loaded: {element_text(dash_duo, 'surfaces-load-status')!r}")

    # Ray cast with the default settings.
    choose(dash_duo, "surfaces-op-select", "intersection")
    choose(dash_duo, "surfaces-isect-motl-motl-select", motl_id)
    click(dash_duo, "surfaces-op-run-btn")
    wait_for(lambda: "Cast" in element_text(dash_duo, "surfaces-op-status"),
             message=f"ray cast did not run: {element_text(dash_duo, 'surfaces-op-status')!r}")

    def table_rows():
        return dash_duo.driver.execute_script(
            "var t = document.querySelector('#surfaces-df-slot-display tbody');"
            "return t ? Array.from(t.rows).map(r => Array.from(r.cells).map(c => c.innerText)) : [];"
        )

    def header():
        return dash_duo.driver.execute_script(
            "return Array.from(document.querySelectorAll('#surfaces-df-slot-display th')).map(c => c.innerText);"
        )

    rows = wait_for(lambda: (lambda r: r if len(r) == len(coat) else None)(table_rows()),
                    message="the results table does not show every particle")
    d1 = header().index("d1")
    distances = [r[d1] for r in rows if r[d1] not in ("", "nan", "NaN")]
    assert distances, "no particle has a distance"

    # Save CSV: every row is written to the folder and file name chosen in the save dialog.
    csv_path = tmp_path / "chosen" / "results.csv"
    csv_path.parent.mkdir()
    click(dash_duo, "surfaces-df-slot-save-csv-btn")
    set_props(dash_duo, {"type": "path-input", "owner": "surfaces-df-slot-csv-path"}, value=str(csv_path))
    click(dash_duo, "surfaces-df-slot-csv-save-btn")
    wait_for(csv_path.exists,
             message=f"Save CSV wrote nothing: {element_text(dash_duo, 'surfaces-df-slot-csv-status-label')!r}")
    import pandas as pd
    (saved,) = wait_for(lambda: (lambda d: (d,) if len(d) == len(coat) else None)(pd.read_csv(csv_path)),
                        message="the saved file does not hold every row")
    assert "d1" in saved.columns

    # A parametric fit of the same particles; with the mesh selected too, the ray cast asks for the source.
    choose(dash_duo, "surfaces-load-select", "param_motl")
    choose(dash_duo, "surfaces-load-motl-motl-select", motl_id)
    set_props(dash_duo, "surfaces-load-mode", value="add")
    click(dash_duo, "surfaces-load-run-btn")
    wait_for(lambda: component_props(dash_duo, "parametric-active").get("data"),
             message=f"no parametric fit: {element_text(dash_duo, 'surfaces-load-status')!r}")
    wait_for(lambda: dash_duo.driver.execute_script(
        "var e = document.getElementById('surfaces-isect-source-row'); return e && getComputedStyle(e).display !== 'none';"),
        message="the ray cast never asked for the source")
    choose(dash_duo, "surfaces-isect-source", "parametric")
    click(dash_duo, "surfaces-op-run-btn")
    wait_for(lambda: "parametric fit" in element_text(dash_duo, "surfaces-op-status"),
             message=f"ray cast on the fit did not run: {element_text(dash_duo, 'surfaces-op-status')!r}")
    fit_rows = wait_for(lambda: (lambda r: r if len(r) == len(coat) else None)(table_rows()),
                        message="the fit's results table does not show every particle")
    assert header()[:2] == ["d1", "d2"] and fit_rows

    # Replay: the exported session script loads the mesh with the same pixel size.
    import os, subprocess, sys
    script = tmp_path / "session.py"
    export_and_replay(dash_duo, [], script)
    (line,) = [l for l in script.read_text(encoding="utf-8").splitlines() if ".pixel_size = " in l]
    mesh_var = line.split(".pixel_size")[0].strip()
    repo = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        [sys.executable, "-c", f"exec(open({str(script)!r}, encoding='utf-8').read()); print(repr({mesh_var}.pixel_size))"],
        cwd=str(tmp_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(repo)},
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == "0.784"
    session.close_session()
