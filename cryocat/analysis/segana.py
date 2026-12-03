"""Analysis of particles against segmented objects (label maps)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from cryocat.core import cryomask
from cryocat.core import cryomotl
from cryocat.core.cryomotl import MotlSource
from cryocat.utils import geom
from cryocat.utils import imageutils
from cryocat.utils import ioutils
from cryocat._types import MapSource, MotlColumn, PathOrStr, TomoDimensions
from cryocat.utils.classutils import cli_exposed


@cli_exposed()
def label_distances(
    input_motl: MotlSource,
    tomo_list: TomoDimensions,
    tomo_masks: MapSource | list[MapSource],
    mode: Literal["projected", "intersection"] = "projected",
    labels: list[int] | None = None,
    max_distance: float | None = None,
    direction: Literal["forward", "reverse", "both"] = "both",
    pixel_size: float | None = None,
    output_path: PathOrStr | None = None,
    tomo_id_column: MotlColumn = "tomo_id",
) -> pd.DataFrame:
    """Distance from every particle to every labeled object of its tomogram.

    The motl and the label maps are in the same frame and size; motl coordinates start at 1, array indices at 0
    (see :meth:`cryocat.core.cryomotl.Motl.get_map_values`). Both modes measure to the surface of the object: the
    exposed voxel faces of the label (:func:`cryocat.utils.imageutils.label_boundary_faces`). A particle inside a
    label gets a negative distance in both modes; whether it is inside is read at its voxel through
    :meth:`~cryocat.core.cryomotl.Motl.get_map_values`.

    Parameters
    ----------
    input_motl : MotlSource
        Particles, from any number of tomograms.
    tomo_list : TomoDimensions
        Tomogram indices specifying the label maps provided. See :func:`cryocat.utils.ioutils.tlt_load` for more
        information on formatting.
    tomo_masks : MapSource or list of MapSource
        A label map, or a list of them, as ndarrays or paths to map files. If a single map is given (instead of a
        list) it is used for all tomograms in ``tomo_list``. Each is read with
        :func:`cryocat.core.cryomask.read_label_map`, without binarizing; label 0 is background.
    mode : {'projected', 'intersection'}, default='projected'
        ``'projected'``: the distance from the particle to the nearest point of each label's surface, negative
        when the particle lies inside that label.
        ``'intersection'``: the distance along a ray from the particle to where it first enters each label; when
        the particle lies inside the label, minus the distance to where the ray leaves it. The ray visits every
        voxel it passes through (:func:`cryocat.utils.geom.voxel_traversal`) and ends at ``max_distance`` or
        where it leaves the volume.
    labels : list of int, optional
        Labels to measure to. Defaults to None (every label of the map).
    max_distance : float, optional
        In voxels, also when ``pixel_size`` is given: pairs farther apart than this are left out. Defaults to
        None (no cap).
    direction : {'forward', 'reverse', 'both'}, default='both'
        Used by ``'intersection'`` only; the convention of
        :meth:`cryocat.analysis.assembly.ParametricAssembly.compute_intersection`. ``'forward'`` casts the ray
        against the particle normal (:func:`cryocat.utils.geom.euler_angles_to_normals`) and ``'reverse'`` along
        it, each with positive distances outside the label; ``'both'`` casts both ways with distances positive
        against the normal: ``d1`` for the forward ray and ``d2``, negative, for the reverse one. Inside the
        label every side is negative. So with ``'both'``: a negative ``d2`` is an ordinary hit behind the
        particle, and a negative ``d1`` means the particle is inside the label (its ``d2`` is then negative too).
    pixel_size : float, optional
        When given, the distances are in physical units (voxels times ``pixel_size``); hit points stay in voxels.
        Defaults to None (distances in voxels).
    output_path : PathOrStr, optional
        Path to write the table to as CSV. Defaults to None (not written).
    tomo_id_column : MotlColumn, default='tomo_id'
        Column holding the tomogram number the entries of ``tomo_list`` refer to.

    Returns
    -------
    pandas.DataFrame
        One row per particle and label: ``subtomo_id``, ``tomo_id_column``, ``label``, then for ``'projected'``
        ``distance`` and the nearest surface point ``hit_points_x/y/z``; for ``'intersection'`` ``d1`` and the
        point where the ray enters (or, inside, leaves) the label ``hit_points_x/y/z``, and with ``'both'`` also
        ``d2`` and ``hit_points_2_x/y/z``, as in ``compute_intersection``. Points are in motl coordinates. A side
        that does not reach the label is NaN; a pair reached on no side is left out.

    Raises
    ------
    ValueError
        If ``mode`` or ``direction`` is unknown, or if the number of tomograms does not match the number of label
        maps when ``tomo_masks`` is a list.
    """
    motl = cryomotl.Motl.load(input_motl)
    table = _distance_table(motl, tomo_list, tomo_masks, mode, labels, max_distance, direction, tomo_id_column)
    table = table.drop(columns="row")
    if pixel_size is not None:
        distance_columns = [c for c in ("distance", "d1", "d2") if c in table.columns]
        table[distance_columns] = table[distance_columns] * pixel_size

    if output_path is not None:
        table.to_csv(output_path, index=False)

    return table


@cli_exposed(hide=("output_path",), output="motl")
def assign_affiliation(
    input_motl: MotlSource,
    tomo_list: TomoDimensions,
    tomo_masks: MapSource | list[MapSource],
    mode: Literal["projected", "intersection"] = "projected",
    labels: list[int] | None = None,
    max_distance: float | None = None,
    direction: Literal["forward", "reverse", "both"] = "both",
    pixel_size: float | None = None,
    label_column: MotlColumn = "object_id",
    distance_column: MotlColumn | None = None,
    unassigned_value: float | None = None,
    tie_tolerance: float = 0.0,
    output_path: PathOrStr | None = None,
    tomo_id_column: MotlColumn = "tomo_id",
) -> cryomotl.Motl:
    """Assign each particle the label of the object it belongs to: the label at the smallest distance.

    The distances are those of :func:`label_distances`, which takes the same ``tomo_list``, ``tomo_masks``,
    ``mode``, ``labels``, ``max_distance``, ``direction``, ``pixel_size`` and ``tomo_id_column``. A negative
    distance (the particle is inside the label) wins. With ``direction='both'`` a side counts by its absolute
    distance, because a negative ``d2`` is an ordinary hit behind the particle; the particle is inside the label
    only when ``d1`` is negative.

    A particle whose distances to several labels are within ``tie_tolerance`` of its smallest one is kept once
    per such label, so it appears more than once in the returned motl; these particles and their labels are
    printed. Per tomogram, the numbers of assigned and unassigned particles are printed.

    Parameters
    ----------
    input_motl : MotlSource
        Particles, from any number of tomograms.
    tomo_list : TomoDimensions
        See :func:`label_distances`.
    tomo_masks : MapSource or list of MapSource
        See :func:`label_distances`.
    mode : {'projected', 'intersection'}, default='projected'
        See :func:`label_distances`.
    labels : list of int, optional
        See :func:`label_distances`.
    max_distance : float, optional
        In voxels: a particle with no label this close is unassigned. Defaults to None (no cap).
    direction : {'forward', 'reverse', 'both'}, default='both'
        See :func:`label_distances`; a particle whose rays reach no label is unassigned.
    pixel_size : float, optional
        Scales the distance written into ``distance_column``. Defaults to None (voxels).
    label_column : MotlColumn, default='object_id'
        Column that receives the label.
    distance_column : MotlColumn, optional
        Column that receives the distance to the label: negative inside, otherwise the absolute distance of the
        nearer side. Defaults to None (not written).
    unassigned_value : float, optional
        Written into ``label_column`` for the particles with no label, as for
        :meth:`cryocat.analysis.assembly.ParametricAssembly.assign_affiliation_distance_based`. Defaults to None,
        written as NaN.
    tie_tolerance : float, default=0.0
        In voxels, like ``max_distance``, also when ``pixel_size`` is given: every label whose distance is at
        most this much larger than the smallest one counts as tied. Defaults to 0.0 (only exactly equal
        distances tie).
    output_path : PathOrStr, optional
        Path to save the result. Defaults to None (not written).
    tomo_id_column : MotlColumn, default='tomo_id'
        Column holding the tomogram number the entries of ``tomo_list`` refer to.

    Returns
    -------
    Motl
        The particles with their labels, in their original order; a tied particle once per label.
    """
    motl = cryomotl.Motl.load(input_motl)
    motl.df = motl.df.reset_index(drop=True)
    table = _distance_table(motl, tomo_list, tomo_masks, mode, labels, max_distance, direction, tomo_id_column)

    if mode == "projected":
        table["key"] = table["distance"]
    elif direction != "both":
        table["key"] = table["d1"]
    else:
        nearer = np.fmin(table["d1"].abs(), table["d2"].abs())
        table["key"] = np.where(table["d1"] < 0, table["d1"], nearer)

    winners = table[table["key"] <= table.groupby("row")["key"].transform("min") + tie_tolerance]
    winners = winners.sort_values(["row", "label"], kind="stable")

    tied = winners.groupby("row")["label"].agg(tuple)
    tied = tied[tied.map(len) > 1]
    if not tied.empty:
        groups = tied.value_counts()
        listed = ", ".join(f"{list(group)}: {count}" for group, count in groups.items())
        print(f"{len(tied)} particles are tied between labels, kept once per label: {listed}")

    assigned = motl.df.iloc[winners["row"].to_numpy()].copy()
    assigned[label_column] = winners["label"].to_numpy()
    unassigned_rows = np.setdiff1d(np.arange(len(motl.df)), winners["row"].to_numpy())
    unassigned = motl.df.iloc[unassigned_rows].copy()
    unassigned[label_column] = np.nan if unassigned_value is None else unassigned_value
    if distance_column is not None:
        scale = 1.0 if pixel_size is None else pixel_size
        assigned[distance_column] = winners["key"].to_numpy() * scale
        unassigned[distance_column] = np.nan

    order = np.concatenate([winners["row"].to_numpy(), unassigned_rows])
    result_df = pd.concat([assigned, unassigned], ignore_index=True).iloc[np.argsort(order, kind="stable")]
    result = cryomotl.Motl(result_df.reset_index(drop=True))

    is_assigned = motl.df.index.isin(winners["row"])
    for t in motl.get_unique_values(column_name=tomo_id_column):
        in_tomo = (motl.df[tomo_id_column] == t).to_numpy()
        print(
            f"Tomogram #{ioutils.format_id(t)}: {np.sum(in_tomo & is_assigned)} particles assigned, "
            f"{np.sum(in_tomo & ~is_assigned)} unassigned"
        )

    if output_path is not None:
        result.write_out(output_path)

    return result


@cli_exposed()
def object_label_report(
    input_motl: MotlSource,
    label_column: MotlColumn,
    object_column: MotlColumn = "object_id",
    unassigned_value: float | None = None,
    objects_output_path: PathOrStr | None = None,
    pairs_output_path: PathOrStr | None = None,
    tomo_id_column: MotlColumn = "tomo_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the objects of a motl with the labels its particles were assigned (see :func:`assign_affiliation`).

    Per tomogram and object, the labels its particles have and how many particles have each; and every pair of
    labels shared by the particles of one object, which are candidates for :func:`cryocat.core.cryomask.merge_labels`.
    Particles whose label is ``unassigned_value`` are counted per object in ``n_unassigned``, not under a label.
    A particle kept once per label by :func:`assign_affiliation` counts once for each.

    Parameters
    ----------
    input_motl : MotlSource
        Particles with an object and a label each.
    label_column : MotlColumn
        Column holding the label of each particle.
    object_column : MotlColumn, default='object_id'
        Column holding the object of each particle.
    unassigned_value : float, optional
        Label value of the unassigned particles. Defaults to None (NaN).
    objects_output_path : PathOrStr, optional
        Path to write the per-object table to as CSV. Defaults to None (not written).
    pairs_output_path : PathOrStr, optional
        Path to write the table of label pairs to as CSV. Defaults to None (not written).
    tomo_id_column : MotlColumn, default='tomo_id'
        Column holding the tomogram of each particle.

    Returns
    -------
    objects : pandas.DataFrame
        One row per tomogram, object and label: ``tomo_id_column``, ``object_column``, ``label``,
        ``n_particles``, ``is_main``, True for the label most of the object's particles have (for each of them
        when several have as many), and ``n_unassigned``, the object's particles without a label, repeated on
        each of its rows. An object none of whose particles has a label has one row, with ``label`` NaN,
        ``n_particles`` 0 and ``is_main`` False. Sorted by object, then by count, largest first.
    pairs : pandas.DataFrame
        One row per tomogram, object and pair of labels its particles share: ``tomo_id_column``,
        ``object_column``, ``label_1``, ``label_2`` (``label_1 < label_2``), ``n_particles_1``, ``n_particles_2``.
    """
    motl = cryomotl.Motl.load(input_motl)
    df = motl.df[[tomo_id_column, object_column, label_column]].rename(columns={label_column: "label"})
    no_label = df["label"].isna() if unassigned_value is None else df["label"] == unassigned_value
    keys = [tomo_id_column, object_column]
    unassigned_counts = df[no_label].groupby(keys).size().rename("n_unassigned").reset_index()
    df = df[~no_label]

    objects = df.groupby([*keys, "label"]).size().reset_index(name="n_particles")
    objects["is_main"] = objects["n_particles"] == objects.groupby(keys)["n_particles"].transform("max")

    pairs = objects[[*keys, "label", "n_particles"]].merge(
        objects[[*keys, "label", "n_particles"]], on=keys, suffixes=("_1", "_2")
    )
    pairs = pairs[pairs["label_1"] < pairs["label_2"]].sort_values([*keys, "label_1", "label_2"])
    pairs = pairs[[*keys, "label_1", "label_2", "n_particles_1", "n_particles_2"]].reset_index(drop=True)

    objects = objects.merge(unassigned_counts, on=keys, how="outer")
    objects["n_particles"] = objects["n_particles"].fillna(0).astype(int)
    objects["is_main"] = objects["is_main"].fillna(False).astype(bool)
    objects["n_unassigned"] = objects["n_unassigned"].fillna(0).astype(int)
    objects = objects.sort_values([*keys, "n_particles", "label"], ascending=[True, True, False, True])
    objects = objects.reset_index(drop=True)

    n_objects = len(objects.groupby(keys))
    n_shared = len(pairs.groupby(keys)) if not pairs.empty else 0
    n_with_unassigned = int((objects.groupby(keys)["n_unassigned"].first() > 0).sum())
    print(
        f"{n_objects} objects; {n_shared} have particles with more than one label, {len(pairs)} label pairs; "
        f"{n_with_unassigned} have particles without a label"
    )

    if objects_output_path is not None:
        objects.to_csv(objects_output_path, index=False)
    if pairs_output_path is not None:
        pairs.to_csv(pairs_output_path, index=False)

    return objects, pairs


def _distance_table(
    motl: cryomotl.Motl,
    tomo_list: TomoDimensions,
    tomo_masks: MapSource | list[MapSource],
    mode: str,
    labels: list[int] | None,
    max_distance: float | None,
    direction: str,
    tomo_id_column: str,
) -> pd.DataFrame:
    """The table of :func:`label_distances`, in voxels, with the position of each particle in ``motl.df`` in ``row``."""
    if mode not in ("projected", "intersection"):
        raise ValueError(f"mode must be 'projected' or 'intersection', got {mode!r}")
    if direction not in ("forward", "reverse", "both"):
        raise ValueError(f"direction must be 'forward', 'reverse' or 'both', got {direction!r}")

    tomos = ioutils.tlt_load(tomo_list, sort_angles=False)
    if isinstance(tomo_masks, list):
        if len(tomos) != len(tomo_masks):
            raise ValueError("The list of tomograms has different length than lists of tomogram masks")
    else:
        label_map = cryomask.read_label_map(tomo_masks)

    if mode == "projected":
        value_columns = ["distance", "hit_points_x", "hit_points_y", "hit_points_z"]
    else:
        sides = _ray_sides(direction)
        value_columns = [distance_column for distance_column, _, _, _ in sides]
        value_columns += [f"{prefix}_{axis}" for _, prefix, _, _ in sides for axis in "xyz"]
    columns = ["row", "subtomo_id", tomo_id_column, "label", *value_columns]

    frames = []
    for i, t in enumerate(tomos):
        rows = np.flatnonzero((motl.df[tomo_id_column] == t).to_numpy())
        if len(rows) == 0:
            continue
        tm = cryomotl.Motl(motl.df.iloc[rows].reset_index(drop=True))
        if isinstance(tomo_masks, list):
            label_map = cryomask.read_label_map(tomo_masks[i])

        label_ids = np.unique(label_map)
        label_ids = label_ids[label_ids != 0]
        if labels is not None:
            label_ids = label_ids[np.isin(label_ids, labels)]

        if mode == "projected":
            table = _projected_distances(tm, label_map, label_ids, max_distance)
        else:
            table = _intersection_distances(tm, label_map, label_ids, max_distance, direction)
        table["subtomo_id"] = tm.df["subtomo_id"].to_numpy()[table["particle"].to_numpy(dtype=int)]
        table["row"] = rows[table["particle"].to_numpy(dtype=int)]
        table[tomo_id_column] = t
        frames.append(table)

    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return result.reindex(columns=columns)


def _projected_distances(
    tm: cryomotl.Motl, label_map: np.ndarray, label_ids: np.ndarray, max_distance: float | None
) -> pd.DataFrame:
    """Signed distance from each particle of one tomogram to the nearest point of each label's surface."""
    positions = tm.get_coordinates() - 1
    particle_labels, _ = tm.get_map_values(label_map, fill_value=0)

    voxels, axes, sides, face_labels = imageutils.label_boundary_faces(label_map)
    normals = np.eye(3)[axes]
    centers = voxels + 0.5 * sides[:, np.newaxis] * normals
    half_extents = 0.5 * (1.0 - normals)

    frames = []
    for label in label_ids:
        in_label = face_labels == label
        points, distances = _nearest_face_points(positions, centers[in_label], half_extents[in_label])
        signed = np.where(particle_labels == label, -distances, distances)
        keep = np.ones(len(signed), dtype=bool) if max_distance is None else np.abs(signed) <= max_distance
        frames.append(
            pd.DataFrame(
                {
                    "particle": np.flatnonzero(keep),
                    "label": label,
                    "distance": signed[keep],
                    **{f"hit_points_{axis}": points[keep, k] + 1 for k, axis in enumerate("xyz")},
                }
            )
        )

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["particle", "label"])


def _nearest_face_points(
    points: np.ndarray, centers: np.ndarray, half_extents: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point on a set of voxel faces to each point, and its distance.

    The faces are searched by their centers; a face lies within half its diagonal of its center, so the nearest
    face has its center no farther than the nearest center plus that half diagonal.
    """
    tree = KDTree(centers)
    center_distances, _ = tree.query(points)
    candidates = tree.query_ball_point(points, r=center_distances + np.sqrt(0.5))

    owners = np.repeat(np.arange(len(points)), [len(c) for c in candidates])
    faces = np.concatenate(candidates).astype(int)
    closest = geom.closest_points_on_boxes(
        points[owners], centers[faces] - half_extents[faces], centers[faces] + half_extents[faces]
    )
    distances = np.linalg.norm(points[owners] - closest, axis=1)

    order = np.lexsort((distances, owners))
    first = order[np.r_[0, np.flatnonzero(np.diff(owners[order])) + 1]]
    return closest[first], distances[first]


def _ray_sides(direction: str) -> list[tuple[str, str, float, float]]:
    """For each ray cast in *direction*: its distance column, its hit-point prefix, its direction along the
    particle normal, and the sign of its distances outside the label (negative only for the reverse side of
    ``'both'``)."""
    forward = ("d1", "hit_points", -1.0, 1.0)
    if direction == "forward":
        return [forward]
    if direction == "reverse":
        return [("d1", "hit_points", 1.0, 1.0)]
    return [forward, ("d2", "hit_points_2", 1.0, -1.0)]


def _intersection_distances(
    tm: cryomotl.Motl, label_map: np.ndarray, label_ids: np.ndarray, max_distance: float | None, direction: str
) -> pd.DataFrame:
    """Distance along the rays from each particle of one tomogram to where they first enter each label, or, inside
    a label, minus the distance to where they leave it."""
    positions = tm.get_coordinates() - 1
    normals = geom.euler_angles_to_normals(tm.get_angles())

    table = None
    for distance_column, prefix, along_normal, outside_sign in _ray_sides(direction):
        ray_directions = along_normal * normals
        events = _ray_label_events(positions, ray_directions, label_map, label_ids, max_distance)
        t = events["t"].to_numpy()
        rays = events["ray"].to_numpy()
        hit_points = positions[rays] + ray_directions[rays] * np.abs(t)[:, np.newaxis]
        side = pd.DataFrame(
            {
                "particle": rays,
                "label": events["label"].to_numpy(),
                distance_column: np.where(t < 0, t, outside_sign * t),
                **{f"{prefix}_{axis}": hit_points[:, k] + 1 for k, axis in enumerate("xyz")},
            }
        )
        table = side if table is None else table.merge(side, on=["particle", "label"], how="outer")

    return table.sort_values(["particle", "label"], ignore_index=True)


def _ray_label_events(
    positions: np.ndarray,
    directions: np.ndarray,
    label_map: np.ndarray,
    label_ids: np.ndarray,
    max_distance: float | None,
) -> pd.DataFrame:
    """For each ray and label: the distance at which the ray first enters that label, or, for the label the ray
    starts in, minus the distance at which it leaves it. Events farther than ``max_distance`` are left out."""
    n_rays = len(positions)
    previous = np.zeros(n_rays, dtype=label_map.dtype)
    start_label = np.zeros(n_rays, dtype=label_map.dtype)
    started = np.zeros(n_rays, dtype=bool)
    in_start_label = np.zeros(n_rays, dtype=bool)
    exit_t = np.full(n_rays, np.nan)
    rays, entered_labels, distances = [], [], []

    for ray_ids, voxels, t_enter, t_exit in geom.voxel_traversal(positions, directions, label_map.shape, max_distance):
        current = label_map[voxels[:, 0], voxels[:, 1], voxels[:, 2]]

        first = ~started[ray_ids]
        start_label[ray_ids[first]] = current[first]
        in_start_label[ray_ids[first]] = current[first] != 0
        started[ray_ids[first]] = True

        still_inside = in_start_label[ray_ids] & (current == start_label[ray_ids])
        exit_t[ray_ids[still_inside]] = t_exit[still_inside]
        in_start_label[ray_ids[~still_inside]] = False

        entered = (current != previous[ray_ids]) & (current != start_label[ray_ids]) & np.isin(current, label_ids)
        rays.append(ray_ids[entered])
        entered_labels.append(current[entered])
        distances.append(t_enter[entered])
        previous[ray_ids] = current

    # The steps run in increasing distance along each ray, so the first entry is the first row.
    entries = pd.DataFrame(
        {
            "ray": np.concatenate(rays) if rays else np.array([], dtype=int),
            "label": np.concatenate(entered_labels) if rays else np.array([], dtype=label_map.dtype),
            "t": np.concatenate(distances) if rays else np.array([]),
        }
    ).drop_duplicates(["ray", "label"], keep="first")

    inside = started & (start_label != 0) & np.isin(start_label, label_ids)
    exits = pd.DataFrame({"ray": np.flatnonzero(inside), "label": start_label[inside], "t": -exit_t[inside]})

    events = pd.concat([entries, exits], ignore_index=True)
    if max_distance is not None:
        events = events[events["t"].abs() <= max_distance]
    return events.reset_index(drop=True)
