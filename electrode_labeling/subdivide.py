"""Split an atlas parcel into anterior/posterior (or dorsal/ventral) sub-parcels.

NMM gives one ``Left MTG middle temporal gyrus``; the analysis needs ``aMTG`` and
``pMTG``.  The split is defined by the **geometry of the parcel itself** -- the centroid
of the parcel's own voxels in the atlas volume -- and never by where contacts happen to
land.  That makes the boundary patient-independent, deterministic, and reproducible by
anyone holding the same atlas file, which a contact-derived boundary would not be.

Each contact also gets its **signed distance to the split plane**.  A contact 2 mm from
the boundary is a different kind of ``aMTG`` than one 25 mm from it, and that distance is
what makes an anterior/posterior call auditable rather than merely asserted.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from .atlas import Atlas

#: Parcels split for this project, and the labels their halves receive.
#:
#: The names on the right deliberately match the vocabulary the hand-labelled atlas used
#: (aMTG/pMTG, aSTG/pSTG, ...), so the concordance table compares like with like.  That
#: is a reporting convenience, not a commitment: the final ROI vocabulary is chosen after
#: the concordance data exists.
SUBDIVISIONS: dict[str, dict] = {
    "Left MTG middle temporal gyrus":     dict(axis="y", n=2, labels=("pMTG", "aMTG")),
    "Left STG superior temporal gyrus":   dict(axis="y", n=2, labels=("pSTG", "aSTG")),
    "Left ITG inferior temporal gyrus":   dict(axis="y", n=2, labels=("pITG", "aITG")),
    "Left FuG fusiform gyrus":            dict(axis="y", n=2, labels=("pFus", "aFus")),
}

#: The complement of a subdivision: several atlas parcels collapsing to one ROI.
#:
#: NMM is finer than the analysis needs in places -- six separate orbital parcels, three
#: parts of the inferior frontal gyrus -- and naming each one costs a hue the palette does
#: not have.  Merging keeps the ROI vocabulary at a granularity a figure can carry.
#:
#: A parcel may be merged **or** subdivided, never both: a merged parcel never reaches the
#: subdivision step, which is why parahippocampal gyrus no longer appears in
#: :data:`SUBDIVISIONS`.  A test asserts the two sets are disjoint.
#:
#: Two entries are worth reading twice.  **`OrIFG` belongs to IFG, not orbitofrontal**,
#: despite reading as "orbital part of ..." -- it is the pars orbitalis of the inferior
#: frontal gyrus.  And **`AOrG` and `MCgG` carry no contacts in the current cohort** but are
#: listed anyway, so a future participant's contacts land in the right ROI instead of
#: silently falling through to grey.
MERGES: dict[str, tuple[str, ...]] = {
    "orbitofrontal": (
        "Left AOrG anterior orbital gyrus",
        "Left GRe gyrus rectus",
        "Left LOrG lateral orbital gyrus",
        "Left MFC medial frontal cortex",
        "Left MOrG medial orbital gyrus",
        "Left POrG posterior orbital gyrus",
    ),
    "IFG": (
        "Left OpIFG opercular part of the inferior frontal gyrus",
        "Left OrIFG orbital part of the inferior frontal gyrus",
        "Left TrIFG triangular part of the inferior frontal gyrus",
    ),
    "cingulate": (
        "Left ACgG anterior cingulate gyrus",
        "Left MCgG middle cingulate gyrus",
        "Left PCgG posterior cingulate gyrus",
    ),
    "parahippocampal": (
        "Left PHG parahippocampal gyrus",
    ),
    "insula": (
        "Left AIns anterior insula",
        "Left PIns posterior insula",
    ),
}


def merge_map(merges: dict[str, tuple[str, ...]] | None = None) -> dict[str, str]:
    """atlas label -> merged ROI name, hemisphere-agnostic on the member side."""
    merges = MERGES if merges is None else merges
    out: dict[str, str] = {}
    for roi, members in merges.items():
        for member in members:
            out[member] = roi
            for side in ("Left ", "Right "):
                if member.startswith(side):
                    out[member[len(side):]] = roi
    return out


def apply_merge(label: str, mapping: dict[str, str] | None = None) -> str:
    """Collapse an atlas label to its merged ROI, or return it unchanged."""
    mapping = merge_map() if mapping is None else mapping
    if label in mapping:
        return mapping[label]
    for side in ("Left ", "Right "):
        if label.startswith(side) and label[len(side):] in mapping:
            return mapping[label[len(side):]]
    return label

#: Anterior is +y in MNI, so a principal axis is flipped to point anteriorly before it is
#: used.  Without this the sign of the split distance -- and therefore which half is
#: called anterior -- would depend on an arbitrary SVD sign convention.
_ANTERIOR = np.array([0.0, 1.0, 0.0])


class Subdivision:
    """The split plane of one parcel: a point, a normal, and the resulting labels."""

    def __init__(self, parcel: str, centroid: np.ndarray, normal: np.ndarray,
                 labels: tuple[str, ...], edges: np.ndarray, axis: str):
        self.parcel = parcel
        self.centroid = centroid
        self.normal = normal
        self.labels = labels
        self.edges = edges          # interior boundaries along the projection
        self.axis = axis

    def signed_distance(self, xyz: np.ndarray) -> float:
        """Distance from the split plane, mm.  Positive is anterior (or dorsal)."""
        return float(np.dot(np.asarray(xyz, dtype=float) - self.centroid, self.normal))

    def assign(self, xyz: np.ndarray) -> str:
        return self.labels[int(np.searchsorted(self.edges, self.signed_distance(xyz)))]


def _parcel_voxels_world(atlas: Atlas, parcel: str) -> np.ndarray:
    """World coordinates of a parcel's voxels.

    Cached on the atlas instance rather than in a module-level `lru_cache`: keying a
    global cache by ``atlas`` keeps every participant's ~230 MB volume alive for the whole
    run.
    """
    cached = atlas._parcel_voxels.get(parcel)
    if cached is not None:
        return cached

    indices = [i for i, name in atlas.lut.items() if name == parcel]
    if not indices:
        raise KeyError(f"{parcel!r} is not a label in atlas {atlas.name!r}")
    if len(indices) == 1:
        mask = atlas.data == indices[0]        # much faster than isin for one value
    else:
        mask = np.isin(atlas.data, np.array(indices, dtype=atlas.data.dtype))
    ijk = np.argwhere(mask)
    if len(ijk) == 0:
        raise ValueError(f"{parcel!r} has no voxels in atlas {atlas.name!r}")
    homogeneous = np.hstack([ijk, np.ones((len(ijk), 1))])
    atlas._parcel_voxels[parcel] = world = (atlas.affine @ homogeneous.T).T[:, :3]
    return world


def build(points: np.ndarray, parcel: str, axis: str = "y", n: int = 2,
          labels: tuple[str, ...] | None = None) -> Subdivision:
    """Derive a parcel's split plane from a cloud of points belonging to it.

    ``points`` is an ``(N, 3)`` array of **world coordinates** -- the parcel's own voxel
    centres for a volumetric atlas (:func:`build_from_atlas`), or its surface vertices for
    a surface parcellation (:mod:`surface`).  Taking a point cloud rather than an
    :class:`~.atlas.Atlas` is what lets one piece of geometry serve both: the rule is
    "split at the centroid of the parcel's own geometry", and what represents that geometry
    is the caller's business.

    ``axis="y"``    split on MNI y at the parcel's centroid -- the simplest rule to state
                    in a methods section.
    ``axis="pc1"``  project onto the parcel's first principal axis and split at the
                    centroid.  More faithful for a gyrus that runs obliquely (MTG, ITG
                    and fusiform all do), and the natural sensitivity analysis against
                    ``"y"``.
    ``axis="z"``    dorsal/ventral.

    For ``n == 2`` the boundary is the centroid, i.e. the geometric centre.  For ``n > 2``
    the boundaries are evenly spaced quantiles of the projected points, which is a
    different (equal-count, not equal-extent) rule -- stated here because the two coincide
    only for a symmetric parcel.

    Note the two point clouds are **not** the same density.  Voxels are a uniform grid, so
    their centroid is the centroid of the parcel's *volume*; surface vertices are denser in
    sulci, so their centroid is the centroid of the parcel's *area* weighted by folding.
    The two agree closely for the elongated temporal gyri split here, but they are
    different quantities and a comparison of the resulting planes has to say so.
    """
    world = np.asarray(points, dtype=float)
    if world.ndim != 2 or world.shape[1] != 3:
        raise ValueError(f"{parcel!r}: expected an (N, 3) point cloud, got {world.shape}")
    if len(world) == 0:
        raise ValueError(f"{parcel!r} has no points to split")
    centroid = world.mean(axis=0)

    if axis == "pc1":
        _, _, vt = np.linalg.svd(world - centroid, full_matrices=False)
        normal = vt[0]
    elif axis in ("x", "y", "z"):
        normal = np.eye(3)["xyz".index(axis)]
    else:
        raise ValueError(f"unknown axis {axis!r}")

    if np.dot(normal, _ANTERIOR if axis != "z" else np.array([0.0, 0.0, 1.0])) < 0:
        normal = -normal

    projection = (world - centroid) @ normal
    if n == 2:
        edges = np.array([0.0])                       # the centroid itself
    else:
        edges = np.quantile(projection, np.linspace(0, 1, n + 1)[1:-1])

    if labels is None:
        labels = tuple(f"{parcel}[{i}]" for i in range(n))
    if len(labels) != n:
        raise ValueError(f"{parcel!r}: {n} parts but {len(labels)} labels")
    return Subdivision(parcel, centroid, normal, labels, edges, axis)


def build_from_atlas(atlas: Atlas, parcel: str, **spec) -> Subdivision:
    """:func:`build` over a volumetric parcel's own voxel centres."""
    return build(_parcel_voxels_world(atlas, parcel), parcel, **spec)


def build_all(atlas: Atlas, subdivisions: dict[str, dict] | None = None,
              axis_override: str | None = None) -> dict[str, Subdivision]:
    subdivisions = SUBDIVISIONS if subdivisions is None else subdivisions
    out = {}
    for parcel, spec in subdivisions.items():
        spec = dict(spec)
        if axis_override:
            spec["axis"] = axis_override
        out[parcel] = build_from_atlas(atlas, parcel, **spec)
    return out


def planes_table(subdivisions: dict[str, Subdivision], patient: str,
                 labelled: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per participant per subdivided parcel: the plane actually used.

    When subdivisions are built from each participant's own warped atlas, the
    anterior/posterior boundary is patient-specific -- the same anatomical landmark, but
    expressed in that brain.  That makes it something a reader has to be able to check,
    so every centroid and normal is written out rather than left implicit in the code.
    """
    rows = []
    for parcel, sub in subdivisions.items():
        row = {
            "patient": patient,
            "parcel": parcel,
            "axis": sub.axis,
            "centroid_x": sub.centroid[0],
            "centroid_y": sub.centroid[1],
            "centroid_z": sub.centroid[2],
            "normal_x": sub.normal[0],
            "normal_y": sub.normal[1],
            "normal_z": sub.normal[2],
            "labels": " | ".join(sub.labels),
        }
        if labelled is not None:
            for name in sub.labels:
                row[f"n_{name}"] = int((labelled["primary_label"] == name).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def apply(labels: pd.Series, coords: np.ndarray,
          subdivisions: dict[str, Subdivision]) -> tuple[pd.Series, pd.Series]:
    """Map parcel labels through their subdivisions.

    Returns ``(subdivided_label, signed_distance_mm)``.  A label with no subdivision
    passes through unchanged with a NaN distance -- not 0, which would read as "exactly
    on a boundary that does not exist".
    """
    out_labels, out_distance = [], []
    for label, xyz in zip(labels, coords):
        sub = subdivisions.get(label)
        if sub is None:
            out_labels.append(label)
            out_distance.append(np.nan)
        else:
            out_labels.append(sub.assign(xyz))
            out_distance.append(sub.signed_distance(xyz))
    return pd.Series(out_labels, index=labels.index), pd.Series(out_distance, index=labels.index)
