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
    "Left PHG parahippocampal gyrus":     dict(axis="y", n=2, labels=("pPHG", "aPHG")),
}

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


@functools.lru_cache(maxsize=64)
def _parcel_voxels_world(atlas: Atlas, parcel: str) -> np.ndarray:
    indices = [i for i, name in atlas.lut.items() if name == parcel]
    if not indices:
        raise KeyError(f"{parcel!r} is not a label in atlas {atlas.name!r}")
    mask = np.isin(atlas.data, np.array(indices, dtype=atlas.data.dtype))
    ijk = np.argwhere(mask)
    if len(ijk) == 0:
        raise ValueError(f"{parcel!r} has no voxels in atlas {atlas.name!r}")
    homogeneous = np.hstack([ijk, np.ones((len(ijk), 1))])
    return (atlas.affine @ homogeneous.T).T[:, :3]


def build(atlas: Atlas, parcel: str, axis: str = "y", n: int = 2,
          labels: tuple[str, ...] | None = None) -> Subdivision:
    """Derive a parcel's split plane from the atlas volume.

    ``axis="y"``    split on MNI y at the parcel's centroid -- the simplest rule to state
                    in a methods section.
    ``axis="pc1"``  project onto the parcel's first principal axis and split at the
                    centroid.  More faithful for a gyrus that runs obliquely (MTG, ITG
                    and fusiform all do), and the natural sensitivity analysis against
                    ``"y"``.
    ``axis="z"``    dorsal/ventral.

    For ``n == 2`` the boundary is the centroid, i.e. the geometric centre.  For ``n > 2``
    the boundaries are evenly spaced quantiles of the projected voxels, which is a
    different (equal-count, not equal-extent) rule -- stated here because the two coincide
    only for a symmetric parcel.
    """
    world = _parcel_voxels_world(atlas, parcel)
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


def build_all(atlas: Atlas, subdivisions: dict[str, dict] | None = None,
              axis_override: str | None = None) -> dict[str, Subdivision]:
    subdivisions = SUBDIVISIONS if subdivisions is None else subdivisions
    out = {}
    for parcel, spec in subdivisions.items():
        spec = dict(spec)
        if axis_override:
            spec["axis"] = axis_override
        out[parcel] = build(atlas, parcel, **spec)
    return out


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
