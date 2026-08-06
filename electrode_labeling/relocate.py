"""Move contacts that land off grey matter to the nearest grey matter, with provenance.

A depth contact frequently sits just off a gyral bank, and a subdural contact frequently
sits just outside the segmented volume.  Either way the atlas returns no grey-matter
label at the recorded coordinate, and the contact would be stranded.

Two rules, because the geometry differs:

* **sEEG** -- a contact may move *only along its own shank axis*.  A depth electrode is a
  straight line, so a contact's plausible true position lies along that line, not in an
  arbitrary direction.
* **ECoG** -- nearest grey-matter voxel in 3-D.  A grid has no shank, and LeGUI has
  already surface-projected these contacts, so their failure is a boundary effect.

**Nothing is ever overwritten.**  Original coordinates stay in ``x/y/z``; relocated ones
are written to ``x_snap/y_snap/z_snap`` with the displacement, the rule used, and the
labels before and after.  Movement is capped (``config.SNAP_MAX_MM``): uncapped, "nearest
grey matter" always succeeds and manufactures coverage that is not in the data.

Approximation worth knowing: the shank axis is fitted in **MNI space**, where a physically
straight electrode is very slightly curved because the normalisation is nonlinear.  The
first principal component of the shank's MNI coordinates is the best straight-line fit to
that curve, and over a displacement of at most a few millimetres the residual is far below
the atlas voxel size.  Fitting in native space instead would require pushing candidate
points back through LeGUI's deformation field, which buys nothing at this scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .atlas import Atlas

#: Values of `snap_method` written into the output.
NONE = "none"            # already on grey matter, not moved
SHANK = "shank"          # sEEG, constrained to the shank axis
NEAREST = "nearest"      # ECoG, nearest grey voxel in 3-D
CAPPED = "capped"        # no grey matter within the cap; left where it was
NO_AXIS = "no_axis"      # shank too short to fit an axis; left where it was


def shank_axis(coords: np.ndarray) -> np.ndarray | None:
    """Unit vector along a shank, from the first principal component of its contacts.

    Returns ``None`` when fewer than two distinct contacts are available, which is the
    signal that the trajectory is unknown rather than that it is arbitrary.
    """
    coords = np.asarray(coords, dtype=float)
    if len(coords) < 2:
        return None
    centred = coords - coords.mean(axis=0)
    if not np.any(np.linalg.norm(centred, axis=1) > 1e-9):
        return None
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]
    return axis / np.linalg.norm(axis)


def _search_along_axis(atlas: Atlas, xyz: np.ndarray, axis: np.ndarray,
                       radius_mm: float, max_mm: float, step_mm: float):
    """Nearest position along +/- ``axis`` that yields a grey-matter label."""
    steps = np.arange(step_mm, max_mm + 1e-9, step_mm)
    for distance in steps:                       # outward, so the first hit is the nearest
        for sign in (1.0, -1.0):
            candidate = xyz + sign * distance * axis
            label, prob = atlas.dominant_gray(candidate, radius_mm)
            if label:
                return candidate, distance, label, prob
    return None, np.nan, "", 0.0


def _search_nearest(atlas: Atlas, xyz: np.ndarray, radius_mm: float, max_mm: float):
    """Nearest grey-matter voxel centre in 3-D, within ``max_mm``."""
    centre = np.round(atlas.world_to_voxel(xyz)).astype(int)
    voxels = centre + atlas._stencil(float(max_mm))
    inside = np.all((voxels >= 0) & (voxels < np.asarray(atlas.data.shape)), axis=1)
    voxels = voxels[inside]
    if len(voxels) == 0:
        return None, np.nan, "", 0.0
    gray = atlas.gray_mask[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
    voxels = voxels[gray]
    if len(voxels) == 0:
        return None, np.nan, "", 0.0
    world = np.array([atlas.voxel_to_world(v) for v in voxels])
    distances = np.linalg.norm(world - np.asarray(xyz, dtype=float), axis=1)
    order = np.argsort(distances)
    for i in order:
        if distances[i] > max_mm:
            break
        label, prob = atlas.dominant_gray(world[i], radius_mm)
        if label:
            return world[i], float(distances[i]), label, prob
    return None, np.nan, "", 0.0


def relocate(contacts: pd.DataFrame, atlas: Atlas,
             radius_mm: float = config.RADIUS_MM,
             max_mm: float = config.SNAP_MAX_MM,
             step_mm: float = config.SNAP_STEP_MM) -> pd.DataFrame:
    """Add relocation columns to ``contacts``.

    A contact is a candidate only when the atlas yields **no** grey-matter label anywhere
    in its sphere at the current position -- the sphere rule already recovers a contact
    whose single centre voxel is white matter, so relocating those too would move
    contacts that never needed it.
    """
    out = contacts.copy()
    for column, fill in [("x_snap", np.nan), ("y_snap", np.nan), ("z_snap", np.nan),
                         ("displacement_mm", 0.0), ("snap_method", NONE),
                         ("label_before", ""), ("label_after", ""),
                         ("snap_capped", False)]:
        out[column] = fill
    out["snap_axis"] = [None] * len(out)

    # Shank axes are a property of the electrode, so fit them once from every localised
    # contact on the shank -- including ones the surgeons excluded, which still carry
    # trajectory information.
    axes: dict[tuple[str, str], np.ndarray | None] = {}
    for (patient, shank), group in out.groupby(["patient", "shank"]):
        axes[(patient, shank)] = shank_axis(group[["x", "y", "z"]].to_numpy())

    for i, row in out.iterrows():
        xyz = np.array([row.x, row.y, row.z], dtype=float)
        label, _ = atlas.dominant_gray(xyz, radius_mm)
        out.at[i, "label_before"] = label
        if label:                                    # already on grey matter
            out.at[i, "x_snap"], out.at[i, "y_snap"], out.at[i, "z_snap"] = xyz
            out.at[i, "label_after"] = label
            continue

        if row.is_ecog:
            moved, distance, new_label, _ = _search_nearest(atlas, xyz, radius_mm, max_mm)
            method = NEAREST
        else:
            axis = axes.get((row.patient, row.shank))
            if axis is None:
                out.at[i, "x_snap"], out.at[i, "y_snap"], out.at[i, "z_snap"] = xyz
                out.at[i, "snap_method"] = NO_AXIS
                out.at[i, "snap_capped"] = True
                continue
            # Full precision on purpose: this string is the provenance record of the
            # direction a contact was moved in, and the collinearity test in tests/
            # reconstructs the displacement from it.  Rounding here would make a correct
            # relocation look non-collinear.
            out.at[i, "snap_axis"] = ",".join(repr(float(v)) for v in axis)
            moved, distance, new_label, _ = _search_along_axis(
                atlas, xyz, axis, radius_mm, max_mm, step_mm)
            method = SHANK

        if moved is None:                            # no grey matter within the cap
            out.at[i, "x_snap"], out.at[i, "y_snap"], out.at[i, "z_snap"] = xyz
            out.at[i, "snap_method"] = CAPPED
            out.at[i, "snap_capped"] = True
            continue

        out.at[i, "x_snap"], out.at[i, "y_snap"], out.at[i, "z_snap"] = moved
        out.at[i, "displacement_mm"] = distance
        out.at[i, "snap_method"] = method
        out.at[i, "label_after"] = new_label

    return out


#: Columns `relocate` writes, so the native-space wrapper knows what to rename.
_OUTPUT_COLUMNS = ["x_snap", "y_snap", "z_snap", "displacement_mm", "snap_method",
                   "label_before", "label_after", "snap_capped", "snap_axis"]


def relocate_native(contacts: pd.DataFrame, patient: str,
                    radius_mm: float = config.RADIUS_MM,
                    max_mm: float = config.SNAP_MAX_MM,
                    step_mm: float = config.SNAP_STEP_MM) -> pd.DataFrame:
    """Run the same relocation in one participant's **native** space.

    The MNI relocation is the one the labels come from.  This exists because the
    per-participant figures are drawn in native space on the participant's own surface,
    and plotting a recorded coordinate there while the reported label came from a snapped
    one would be showing a different position than the label describes.

    The atlas used is `lw<Atlas>.nii`, which LeGUI itself warped into this participant's
    space -- the same volume the cross-check reproduced exactly, so it is known to be read
    correctly.

    It is also a free robustness check: the normalisation is nonlinear, so if native-space
    relocation moves substantially the same contacts as MNI-space relocation did, the
    result does not depend on the warp.
    """
    subset = contacts[contacts.patient == patient].copy()
    atlas = Atlas.patient_native(patient, "NMM")

    swapped = subset.copy()
    swapped[["x", "y", "z"]] = subset[["x_native", "y_native", "z_native"]].to_numpy()
    result = relocate(swapped, atlas, radius_mm=radius_mm, max_mm=max_mm, step_mm=step_mm)

    for column in _OUTPUT_COLUMNS:
        subset[f"native_{column}"] = result[column].to_numpy()
    return subset.rename(columns={"native_x_snap": "x_native_snap",
                                  "native_y_snap": "y_native_snap",
                                  "native_z_snap": "z_native_snap"})


def native_agreement(contacts: pd.DataFrame) -> str:
    """How closely native-space relocation agrees with the MNI-space one.

    The two run in spaces related by a nonlinear warp, so agreement is evidence that
    which contacts need moving is a property of the anatomy rather than of the
    normalisation.
    """
    kept = contacts[contacts.surgeon_kept]
    moved_mni = kept.snap_method.isin([SHANK, NEAREST])
    moved_native = kept.native_snap_method.isin([SHANK, NEAREST])
    both = int((moved_mni & moved_native).sum())
    union = int((moved_mni | moved_native).sum())
    lines = [
        f"relocated in MNI space       : {int(moved_mni.sum())}",
        f"relocated in native space    : {int(moved_native.sum())}",
        f"  in both                    : {both}"
        + (f"  (Jaccard {both / union:.3f})" if union else ""),
    ]
    if moved_native.any():
        median = kept.loc[moved_native, "native_displacement_mm"].median()
        lines.append(f"native displacement median mm: {median:.2f}")
    return "\n".join(lines)


def relocation_log(contacts: pd.DataFrame, space: str = "native") -> pd.DataFrame:
    """Only the contacts whose position was altered -- the auditable provenance record.

    Defaults to the **native** relocation, which is the one the labels come from.
    """
    prefix = "native_" if space == "native" else ""
    coords = (["x_native", "y_native", "z_native"] if space == "native"
              else ["x", "y", "z"])
    snapped = (["x_native_snap", "y_native_snap", "z_native_snap"] if space == "native"
               else ["x_snap", "y_snap", "z_snap"])

    moved = contacts[contacts[f"{prefix}snap_method"].isin([SHANK, NEAREST])]
    columns = (["patient", "contact", "channel", "shank", "surgeon_kept", "is_ecog"]
               + coords + snapped
               + [f"{prefix}displacement_mm", f"{prefix}snap_method",
                  f"{prefix}snap_axis", f"{prefix}label_before", f"{prefix}label_after"])
    out = moved[columns].copy()
    out["space"] = space
    return out.sort_values(["patient", "shank", "contact"]).reset_index(drop=True)


def summarise(contacts: pd.DataFrame, space: str = "native") -> str:
    prefix = "native_" if space == "native" else ""
    method = contacts[f"{prefix}snap_method"]
    displacement = contacts[f"{prefix}displacement_mm"]

    kept = contacts.surgeon_kept
    moved = kept & method.isin([SHANK, NEAREST])
    capped = kept & method.isin([CAPPED, NO_AXIS])
    lines = [
        f"relocation in {space} space -- surgeon-kept contacts: {int(kept.sum())}",
        f"  already on grey matter     : {int((kept & (method == NONE)).sum())}",
        f"  relocated                  : {int(moved.sum())}"
        f"  ({moved.sum() / max(int(kept.sum()), 1):.1%})",
        f"    by shank (sEEG)          : {int((kept & (method == SHANK)).sum())}",
        f"    by nearest voxel (ECoG)  : {int((kept & (method == NEAREST)).sum())}",
        f"  unassignable within cap    : {int(capped.sum())}",
    ]
    if moved.any():
        lines += [
            f"displacement mm  median    : {displacement[moved].median():.2f}",
            f"                 p90       : {displacement[moved].quantile(0.9):.2f}",
            f"                 max       : {displacement[moved].max():.2f}",
        ]
    return "\n".join(lines)
