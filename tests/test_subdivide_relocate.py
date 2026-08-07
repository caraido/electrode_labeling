"""Subdivision geometry, relocation invariants, and the LeGUI cross-check."""
from __future__ import annotations

import numpy as np
import pytest

from electrode_labeling import config, crosscheck, relocate, subdivide
from .conftest import needs_share

MTG = "Left MTG middle temporal gyrus"


# ------------------------------------------------------------------------ subdivision

def test_halves_partition_the_parcel_exactly(nmm):
    for parcel, spec in subdivide.SUBDIVISIONS.items():
        sub = subdivide.build_from_atlas(nmm,parcel, **spec)
        voxels = subdivide._parcel_voxels_world(nmm, parcel)
        assigned = np.array([sub.assign(v) for v in voxels])
        counts = {label: int((assigned == label).sum()) for label in sub.labels}
        assert sum(counts.values()) == len(voxels), f"{parcel}: voxels lost or double-counted"
        assert all(n > 0 for n in counts.values()), f"{parcel}: an empty half"


def test_anterior_half_is_anterior(nmm):
    for parcel, spec in subdivide.SUBDIVISIONS.items():
        sub = subdivide.build_from_atlas(nmm,parcel, **spec)
        voxels = subdivide._parcel_voxels_world(nmm, parcel)
        assigned = np.array([sub.assign(v) for v in voxels])
        posterior, anterior = sub.labels
        assert voxels[assigned == anterior][:, 1].mean() > \
               voxels[assigned == posterior][:, 1].mean(), parcel


def test_split_plane_passes_through_the_centroid(nmm):
    sub = subdivide.build_from_atlas(nmm,MTG, axis="y", n=2, labels=("pMTG", "aMTG"))
    assert sub.signed_distance(sub.centroid) == pytest.approx(0.0)
    voxels = subdivide._parcel_voxels_world(nmm, MTG)
    assert np.allclose(sub.centroid, voxels.mean(axis=0))


def test_signed_distance_sign_matches_the_label(nmm):
    sub = subdivide.build_from_atlas(nmm,MTG, axis="y", n=2, labels=("pMTG", "aMTG"))
    for point in subdivide._parcel_voxels_world(nmm, MTG)[::500]:
        distance = sub.signed_distance(point)
        assert sub.assign(point) == ("aMTG" if distance >= 0 else "pMTG")


def test_pc1_axis_points_anteriorly(nmm):
    """The SVD sign is arbitrary; without the flip, which half is 'anterior' is a coin toss."""
    for parcel in subdivide.SUBDIVISIONS:
        sub = subdivide.build_from_atlas(nmm,parcel, axis="pc1", n=2, labels=("p", "a"))
        assert sub.normal[1] > 0, parcel


def test_unknown_parcel_raises(nmm):
    with pytest.raises(KeyError):
        subdivide.build_from_atlas(nmm,"Left Nonexistent Gyrus")


# ------------------------------------------------------------------------- relocation

def test_only_contacts_without_grey_are_moved(labeled_contacts):
    moved = labeled_contacts[labeled_contacts.snap_method.isin([relocate.SHANK,
                                                                relocate.NEAREST])]
    assert (moved.label_before == "").all(), "a contact already on grey matter was moved"
    assert (moved.label_after != "").all()


def test_displacement_never_exceeds_the_cap(labeled_contacts):
    assert labeled_contacts.displacement_mm.max() <= config.SNAP_MAX_MM + 1e-9


def test_unmoved_contacts_have_zero_displacement(labeled_contacts):
    unmoved = labeled_contacts[labeled_contacts.snap_method == relocate.NONE]
    assert (unmoved.displacement_mm == 0).all()
    assert np.allclose(unmoved[["x", "y", "z"]].to_numpy(float),
                       unmoved[["x_snap", "y_snap", "z_snap"]].to_numpy(float))


def test_shank_moves_are_collinear_with_the_fitted_axis(labeled_contacts):
    """A depth contact may only move along its own trajectory."""
    shank = labeled_contacts[labeled_contacts.snap_method == relocate.SHANK]
    assert len(shank) > 0
    for _, row in shank.iterrows():
        displacement = np.array([row.x_snap - row.x, row.y_snap - row.y, row.z_snap - row.z])
        axis = np.array([float(v) for v in row.snap_axis.split(",")])
        assert np.linalg.norm(np.cross(displacement, axis)) < 1e-6, row.contact
        assert np.linalg.norm(displacement) == pytest.approx(row.displacement_mm, abs=1e-6)


def test_original_coordinates_are_never_overwritten(labeled_contacts, raw_contacts):
    """Provenance: relocation adds columns, it does not edit the recorded position."""
    merged = raw_contacts.merge(labeled_contacts, on=["patient", "contact"],
                                suffixes=("_orig", ""))
    assert np.allclose(merged[["x_orig", "y_orig", "z_orig"]].to_numpy(float),
                       merged[["x", "y", "z"]].to_numpy(float))


def test_relocation_log_matches_the_moved_contacts(labeled_contacts):
    """Checked in both spaces, each against its own relocation.

    The log defaults to **native**, which is the space the labels come from; the MNI
    relocation still runs so the native-vs-MNI comparison can be regenerated.
    """
    for space, prefix in (("native", "native_"), ("mni", "")):
        log = relocate.relocation_log(labeled_contacts, space=space)
        moved = labeled_contacts[
            labeled_contacts[f"{prefix}snap_method"].isin([relocate.SHANK,
                                                           relocate.NEAREST])]
        assert len(log) == len(moved), space
        assert (log[f"{prefix}displacement_mm"] > 0).all(), space


def test_relocation_is_idempotent(labeled_contacts, nmm):
    """Re-running must not move an already-relocated contact again."""
    sample = labeled_contacts[labeled_contacts.snap_method == relocate.SHANK].head(8).copy()
    if sample.empty:
        pytest.skip("no shank relocations to re-check")
    sample[["x", "y", "z"]] = sample[["x_snap", "y_snap", "z_snap"]].to_numpy()
    again = relocate.relocate(sample, nmm)
    assert (again.snap_method == relocate.NONE).all()
    assert (again.displacement_mm == 0).all()


def test_ecog_uses_nearest_and_seeg_uses_shank(labeled_contacts):
    moved = labeled_contacts[labeled_contacts.snap_method.isin([relocate.SHANK,
                                                                relocate.NEAREST])]
    assert (moved[moved.is_ecog].snap_method == relocate.NEAREST).all()
    assert (moved[~moved.is_ecog].snap_method == relocate.SHANK).all()


def test_shank_axis_needs_two_contacts():
    assert relocate.shank_axis(np.array([[1.0, 2.0, 3.0]])) is None
    axis = relocate.shank_axis(np.array([[0.0, 0, 0], [0.0, 0, 4]]))
    assert np.allclose(np.abs(axis), [0, 0, 1])


# ------------------------------------------------------------------ the cross-check

@needs_share
def test_reproduces_legui_probabilities(raw_contacts):
    """The lookup engine against LeGUI's independent MATLAB implementation.

    LeGUI computed `ElecAtlasProbProj` as a 10 mm sphere on the atlas warped into each
    patient's native space.  Reproducing it exercises affine handling, the world-mm
    stencil, label lookup and the normalisation convention all at once -- which no
    hand-picked ground-truth point can do.
    """
    result = crosscheck.compare_patient(raw_contacts, "AA")
    assert result.top_label_agrees.all()
    assert result.max_abs_diff.max() == pytest.approx(0.0, abs=1e-12)
    assert (result.n_labels_legui == result.n_labels_ours).all()
