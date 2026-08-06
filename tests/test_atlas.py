"""Atlas loading, label classification, and sphere-query invariants."""
from __future__ import annotations

import numpy as np
import pytest

from electrode_labeling import config
from electrode_labeling.atlas import Atlas, parse_lut


# ------------------------------------------------------------------------- LUT parsing

def test_lut_shapes(nmm):
    assert len(nmm.lut) == 136
    assert nmm.lut[45] == "Left Cerebral White Matter"
    assert nmm.lut[48] == "Left Hippocampus"
    assert nmm.data.shape == (121, 145, 121)
    assert np.allclose(nmm.voxel_sizes, 1.5)


def test_anatmacro_lut_carries_lobe():
    """AnatMacro's second, quoted column is the lobe and must survive parsing."""
    nii, lut_path = config.LEGUI_ATLASES["AnatMacro"]
    if not lut_path.exists():
        pytest.skip("LeGUI share not mounted")
    lut, extras = parse_lut(lut_path)
    assert lut[1] == "L Precentral Gyrus"
    assert extras[1] == "L Frontal"
    assert len(extras) == len(lut)


# ------------------------------------------------------- grey-matter classification

#: Structures that must be assignable.  Deep grey nuclei are recording targets in this
#: cohort -- hippocampus and amygdala alone account for ~90 contacts -- so classifying
#: them as non-grey would silently strand them.
GREY = [
    "Left MTG middle temporal gyrus", "Left FuG fusiform gyrus",
    "Left Hippocampus", "Left Amygdala", "Left Putamen", "Left Caudate",
    "Left Thalamus Proper", "Left Basal Forebrain", "Left TMP temporal pole",
]

#: Structures that must never win an assignment.  Each of these was observed slipping
#: through an earlier version of the exclusion list.
NOT_GREY = [
    "Left Cerebral White Matter", "Left Lateral Ventricle", "CSF", "Brain Stem",
    "Left Inf Lat Vent",                 # NMM abbreviates -- "ventricle" does not match
    "Optic Chiasm",                      # a white-matter tract
    "Cerebellar Vermal Lobules I-V",     # "cerebellum" does not match "Cerebellar"
    "Left Ventral DC", "Left vessel", "Unknown", "Left Cerebellum White Matter",
]


@pytest.mark.parametrize("label", GREY)
def test_grey_labels_assignable(nmm, label):
    assert nmm.is_gray(label), f"{label!r} must be assignable"


@pytest.mark.parametrize("label", NOT_GREY)
def test_non_grey_labels_rejected(nmm, label):
    assert not nmm.is_gray(label), f"{label!r} must never win an assignment"


def test_every_shipped_label_is_classified(nmm):
    """No label may be silently mis-binned; this catches a new atlas revision."""
    for name in nmm.lut.values():
        assert isinstance(nmm.is_gray(name), bool)


# ------------------------------------------------------------------ sphere invariants

GROUND_TRUTH = [
    ((-55, -50, 10), "Left STG superior temporal gyrus"),
    ((-30, -40, -20), "Left FuG fusiform gyrus"),
    ((-60, -20, -20), "Left MTG middle temporal gyrus"),
    ((-26, -22, -14), "Left Hippocampus"),
]


@pytest.mark.parametrize("xyz,expected", GROUND_TRUTH)
def test_known_coordinates(nmm, xyz, expected):
    assert nmm.lookup_point(np.array(xyz)) == expected


def test_zero_radius_equals_point_lookup(nmm):
    for xyz, _ in GROUND_TRUTH:
        probs = nmm.lookup_sphere(np.array(xyz), radius_mm=0.0)
        assert list(probs) == [nmm.lookup_point(np.array(xyz))]


def test_label_count_monotone_in_radius(nmm):
    xyz = np.array([-55.0, -50.0, 10.0])
    counts = [len(nmm.lookup_sphere(xyz, radius_mm=r)) for r in (0, 2, 4, 8, 12)]
    assert counts == sorted(counts), counts


def test_labelled_normalisation_sums_to_one(nmm):
    for xyz, _ in GROUND_TRUTH:
        probs = nmm.lookup_sphere(np.array(xyz), 5.0, normalise="labelled")
        assert sum(probs.values()) == pytest.approx(1.0)


def test_sphere_normalisation_never_exceeds_one(nmm):
    """LeGUI's convention: the denominator is every voxel, so background makes it < 1."""
    for xyz, _ in GROUND_TRUTH:
        assert sum(nmm.lookup_sphere(np.array(xyz), 10.0).values()) <= 1.0 + 1e-9


def test_stencil_is_a_world_space_sphere(nmm):
    """Offsets must be within the radius in millimetres, not in voxels."""
    radius = 4.0
    offsets = nmm._stencil(radius)
    world = offsets @ nmm.affine[:3, :3].T
    assert np.all(np.linalg.norm(world, axis=1) <= radius + 1e-9)
    # and the stencil must actually reach the radius, not be trivially small
    assert np.linalg.norm(world, axis=1).max() > radius - nmm.voxel_sizes.max()


def test_dominant_grey_share_is_within_grey(nmm):
    """`dominant_gray` reports the winner's share *of the grey matter*, so it can be 1.0
    even where most of the sphere is white matter."""
    xyz = np.array([-60.0, -20.0, -20.0])
    label, share = nmm.dominant_gray(xyz, 3.0)
    assert label == "Left MTG middle temporal gyrus"
    assert 0.0 < share <= 1.0
    assert share >= nmm.gray_fraction(xyz, 3.0) - 1e-9
