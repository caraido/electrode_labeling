"""Palette pinning, mesh geometry, and native-space relocation."""
from __future__ import annotations

import numpy as np
import pytest

from electrode_labeling import config, mesh, palette, relocate, viz
from .conftest import needs_share


# ------------------------------------------------------------------------ the palette

#: The pinned set, spelled out again here on purpose.  If someone changes `palette.NAMED`
#: -- or makes it depend on contact counts -- this test fails, which is the point: every
#: figure already produced would silently recolour.
EXPECTED_NAMED = (
    "aMTG", "pMTG", "aSTG", "pSTG", "aITG", "pITG", "aFus", "pFus",
    "Left Amygdala", "Left Hippocampus",
    "Left POrG posterior orbital gyrus",
    "Left TrIFG triangular part of the inferior frontal gyrus",
    "Left MFG middle frontal gyrus",
    "Left TMP temporal pole",
    "Left AIns anterior insula",
    "Left SMG supramarginal gyrus",
)


def test_named_regions_are_pinned():
    assert palette.NAMED == EXPECTED_NAMED
    assert len(palette.NAMED) == 16


def test_named_set_does_not_depend_on_the_data(labeled_contacts):
    """Colour must follow the region, never its rank.

    Recomputing the top 16 by contact count must not be how the named set is produced --
    otherwise adding AZ or EH later repaints regions.  Nothing here reads the data except
    to prove the mapping ignores it.
    """
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    subset = kept[kept.patient != "AA"]                    # pretend a participant is absent
    assert palette.assign(subset["primary_label"].head(20)) == \
           [palette.color_of(str(v)) for v in subset["primary_label"].head(20)]
    assert palette.NAMED == EXPECTED_NAMED                 # unchanged by the subsetting


def test_every_named_region_has_a_distinct_colour():
    colors = [palette.color_of(label) for label in palette.NAMED]
    assert len(set(colors)) == len(colors)
    assert palette.OTHER_COLOR not in colors, "a named region must never take the other grey"


def test_unnamed_regions_fall_through_to_grey():
    for label in ("Left PCu precuneus", "Left Caudate", "unassigned", ""):
        assert palette.color_of(label) == palette.OTHER_COLOR


def test_anterior_shade_is_lighter_within_a_family():
    for family, (_, members) in palette.FAMILIES.items():
        if len(members) < 2:
            continue
        lightness = [palette.luminance(palette.color_of(m)) for m in members]
        assert lightness == sorted(lightness, reverse=True), \
            f"{family}: shades must run light (anterior) -> dark (posterior), got {members}"


def test_family_members_share_a_hue():
    """A family's shades must be the same hue, or the grouping conveys nothing."""
    import colorsys
    for family, (_, members) in palette.FAMILIES.items():
        hues = []
        for member in members:
            rgb = tuple(int(palette.color_of(member)[i:i + 2], 16) / 255 for i in (1, 3, 5))
            hues.append(colorsys.rgb_to_hls(*rgb)[0])
        assert max(hues) - min(hues) < 0.02, f"{family}: hues drift across shades"


def test_every_named_region_has_a_display_name():
    for label in palette.NAMED:
        assert palette.display(label) != label or label.startswith(("a", "p"))
        assert len(palette.display(label)) <= 20


def test_legend_covers_every_named_region_plus_other():
    entries = palette.legend_entries()
    assert len(entries) == len(palette.NAMED) + 1
    assert entries[-1][1] == "other"


# ---------------------------------------------------------------------------- meshes

@pytest.fixture(scope="module")
def mni_mesh():
    try:
        return mesh.mni_surface()
    except (OSError, FileNotFoundError):
        pytest.skip("LeGUI share not mounted")


def test_mesh_is_closed_and_clean(mni_mesh):
    vertices, faces, _ = mni_mesh
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 1).sum() == 0, "an open edge means a hole in the shell"

    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    assert (areas < 1e-12).sum() == 0, "degenerate face"
    assert len(np.unique(faces)) == len(vertices), "unreferenced vertex"


def test_normals_are_unit_and_mostly_outward(mni_mesh):
    vertices, _, normals = mni_mesh
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    outward = vertices - vertices.mean(axis=0)
    # A cortical surface is concave in places, so this is a global-orientation check, not
    # a per-vertex one.
    assert float((np.sum(normals * outward, axis=1) > 0).mean()) > 0.75


def test_mesh_is_in_mni_space(mni_mesh):
    """The mesh must sit in the same coordinates as the contacts, unresampled."""
    vertices = mni_mesh[0]
    assert -95 < vertices[:, 0].min() and vertices[:, 0].max() < 95
    assert abs(vertices.mean(axis=0)[0]) < 12, "should straddle the midline"


def test_decimation_reduces_and_stays_valid(mni_mesh):
    """Run against the real mesh: a synthetic one would not exercise the same topology."""
    vertices, faces, _ = mni_mesh
    out_v, out_f = mesh.decimate(vertices, faces, grid_mm=6.0)

    assert len(out_f) < len(faces), "decimation must actually reduce the face count"
    assert out_f.max() < len(out_v), "a face indexes a vertex that does not exist"
    assert len(np.unique(out_f)) == len(out_v), "unreferenced vertex left behind"
    assert (out_f[:, 0] != out_f[:, 1]).all() and (out_f[:, 1] != out_f[:, 2]).all() \
        and (out_f[:, 0] != out_f[:, 2]).all(), "degenerate face survived"
    # Decimating must not move the surface somewhere else.
    assert np.allclose(out_v.mean(axis=0), vertices.mean(axis=0), atol=3.0)


def test_laplacian_smooth_shrinks_roughness(mni_mesh):
    """Displace vertices along their own normals, then check smoothing pulls them back."""
    vertices, faces, normals = mni_mesh
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1.5, len(vertices))[:, None] * normals
    noisy = vertices + noise

    smoothed = mesh.laplacian_smooth(noisy, faces, iterations=8)
    before = float(np.linalg.norm(noisy - vertices, axis=1).mean())
    after = float(np.linalg.norm(smoothed - vertices, axis=1).mean())
    assert after < before, f"smoothing increased the deviation ({after:.3f} >= {before:.3f})"


# ------------------------------------------------------------------------ projection

def test_view_basis_is_orthonormal():
    for view in viz.COHORT_VIEWS + [(45.0, 20.0), (0.0, -90.0)]:
        right, up, towards = viz._basis(view)
        for vector in (right, up, towards):
            assert np.isclose(np.linalg.norm(vector), 1.0)
        assert abs(np.dot(right, up)) < 1e-9
        assert abs(np.dot(right, towards)) < 1e-9


def test_cohort_views_orientation_cues_are_right():
    """The lateral panel must put anterior on the left, or the figure is mirrored."""
    lateral = viz.COHORT_VIEWS[0]
    right, up, _ = viz._basis(lateral)
    assert np.allclose(right, [0, -1, 0])          # image-right is posterior
    assert np.allclose(up, [0, 0, 1])              # image-up is superior
    assert lateral["cues"] == ("A", "P", "S", "I")


def test_left_hemisphere_lands_on_the_L_side():
    """All contacts are left-hemisphere, so in the inferior view they must be on `L`."""
    inferior = viz.COHORT_VIEWS[1]
    left, right_, _, _ = inferior["cues"]
    assert (left, right_) == ("R", "L")
    u, _, _ = viz.project(np.array([[-60.0, 0.0, 0.0]]), inferior)
    assert u[0] > 0, "a left-hemisphere point must project to the image-right (L) side"


# --------------------------------------------------------- native-space relocation

def test_native_snapped_columns_exist(labeled_contacts):
    for column in ("x_native_snap", "y_native_snap", "z_native_snap",
                   "native_displacement_mm", "native_snap_method"):
        assert column in labeled_contacts.columns


def test_native_relocation_obeys_the_same_invariants(labeled_contacts):
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    assert kept.native_displacement_mm.max() <= config.SNAP_MAX_MM + 1e-9

    moved = kept[kept.native_snap_method.isin([relocate.SHANK, relocate.NEAREST])]
    assert (moved.native_label_before == "").all()
    assert (moved.native_label_after != "").all()

    unmoved = kept[kept.native_snap_method == relocate.NONE]
    assert np.allclose(unmoved[["x_native", "y_native", "z_native"]].to_numpy(float),
                       unmoved[["x_native_snap", "y_native_snap", "z_native_snap"]]
                       .to_numpy(float))


def test_native_shank_moves_are_collinear(labeled_contacts):
    shank = labeled_contacts[labeled_contacts.native_snap_method == relocate.SHANK]
    if shank.empty:
        pytest.skip("no native shank relocations")
    for _, row in shank.iterrows():
        displacement = np.array([row.x_native_snap - row.x_native,
                                 row.y_native_snap - row.y_native,
                                 row.z_native_snap - row.z_native])
        axis = np.array([float(v) for v in row.native_snap_axis.split(",")])
        assert np.linalg.norm(np.cross(displacement, axis)) < 1e-6, row.contact


def test_native_positions_are_not_the_mni_ones(labeled_contacts):
    """Guards against the figure silently plotting MNI coordinates on a native surface."""
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    assert not np.allclose(kept[["x_snap", "y_snap", "z_snap"]].to_numpy(float),
                           kept[["x_native_snap", "y_native_snap", "z_native_snap"]]
                           .to_numpy(float))
