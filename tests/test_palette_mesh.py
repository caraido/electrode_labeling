"""Palette pinning, mesh geometry, and native-space relocation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from electrode_labeling import config, mesh, palette, relocate, viz
from .conftest import needs_share


# ------------------------------------------------------------------------ the palette

def test_pinned_set_loads_and_is_self_consistent():
    named = palette.named()
    assert len(named) >= 12
    assert len(set(named)) == len(named), "a region appears in two families"
    for family in palette.load_pinned():
        assert family in palette.FAMILY_HUES, f"{family!r} has no hue"


def test_named_set_does_not_depend_on_the_data(labeled_contacts):
    """Colour must follow the region, never its rank.

    The named set is read from `region_palette.json`, so subsetting the data must not
    change any colour.  Re-pinning is a separate, deliberate command.
    """
    before = palette.named()
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    subset = kept[kept.patient != "AA"]                    # pretend a participant is absent
    assert palette.assign(subset["primary_label"].head(20)) == \
           [palette.color_of(str(v)) for v in subset["primary_label"].head(20)]
    assert palette.named() == before                       # unchanged by the subsetting


def test_repin_keeps_a_surviving_region_in_its_family():
    """The property that makes re-pinning safe as the cohort grows.

    A region that survives a re-pin must stay in the same family, because the family is
    what carries the hue.  Membership may change; hue may not.
    """
    pinned = sum(palette.load_pinned().values(), [])
    counts = {label: 100 - i for i, label in enumerate(palette.named())}
    counts["Left AnG angular gyrus"] = 999           # a newcomer that outranks everything
    proposed, _ = palette.propose(counts, n_named=len(palette.named()))
    for family, members in proposed.items():
        for member in members:
            if member in pinned:
                assert palette.LABEL_FAMILY[member] == family, \
                    f"{member} changed family, so its hue would change"


#: Parietal is split across two hue families -- ventral (`parietal`) and dorsal
#: (`dorsal parietal`) -- because a four-member family held the palette's worst pairs.  The
#: original requirement was never about *one* family, it was that none of these regions
#: silently loses its colour, so both tests below check the regions, not the family.
#:
#: Precuneus left on 2026-08-07: it is medial, and the analysis is now temporal-parietal
#: *surface* only, so `dorsal parietal` is down to superior parietal lobule alone.
_PARIETAL = {"Left SMG supramarginal gyrus", "Left AnG angular gyrus",
             "Left SPL superior parietal lobule"}


def test_parietal_regions_are_named_in_full():
    """Requested explicitly: parietal coverage sits in few participants, so a count-based
    cutoff kept dropping it and left those participants half-anonymous."""
    assert _PARIETAL <= set(palette.named())
    families = {label: family for family, (_, members) in palette.families().items()
                for label in members}
    assert {families[label] for label in _PARIETAL} == {"parietal", "dorsal parietal"}
    assert "Left PCu precuneus" not in palette.named(), "precuneus is medial, and out"


def test_always_named_families_survive_a_low_count():
    """A forced family must not be crowded out by high-count regions elsewhere."""
    counts = {"Left SMG supramarginal gyrus": 1, "Left AnG angular gyrus": 1,
              "Left SPL superior parietal lobule": 1,
              "aMTG": 500, "pMTG": 400, "aSTG": 300}
    proposed, _ = palette.propose(counts, n_named=1)
    assert _PARIETAL <= {m for members in proposed.values() for m in members}


def test_no_family_holds_more_than_the_ladder_separates_well():
    """The constraint the split exists to enforce.

    Four members in one family put the palette's four worst pairs inside `frontal` and
    `parietal` (worst 4.11); splitting them took the worst pair to 7.84.  A family growing
    back past three would undo that silently, so it is asserted rather than remembered.
    """
    for scheme in palette.SCHEMES:
        for family, (_, members) in palette.families(scheme=scheme).items():
            assert len(members) <= 3, f"{scheme} {family} holds {len(members)}: {members}"


def test_excluded_regions_are_never_named():
    """A region the analysis sets aside must not hold a legend slot.

    This used to also assert that an excluded label had *no family entry at all*, which was
    a proxy for the real property.  The proxy stopped being true on 2026-08-07: insula,
    cingulate, entorhinal, parahippocampal, precuneus and the whole frontal set left the
    analysis but keep their `LABEL_FAMILY` entries on purpose, so that re-widening the scope
    is a one-line change in `config` rather than an archaeology exercise in `palette`.

    What is asserted instead is the property itself, both ways round: nothing excluded is in
    the pinned set, and `propose()` will not name one **even if handed a count for it**.
    That second half is why `propose` filters on `exclusion_reason` directly rather than
    trusting `cli repin` to pass analysis-set counts -- the guarantee has to belong to the
    function, not to one of its callers.
    """
    # NMM only: `config.exclusion_reason` speaks the NMM vocabulary, and the DK scheme has
    # its own names for the same cortex (`angular` against `AnG angular gyrus`) plus regions
    # NMM has no parcel for at all (`pSTS`).  Asking it about a DK label answers a different
    # question.  The DK side is checked against its own list, below.
    for label in palette.named():
        assert config.exclusion_reason(label) == "", f"{label} is excluded but named"

    surface = pytest.importorskip("electrode_labeling.surface")
    dk_named = set(palette.named(scheme="dk"))
    for reason, labels in surface.DK_EXCLUDED_REGIONS.items():
        assert not (dk_named & set(labels)), f"{reason}: {dk_named & set(labels)}"

    excluded = {"insula", "cingulate", "parahippocampal", "orbitofrontal", "IFG",
                "Left PCu precuneus", "Left Ent entorhinal area",
                "Left MFG middle frontal gyrus", "Left PrG precentral gyrus"}
    counts = {label: 999 for label in excluded}
    counts.update({"aMTG": 10, "pMTG": 9})
    proposed, _ = palette.propose(counts, n_named=16)
    named = {m for members in proposed.values() for m in members}
    assert not (named & excluded), named & excluded


def test_repin_warns_rather_than_inventing_a_family(monkeypatch):
    """The warning that keeps growing the palette a deliberate act.

    It has to be probed with a region that is **in scope but unfamilied**, which is the only
    case that now matters: an out-of-scope region is dropped before it can reach the warning,
    and that is the right order -- a region the analysis does not use needs no colour and no
    complaint.  Both halves are asserted, because getting the order backwards would either
    spam the warning or hide it.
    """
    monkeypatch.setattr(config, "ANALYSIS_REGIONS",
                        config.ANALYSIS_REGIONS + ("Newly Scoped Gyrus",))
    _, warnings = palette.propose({"Left Newly Scoped Gyrus": 999}, n_named=4)
    assert any("no family" in w for w in warnings)

    proposed, warnings = palette.propose({"Left Nonexistent Gyrus": 999}, n_named=4)
    assert not any("no family" in w for w in warnings), \
        "an out-of-scope region needs no colour and no warning"
    assert not any(proposed.values())


def test_every_named_region_has_a_distinct_colour():
    colors = [palette.color_of(label) for label in palette.named()]
    assert len(set(colors)) == len(colors)
    assert palette.OTHER_COLOR not in colors, "a named region must never take the other grey"


def _lab(hexes):
    from skimage.color import rgb2lab
    rgb = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in hexes])
    return rgb2lab(rgb.reshape(-1, 1, 3)).reshape(-1, 3)


def _dE(one, other):
    from skimage.color import deltaE_ciede2000
    return float(deltaE_ciede2000(one[None], other[None])[0])


def _worst_pair(hexes):
    """Worst CIEDE2000 separation over all pairs -- the number the palette is tuned on."""
    import itertools
    lab = _lab(hexes)
    return min(_dE(lab[i], lab[j]) for i, j in itertools.combinations(range(len(hexes)), 2))


def test_the_palette_keeps_the_separation_the_split_bought():
    """Guards the measured gain, so a future re-pin cannot quietly give it back.

    Capping families at two took the worst pair from 4.11 to 7.84.  The floor here is 6.5,
    below the achieved value but well above where it started -- a regression means someone
    grew a family or changed a hue without re-measuring.
    """
    for scheme in palette.SCHEMES:
        colors = palette.region_colors(scheme=scheme)
        hexes = [colors[label] for label in palette.named(scheme=scheme)]
        worst = _worst_pair(hexes)
        assert worst > 6.5, f"{scheme}: worst pair is {worst:.2f}"


def test_region_colours_never_collide_with_the_qc_colours():
    """Region uses hue, QC uses lightness -- and they must not meet in the middle.

    Red used to mean "set aside" in three QC figures and now means dorsal frontal in the
    coverage figures, which a reader sees side by side.  The QC figures moved to an
    achromatic ramp for exactly that reason; this asserts they stayed there.
    """
    qc = sorted(set(list(viz.USAGE_COLORS.values()) + list(viz.AGREEMENT_COLORS.values())
                    + [viz.UNUSED_COLOR, palette.OTHER_COLOR]))
    qc_lab = _lab(qc)
    for scheme in palette.SCHEMES:
        colors = palette.region_colors(scheme=scheme)
        named = list(palette.named(scheme=scheme))
        region_lab = _lab([colors[label] for label in named])
        for label, one in zip(named, region_lab):
            nearest = min(zip((_dE(one, q) for q in qc_lab), qc))
            assert nearest[0] > 8.0, (f"{scheme} {label} ({colors[label]}) is only "
                                      f"{nearest[0]:.1f} from the QC colour {nearest[1]}")


def test_unnamed_regions_fall_through_to_grey():
    for label in ("Left Caudate", "Left ACgG anterior cingulate gyrus",
                  "Left Putamen", "unassigned", ""):
        assert palette.color_of(label) == palette.OTHER_COLOR
    # and so do the regions excluded from the analysis
    for label in ("Left PrG precentral gyrus", "Left LiG lingual gyrus"):
        assert palette.color_of(label) == palette.OTHER_COLOR


def test_anterior_shade_is_lighter_within_a_family():
    for family, (_, members) in palette.families().items():
        if len(members) < 2:
            continue
        lightness = [palette.luminance(palette.color_of(m)) for m in members]
        assert lightness == sorted(lightness, reverse=True), \
            f"{family}: shades must run light (anterior) -> dark (posterior), got {members}"


def test_family_members_share_a_hue():
    """A family's shades must be the same hue, or the grouping conveys nothing.

    Compared **circularly**: hue wraps at 0/1, so the red family's two shades come out as
    0.000 and 0.999, which a linear `max - min` reads as a full-circle drift.  That is not a
    hypothetical -- it is what happened the moment red entered the palette.
    """
    import colorsys
    for scheme in palette.SCHEMES:
        for family, (_, members) in palette.families(scheme=scheme).items():
            hues = []
            for member in members:
                color = palette.color_of(member, scheme)
                rgb = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
                hues.append(colorsys.rgb_to_hls(*rgb)[0])
            spread = max(min(abs(a - b), 1 - abs(a - b)) for a in hues for b in hues)
            assert spread < 0.02, f"{scheme} {family}: hues drift across shades ({hues})"


def test_every_named_region_has_a_display_name():
    """Short enough for a legend, and never a raw NMM string with its abbreviation in it."""
    for label in palette.named():
        shown = palette.display(label)
        assert shown and len(shown) <= 20, f"{label!r} -> {shown!r}"
        assert not shown.startswith("Left "), f"{label!r} kept its hemisphere prefix"


def test_legend_covers_every_named_region_plus_other():
    entries = palette.legend_entries()
    assert len(entries) == len(palette.named()) + 1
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


# ------------------------------------------------------- labels come from native space

def test_every_kept_contact_is_labelled(labeled_contacts):
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    assert kept.primary_label.notna().all()
    assert (kept.primary_label.astype(str).str.len() > 0).all()


def test_no_mni_derived_label_survives(labeled_contacts):
    """`Do not label based on the MNI brain` -- enforced, not just intended."""
    for column in ("mni_primary_label", "mni_parcel", "anatmacro_label"):
        assert column not in labeled_contacts.columns


def test_subdivision_planes_are_per_participant():
    """The a/p boundary is now patient-specific, so it has to be written out."""
    path = config.output_dir() / "subdivision_planes.csv"
    if not path.exists():
        pytest.skip("subdivision_planes.csv not written; run `cli label`")
    planes = pd.read_csv(path)
    assert set(planes.patient) == set(config.patients())
    # Two participants must not share a centroid: that would mean the plane was not
    # actually rebuilt from their own anatomy.
    for parcel, group in planes.groupby("parcel"):
        assert group.centroid_y.nunique() > 1, f"{parcel}: identical plane for everyone"


def test_anterior_half_is_anterior_for_every_participant(labeled_contacts):
    """Asserted per participant, because each has their own split plane."""
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    for patient, group in kept.groupby("patient"):
        for anterior, posterior in (("aMTG", "pMTG"), ("aSTG", "pSTG"),
                                    ("aITG", "pITG"), ("aFus", "pFus")):
            a = group[group.primary_label == anterior].y_native_snap
            p = group[group.primary_label == posterior].y_native_snap
            if len(a) and len(p):
                assert a.mean() > p.mean(), f"{patient}: {anterior} is not anterior to {posterior}"


def test_split_distance_sign_matches_the_label(labeled_contacts):
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    subdivided = kept[kept.primary_label.str.match(r"^[ap][A-Z]")]
    assert len(subdivided) > 0
    anterior = subdivided[subdivided.primary_label.str.startswith("a")]
    posterior = subdivided[subdivided.primary_label.str.startswith("p")]
    assert (anterior.split_distance_mm >= 0).all()
    assert (posterior.split_distance_mm < 0).all()


# -------------------------------------------------------------------- figure geometry

def test_every_patient_view_puts_anterior_left():
    """Checked for **both** atlas figure sets, which must use the same angles.

    The DK panels are drawn at the NMM panels' angles on purpose -- the search maximises
    separation of the dots and does not depend on their colour -- so a divergence here would
    mean the two sets can no longer be compared by eye.
    """
    frames = {}
    for atlas in ("nmm", "dk"):
        path = config.figures_dir(atlas) / "patient_native" / "view_angles.csv"
        if not path.exists():
            pytest.skip(f"{atlas} view_angles.csv not written; run `cli figures`")
        frames[atlas] = pd.read_csv(path).set_index("display_id").sort_index()
        for _, row in frames[atlas].iterrows():
            assert viz.anterior_is_left((row.azim_deg, row.elev_deg)), \
                f"{atlas} {row.name}: anterior is not on the left at " \
                f"azim {row.azim_deg}, elev {row.elev_deg}"
    assert frames["nmm"][["azim_deg", "elev_deg"]].equals(
        frames["dk"][["azim_deg", "elev_deg"]]), \
        "the DK panels are drawn at different angles from the NMM ones"


def test_best_view_respects_the_constraint():
    rng = np.random.default_rng(0)
    points = rng.normal(0, 20, (40, 3)) + np.array([-50.0, -20.0, 0.0])
    assert viz.anterior_is_left(viz.best_view(points))


def test_path_alpha_is_denser_at_the_rim():
    """Opacity must rise towards the silhouette, where the ray crosses more tissue."""
    facing = np.array([1.0, 0.8, 0.5, 0.3, 0.15, 0.0])
    alpha = viz._path_alpha(facing, viz.ALPHA_FRONT)
    assert np.all(np.diff(alpha) >= -1e-12), "alpha must not fall as the face turns edge-on"
    assert alpha[0] == pytest.approx(viz.ALPHA_FRONT, abs=1e-9), "face-on == the base value"
    assert alpha.max() <= viz.ALPHA_CAP + 1e-9
    assert alpha[-1] > alpha[0] * 2, "the rim should be markedly denser than the centre"
