"""The Desikan-Killiany surface path.

This path has **no equivalent of the LeGUI cross-check**.  The volumetric labeller could be
validated against an independent MATLAB implementation of the same query, exactly, on all
1547 contacts; nothing outside this project has computed DK labels for these electrodes.
So the checks here are of a different and weaker kind, and are grouped by what each one can
actually rule out:

1. **The transform** -- the two published matrices are inverses, the shift is the right
   size, and pushing fsaverage through it lands *more* of its surface inside NMM's cortical
   ribbon than leaving it alone.  That last one is the closest thing to an outside check
   available, and it is why it is asserted rather than merely printed.
2. **The vocabulary** -- every parcel named in a merge, a subdivision or the canonical map
   exists in the annotation.  A typo would silently send a whole region to grey.
3. **The geometry** -- the a/p split behaves like the volumetric one, and every analysis
   contact is near the cortical surface, which it must be now that the analysis set is
   entirely cortical.
4. **The taxonomy** -- no subcortical label survives into the analysis set.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from electrode_labeling import config, label as label_mod, palette, subdivide
from .conftest import needs_share


def _surface():
    surface = pytest.importorskip("electrode_labeling.surface")
    try:
        surface.fetch(quiet=True)
    except OSError as error:                      # no network and nothing cached
        pytest.skip(f"fsaverage not cached and not reachable: {error}")
    return surface


@pytest.fixture(scope="module")
def surf():
    return _surface()


@pytest.fixture(scope="module")
def lh(surf):
    return surf.fsaverage("lh")


# ------------------------------------------------------------------------- the transform

def test_the_two_matrices_are_inverses(surf):
    """The check that neither was mistyped.

    Both are transcribed from the FreeSurfer wiki to four decimals, and the wiki states
    they are inverses of each other.  A single wrong digit shows up here at ~1e-3, well
    above the ~4.5e-5 that four-decimal rounding alone produces.
    """
    product = surf.MNI305_TO_MNI152 @ surf.MNI152_TO_MNI305
    error = np.abs(product - np.eye(4)).max()
    assert error < 1e-3, f"max |A@B - I| = {error}"
    assert error > 0, "exactly zero would mean one was computed from the other, not read"


def test_it_is_not_a_talairach_transform(surf):
    """`icbm_spm2tal` and Brett's `mni2tal` both target Talairach, not MNI305.

    Applying either before an fsaverage lookup *adds* error.  The signatures differ
    unmistakably: a Talairach transform scales z by ~0.92-0.94 and is often piecewise in z,
    whereas the MNI152<->MNI305 affine is within 0.3% of identity in every diagonal term and
    is a single matrix.
    """
    diagonal = np.diag(surf.MNI152_TO_MNI305)[:3]
    assert np.allclose(diagonal, 1.0, atol=0.01), diagonal
    for matrix in (surf.MNI152_TO_MNI305, surf.MNI305_TO_MNI152):
        assert np.allclose(matrix[3], [0, 0, 0, 1])


def test_the_shift_is_millimetres_not_centimetres(surf, lh):
    """~1-2 mm is the published scale.  Near zero means it was never applied."""
    shift = np.linalg.norm(surf.to_mni152(lh.vertices) - lh.vertices, axis=1)
    assert 1.0 < np.median(shift) < 4.0, np.median(shift)


@needs_share
def test_the_transform_direction_is_the_one_that_fits_nmm(surf):
    """The closest thing this path has to an outside check.

    NMM.nii is in MNI152.  Push all 163842 fsaverage vertices through each candidate
    direction and count how many land inside its cortical ribbon: bringing fsaverage *into*
    MNI152 should beat leaving it alone, which should beat the reverse.  163k points give
    this power the 1050 contacts do not -- contact-to-pial distance is ~2.5 mm median while
    the two candidate directions differ by only ~4.4 mm, so the obvious test on the
    contacts themselves cannot separate them.
    """
    check = surf.transform_check()
    assert (check["in_nmm_grey_305_to_152"]
            > check["in_nmm_grey_identity"]
            > check["in_nmm_grey_152_to_305"]), check


# ------------------------------------------------------------------------ the vocabulary

def test_every_merged_parcel_is_a_real_annotation_label(surf, lh):
    """A typo in DK_MERGES would send a whole region to grey without an error."""
    for roi, members in surf.DK_MERGES.items():
        for member in members:
            assert member in lh.names, f"{roi}: {member!r} is not a DK parcel"


def test_every_subdivided_parcel_is_a_real_annotation_label(surf, lh):
    for parcel in surf.DK_SUBDIVISIONS:
        assert parcel in lh.names, parcel


def test_merge_and_subdivide_are_disjoint(surf):
    merged = {m for members in surf.DK_MERGES.values() for m in members}
    assert not (merged & set(surf.DK_SUBDIVISIONS))


def test_excluded_dk_regions_are_real_and_have_no_palette_family(surf, lh):
    """Mirrors the NMM rule: a region the analysis sets aside must not be nameable."""
    for reason, labels in surf.DK_EXCLUDED_REGIONS.items():
        for name in labels:
            assert name in lh.names, f"{reason}: {name!r} is not a DK parcel"
            assert name not in palette.LABEL_FAMILY_DK, \
                f"{name} is both excluded and nameable"


def test_canonical_map_covers_every_roi_the_pipeline_can_produce(surf, lh):
    """Any ROI missing from DK_CANONICAL silently becomes 'not comparable'."""
    merges = surf.DK_MERGES
    produced = set()
    for name in lh.names:
        if name in surf.DK_NON_CORTICAL:
            continue
        roi = subdivide.apply_merge(name, subdivide.merge_map(merges))
        if roi in surf.DK_SUBDIVISIONS:
            produced.update(surf.DK_SUBDIVISIONS[roi]["labels"])
        else:
            produced.add(roi)
    missing = produced - set(surf.DK_CANONICAL)
    assert not missing, f"no canonical mapping for {sorted(missing)}"


def test_canonical_keys_are_ones_the_nmm_side_can_produce(surf):
    """Both sides must speak the same vocabulary or nothing ever agrees."""
    nmm_keys = set(label_mod._CANONICAL)
    for roi, keys in surf.DK_CANONICAL.items():
        unknown = set(keys) - nmm_keys
        assert not unknown, f"{roi}: {sorted(unknown)} is not a key label._CANONICAL uses"


def test_psts_is_comparable_to_both_banks(surf):
    """It is the banks of the STS; NMM divides that cortex between STG and MTG.

    Scoring it against either alone would count a difference between the atlases as an
    error in a label.
    """
    assert surf.agrees("Left STG superior temporal gyrus", "pSTS")
    assert surf.agrees("Left MTG middle temporal gyrus", "pSTS")
    assert not surf.agrees("Left FuG fusiform gyrus", "pSTS")


def test_dk_angular_is_not_the_inferior_parietal_lobule(surf, lh):
    """DK's `inferiorparietal` excludes supramarginal, despite the name.

    Classically the IPL is supramarginal + angular.  DK carves supramarginal out as its own
    parcel and what is left is essentially the angular gyrus -- disjoint from supramarginal
    and ~28 mm further posterior.  Encoding the *classical* containment made the scoring
    asymmetric: NMM-SMG/DK-inferiorparietal counted as agreement while the mirror-image
    NMM-AnG/DK-supramarginal counted as disagreement.  Both are boundary disagreements.
    """
    smg, ipar = lh.parcel_points("supramarginal"), lh.parcel_points("inferiorparietal")
    assert ipar[:, 1].mean() < smg[:, 1].mean() - 15, "expected DK inferiorparietal to be " \
                                                      "well posterior to supramarginal"
    assert "SMG" not in surf.DK_CANONICAL["angular"]
    # ...and the ROI is renamed, so no figure legend says "inferior parietal" beside a
    # separate "supramarginal".  `dk_parcel` keeps the atlas's own word.
    assert surf.DK_MERGES["angular"] == ("inferiorparietal",)

    matched = ("Left SMG supramarginal gyrus", "Left AnG angular gyrus")
    assert surf.agrees(matched[0], "supramarginal")
    assert surf.agrees(matched[1], "angular")
    # ...and the two crossings are disagreements, in both directions.
    assert not surf.agrees(matched[0], "angular")
    assert not surf.agrees(matched[1], "supramarginal")


def test_two_dk_parcels_never_share_a_structure_undeclared(surf):
    """The guard for the class of error `angular` (DK's `inferiorparietal`) fell into.

    Two different DK ROIs resolving to the same canonical structure turns a boundary
    disagreement into an agreement -- and typically only in one direction, which is what
    makes it hard to notice.  Every real exception is declared in `DK_MAY_SHARE`.
    """
    subdivisions = {label: parcel
                    for parcel, spec in surf.DK_SUBDIVISIONS.items()
                    for label in (*spec["labels"], parcel)}
    rois = sorted(surf.DK_CANONICAL)
    for a, b in itertools.combinations(rois, 2):
        if not set(surf.DK_CANONICAL[a]) & set(surf.DK_CANONICAL[b]):
            continue
        if subdivisions.get(a) and subdivisions.get(a) == subdivisions.get(b):
            continue                      # a/p halves of one parcel -- meant to share
        assert frozenset({a, b}) in surf.DK_MAY_SHARE, (
            f"{a} and {b} both resolve to "
            f"{sorted(set(surf.DK_CANONICAL[a]) & set(surf.DK_CANONICAL[b]))}; "
            f"declare it in DK_MAY_SHARE with a reason, or fix the mapping")


def test_declared_sharing_is_symmetric(surf):
    """A containment holds whichever atlas said which, so it must be scored both ways."""
    for pair in surf.DK_MAY_SHARE:
        a, b = sorted(pair)
        shared = set(surf.DK_CANONICAL[a]) & set(surf.DK_CANONICAL[b])
        assert shared, f"{a}/{b} is declared as sharing but shares nothing"


def test_every_merged_roi_name_still_resolves(surf):
    """The bug class that cost 55 contacts a verdict.

    `Left POrG posterior orbital gyrus` matched the `orbital` pattern and resolved fine;
    the moment `MERGES` collapsed it to `orbitofrontal` -- which does not contain the
    substring `orbital` -- it resolved to nothing, and every contact carrying it was scored
    "not comparable" against DK, including 51 where **both atlases had said orbitofrontal**.
    Merging renames a label, and a rename can silently break a substring match.
    """
    for roi in subdivide.MERGES:
        assert label_mod.canonical(roi), f"NMM merged ROI {roi!r} resolves to nothing"
    for roi in surf.DK_MERGES:
        assert roi in surf.DK_CANONICAL, f"DK merged ROI {roi!r} has no canonical mapping"
    for spec in list(subdivide.SUBDIVISIONS.values()) + list(surf.DK_SUBDIVISIONS.values()):
        for name in spec["labels"]:
            assert label_mod.canonical(name), f"subdivided label {name!r} resolves to nothing"


def test_orbitofrontal_agrees_with_itself(surf):
    """The specific case: the same word on both sides must be an agreement."""
    assert surf.comparable("orbitofrontal", "orbitofrontal")
    assert surf.agrees("orbitofrontal", "orbitofrontal")


def test_no_dk_counterpart_is_declared_not_accidental(surf):
    """`not comparable` must mean "the other atlas has no such parcel", never "we forgot".

    NMM's frontal operculum has no DK parcel -- that cortex falls inside parsopercularis or
    insula -- so those contacts get no verdict.  The label still resolves in
    `label._CANONICAL` (AnatMacro needs it); what makes it uncomparable is the explicit
    declaration, so a future edit to the canonical map cannot flip the behaviour by accident.
    """
    assert label_mod.canonical("Left FO frontal operculum") == {"FO"}
    assert "FO" in surf.NMM_WITHOUT_DK_COUNTERPART
    assert surf.NMM_WITHOUT_DK_COUNTERPART["FO"]
    assert not surf.comparable("Left FO frontal operculum", "insula")
    assert surf.agrees("Left FO frontal operculum", "insula")      # no verdict, not a miss


def test_agreement_is_not_scored_when_one_side_has_no_counterpart(surf):
    assert surf.agrees("Left Some Unmapped Structure", "aMTG")     # no verdict, not a miss
    assert not surf.comparable("Left Some Unmapped Structure", "aMTG")
    assert surf.comparable("Left MTG middle temporal gyrus", "aMTG")


# -------------------------------------------------------------------------- the geometry

def test_the_annotation_matches_the_surface(lh):
    assert len(lh.parcel) == len(lh.vertices)
    assert lh.faces.max() < len(lh.vertices)
    assert set(lh.names) >= {"middletemporal", "superiortemporal", "fusiform", "insula"}
    # `parcel` holds positions in `names`, not raw annotation keys -- a positional lookup
    # on raw keys would mislabel any parcellation whose keys are sparse.
    assert lh.parcel.min() >= 0 and lh.parcel.max() < len(lh.names)
    assert len(lh.names) == 37, ("DK is 34 cortical parcels plus unknown and corpuscallosum, "
                                 "plus the synthetic `unlabelled` row")


def test_unlabelled_vertices_are_not_silently_given_a_parcel(surf, lh):
    """The medial wall must not end up as insula.

    FreeSurfer writes `-1` for a vertex with no label, and 8.5% of fsaverage vertices carry
    it -- the medial wall.  `-1` is not the table's `unknown` row (which never occurs in
    this data at all), so reading the annotation positionally resolves it to `names[-1]`,
    the *last* row, which is `insula`.  That silently invents ~13900 insula vertices, and
    because the insula is the deepest cortical sheet in the brain they sit exactly where a
    deep contact looks for its nearest cortex.

    This test reads the raw file and asserts the mapping directly, because the failure has
    no symptom -- every count stays plausible and every contact still gets a label.
    """
    import nibabel as nib

    _, annot_path = surf._paths("lh")
    raw = np.asarray(nib.load(str(annot_path)).darrays[0].data, dtype=np.int64)
    missing = raw < 0
    assert missing.any(), "expected fsaverage to carry unlabelled vertices"
    assert 0.02 < missing.mean() < 0.20, missing.mean()

    resolved = np.array(lh.names, dtype=object)[lh.parcel]
    assert (resolved[missing] == surf.UNLABELLED).all()
    assert not lh.cortical[missing].any(), "unlabelled vertices must be out of every vote"
    assert (resolved[~missing] != surf.UNLABELLED).all()

    insula = (resolved == "insula")
    assert insula.sum() < missing.sum(), \
        "insula holds more vertices than the medial wall -- the -1 bug is back"


def test_the_left_hemisphere_surface_is_on_the_left(lh):
    assert lh.vertices[:, 0].mean() < -10


def test_boundary_vertices_are_a_small_minority(lh):
    """If everything is a boundary the margin is meaningless; if nothing is, it is broken."""
    boundary = lh._boundary_mask()
    assert 0.01 < boundary.mean() < 0.20, boundary.mean()


def test_ground_truth_coordinates_land_in_the_expected_parcel(surf):
    """MNI152 coordinates well inside each parcel this project cares about.

    Chosen deep in the gyrus rather than at a landmark: a coordinate near a boundary tests
    the boundary, not the lookup.  Every one of these is at least 4 mm from the nearest
    parcel boundary, so the assertion cannot be flipped by a sub-millimetre change in the
    transform -- which is the point, since this test is about gross correctness (is the
    hemisphere right, is the transform applied at all) rather than precision.

    Fusiform is the entry worth pinning: at x = -52 the ventral surface is already inferior
    temporal, so the coordinate has to be medial enough (x = -38) to be in fusiform proper.
    Likewise precentral has to be anterior to the central sulcus at that height -- y = -20,
    z = 54 is behind it and is postcentral.
    """
    cases = [
        ((-58, -20, -12), "middletemporal"),
        ((-58, -12, 2), "superiortemporal"),
        ((-38, -50, -20), "fusiform"),
        ((-52, -60, -8), "inferiortemporal"),
        ((-38, 4, 2), "insula"),
        ((-50, 26, 10), "parstriangularis"),
        ((-56, -48, 32), "supramarginal"),
        ((-8, -58, 38), "precuneus"),
        ((-24, -30, -18), "parahippocampal"),
        ((-44, -8, 46), "precentral"),
        ((-44, -30, 54), "postcentral"),
    ]
    atlas = surf.fsaverage("lh")
    for xyz, expected in cases:
        got = atlas.query(surf.to_mni305(xyz)[0], config.RADIUS_MM)
        assert got["label"] == expected, f"{xyz} -> {got['label']}, expected {expected}"
        assert got["boundary_margin_mm"] > 4.0, \
            f"{xyz} is only {got['boundary_margin_mm']:.1f} mm from a boundary -- pick a " \
            f"point deeper inside the parcel"


def test_anterior_half_is_anterior(surf, lh):
    """The same invariant the volumetric subdivisions carry."""
    subs = surf.build_subdivisions(lh)
    for parcel, sub in subs.items():
        points = lh.parcel_points(parcel)
        assigned = np.array([sub.assign(p) for p in points])
        posterior, anterior = sub.labels
        assert (points[assigned == anterior][:, 1].mean()
                > points[assigned == posterior][:, 1].mean()), parcel
        assert (assigned == anterior).any() and (assigned == posterior).any(), parcel


def test_the_split_plane_passes_through_the_parcel_centroid(surf, lh):
    subs = surf.build_subdivisions(lh)
    for parcel, sub in subs.items():
        assert np.allclose(sub.centroid, lh.parcel_points(parcel).mean(axis=0))
        assert sub.signed_distance(sub.centroid) == pytest.approx(0.0)


def test_build_takes_a_point_cloud_from_either_source(surf, lh, nmm):
    """One geometry function, two supports -- that is the point of the refactor."""
    volumetric = subdivide.build_from_atlas(nmm, "Left MTG middle temporal gyrus",
                                            axis="y", n=2, labels=("pMTG", "aMTG"))
    surface_based = subdivide.build(lh.parcel_points("middletemporal"), "middletemporal",
                                    axis="y", n=2, labels=("pMTG", "aMTG"))
    assert np.allclose(volumetric.normal, surface_based.normal)
    # Same rule, different brains and different supports -- the planes should be in the
    # same neighbourhood but must not be identical, which would mean one was reused.
    assert 0 < abs(volumetric.centroid[1] - surface_based.centroid[1]) < 25


def test_build_rejects_a_malformed_point_cloud():
    with pytest.raises(ValueError):
        subdivide.build(np.zeros((0, 3)), "empty")
    with pytest.raises(ValueError):
        subdivide.build(np.zeros((5, 2)), "flat")


# ---------------------------------------------------------------- against the real cohort

def test_every_analysis_contact_is_near_the_cortical_surface(labeled_contacts):
    """It must be, now that the analysis set is entirely cortical.

    A violation means the transform, the hemisphere assignment or the exclusion list is
    wrong -- a contact 20 mm from any cortex is not a DK labelling problem, it is a sign
    something upstream put it in the wrong place.
    """
    if "dk_dist_to_surface_mm" not in labeled_contacts.columns:
        pytest.skip("dk columns not computed; run `cli dk`")
    from electrode_labeling import report
    analysis = report.analysis_set(labeled_contacts)
    assert analysis.dk_dist_to_surface_mm.max() < 15.0
    assert analysis.dk_dist_to_surface_mm.median() < 5.0


def test_no_dk_label_is_ever_further_than_the_cap(labeled_contacts, surf):
    if "dk_dist_to_surface_mm" not in labeled_contacts.columns:
        pytest.skip("dk columns not computed; run `cli dk`")
    labelled = labeled_contacts[labeled_contacts.dk_label != ""]
    assert (labelled.dk_dist_to_surface_mm <= surf.DK_MAX_DIST_MM + 1e-9).all()
    unlabelled = labeled_contacts[labeled_contacts.dk_unrepresentable]
    assert (unlabelled.dk_label == "").all()


def test_dk_probability_is_a_fraction(labeled_contacts):
    if "dk_prob" not in labeled_contacts.columns:
        pytest.skip("dk columns not computed; run `cli dk`")
    values = labeled_contacts.dk_prob.dropna()
    assert (values > 0).all() and (values <= 1).all()


def test_the_mni305_columns_are_the_transformed_mni_ones(labeled_contacts, surf):
    if "x_mni305" not in labeled_contacts.columns:
        pytest.skip("dk columns not computed; run `cli dk`")
    expected = surf.to_mni305(labeled_contacts[["x", "y", "z"]].to_numpy(float))
    got = labeled_contacts[["x_mni305", "y_mni305", "z_mni305"]].to_numpy(float)
    assert np.allclose(expected, got)


# --------------------------------------------------------- subcortical leaves the analysis

def test_hippocampus_and_amygdala_are_excluded():
    for name in ("Left Hippocampus", "Left Amygdala", "Right Hippocampus"):
        assert config.exclusion_reason(name) == "subcortical", name


def test_the_cortex_that_looks_subcortical_is_excluded_as_medial_not_subcortical():
    """Entorhinal, parahippocampal and insula are cortex, and the distinction still matters.

    All three left the analysis on 2026-08-07, but as `medial`, not `subcortical`.  That is
    not pedantry: `subcortical` is what makes the analysis set representable on a *surface*
    atlas, and these three have DK surface parcels.  Filing them under `subcortical` would
    make the DK comparability argument say something false.
    """
    for name in ("Left Ent entorhinal area", "Left PHG parahippocampal gyrus",
                 "Left AIns anterior insula", "Left PIns posterior insula",
                 "parahippocampal", "insula"):
        assert config.exclusion_reason(name) == "medial", name


def test_no_subcortical_label_survives_into_the_analysis_set(labeled_contacts):
    from electrode_labeling import report
    analysis = report.analysis_set(labeled_contacts)
    for name in analysis.primary_label.unique():
        assert config.exclusion_reason(name) != "subcortical", name
    # A second, independent pass over the label strings, so a structure added to NMM in
    # future is caught even if nobody remembers to list it in EXCLUDED_REGIONS.
    # `hippocampus`, not `hippocamp`: the *para*hippocampal gyrus is cortex and stays.
    tokens = ("hippocampus", "amygdal", "putamen", "caudate", "pallid", "thalam",
              "accumbens", "basal forebrain")
    for name in analysis.primary_label.unique():
        assert not any(token in name.lower() for token in tokens), name


def test_the_analysis_set_has_no_subcortical_dk_parcel(labeled_contacts):
    """DK's aparc has no subcortical parcels at all, which is the point of the exclusion."""
    if "dk_parcel" not in labeled_contacts.columns:
        pytest.skip("dk columns not computed; run `cli dk`")
    from electrode_labeling import report
    analysis = report.analysis_set(labeled_contacts)
    assert not (analysis.dk_parcel == "").any(), "a contact got no DK parcel at all"


# ----------------------------------------------------------------------------- the palette

def test_both_schemes_draw_from_the_same_family_hues():
    """The whole reason the DK figures are readable beside the NMM ones."""
    for scheme in palette.SCHEMES:
        for family in set(palette._maps(scheme)["family"].values()):
            assert family in palette.FAMILY_HUES, f"{scheme}: {family}"
    for family, members in palette.load_pinned(scheme="dk").items():
        assert palette.FAMILY_HUES[family] == palette.families(scheme="nmm").get(
            family, (palette.FAMILY_HUES[family], ()))[0], family


def test_a_region_keeps_its_hue_across_schemes():
    """Shades may differ where a family has a different number of members; hue may not."""
    nmm_colors = palette.region_colors(scheme="nmm")
    dk_colors = palette.region_colors(scheme="dk")
    shared = set(nmm_colors) & set(dk_colors) - {palette.OTHER}
    assert shared, "the two schemes share no label at all -- the comparison is meaningless"
    nmm_family = {m: f for f, (_, members) in palette.families(scheme="nmm").items()
                  for m in members}
    dk_family = {m: f for f, (_, members) in palette.families(scheme="dk").items()
                 for m in members}
    for label in shared:
        assert nmm_family[label] == dk_family[label], label


def test_the_dk_scheme_names_no_excluded_region():
    surf = _surface()
    named = set(palette.named(scheme="dk"))
    for labels in surf.DK_EXCLUDED_REGIONS.values():
        assert not (named & set(labels)), named & set(labels)


def test_an_unknown_scheme_is_an_error():
    with pytest.raises(ValueError):
        palette.region_colors(scheme="destrieux")
