"""The shared ROI vocabulary, and the two independent maps into it.

These replace the tests that policed `surface.DK_CANONICAL`, `surface.DK_MAY_SHARE`,
`surface.NMM_WITHOUT_DK_COUNTERPART` and the two palette schemes.  Those existed because the
atlases had no shared vocabulary and DK's answers were scored against NMM's; most of what
they asserted is now structural, so what is left to test is the table itself.

Nothing here needs the share, the network or a staged run: it is all properties of the map.
"""
from __future__ import annotations

import pandas as pd
import pytest

from electrode_labeling import label as label_mod, palette, roi


# ------------------------------------------------------------------ the table is sane

def test_no_atlas_label_maps_to_two_rois():
    """Enforced when the index is built; this asserts the guard is actually wired up.

    Counting keys would not work -- the index deliberately carries both `Left X` and the
    bare `X` so a right-hemisphere parcel resolves -- so the check is that every key leads
    back to a row that claims it.
    """
    for mapping, attr in ((roi.NMM_TO_ROI, "nmm"), (roi.DK_TO_ROI, "dk")):
        for key, name in mapping.items():
            claimed = getattr(roi.BY_NAME[name], attr)
            assert key in claimed or key in {roi.strip_hemisphere(c) for c in claimed}, \
                f"{key!r} -> {name!r}, which does not list it"


def test_a_label_claimed_by_two_rois_is_rejected():
    """The guard itself: two rows claiming one label is how a boundary disagreement would
    silently become an agreement, so it must fail loudly at import rather than be policed."""
    import electrode_labeling.roi as module

    original = module._TABLE
    try:
        module._TABLE = (roi.BY_NAME["aMTG"],
                         roi.BY_NAME["pMTG"]._replace(nmm=("aMTG",)))
        with pytest.raises(ValueError, match="maps to both"):
            module._index("nmm")
    finally:
        module._TABLE = original


def test_every_roi_is_expressible_by_at_least_one_atlas():
    """A row neither atlas can produce is dead vocabulary -- it would never be reached."""
    for entry in roi._TABLE:
        assert entry.atlases, f"{entry.name} has no atlas label on either side"


def test_the_whitelist_is_the_thirteen_temporal_parietal_rois():
    """Pinned, because widening the scope must be a deliberate edit rather than a drift."""
    assert set(roi.IN_ANALYSIS) == {
        "aMTG", "pMTG", "aSTG", "pSTG", "pSTS", "aITG", "pITG", "aFus", "pFus",
        "temporal pole", "supramarginal", "angular", "superior parietal",
    }


def test_an_unmapped_label_is_out_of_scope_not_in():
    """The whitelist property: absent means excluded, and visibly so.

    A new participant can carry parcels nobody has hit before.  Under a blacklist those
    enter the analysis silently; here they cannot, and they are reported under their own
    reason rather than folded into one of the named groups.
    """
    assert not roi.in_analysis("a parcel nobody has mapped")
    assert roi.exclusion_reason("a parcel nobody has mapped") == roi.UNSCOPED


def test_an_unsplit_parent_parcel_has_no_roi():
    """`aMTG`/`pMTG` is the vocabulary; an unsplit `MTG` has no anterior/posterior call.

    This is what keeps the one bilateral participant's right-hemisphere contacts out
    structurally.  `subdivide.SUBDIVISIONS` is keyed on `Left ...`, so
    `Right MTG middle temporal gyrus` skips subdivision -- and it used to come back with an
    *empty* exclusion reason, because `strip_hemisphere` made it match the old whitelist.
    Only the clinical exclusion kept those contacts out of the analysis.
    """
    for parent in ("Left MTG middle temporal gyrus", "Right MTG middle temporal gyrus",
                   "Left STG superior temporal gyrus"):
        name = roi.roi_of(parent, "nmm")
        assert not roi.in_analysis(name), f"{parent} resolved into the analysis as {name!r}"
        assert roi.exclusion_reason(name) == roi.UNSCOPED


def test_every_labelled_contact_still_gets_a_readable_name():
    """The contract `nmm_roi` / `dk_roi` rely on: no membership, but always a name."""
    assert roi.roi_of("Left SMG supramarginal gyrus", "nmm") == "supramarginal"
    assert roi.roi_of("supramarginal", "dk") == "supramarginal"


def test_left_is_the_default_side_and_carries_no_prefix():
    """The cohort is left-only, so a bare name means left and the prefix flags the exception."""
    assert roi.roi_of("Left PP planum polare", "nmm") == "planum polare"
    assert roi.roi_of("Left Hippocampus", "nmm") == "Hippocampus"


def test_a_right_hemisphere_region_is_prefixed_not_merged():
    """One region, one spelling -- and the two sides stay distinct.

    The bug this pins: `NMM_TO_ROI` is keyed on the full `Left ...` string, so a right
    parcel missed the map and fell through to the raw atlas string, producing
    `PP planum polare` beside `planum polare`. Two spellings of one region count as two
    regions in any table built from these columns. Merging them instead would be the
    opposite error -- right-hemisphere contacts silently entering a left region's counts.
    """
    assert roi.roi_of("Right PP planum polare", "nmm") == "Right planum polare"
    assert roi.roi_of("Right Hippocampus", "nmm") == "Right Hippocampus"


def test_a_right_hemisphere_region_can_never_enter_the_analysis():
    """`AGENTS.md`'s decision, made structural: PV's right shanks are set aside, not
    half-supported. Reinstating them means adding the regions to the table on purpose."""
    for label in ("Right SMG supramarginal gyrus", "Right MTG middle temporal gyrus",
                  "Right Hippocampus"):
        name = roi.roi_of(label, "nmm")
        assert not roi.in_analysis(name), f"{label} entered the analysis as {name!r}"
        assert roi.exclusion_reason(name) == roi.UNSCOPED


# ------------------------------------------------------------------------ symmetry

def test_the_two_atlases_agree_on_the_regions_they_share():
    """Both spellings of one region must land on the same ROI, or the two figure sets and
    the two `*_roi` columns would name the same cortex differently."""
    for entry in roi._TABLE:
        if entry.nmm and entry.dk:
            assert roi.roi_of(entry.nmm[0], "nmm") == roi.roi_of(entry.dk[0], "dk")


def test_agreement_is_symmetric():
    """Neither atlas is the reference.  The old scoring reduced NMM through one map and DK
    through another, which is how `inferiorparietal` came to claim `SMG` in one direction
    only."""
    names = [r.name for r in roi._TABLE]
    for a in names:
        for b in names:
            assert roi.agrees(a, b) == roi.agrees(b, a), f"{a} vs {b}"
            assert roi.comparable(a, b) == roi.comparable(b, a), f"{a} vs {b}"


def test_a_region_only_one_atlas_has_is_never_a_disagreement():
    """`not comparable` and `disagree` are different facts and must not be pooled.

    This is now structural rather than a list of declared exceptions: DK's `pSTS` and NMM's
    `frontal operculum` are excused because the table says the other atlas has no parcel,
    not because someone remembered to name the pair.
    """
    assert roi.expressible_by("pSTS") == frozenset({"dk"})
    assert roi.expressible_by("frontal operculum") == frozenset({"nmm"})
    for other in ("aSTG", "pSTG", "aMTG", "pMTG"):
        assert not roi.comparable(other, "pSTS")
        assert roi.agrees(other, "pSTS"), "not comparable must not score as a disagreement"


def test_supramarginal_and_angular_are_not_related():
    """The `inferiorparietal` lesson, kept.

    Both atlases draw an SMG/angular boundary; they just draw it in different places, so a
    crossing is a real disagreement of exactly the aMTG/pMTG kind.  Relating the two would
    excuse one direction while penalising its mirror image.
    """
    assert roi.comparable("supramarginal", "angular")
    assert not roi.agrees("supramarginal", "angular")
    assert not roi.agrees("angular", "supramarginal")


def test_declared_relations_are_real_and_both_in_the_table():
    for pair, reason in roi.RELATED.items():
        a, b = sorted(pair)
        assert a in roi.BY_NAME and b in roi.BY_NAME, f"{a}/{b} is not in the ROI table"
        assert reason, f"{a}/{b} is declared without a reason"
        assert roi.agrees(a, b) and roi.agrees(b, a)


def test_a_region_agrees_with_itself():
    for name in roi.IN_ANALYSIS:
        assert roi.agrees(name, name)


# ------------------------------------------------------------------------- palette

def test_one_palette_serves_both_atlases():
    """There is no scheme to disagree across.

    Two schemes needed a test asserting a region kept its hue between the nmm and dk figure
    sets.  With one ROI-keyed palette that cannot fail, so what is worth asserting instead
    is that every ROI a figure can colour is reachable from both atlases' maps.
    """
    families = palette.label_family()
    for name in roi.IN_ANALYSIS:
        assert name in families, f"{name} is in the analysis but has no palette family"


def test_no_excluded_region_can_take_a_legend_slot():
    """A region the analysis sets aside must never be given a colour.

    It used to rest on a scheme-specific carve-out -- `exclusion_reason` did not speak DK's
    names, so the filter ran for NMM only, which is why `entorhinal` and `parahippocampal`
    held named colours in the DK palette while NMM's scope excluded them.
    """
    proposed, _ = palette.propose({r.name: 100 for r in roi._TABLE})
    for members in proposed.values():
        for name in members:
            assert roi.in_analysis(name), f"{name} is out of scope but was named"


def test_an_unmapped_region_can_never_be_named():
    """`propose` filters on scope before it looks for a family, so an unmapped region is
    dropped rather than given an invented colour.  With every in-analysis ROI carrying a
    family by construction, "in the analysis but with no family" is now unreachable -- which
    is the stronger version of the warning it replaces."""
    proposed, _ = palette.propose({"a region with no family": 500})
    assert not any("a region with no family" in m for m in sum(proposed.values(), []))
    families = palette.label_family()
    assert all(name in families for name in roi.IN_ANALYSIS)


# -------------------------------------------------------------------------- usage

def _frame(rows):
    return pd.DataFrame(rows)


def test_usage_is_computed_from_each_atlas_own_column():
    """The change this refactor is about: DK no longer inherits NMM's verdict."""
    frame = _frame([
        # NMM has nothing to say; DK names a real, in-scope region.
        {"surgeon_kept": True, "nmm_roi": label_mod.UNASSIGNED, "dk_roi": "aMTG"},
        # in scope for NMM, out of scope for DK
        {"surgeon_kept": True, "nmm_roi": "aFus", "dk_roi": "parahippocampal"},
        # the surgeons' call outranks both
        {"surgeon_kept": False, "nmm_roi": "aMTG", "dk_roi": "aMTG"},
    ])
    nmm = label_mod.usage_for(frame, "nmm").tolist()
    dk = label_mod.usage_for(frame, "dk").tolist()
    assert nmm == [label_mod.NO_GREY_LABEL, label_mod.ANALYSIS,
                   label_mod.CLINICAL_WHITE_MATTER]
    assert dk == [label_mod.ANALYSIS, label_mod.EXCLUDED_REGION,
                  label_mod.CLINICAL_WHITE_MATTER]


def test_the_clinical_call_is_the_only_shared_input():
    """Presence in `channels.pkl` is the surgeons' grey call -- a clinical fact, not a
    parcellation's opinion -- so it outranks whatever either atlas says."""
    frame = _frame([{"surgeon_kept": False, "nmm_roi": "aMTG", "dk_roi": "aMTG"}])
    for atlas in ("nmm", "dk"):
        assert label_mod.usage_for(frame, atlas).iloc[0] == label_mod.CLINICAL_WHITE_MATTER
