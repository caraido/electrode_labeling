"""Cohort and join integrity.

A regression in any of these means the cohort silently changed, which is the failure mode
that produces a complete-looking result computed over the wrong contacts.
"""
from __future__ import annotations

import re

import pytest

from electrode_labeling import config, legui
from .conftest import needs_share

#: Contacts per participant, as established when the pipeline was built.  Hard-coded on
#: purpose: these are the numbers every reported N traces back to.
EXPECTED_KEPT = {
    "VB": 50, "CP": 94, "RB": 89, "EM": 82, "AP": 77, "MM": 68,
    "WBH": 94, "LH": 108, "AA": 97, "EH": 108, "DR": 96, "KAW": 87,
    # joined 2026-08-07.  PV is 76 rather than the 92 rows in its channels.pkl: its 16
    # right-hemisphere RA/RB contacts are set aside -- see config.EXCLUDED_CONTACTS.
    "AZ": 99, "SE": 115, "PV": 76,
}
EXPECTED_TOTAL_KEPT = 1340
EXPECTED_TOTAL_LOCALISED = 2025


def test_cohort_is_fifteen():
    """AZ, SE and PV joined on 2026-08-07, so nobody is deferred any more.

    The deferral machinery still has to work -- the next incomplete participant belongs in
    `DEFERRED` rather than being quietly left out -- so it is exercised on a fake key.
    """
    assert config.patients() == ["VB", "CP", "RB", "EM", "AP", "MM", "WBH", "LH",
                                 "AA", "EH", "DR", "KAW", "AZ", "SE", "PV"]
    assert config.DEFERRED == {}
    assert all(v is not None for v in config.PATIENT_IMAGING.values())
    with pytest.raises(KeyError):
        config.imaging_dir("NOBODY")


def test_excluded_contacts_are_named_with_a_reason():
    """A dropped analysis channel has to be visible in source, not just absent."""
    assert config.EXCLUDED_CONTACTS["EH"] == ("W16", "W17", "W18")
    assert len(config.EXCLUDED_CONTACTS["PV"]) == 16
    for patient in config.EXCLUDED_CONTACTS:
        assert config.EXCLUDED_REASON.get(patient), f"{patient} excluded without a reason"


def test_excluded_contacts_never_reach_the_analysis_and_are_reported(raw_contacts):
    """Both kinds of excluded contact, which fail differently and must both be caught.

    EH's `W16`-`W18` were **never localised** -- LeGUI's W shank stops at W15 -- so they do
    not exist in the frame at all.  PV's `RA`/`RB` *are* localised; they are set aside
    deliberately, so the rows are present and simply never `surgeon_kept`.  Asserting
    absence would pass for EH and fail for PV while both are behaving correctly, so the
    check is on `surgeon_kept`, which is what the analysis actually reads.
    """
    note = __import__("electrode_labeling.report", fromlist=["report"]).cohort_note()
    for patient, contacts in config.EXCLUDED_CONTACTS.items():
        kept = set(raw_contacts[(raw_contacts.patient == patient)
                                & raw_contacts.surgeon_kept].contact)
        assert not kept & set(contacts), f"{patient}: excluded contacts are surgeon_kept"
        for contact in contacts:
            assert contact in note, "the cohort note must name every excluded contact"


def test_pv_right_hemisphere_shanks_are_the_only_bilateral_case(raw_contacts):
    """PV is the one participant with contacts on the right, and they are set aside.

    Not a cosmetic exclusion: `palette.LABEL_FAMILY` and `subdivide.SUBDIVISIONS` are keyed
    on `Left ...`, so a right-hemisphere parcel would skip anterior/posterior splitting and
    fall through to grey without erroring.  If this test is ever relaxed, those two maps have
    to be made hemisphere-agnostic first.
    """
    assert all(c.startswith(("RA", "RB")) for c in config.EXCLUDED_CONTACTS["PV"])
    kept = raw_contacts[raw_contacts.surgeon_kept]
    assert not any(c.startswith(("RA", "RB"))
                   for c in kept[kept.patient == "PV"].contact)
    assert (kept.x < 0).all(), "a surgeon-kept contact on the right hemisphere"


def test_kept_counts_per_patient(raw_contacts):
    counts = raw_contacts[raw_contacts.surgeon_kept].groupby("patient").size().to_dict()
    assert counts == EXPECTED_KEPT


def test_totals(raw_contacts):
    assert int(raw_contacts.surgeon_kept.sum()) == EXPECTED_TOTAL_KEPT
    assert len(raw_contacts) == EXPECTED_TOTAL_LOCALISED


def test_every_manual_channel_is_localised(raw_contacts):
    """The join must not drop an analysis channel."""
    for patient in config.patients():
        kept = legui.surgeon_kept(patient)
        got = set(raw_contacts[raw_contacts.patient == patient].contact)
        assert not (kept - got), f"{patient}: {sorted(kept - got)} unlocalised"


def test_excluded_regions_have_reasons():
    assert set(config.EXCLUDED_REGIONS) == {"sensorimotor", "occipital", "auditory_belt",
                                            "subcortical", "medial", "frontal"}
    for reason, labels in config.EXCLUDED_REGIONS.items():
        assert labels, f"{reason} lists no regions"


def test_the_analysis_set_is_exactly_the_whitelist(labeled_contacts):
    """Every analysis label is a whitelisted region, and nothing else got in.

    The tighter half of the pair: `test_analysis_set_drops_exactly_the_excluded` checks the
    counts add up, this checks the *vocabulary*.  It is what would have caught SE's six
    supplementary-motor contacts had the whitelist not caught them first.
    """
    from electrode_labeling import report
    analysis = report.analysis_set(labeled_contacts)
    bare = {config.strip_hemisphere(v) for v in analysis.primary_label.unique()}
    assert bare <= set(config.ANALYSIS_REGIONS), bare - set(config.ANALYSIS_REGIONS)


def test_an_unscoped_region_is_reported_not_silently_dropped(labeled_contacts):
    """A parcel nobody has hit before must be visible, not merely absent.

    SE arrived with contacts in `SMC supplementary motor cortex`, a parcel no earlier
    participant had.  It was reported as `not_temporal_parietal` and then filed under
    `sensorimotor` deliberately.  Anything still carrying the unscoped reason is a region
    somebody needs to look at and classify.
    """
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    unscoped = kept[kept.exclusion_reason == config.UNSCOPED_REASON]
    assert unscoped.empty, (
        "unclassified regions -- add each to EXCLUDED_REGIONS or ANALYSIS_REGIONS:\n"
        + unscoped.primary_label.value_counts().to_string())


def test_the_whitelist_decides_and_an_unknown_region_is_excluded():
    """The property that makes adding a participant safe.

    Three participants joined at the same time as the scope narrowed, and a new participant
    can carry contacts in NMM parcels nobody has hit before.  Under a blacklist those land in
    the analysis silently because nothing names them; the whitelist is what stops that, and
    the unknown region has to be *reported* rather than merely dropped.
    """
    assert config.exclusion_reason("Left Nonexistent Gyrus") == config.UNSCOPED_REASON
    for label in config.ANALYSIS_REGIONS:
        assert config.exclusion_reason(label) == "", label
        assert config.exclusion_reason("Left " + label) == "", label


def test_no_grey_matter_is_not_an_out_of_scope_region():
    """`unassigned` means the atlas found white matter -- a different state from `out of
    scope`, and the whitelist must not collapse the two."""
    assert config.exclusion_reason(config.UNASSIGNED) == ""
    assert config.exclusion_reason("") == ""


def test_exclusion_matching_ignores_hemisphere():
    """So a future right-hemisphere participant needs no edit to the list."""
    for side in ("Left ", "Right "):
        assert config.exclusion_reason(side + "PrG precentral gyrus") == "sensorimotor"
        assert config.exclusion_reason(side + "LiG lingual gyrus") == "occipital"
        assert config.exclusion_reason(side + "PCu precuneus") == "medial"
        assert config.exclusion_reason(side + "MFG middle frontal gyrus") == "frontal"
    assert config.exclusion_reason("Left MTG middle temporal gyrus") == ""
    assert config.exclusion_reason("aFus") == ""


def test_the_scope_is_temporal_parietal_surface():
    """The decision of 2026-08-07, asserted rather than remembered.

    Medial and deep structure, frontal, occipital, auditory belt and sensorimotor are all
    out; lateral/ventral temporal and lateral parietal are in.  Fusiform, temporal pole and
    superior parietal lobule were the three borderline calls and all three are IN.
    """
    for label, reason in [
        ("insula", "medial"), ("cingulate", "medial"), ("parahippocampal", "medial"),
        ("Left Ent entorhinal area", "medial"), ("Left PCu precuneus", "medial"),
        ("orbitofrontal", "frontal"), ("IFG", "frontal"),
        ("Left SFG superior frontal gyrus", "frontal"),
        ("Left FO frontal operculum", "frontal"),
    ]:
        assert config.exclusion_reason(label) == reason, label
    for label in ("aFus", "pFus", "Left TMP temporal pole",
                  "Left SPL superior parietal lobule", "Left AnG angular gyrus",
                  "Left SMG supramarginal gyrus"):
        assert config.exclusion_reason(label) == "", label


def test_fusiform_is_never_excluded_as_occipital():
    """The occipital list abuts fusiform, which the paper is about.  Guard the boundary."""
    for label in ("Left FuG fusiform gyrus", "aFus", "pFus",
                  "Left ITG inferior temporal gyrus", "pITG"):
        assert config.exclusion_reason(label) == "", label


def test_excluded_contacts_are_flagged_not_dropped(labeled_contacts):
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    excluded = kept[kept.analysis_excluded]
    assert len(excluded) > 0
    # still present in the table, with a reason
    assert (excluded.exclusion_reason != "").all()
    assert set(excluded.exclusion_reason) <= set(config.EXCLUDED_REGIONS) | {
        config.UNSCOPED_REASON}
    # and the flag agrees with the label, not with anything else
    for _, row in excluded.iterrows():
        assert config.exclusion_reason(row.primary_label) == row.exclusion_reason


def test_analysis_set_drops_exactly_the_excluded(labeled_contacts):
    from electrode_labeling import label as label_mod, report
    kept = labeled_contacts[labeled_contacts.surgeon_kept]
    analysis = report.analysis_set(labeled_contacts)
    # Surgeon-kept minus the excluded regions minus the ones with no grey label at all --
    # the last group is small but real, and lumping it in with the regions we chose to
    # drop would blur two different facts.
    unassigned = int((kept.primary_label == label_mod.UNASSIGNED).sum())
    assert len(analysis) == len(kept) - int(kept.analysis_excluded.sum()) - unassigned
    assert not analysis.analysis_excluded.any()
    for label in analysis.primary_label.unique():
        assert config.exclusion_reason(label) == "", f"{label} survived into the analysis set"


def test_merge_members_are_real_atlas_labels():
    """A typo in MERGES would silently send a whole region to grey."""
    from electrode_labeling import subdivide
    from electrode_labeling.atlas import Atlas
    try:
        names = set(Atlas.legui("NMM").lut.values())
    except (OSError, FileNotFoundError):
        pytest.skip("LeGUI share not mounted")
    for roi, members in subdivide.MERGES.items():
        for member in members:
            assert member in names, f"{roi}: {member!r} is not an NMM label"


def test_merge_and_subdivide_are_disjoint():
    """A parcel is merged or subdivided, never both, or the order would decide the label."""
    from electrode_labeling import subdivide
    merged = {m for members in subdivide.MERGES.values() for m in members}
    assert not (merged & set(subdivide.SUBDIVISIONS)), \
        merged & set(subdivide.SUBDIVISIONS)


def test_orifg_is_ifg_not_orbitofrontal():
    """It reads as 'orbital part of...' but it is the pars orbitalis of the IFG."""
    from electrode_labeling import subdivide
    assert subdivide.apply_merge(
        "Left OrIFG orbital part of the inferior frontal gyrus") == "IFG"
    assert subdivide.apply_merge("Left POrG posterior orbital gyrus") == "orbitofrontal"


def test_every_merged_roi_is_classified_one_way_or_the_other():
    """Merging renames a label, and `exclusion_reason` sees the **merged** name.

    This test used to assert no merged ROI was excluded.  That inverted on 2026-08-07: four
    of the five merged ROIs -- `orbitofrontal`, `IFG`, `cingulate`, `parahippocampal`,
    `insula` -- are now deliberately out of scope.  What still has to hold is that each one
    lands somewhere *deliberate*: either in `ANALYSIS_REGIONS` or in a **named** group.
    Falling through to `not_temporal_parietal` would mean the merged name was never added to
    the exclusion list, which is exactly the silent-miss this catches.
    """
    from electrode_labeling import subdivide
    for roi in subdivide.MERGES:
        reason = config.exclusion_reason(roi)
        assert reason != config.UNSCOPED_REASON, \
            f"merged ROI {roi!r} is unclassified -- add the merged name to " \
            f"EXCLUDED_REGIONS or ANALYSIS_REGIONS, not just the parcels it came from"


def test_every_subdivided_label_is_in_scope():
    """`aMTG` and friends are the analysis vocabulary; none may be excluded by accident."""
    from electrode_labeling import subdivide
    for spec in subdivide.SUBDIVISIONS.values():
        for label in spec["labels"]:
            assert config.exclusion_reason(label) == "", label


def test_deep_grey_nuclei_leave_the_analysis():
    """The `subcortical` group takes every non-cortical grey structure.

    Hippocampus and amygdala are recording targets and were kept until the DK surface
    comparison was added; they leave now because `aparc` is a *surface* parcellation and
    has no parcel for either, so keeping them would mean comparing the two atlases on a set
    only one of them can represent.  They stay in the table, flagged -- see
    `tests/test_surface.py` for the invariant that none survives into the analysis set.

    They remain **grey matter** for the assignment rule (`config.NON_GRAY` does not list
    them), so a contact in hippocampus is still labelled hippocampus rather than falling to
    `unassigned` and being relocated somewhere it is not.  Grey-ness and inclusion are
    separate decisions recorded in separate places.
    """
    for label in ("Left Hippocampus", "Left Amygdala", "Left Putamen",
                  "Left Caudate", "Left Thalamus Proper", "Left Basal Forebrain"):
        assert config.exclusion_reason(label) == "subcortical", label
    # Entorhinal and parahippocampal are cortex, so they are not `subcortical` -- but as of
    # 2026-08-07 they are `medial`, and out of the analysis for that reason instead.  The
    # distinction is worth keeping: it is why they still get a real atlas label rather than
    # falling through to `unassigned`.
    for label in ("Left Ent entorhinal area", "Left PHG parahippocampal gyrus"):
        assert config.exclusion_reason(label) == "medial", label


def test_auditory_belt_is_excluded():
    for label in ("Left PP planum polare", "Left PT planum temporale",
                  "Left TTG transverse temporal gyrus"):
        assert config.exclusion_reason(label) == "auditory_belt", label


# ------------------------------------------------------------------ the usage taxonomy

def test_usage_takes_exactly_the_four_values(labeled_contacts):
    from electrode_labeling import label as label_mod
    assert set(labeled_contacts.usage) <= set(label_mod.USAGE_ORDER)
    assert labeled_contacts.usage.notna().all()


def test_usage_partitions_every_localised_contact(labeled_contacts):
    from electrode_labeling import label as label_mod
    counts = labeled_contacts.usage.value_counts()
    assert counts.sum() == len(labeled_contacts)
    # and the states mean what they say
    for state in label_mod.USAGE_ORDER:
        subset = labeled_contacts[labeled_contacts.usage == state]
        if state == label_mod.CLINICAL_WHITE_MATTER:
            assert not subset.surgeon_kept.any()
        else:
            assert subset.surgeon_kept.all(), state
    assert (labeled_contacts[labeled_contacts.usage == label_mod.NO_GREY_LABEL]
            .primary_label == label_mod.UNASSIGNED).all()
    assert (labeled_contacts[labeled_contacts.usage == label_mod.EXCLUDED_REGION]
            .exclusion_reason != "").all()


def test_analysis_set_is_exactly_the_analysis_usage(labeled_contacts):
    from electrode_labeling import label as label_mod, report
    analysis = report.analysis_set(labeled_contacts)
    assert (analysis.usage == label_mod.ANALYSIS).all()
    assert len(analysis) == int((labeled_contacts.usage == label_mod.ANALYSIS).sum())
    # nothing in the analysis set is excluded, unassigned, or clinically white matter
    assert analysis.surgeon_kept.all()
    assert (analysis.exclusion_reason == "").all()
    assert (analysis.primary_label != label_mod.UNASSIGNED).all()


def test_coordinates_are_left_hemisphere_and_finite(raw_contacts):
    kept = raw_contacts[raw_contacts.surgeon_kept]
    assert kept[["x", "y", "z"]].notna().all().all()
    assert (kept.x < 0).all(), "a right-hemisphere contact is a coordinate-sign bug"


def test_em_l_shank_recovered_from_electrodes_mat(raw_contacts):
    """EM's L shank has no recorded-channel number, so it exists only in Electrodes.mat.

    Five of those contacts (L3-L7) are live analysis channels labelled pSTG by hand.  If
    the fallback regresses they vanish from the cohort without an error.
    """
    em = raw_contacts[(raw_contacts.patient == "EM") & raw_contacts.surgeon_kept]
    recovered = em[em.source == "Electrodes"]
    assert set(recovered.contact) == {"L3", "L4", "L5", "L6", "L7"}
    assert recovered.channel.isna().all(), "LeGUI holds no channel number for these"
    assert recovered.nmm_point.str.contains("superior temporal").all()


# ------------------------------------------------------- surgeon exclusion provenance

_AA_SCRIPT = "2025-07-16 AA/step1_data_labeling_v4_aa_czc_v3.m"


@needs_share
def test_aa_exclusions_match_the_preprocessing_script(raw_contacts):
    """The grey/not-grey convention checked against an independent written source.

    Tissue type is not a column anywhere -- it is presence in `*channels.pkl`.  AA's
    preprocessing script is the one place that convention is written down, as
    `elecs2exclude` under the comment "Remove pre-defined exclusion channels (white
    matter, ref, etc.)".  The localised-but-absent contacts must be exactly that list.
    """
    path = config.SHARE / _AA_SCRIPT
    if not path.exists():
        pytest.skip("AA preprocessing script not on the share")
    text = path.read_text(errors="replace")
    block = re.search(r"elecs2exclude\s*=\s*\{(.*?)\}", text, re.S)
    assert block, "elecs2exclude not found -- the provenance link is broken"
    listed = set(re.findall(r"'([^']+)'", block.group(1)))

    aa = raw_contacts[raw_contacts.patient == "AA"]
    excluded = set(aa[~aa.surgeon_kept].contact)

    # DC03 is in the script but is a DC/trigger channel, not an electrode LeGUI
    # localised -- the script's own comment says as much.
    assert excluded == listed - {"DC03"}
