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
    "WBH": 94, "LH": 108, "AA": 97, "DR": 96, "KAW": 87,
}
EXPECTED_TOTAL_KEPT = 942
EXPECTED_TOTAL_LOCALISED = 1406


def test_cohort_is_eleven():
    assert config.patients() == ["VB", "CP", "RB", "EM", "AP", "MM",
                                 "WBH", "LH", "AA", "DR", "KAW"]
    assert set(config.DEFERRED) == {"AZ", "EH"}
    for patient in config.DEFERRED:
        assert config.PATIENT_IMAGING[patient] is None
        with pytest.raises(KeyError):
            config.imaging_dir(patient)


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
