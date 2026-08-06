"""Paths, cohort definition, and pipeline defaults.

Machine-specific locations are read from environment variables so this module stays
valid on another workstation; the defaults below are this machine's values and are
also recorded in ``CLAUDE.local.md``.  Override with::

    ELECTRODE_LABELING_SHARE   root of the lab share holding the LeGUI outputs
    ELECTRODE_LABELING_LEGUI   root of the LeGUI 1.2 distribution (ships the atlases)
    SPEECH_MAIN                the `main/` repository, read-only source of *channels.pkl
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- roots

SHARE = Path(os.environ.get(
    "ELECTRODE_LABELING_SHARE",
    r"N:\ECoG speech project\Epilepsy",
))

LEGUI_DIST = Path(os.environ.get(
    "ELECTRODE_LABELING_LEGUI",
    r"N:\Imaging resources\LeGUI-1.2\LeGUI-1.2\LeGUI",
))

MAIN = Path(os.environ.get(
    "SPEECH_MAIN",
    Path(__file__).resolve().parents[2] / "main",
))

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "output"
ATLAS_CACHE = PROJECT / "atlases"

# ------------------------------------------------------------------------- cohort

# Per-patient LeGUI output directory, relative to SHARE.  Pinned rather than globbed:
# the directory naming on the share is inconsistent (`AA_Imaging`, `DR_imaging`, a bare
# `Imaging` for RB) and VB has four copies of ChannelMap.mat.
#
# VB: three of its four copies match the recorded channels 50/50, but only
# `Analysis PRP/GKK029/Registered` is a *complete* LeGUI output -- it alone carries
# Surfaces.mat / MR.nii / MRGray.nii / lwNMM.nii alongside ChannelMap.mat.  The copy
# under `Original data files/Imaging/Registered` has ChannelMap.mat + Electrodes.mat
# and nothing else, which labels fine and then fails at the native-space figure.
PATIENT_IMAGING: dict[str, str | None] = {
    "VB":  "2023-08-16 VB/Analysis PRP/GKK029/Registered",
    "CP":  "2023-12-07 CP/CP_Imaging/Registered",
    "RB":  "2024-01-25 RB/Imaging/Registered",
    "EM":  "2024-06-28 EM/EM_Imaging/Registered",
    "AP":  "2024-08-17 AP/AP_Imaging/Registered",
    "MM":  "2025-02-27 MM/MM_Imaging/Registered",
    "WBH": "2025-03-26 WBH/WBH_Imaging/Registered",
    "LH":  "2025-04-30 LH/LH_Imaging/Registered",
    "AA":  "2025-07-16 AA/AA_Imaging/Registered",
    "DR":  "2026-01-15 DR/DR_imaging/Registered",
    "KAW": "2026-03-05 KAW/KAW_imaging/Registered",

    # -- deferred, deliberately not processed this round -----------------------
    # AZ: LeGUI normalisation completed (MR.nii, y_MR.nii, iy_MR.nii, segmentations)
    #     but electrode assignment never ran -- no ChannelMap.mat, Electrodes.mat or
    #     lw*.nii exist.  Alec is running the assignment step.
    "AZ":  None,
    # EH: 108 of 111 recorded channels match; W16/W17/W18 are absent from LeGUI's
    #     LabelMap.  Alec is investigating before this participant is included.
    "EH":  None,
}

#: Reason each deferred participant is absent, surfaced in every coverage report.
DEFERRED = {
    "AZ": "no ChannelMap.mat -- LeGUI electrode assignment never ran",
    "EH": "W16/W17/W18 missing from LeGUI LabelMap (108/111 matched)",
}

#: Subdural grid/strip participants.  Everyone else is sEEG.  This drives the
#: relocation rule (a grid has no shank axis) and the tissue-discordance reporting
#: (SPM's segmentation cannot classify a contact that sits outside the volume, so
#: `legui_type` is `Unknown` for most of these and is not evidence of anything).
ECOG_PATIENTS = frozenset({"MM", "VB"})


def patients() -> list[str]:
    """Participants processed this round, in cohort order."""
    return [p for p, v in PATIENT_IMAGING.items() if v is not None]


def imaging_dir(patient: str) -> Path:
    rel = PATIENT_IMAGING.get(patient)
    if rel is None:
        why = DEFERRED.get(patient, "not in the cohort")
        raise KeyError(f"{patient} has no LeGUI output: {why}")
    return SHARE / rel


def channel_map(patient: str) -> Path:
    return imaging_dir(patient) / "ChannelMap.mat"


def surfaces(patient: str) -> Path:
    return imaging_dir(patient) / "Surfaces.mat"


def channels_pkl(patient: str) -> Path:
    """The hand-labelled channel table in `main/`.

    Prefer the picture-naming file where several exist: ROI content is task-invariant,
    and picture naming is the one every participant has.  AA is the lone participant
    whose file carries no task segment (`AA_channels.pkl`), so a glob of
    `*_picture_naming_channels.pkl` silently drops it.
    """
    cands = sorted((MAIN / "data" / patient).glob(f"{patient}_*channels.pkl"))
    if not cands:
        raise FileNotFoundError(f"no *channels.pkl for {patient} under {MAIN / 'data' / patient}")
    picture = [p for p in cands if "picture" in p.name]
    return (picture or cands)[0]


# ---------------------------------------------------------------- atlases on disk

#: Atlases shipped with the LeGUI distribution, natively in SPM's MNI152 (IXI549)
#: space -- the same space as ElecXYZMNIProj, so no resampling is involved.
LEGUI_ATLASES = {
    "NMM":       (LEGUI_DIST / "nmm" / "NMM.nii",             LEGUI_DIST / "nmm" / "NMM.txt"),
    "Anat":      (LEGUI_DIST / "atlases" / "Anat.nii",        LEGUI_DIST / "atlases" / "Anat.txt"),
    "AnatMacro": (LEGUI_DIST / "atlases" / "AnatMacro.nii",   LEGUI_DIST / "atlases" / "AnatMacro.txt"),
}

#: Label substrings that are NOT grey matter.  Used to build the grey-matter mask that
#: drives both the assignment rule and relocation.  Matched case-insensitively as
#: substrings because the three LUTs word things differently.
#:
#: Exclusion-based rather than a cortical whitelist on purpose: hippocampus and amygdala
#: are legitimate targets here (57 and 27 contacts) and must remain assignable.
#: Deep grey nuclei (hippocampus, amygdala, caudate, putamen, pallidum, thalamus, basal
#: forebrain) are deliberately NOT listed -- they stay assignable.  Every token below was
#: checked against the actual NMM/Anat/AnatMacro tables, not guessed: `inf lat vent` and
#: `cerebell` in particular are needed because NMM writes "Left Inf Lat Vent" and
#: "Cerebellar Vermal Lobules I-V", which "ventricle" and "cerebellum" do not match.
#: `tests/test_atlas.py` asserts the resulting classification of every shipped label.
NON_GRAY = (
    "white matter",
    "csf",
    "ventricle",
    "inf lat vent",     # inferior lateral ventricle -- CSF space, not grey matter
    "unknown",
    "background",
    "vessel",
    "cerebellum",
    "cerebell",         # also catches "Cerebellar Vermal Lobules ..."
    "brain stem",
    "brainstem",
    "optic chiasm",     # a white-matter tract
    "ventral dc",       # ventral diencephalon: mixed midbrain/hypothalamus/white matter
)

# ------------------------------------------------------------------- pipeline defaults

#: Primary sphere radius for the assignment rule, mm.  3 mm is the standard choice;
#: 5 and 10 mm are run as a sensitivity analysis.  10 mm is also LeGUI's own
#: ProbRadius, which is what makes the cross-check against ElecAtlasProbProj possible.
RADIUS_MM = 3.0
RADII_SENSITIVITY = (3.0, 5.0, 10.0)

#: Relocation.  A contact may move at most SNAP_MAX_MM towards grey matter; one that
#: would need more stays where it is and is flagged.  Without a cap "nearest grey
#: matter" always succeeds and manufactures coverage that is not in the data.
SNAP_MAX_MM = 5.0
SNAP_STEP_MM = 0.5

#: Boundary-audit thresholds.  Flags only -- none of these ever drives an exclusion.
MIN_WINNER_PROB = 0.6
MIN_SPLIT_DISTANCE_MM = 5.0
