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

#: The **primary** atlas: the one whose labels every table, figure and count is about
#: unless it says otherwise.  Named here rather than spelled `"nmm"` in a dozen places, so
#: the layout says which atlas is primary instead of leaving it to be inferred.
PRIMARY_ATLAS = "nmm"

#: Output is laid out **by atlas**, both here and under `figures/`.  Anything whose content
#: would change if you changed the atlas lives in that atlas's directory; anything about the
#: cohort, the run or the staged data stays at the top; and a *comparison* between two
#: atlases belongs to neither, so it also stays at the top.
#:
#: Names inside an atlas directory carry no atlas prefix, since the directory already does:
#: `nmm/subdivision_planes.csv` and `dk/subdivision_planes.csv` are counterparts, and
#: `nmm/00_cohort_used.png` and `dk/00_cohort_used.png` are the same figure twice.
#:
#: ::
#:
#:     output/           cohort.txt, run_manifest.json, the parquets, nmm_vs_dk_*
#:     ├── nmm/          the primary labels and everything derived from them
#:     ├── dk/           the Desikan-Killiany surface comparison
#:     └── figures/      06_nmm_vs_dk_agreement
#:         ├── nmm/
#:         └── dk/


def output_dir(atlas: str | None = PRIMARY_ATLAS) -> Path:
    """`output/<atlas>/`, or `output/` itself for cross-atlas and run-level artifacts."""
    return OUTPUT if atlas is None else OUTPUT / atlas.lower()


def figures_dir(atlas: str | None = PRIMARY_ATLAS) -> Path:
    """`output/figures/<atlas>/`, or `output/figures/` for a cross-atlas figure."""
    return OUTPUT / "figures" if atlas is None else OUTPUT / "figures" / atlas.lower()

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
    "EH":  "2025-09-11 EH/EH_Imaging/Registered",
    "DR":  "2026-01-15 DR/DR_imaging/Registered",
    "KAW": "2026-03-05 KAW/KAW_imaging/Registered",

    # -- deferred, deliberately not processed -----------------------------------
    # Each of these is one line away from joining the cohort; what is missing is named
    # rather than left to be rediscovered.
    "AZ":  None,
    "SE":  None,
    "PV":  None,
}

#: Reason each deferred participant is absent, surfaced in every coverage report.
#:
#: AZ was re-checked on 2026-08-06: `AZ_Imaging/Registered` had been rebuilt the previous
#: day with MR.nii, y_MR.nii, iy_MR.nii and all five segmentations, but still has no
#: ChannelMap.mat, Electrodes.mat, Surfaces.mat or lw*.nii.  The normalisation re-ran; the
#: electrode-assignment step did not.
#:
#: SE (2026-06-09) and PV (2026-04-29) have *complete* LeGUI output under
#: `<PAT>_imaging/Registered`.  What they lack is on the `main/` side: no
#: `main/data/<PAT>/` directory, so no `*channels.pkl` and therefore no clinical
#: grey/white call, and no `display_id` in `figures_for_paper/participants.json`, so
#: nothing that could be labelled in a figure.
DEFERRED = {
    "AZ": "no ChannelMap.mat -- LeGUI electrode assignment never ran",
    "SE": "LeGUI output ready, but no main/data/SE channels.pkl and no display_id",
    "PV": "LeGUI output ready, but no main/data/PV channels.pkl and no display_id",
}

#: Contacts that exist in the recording but that LeGUI never localised, so they cannot be
#: labelled.  Excluded by name rather than by relaxing the join check: the check exists to
#: stop analysis channels disappearing unnoticed, and a named exclusion is the opposite of
#: unnoticed.  Every coverage report lists these.
#:
#: EH W16-W18: real recorded channels -- they appear in `EH_picture_naming_df.pkl`'s
#: `channel_names` (111 entries) and in `EH_picture_naming_channels.pkl`, hand-labelled
#: `IPL` with `clean=True`.  LeGUI's `W` shank stops at W15 in *both* ChannelMap.mat and
#: Electrodes.mat, so there is no coordinate to recover them from.  Localising them means
#: assigning the distal W contacts in LeGUI.
EXCLUDED_CONTACTS: dict[str, tuple[str, ...]] = {
    "EH": ("W16", "W17", "W18"),
}

EXCLUDED_REASON = {
    "EH": "W16-W18 recorded but not localised: LeGUI's W shank stops at W15",
}

#: Regions excluded from the analysis on anatomical grounds -- reason -> atlas labels.
#:
#: These are **well-localised contacts being set aside deliberately**, which is a different
#: thing from `EXCLUDED_CONTACTS` above (recorded channels LeGUI never localised).  They
#: stay in `nmm/contacts_labeled.csv` flagged with `analysis_excluded` and `exclusion_reason`,
#: so nothing disappears -- they are only omitted from coverage tables and figures.
#:
#: Matched with the hemisphere prefix stripped, so a future right-hemisphere participant is
#: handled without editing this list.
#:
#: **`lingual gyrus` is the one judgement call here.**  DK and NMM both place it in the
#: occipital lobe, but it is ventromedial and abuts fusiform, which is central to this
#: paper.  It accounts for 10 of the 29 occipital contacts (VB 4, LH 4, RB 2).  Moving it
#: out of this list is a one-line change if it should count as ventral temporal instead.
EXCLUDED_REGIONS: dict[str, tuple[str, ...]] = {
    "sensorimotor": (
        "PrG precentral gyrus",
        "PoG postcentral gyrus",
        "CO central operculum",
    ),
    "occipital": (
        "MOG middle occipital gyrus",
        "IOG inferior occipital gyrus",
        "SOG superior occipital gyrus",
        "Calc calcarine cortex",
        "Cun cuneus",
        "LiG lingual gyrus",
    ),
    # Excluding auditory cortex from a speech paper is a scope decision, not an oversight.
    # It removes 29 contacts and is the kind of thing a reviewer asks about, so it should
    # be argued in the methods rather than merely done.
    "auditory_belt": (
        "PP planum polare",
        "PT planum temporale",
        "TTG transverse temporal gyrus",
    ),
    # Every non-cortical grey structure.  Hippocampus (72 contacts) and amygdala (29) are
    # the only two that carry contacts today besides putamen; the rest are listed so a
    # future participant does not land in the analysis unnoticed.
    #
    # This is the group that makes the analysis set **entirely cortical**, which is what
    # lets the DK surface parcellation label the same contacts NMM does -- `aparc` is a
    # surface atlas and has no hippocampus or amygdala at all (those live in FreeSurfer's
    # volumetric `aseg`).  Entorhinal, parahippocampal and insula are cortex and stay.
    "subcortical": (
        "Hippocampus",
        "Amygdala",
        "Putamen",
        "Caudate",
        "Pallidum",
        "Accumbens Area",
        "Thalamus Proper",
        "Basal Forebrain",
    ),
}


def strip_hemisphere(label: str) -> str:
    for prefix in ("Left ", "Right "):
        if label.startswith(prefix):
            return label[len(prefix):]
    return label


def exclusion_reason(label: str) -> str:
    """Why this region is set aside, or ``""`` if it is part of the analysis."""
    bare = strip_hemisphere(str(label))
    for reason, labels in EXCLUDED_REGIONS.items():
        if bare in labels:
            return reason
    return ""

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

#: FreeSurfer's `fsaverage` surface + Desikan-Killiany annotation, cached locally the same
#: way the warped volumes are.  Four small files (~15 MB): `{lh,rh}.pial` and
#: `{lh,rh}.aparc.annot`.  See `surface.py` -- this is a **secondary, comparison-only**
#: labelling and never replaces the native-space NMM label.
FSAVERAGE_CACHE = ATLAS_CACHE / "fsaverage"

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
#: Exclusion-based rather than a cortical whitelist on purpose.  Deep grey nuclei
#: (hippocampus, amygdala, caudate, putamen, pallidum, thalamus, basal forebrain) are
#: deliberately NOT listed -- they are grey matter and stay *assignable*, so a contact in
#: hippocampus gets the label "Left Hippocampus" rather than falling to `unassigned` and
#: being relocated somewhere it is not.  They are then dropped downstream by the
#: `subcortical` entry in :data:`EXCLUDED_REGIONS`, which is a different decision recorded
#: in a different place.  Every token below was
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
