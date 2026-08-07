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

#: The lab's shared pickled-data tree, laid out as `<PAT>/<PAT>_<task>_channels.pkl`.
#:
#: **Not a copy of `main/data/`, and not interchangeable with it.**  It carries 26
#: `*channels.pkl` against 21 locally -- AA, AZ, LH and WBH have auditory files here that do
#: not exist in `main/data/` at all -- and where the two differ the share is the cleaner and
#: usually the newer one (its LH picture file has 108 rows against the local 109, the local
#: copy having picked up a duplicate `A1`).  Treat it as the fuller source, never as a
#: destination to mirror `main/data/` onto.
PICKLE_SHARE = Path(os.environ.get(
    "SPEECH_PICKLE_SHARE",
    r"\\fsmresfiles.fsm.northwestern.edu\fsmresfiles\Neurology\Slutzky_Lab"
    r"\ECoG speech project\iEEG pickled data",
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

    # Added 2026-08-07, once the last three coregistrations landed.  Note AZ's directory is
    # dated 2025-11-05, not the 2026 date its old deferral note implied -- LeGUI's
    # electrode-assignment step re-ran on 2026-08-06 into the original 2025 folder.  Pinned
    # from what is actually on the share, never globbed.
    "AZ":  "2025-11-05 AZ/AZ_Imaging/Registered",
    "SE":  "2026-06-09 SE/SE_imaging/Registered",
    "PV":  "2026-04-29 PV/PV_imaging/Registered",
}

#: Participants with LeGUI output that are deliberately not processed.
#:
#: **Empty since 2026-08-07** -- AZ, SE and PV all joined the cohort.  The dict and the
#: machinery around it stay: `report.cohort_note()` reads it, every coverage report names
#: whatever is in it, and the next participant to arrive incomplete belongs here rather than
#: being left out silently.  What each of the three was waiting on, for the record: AZ had no
#: `ChannelMap.mat` (the electrode-assignment step had never run, only the normalisation);
#: SE and PV had complete LeGUI output but no `display_id` in
#: `figures_for_paper/participants.json`, so nothing about them could be labelled in a figure
#: without shipping their initials.
DEFERRED: dict[str, str] = {}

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
#: PV RA/RB: **PV is the one bilateral participant.**  Sixteen of its 92 surgeon-kept
#: contacts sit on the right hemisphere, on two shanks named for it.  Every other
#: participant is left-only and the whole project asserts that -- the palette keys, the
#: subdivision parcels and the cohort views are all `Left ...`, so a right-hemisphere parcel
#: would silently skip a/p splitting and fall through to grey.  They are set aside rather
#: than half-supported.  The cost is 7 right-MTG contacts that would otherwise have entered
#: the analysis; the other 9 are amygdala/hippocampus and the `subcortical` rule drops them
#: anyway.  Reinstating them means making `palette.LABEL_FAMILY` and
#: `subdivide.SUBDIVISIONS` hemisphere-agnostic first, not just deleting this entry.
EXCLUDED_CONTACTS: dict[str, tuple[str, ...]] = {
    "EH": ("W16", "W17", "W18"),
    "PV": ("RA1", "RA2", "RA3", "RA4", "RA5", "RA10", "RA11", "RA12", "RA13",
           "RB1", "RB2", "RB3", "RB4", "RB10", "RB11", "RB12"),
}

EXCLUDED_REASON = {
    "EH": "W16-W18 recorded but not localised: LeGUI's W shank stops at W15",
    "PV": "RA/RB shanks are right-hemisphere; this cohort is left-only",
}

#: **The analysis is temporal-parietal surface cortex, and this list is the authority.**
#:
#: Decided 2026-08-07: the main analysis covers the lateral and ventral temporal lobe plus
#: lateral parietal cortex, and nothing else -- no medial or deep structure, no frontal, no
#: occipital, no auditory belt, no sensorimotor.  On the 12-participant cohort that stood
#: before this change it took the analysis set from 847 to 530.
#:
#: A **whitelist**, not just a longer blacklist, and the reason is specific.  Three
#: participants joined at the same time as this change, and a new participant can carry
#: contacts in NMM parcels nobody has hit before.  Under a pure blacklist those land in the
#: analysis silently, because nothing names them; under a whitelist they cannot.
#: :data:`EXCLUDED_REGIONS` still exists and still does real work -- it supplies the *reason*
#: a region was dropped, which is what `excluded_regions.csv` and `cohort_note()` report --
#: but a region absent from both lists is excluded, not included, and is reported as
#: `not_temporal_parietal` so it gets noticed.
#:
#: Names are the **post-merge, post-subdivision** ones, because that is what
#: `label.primary_label` holds by the time `exclusion_reason` sees it.  Hemisphere prefixes
#: are stripped before matching.
ANALYSIS_REGIONS: tuple[str, ...] = (
    # lateral temporal.  The parent parcels are listed beside their halves: `primary_label`
    # always carries the subdivided name, but `exclusion_reason` is also asked about raw
    # parcels, and answering "not temporal parietal" for `MTG middle temporal gyrus` would
    # be plainly false.
    "aMTG", "pMTG", "MTG middle temporal gyrus",
    "aSTG", "pSTG", "STG superior temporal gyrus",
    "aITG", "pITG", "ITG inferior temporal gyrus",
    # ventral temporal.  Fusiform is what much of this paper is about; it is lateral to
    # parahippocampal and entorhinal, which are excluded as medial.
    "aFus", "pFus", "FuG fusiform gyrus",
    "TMP temporal pole",
    # lateral parietal.  Precuneus is deliberately absent -- it is medial.
    "SMG supramarginal gyrus",
    "AnG angular gyrus",
    "SPL superior parietal lobule",
)

#: Why a region is set aside -- reason -> atlas labels.  Read with :data:`ANALYSIS_REGIONS`,
#: which is what actually decides inclusion; this names the groups so a reader is told *why*
#: rather than just that something is missing.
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
#: out of this list is a one-line change if it should count as ventral temporal instead --
#: but it would also have to be added to :data:`ANALYSIS_REGIONS` to have any effect.
EXCLUDED_REGIONS: dict[str, tuple[str, ...]] = {
    "sensorimotor": (
        "PrG precentral gyrus",
        "PoG postcentral gyrus",
        "CO central operculum",
        # Added 2026-08-07.  SE arrived with 6 contacts in a parcel no earlier participant
        # had touched, and the whitelist reported them as `not_temporal_parietal` rather
        # than letting them into the analysis unnamed -- which is the whole reason the
        # whitelist is the authority.  SMA is medial premotor cortex; filed with the motor
        # areas rather than with `frontal` because that is what it is.
        "SMC supplementary motor cortex",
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
    # Medial and deep cortex.  Grouped and named the way the meeting grouped it -- insula is
    # in here because that is where the decision put it, though anatomically it is deep and
    # opercular rather than medial.  Recorded as-decided rather than quietly reclassified.
    #
    # Both the raw NMM parcels and the merged ROI names appear, because `exclusion_reason` is
    # applied to `primary_label`, i.e. after `subdivide.MERGES` has run.  Miss the merged name
    # and the exclusion silently does nothing.
    "medial": (
        "ACgG anterior cingulate gyrus",
        "MCgG middle cingulate gyrus",
        "PCgG posterior cingulate gyrus",
        "cingulate",                        # the merged ROI
        "PCu precuneus",
        "AIns anterior insula",
        "PIns posterior insula",
        "insula",                           # the merged ROI
        "PHG parahippocampal gyrus",
        "parahippocampal",                  # the merged ROI
        "Ent entorhinal area",
    ),
    "frontal": (
        "MFG middle frontal gyrus",
        "SFG superior frontal gyrus",
        "FO frontal operculum",
        "FRP frontal pole",
        "AOrG anterior orbital gyrus",
        "GRe gyrus rectus",
        "LOrG lateral orbital gyrus",
        "MFC medial frontal cortex",
        "MOrG medial orbital gyrus",
        "POrG posterior orbital gyrus",
        "orbitofrontal",                    # the merged ROI
        "OpIFG opercular part of the inferior frontal gyrus",
        "OrIFG orbital part of the inferior frontal gyrus",
        "TrIFG triangular part of the inferior frontal gyrus",
        "IFG",                              # the merged ROI
    ),
}

#: Reason reported for a region that is in neither list.  Not an error -- a parcel nobody has
#: hit before is a normal consequence of adding a participant -- but it must be visible, so
#: it gets its own reason string rather than being folded into one of the named groups.
UNSCOPED_REASON = "not_temporal_parietal"

#: Written where no grey-matter label exists within the relocation cap.  Lives here rather
#: than only in :mod:`label` because :func:`exclusion_reason` has to recognise it: "the atlas
#: found white matter" is not "this region is out of scope", and the whitelist would
#: otherwise report it as the latter.  `label.UNASSIGNED` is an alias for this.
UNASSIGNED = "unassigned"


def strip_hemisphere(label: str) -> str:
    for prefix in ("Left ", "Right "):
        if label.startswith(prefix):
            return label[len(prefix):]
    return label


def exclusion_reason(label: str) -> str:
    """Why this region is set aside, or ``""`` if it is part of the analysis.

    :data:`ANALYSIS_REGIONS` decides; :data:`EXCLUDED_REGIONS` only supplies the wording.
    A region in neither list is **excluded**, and reported as
    :data:`UNSCOPED_REASON` so that it is noticed rather than assumed.
    """
    bare = strip_hemisphere(str(label))
    if bare in ANALYSIS_REGIONS:
        return ""
    if bare in (UNASSIGNED, ""):
        return ""                     # no grey matter found -- a different state entirely
    for reason, labels in EXCLUDED_REGIONS.items():
        if bare in labels:
            return reason
    return UNSCOPED_REASON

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
