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

from . import roi as _roi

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

#: The two atlases, as **peers**.  There is no primary: each labels every contact in its own
#: vocabulary, maps that vocabulary into the shared one in :mod:`roi`, and scopes and reports
#: itself without consulting the other.  Order here is presentation only.
#:
#: They are *not* equally verified, and that must not be flattened away: the NMM path
#: reproduces LeGUI's independently-written MATLAB `ElecAtlasProbProj` exactly (1547/1547),
#: while nothing outside this project has ever computed DK labels for these electrodes, so
#: that path rests on the transform-direction check and internal consistency.  A difference
#: in evidence, not in rank.
ATLASES: tuple[str, ...] = ("nmm", "dk")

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
#:     output/           cohort.txt, run_manifest.json, the parquets,
#:                       tissue_discordance.csv, writeback_log.csv, nmm_vs_dk_*
#:     ├── nmm/          the native-space Neuromorphometrics labels
#:     ├── dk/           the fsaverage-surface Desikan-Killiany labels
#:     └── figures/      06_nmm_vs_dk_agreement
#:         ├── nmm/
#:         └── dk/
#:
#: There is no default: every call names the atlas it means.  A default was how `dk` came to
#: be reported against `nmm`'s analysis set without anything saying so.


def output_dir(atlas: str | None) -> Path:
    """`output/<atlas>/`, or `output/` itself for cross-atlas and run-level artifacts."""
    return OUTPUT if atlas is None else OUTPUT / atlas.lower()


def figures_dir(atlas: str | None) -> Path:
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

#: **Moved to :mod:`roi`, and deliberately not re-exported.**
#:
#: The scope used to be written in NMM's own label strings, which is what made it NMM's
#: scope rather than the analysis's: DK had only a blacklist, reporting-only, and every DK
#: table was filtered by whether *NMM* thought the contact was in.  It is now one whitelist
#: in the shared ROI vocabulary -- `roi.IN_ANALYSIS` -- applied to each atlas through that
#: atlas's own map, so neither is defined in terms of the other.
#:
#: It is still a whitelist, for the reason it always was: a new participant can carry parcels
#: nobody has hit before, and under a blacklist those enter the analysis silently. That is
#: not hypothetical -- SE arrived with six supplementary-motor contacts on the day the
#: whitelist went in.
#:
#: Use :func:`roi.in_analysis`, :func:`roi.exclusion_reason` and :data:`roi.IN_ANALYSIS`.
#: The removed names, for anyone following a reference to them:
#: ``ANALYSIS_REGIONS`` -> :data:`roi.IN_ANALYSIS`; ``EXCLUDED_REGIONS`` -> the ``reason``
#: field on each :class:`roi.ROI`; ``exclusion_reason`` -> :func:`roi.exclusion_reason`,
#: which now takes an ROI name rather than an atlas label.

#: Written where no grey-matter label exists within the relocation cap.  A real, reportable
#: outcome, and **not** an out-of-scope region: `roi.exclusion_reason` must not report "the
#: atlas found white matter" as "this region is not temporal-parietal".
UNASSIGNED = "unassigned"

#: Re-exported so the many call sites that ask about a hemisphere prefix do not each have to
#: know it lives in :mod:`roi` now.  One definition, two names.
strip_hemisphere = _roi.strip_hemisphere

#: Reported for a region in neither list.  See :data:`roi.UNSCOPED`.
UNSCOPED_REASON = _roi.UNSCOPED

#: Subdural grid/strip participants.  Everyone else is sEEG.  This drives the
#: relocation rule (a grid has no shank axis) and the tissue-discordance reporting
#: (SPM's segmentation cannot classify a contact that sits outside the volume, so
#: `legui_type` is `Unknown` for most of these and is not evidence of anything).
ECOG_PATIENTS = frozenset({"MM", "VB"})


#: Participants whose data exists and is labelled, but whose results are **not reported**.
#:
#: Mirrors `main/utils/config.py`'s `RETIRED_PATIENTS`, and mirrors its reasoning: the roster
#: above is the historical record and a name is never deleted from it, because that would
#: erase the fact that the participant was ever enrolled.  The reported cohort is *derived*.
#:
#: **Retired means not reported, not unlabelled**, and that distinction is load-bearing here:
#: `writeback` still refreshes a retired participant's `channels.pkl` columns, which it could
#: not do if the name were removed from `PATIENT_IMAGING`.  A retired participant is not a
#: deleted one -- its data lives in `main/data_archive/` and its runs are kept.
RETIRED: dict[str, str] = {
    "CP": "retired 2026-08-12 by group consensus; not reported (main/AGENTS.md)",
}


def patients() -> list[str]:
    """The **reported** cohort, in roster order -- retired participants dropped."""
    return [p for p in imaged_patients() if p not in RETIRED]


def imaged_patients() -> list[str]:
    """Everyone with usable imaging, retired participants **included**.

    Use this only where a retired participant still needs processing rather than reporting --
    `writeback`, which keeps their pkl label columns current.  Everything that counts,
    tabulates or draws wants :func:`patients`.
    """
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

    A retired participant's tree is moved to `main/data_archive/<PAT>/`, so that is searched
    too -- second, never first.  Retired means *not reported*, not *not labelled*: CP's
    `channels.pkl` columns are still refreshed by `writeback`, and a participant whose
    hand-labelled table cannot be found cannot be labelled at all.
    """
    roots = [MAIN / "data" / patient, MAIN / "data_archive" / patient]
    for root in roots:
        cands = sorted(root.glob(f"{patient}_*channels.pkl"))
        if cands:
            picture = [p for p in cands if "picture" in p.name]
            return (picture or cands)[0]
    raise FileNotFoundError(
        f"no *channels.pkl for {patient} under any of {[str(r) for r in roots]}")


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
#: `subcortical` group in :mod:`roi`, which is a different decision recorded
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
