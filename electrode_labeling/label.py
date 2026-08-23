"""The assignment rule: coordinate -> grey-matter parcel -> subdivided ROI.

**Labelling happens in each participant's own brain, not in MNI.**  The atlas used is
``lw<Atlas>.nii`` -- the one LeGUI warped into that participant's anatomy -- queried at the
recorded native coordinate.  Same atlas, same 136-label vocabulary for everyone; the
difference from the MNI route is only which of the two the nonlinear warp is applied to.

Why the native route: electrode localisation from CT is roughly millimetre-accurate while
spatial normalisation is the larger error source, so warping the *atlas* leaves the contact
where it was actually measured, whereas warping the *electrode* moves it.  Measured on this
cohort, 90 contacts found no grey matter at their recorded MNI position against 36 in native
space, and relocation was needed for 77 against 33 -- i.e. much of the MNI relocation was
compensating for template mismatch rather than for electrode-to-cortex offset.  LeGUI's own
``ElecAtlasProj`` is computed this way, and the cross-check that reproduced it exactly was a
native-space query, so this path is the validated one.

Pooling across participants needs a common label *vocabulary*, not a common coordinate
space.  MNI coordinates survive only to position the aggregate illustration figure.

Primary label = the highest-occupancy **grey-matter** label within a sphere of
``config.RADIUS_MM``, then subdivided anterior/posterior where a subdivision is defined.
Using the sphere rather than the single centre voxel matters: a depth contact sitting just
off a gyral bank has white matter at its centre voxel and the gyrus a millimetre away.  The
unmodified point label is carried alongside, so the choice stays inspectable.

Two label sets are always produced and both are written out:

``nmm_label_raw``   at the recorded coordinate, nothing moved.
``nmm_label``       after relocation (see :mod:`relocate`).

Reporting one without the other overstates coverage.  Relocation biases towards finding
grey matter -- that is its purpose -- so the defensible presentation is the pair plus the
displacement distribution, not an assertion that the movement was small.
"""
from __future__ import annotations

import gc
import re

import numpy as np
import pandas as pd

from . import config, roi as roi_mod, subdivide
from .atlas import Atlas

#: Written where no grey-matter label exists within the cap.  A real, reportable outcome:
#: the contact is in white matter and the atlas says so.  Never silently dropped.
#:
#: Defined in :mod:`config` and aliased here: `config.exclusion_reason` has to recognise the
#: sentinel too, so that the scope whitelist does not report "no grey matter found" as
#: "region out of scope".  One definition, two readers.
UNASSIGNED = config.UNASSIGNED

#: The four states a contact can be in, in precedence order.  One taxonomy, computed once,
#: used by every table and every figure -- otherwise a coverage count and a figure can
#: disagree about which contacts are in and nobody notices.
CLINICAL_WHITE_MATTER = "clinical_white_matter"   # the surgeons' own call
NO_GREY_LABEL = "no_grey_label"                   # atlas found no grey matter within the cap
EXCLUDED_REGION = "excluded_region"               # a region we set aside on purpose
ANALYSIS = "analysis"

USAGE_ORDER = (ANALYSIS, CLINICAL_WHITE_MATTER, NO_GREY_LABEL, EXCLUDED_REGION)

#: The column each atlas's usage is written to.  One taxonomy, computed **once per atlas**.
USAGE_COLUMN = {"nmm": "usage_nmm", "dk": "usage_dk"}

#: Where each atlas's ROI name lives.  These are the shared vocabulary (see :mod:`roi`), not
#: the atlas's own words -- `nmm_label` and `dk_label` keep those.
ROI_COLUMN = {"nmm": "nmm_roi", "dk": "dk_roi"}


def usage_for(frame: pd.DataFrame, atlas: str) -> pd.Series:
    """Classify every contact **for one atlas**, from that atlas's own information.

    Four states, same taxonomy for both, and the precedence matters.  A contact the surgeons
    excluded is *clinically* white matter whatever any atlas later says about it, so that
    call comes first -- it is the one input that is genuinely shared, because it is a
    clinical fact rather than a parcellation's opinion.  `no_grey_label` ranks above
    `excluded_region` because it is not an exclusion decision at all: it is the atlas
    reporting it has nothing to say, and grouping that with well-localised regions we chose
    to drop would blur two different facts.

    What `no_grey_label` *means* differs by atlas, and that is the point -- each says it in
    its own terms.  For NMM: no grey matter within the relocation cap.  For DK: no cortex
    within `surface.DK_MAX_DIST_MM`, which is why the DK label is empty.  Neither consults
    the other; before this, DK had no usage of its own and every DK table was filtered by
    NMM's.
    """
    roi_column = ROI_COLUMN[atlas]
    names = frame[roi_column].fillna("").astype(str)
    usage = pd.Series(ANALYSIS, index=frame.index, dtype=object)
    usage[[not roi_mod.in_analysis(n) for n in names]] = EXCLUDED_REGION
    usage[names.isin(["", UNASSIGNED])] = NO_GREY_LABEL
    usage[~frame["surgeon_kept"].astype(bool)] = CLINICAL_WHITE_MATTER
    return usage


def _assign_block(atlas: Atlas, coords: np.ndarray, subs: dict, radius_mm: float):
    """Grey-matter parcel -> merged ROI -> subdivided ROI, in that order.

    Merging first means a merged parcel never reaches the subdivision step, which is what
    makes the two mutually exclusive rather than order-dependent.
    """
    merges = subdivide.merge_map()
    labels, probs, fractions, distances = [], [], [], []
    for xyz in coords:
        if not np.all(np.isfinite(xyz)):
            labels.append(UNASSIGNED); probs.append(np.nan)
            fractions.append(np.nan); distances.append(np.nan)
            continue
        label, prob = atlas.dominant_gray(xyz, radius_mm)
        fractions.append(atlas.gray_fraction(xyz, radius_mm))
        if not label:
            labels.append(UNASSIGNED); probs.append(np.nan); distances.append(np.nan)
            continue
        merged = subdivide.apply_merge(label, merges)
        if merged != label:
            labels.append(merged); distances.append(np.nan); probs.append(prob)
            continue
        sub = subs.get(label)
        labels.append(sub.assign(xyz) if sub else label)
        distances.append(sub.signed_distance(xyz) if sub else np.nan)
        probs.append(prob)
    return labels, probs, fractions, distances


def label_native(contacts: pd.DataFrame, radius_mm: float = config.RADIUS_MM,
                 subdivision_axis: str = "y", secondary_name: str | None = "AnatMacro"):
    """Label every contact in its own participant's brain.

    Each participant is labelled against ``lwNMM.nii`` in their own space, and their
    subdivisions are built from **their own** parcel geometry -- so the anterior/posterior
    boundary is that participant's parcel centroid, not a shared MNI plane.  That is more
    faithful to the individual anatomy, and the cost is that ``aMTG`` denotes a slightly
    different division per brain; :func:`subdivide.planes_table` writes every plane out so
    the boundary actually used is auditable rather than implicit.

    Returns ``(labelled_contacts, planes, radius_sensitivity)``.  The radius sweep is done
    here rather than in its own pass because each participant's atlas is already loaded --
    re-opening twelve ~230 MB volumes from the share to answer one question is not worth it.
    """
    frames, planes, sweeps = [], [], []
    # Everyone imaged, not the reported cohort: `writeback` refreshes a retired
    # participant's pkl columns, so its labels have to exist.  See `legui.extract`.
    for patient in config.imaged_patients():
        atlas = Atlas.patient_native(patient, "NMM")
        subs = subdivide.build_all(atlas, axis_override=subdivision_axis)
        secondary = (Atlas.patient_native(patient, secondary_name)
                     if secondary_name else None)

        subset = contacts[contacts.patient == patient]
        labelled = label_contacts(subset, atlas, radius_mm=radius_mm, subdivisions=subs,
                                  secondary=secondary, space="native")
        frames.append(labelled)
        planes.append(subdivide.planes_table(subs, patient, labelled))
        sweeps.append(sensitivity(labelled, atlas, subdivisions=subs))

        # A native atlas is ~230 MB and there are two per participant.  Drop them before
        # the next patient, or the run holds every volume it has ever opened and slows to
        # a crawl once it starts swapping.
        del atlas, secondary, subs
        gc.collect()

    return (pd.concat(frames, ignore_index=True),
            pd.concat(planes, ignore_index=True),
            pd.concat(sweeps, ignore_index=True))


def radius_agreement(sweep: pd.DataFrame,
                     radii: tuple[float, ...] = config.RADII_SENSITIVITY) -> dict[str, float]:
    """Label agreement between the primary radius and each sensitivity radius."""
    kept = sweep[sweep.surgeon_kept]
    base = f"label_r{radii[0]:g}"
    return {f"agreement_r{radii[0]:g}_vs_r{r:g}":
            round(float((kept[base] == kept[f"label_r{r:g}"]).mean()), 4)
            for r in radii[1:]}


#: Which coordinate columns each space labels at.
_SPACE_COLUMNS = {
    "native": (["x_native", "y_native", "z_native"],
               ["x_native_snap", "y_native_snap", "z_native_snap"]),
    "mni": (["x", "y", "z"], ["x_snap", "y_snap", "z_snap"]),
}


def label_contacts(contacts: pd.DataFrame, atlas: Atlas,
                   radius_mm: float = config.RADIUS_MM,
                   subdivisions: dict | None = None,
                   secondary: Atlas | None = None,
                   space: str = "native") -> pd.DataFrame:
    """Add label columns to a relocated contacts frame, in the given space."""
    subs = subdivisions if subdivisions is not None else subdivide.build_all(atlas)
    out = contacts.copy()

    raw_columns, snap_columns = _SPACE_COLUMNS[space]
    raw_xyz = out[raw_columns].to_numpy(dtype=float)
    snap_xyz = out[snap_columns].to_numpy(dtype=float)

    # The split distance at the *unmoved* position is not carried: `split_distance_mm`
    # qualifies the label that is reported, which is the post-relocation one below.
    labels, probs, fractions, _ = _assign_block(atlas, raw_xyz, subs, radius_mm)
    out["nmm_label_raw"] = labels
    out["nmm_prob_raw"] = probs
    out["atlas_gray_frac_raw"] = fractions

    labels, probs, fractions, distances = _assign_block(atlas, snap_xyz, subs, radius_mm)
    out["nmm_label"] = labels
    out["nmm_prob"] = probs
    out["atlas_gray_frac"] = fractions
    out["split_distance_mm"] = distances

    out["nmm_parcel"] = [atlas.lookup_point(p) for p in raw_xyz]
    out["radius_mm"] = radius_mm

    # NMM's own words -> the shared vocabulary.  `dk_roi` is produced the same way in
    # `surface.label_dk`, from DK's map, with no reference to this column.
    out["nmm_roi"] = [roi_mod.roi_of(v, "nmm") if v != UNASSIGNED else UNASSIGNED
                      for v in out["nmm_label"]]

    # A second atlas is the only independent check available per contact: if NMM and
    # AnatMacro disagree about which gyrus this is, the contact is near a boundary
    # whatever the winner probability says.
    if secondary is not None:
        second = [secondary.dominant_gray(p, radius_mm)[0] if np.all(np.isfinite(p)) else ""
                  for p in snap_xyz]
        out["secondary_label"] = second
        out["atlas_disagree"] = [
            bool(a and b and not _same_gyrus(a, b)) for a, b in zip(out["nmm_label"], second)
        ]
    else:
        out["atlas_disagree"] = False

    # The relocation that matters is the one performed in the space being labelled.
    prefix = "native_" if space == "native" else ""
    displacement = out[f"{prefix}displacement_mm"]
    capped = out[f"{prefix}snap_capped"]

    # Anatomical exclusions.  Flagged, never dropped: these are well-localised contacts set
    # aside on purpose, and a coverage number that omitted them without saying so would be
    # misleading.  Reports and figures filter on this; the table keeps every row.
    #
    # Asked of the **ROI**, not the atlas label: scope is a property of the region the
    # analysis speaks about, and asking it of NMM's label string is what made it NMM's scope.
    # `unassigned` is not out of scope -- the atlas found nothing, which is a different
    # state -- so it is answered as "" and picked up by `usage_for` instead.
    out["exclusion_reason"] = ["" if v == UNASSIGNED else roi_mod.exclusion_reason(v)
                               for v in out["nmm_roi"]]
    out["analysis_excluded"] = out["exclusion_reason"] != ""
    out[USAGE_COLUMN["nmm"]] = usage_for(out, "nmm")

    out["flag_low_prob"] = out["nmm_prob"] < config.MIN_WINNER_PROB
    out["flag_near_split"] = out["split_distance_mm"].abs() < config.MIN_SPLIT_DISTANCE_MM
    out["flag_unassigned"] = out["nmm_label"] == UNASSIGNED
    out["flag_relocated"] = displacement > 0
    out["flag_capped"] = capped.astype(bool)
    out["flag_any"] = out[["flag_low_prob", "flag_near_split", "flag_unassigned",
                           "flag_relocated", "flag_capped", "atlas_disagree"]].any(axis=1)
    return out


#: Canonical structure -> the ways the shipped atlases spell it.  NMM writes "Left MTG
#: middle temporal gyrus" and AnatMacro "L Middle Temporal Gyrus", so a bare token
#: comparison calls two spellings of one gyrus a disagreement.  Abbreviations are matched
#: on word boundaries; descriptive phrases as substrings.
_CANONICAL: dict[str, tuple[str, ...]] = {
    "MTG":  (r"\bmtg\b", "middle temporal"),
    "STG":  (r"\bstg\b", "superior temporal"),
    "ITG":  (r"\bitg\b", "inferior temporal"),
    "TTG":  (r"\bttg\b", "transverse temporal"),
    "Fus":  (r"\bfug\b", "fusiform"),
    "PHG":  (r"\bphg\b", "parahippocampal"),
    "Hipp": ("hippocamp",),
    "Amyg": ("amygdala",),
    "Ent":  (r"\bent\b", "entorhinal"),
    "TMP":  (r"\btmp\b", "temporal pole"),
    "PT":   (r"\bpt\b", "planum temporale"),
    "PP":   (r"\bpp\b", "planum polare"),
    "SMG":  (r"\bsmg\b", "supramarginal"),
    "AnG":  (r"\bang\b", "angular"),
    "SPL":  (r"\bspl\b", "superior parietal"),
    "IPL":  (r"\bipl\b", "inferior parietal"),
    "PCu":  (r"\bpcu\b", "precuneus"),
    "MFG":  (r"\bmfg\b", "middle frontal"),
    "SFG":  (r"\bsfg\b", "superior frontal"),
    "IFG":  (r"\b(op|tr|or)?ifg\b", "inferior frontal"),
    "PrG":  (r"\bprg\b", "precentral"),
    "PoG":  (r"\bpog\b", "postcentral"),
    "Ins":  ("insula", r"\bains\b", r"\bpins\b"),
    "Cing": ("cingulate", r"\b[apm]cgg\b"),
    # `orbitofrontal` is here as well as `orbital` because the **merged ROI name** has to
    # resolve, not just the raw parcels it was built from.  `Left POrG posterior orbital
    # gyrus` matched `orbital` and resolved fine; the moment `subdivide.MERGES` collapsed it
    # to `orbitofrontal` -- which does not contain the substring `orbital` -- it stopped
    # resolving, and 55 contacts were silently scored "not comparable" against DK, 51 of them
    # cases where both atlases had said `orbitofrontal`.  A test now checks every merged name.
    "Orb":  ("orbital", "orbitofrontal"),
    "FO":   (r"\bfo\b", "frontal operculum"),
    # `cuneus` is anchored.  As a bare substring it also matched *pre*cuneus, so
    # `Left PCu precuneus` resolved to {PCu, Occ} and DK's `cuneus` "agreed" with NMM's
    # precuneus -- while the mirror pair correctly disagreed, which is the asymmetric false
    # agreement `surface.DK_MAY_SHARE` exists to prevent, on the side no test was watching.
    # `\bcuneus\b` fails inside `precuneus` (both neighbours are word characters) and still
    # matches AnatMacro's `L Cuneus`; NMM's own `Cun cuneus` is covered by `\bcun\b` above.
    "Occ":  ("occipital", "calcarine", r"\bcalc\b", r"\bcun\b", r"\bcuneus\b"),
    "Ling": ("lingual",),
}

#: Subdivided labels this project mints -- `aMTG` is an `MTG`, and no regex should have to
#: know that.
_SUBDIVIDED = {label: key
               for key in ("MTG", "STG", "ITG", "Fus", "PHG")
               for label in (f"a{key}", f"p{key}")}


def _canonical(label: str) -> set[str]:
    if label in _SUBDIVIDED:
        return {_SUBDIVIDED[label]}
    low = label.lower()
    return {key for key, patterns in _CANONICAL.items()
            if any(re.search(p, low) if "\\b" in p else p in low for p in patterns)}


def canonical(label: str) -> set[str]:
    """Which structure(s) an atlas label names, in a vocabulary shared across atlases.

    Public because the DK surface comparison in :mod:`surface` needs the same reduction:
    "does NMM's `Left MTG middle temporal gyrus` name the same thing as DK's
    `middletemporal`" is the same question as the NMM-vs-AnatMacro one already asked here.
    """
    return _canonical(label)


#: Pairs where one atlas's parcel *contains* the other's rather than contradicting it.
#: AnatMacro's inferior parietal lobule subsumes supramarginal and angular gyri; its
#: superior temporal gyrus subsumes planum temporale, planum polare and Heschl's gyrus;
#: its parahippocampal gyrus subsumes entorhinal cortex.  Calling these "disagreements"
#: buries the real boundary cases (MTG/ITG, amygdala/hippocampus) in noise.
_COMPATIBLE = {
    frozenset({"SMG", "IPL"}),
    frozenset({"AnG", "IPL"}),
    frozenset({"PT", "STG"}),
    frozenset({"PP", "STG"}),
    frozenset({"TTG", "STG"}),
    frozenset({"Ent", "PHG"}),
}


def _same_gyrus(a: str, b: str) -> bool:
    """Whether two labels from different atlases name the same structure.

    Deliberately loose: the vocabularies differ in wording and in granularity, so this
    asks whether they resolve to a common canonical structure, or to a pair where one
    contains the other.  When neither label resolves to anything comparable the answer is
    "no disagreement" -- the flag it feeds is a prompt to look, not a verdict, and a flag
    nobody can act on is noise.
    """
    ca, cb = _canonical(a), _canonical(b)
    if not ca or not cb:
        return True
    if ca & cb:
        return True
    return any(frozenset({x, y}) in _COMPATIBLE for x in ca for y in cb)


def sensitivity(contacts: pd.DataFrame, atlas: Atlas,
                radii: tuple[float, ...] = config.RADII_SENSITIVITY,
                subdivisions: dict | None = None,
                space: str = "native") -> pd.DataFrame:
    """Primary label at each radius, to show how much the choice of 3 mm matters."""
    subs = subdivisions if subdivisions is not None else subdivide.build_all(atlas)
    _, snap_columns = _SPACE_COLUMNS[space]
    snap_xyz = contacts[snap_columns].to_numpy(dtype=float)
    out = contacts[["patient", "contact", "surgeon_kept"]].copy()
    for radius in radii:
        labels, _, _, _ = _assign_block(atlas, snap_xyz, subs, radius)
        out[f"label_r{radius:g}"] = labels
    return out
