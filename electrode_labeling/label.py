"""The assignment rule: coordinate -> grey-matter parcel -> subdivided ROI.

Primary label = the highest-occupancy **grey-matter** label within a sphere of
``config.RADIUS_MM``, then subdivided anterior/posterior where a subdivision is defined.

Using the sphere rather than the single centre voxel matters: a depth contact sitting just
off a gyral bank has white matter at its centre voxel and the gyrus a millimetre away, and
a point lookup would throw it away.  The unmodified point label is carried alongside, so
the choice is inspectable rather than baked in.

Two label sets are always produced and both are written out:

``primary_label_raw``   at the recorded coordinate, nothing moved.
``primary_label``       after relocation (see :mod:`relocate`).

Reporting one without the other overstates coverage.  Relocation biases towards finding
grey matter -- that is its purpose -- so the defensible presentation is the pair plus the
displacement distribution, not an assertion that the movement was small.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config, subdivide
from .atlas import Atlas

#: Written where no grey-matter label exists within the cap.  A real, reportable outcome:
#: the contact is in white matter and the atlas says so.  Never silently dropped.
UNASSIGNED = "unassigned"


def _assign_block(atlas: Atlas, coords: np.ndarray, subs: dict, radius_mm: float):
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
        sub = subs.get(label)
        labels.append(sub.assign(xyz) if sub else label)
        distances.append(sub.signed_distance(xyz) if sub else np.nan)
        probs.append(prob)
    return labels, probs, fractions, distances


def label_contacts(contacts: pd.DataFrame, atlas: Atlas,
                   radius_mm: float = config.RADIUS_MM,
                   subdivisions: dict | None = None,
                   secondary: Atlas | None = None) -> pd.DataFrame:
    """Add label columns to a relocated contacts frame."""
    subs = subdivisions if subdivisions is not None else subdivide.build_all(atlas)
    out = contacts.copy()

    raw_xyz = out[["x", "y", "z"]].to_numpy(dtype=float)
    snap_xyz = out[["x_snap", "y_snap", "z_snap"]].to_numpy(dtype=float)

    labels, probs, fractions, distances = _assign_block(atlas, raw_xyz, subs, radius_mm)
    out["primary_label_raw"] = labels
    out["primary_prob_raw"] = probs
    out["atlas_gray_frac_raw"] = fractions

    labels, probs, fractions, distances = _assign_block(atlas, snap_xyz, subs, radius_mm)
    out["primary_label"] = labels
    out["primary_prob"] = probs
    out["atlas_gray_frac"] = fractions
    out["split_distance_mm"] = distances

    out["point_label"] = [atlas.lookup_point(p) for p in raw_xyz]
    out["radius_mm"] = radius_mm

    # A second atlas is the only independent check available per contact: if NMM and
    # AnatMacro disagree about which gyrus this is, the contact is near a boundary
    # whatever the winner probability says.
    if secondary is not None:
        second = [secondary.dominant_gray(p, radius_mm)[0] if np.all(np.isfinite(p)) else ""
                  for p in snap_xyz]
        out[f"{secondary.name.lower()}_label"] = second
        out["atlas_disagree"] = [
            bool(a and b and not _same_gyrus(a, b)) for a, b in zip(out["primary_label"], second)
        ]
    else:
        out["atlas_disagree"] = False

    out["flag_low_prob"] = out["primary_prob"] < config.MIN_WINNER_PROB
    out["flag_near_split"] = out["split_distance_mm"].abs() < config.MIN_SPLIT_DISTANCE_MM
    out["flag_unassigned"] = out["primary_label"] == UNASSIGNED
    out["flag_relocated"] = out["displacement_mm"] > 0
    out["flag_any"] = out[["flag_low_prob", "flag_near_split", "flag_unassigned",
                           "flag_relocated", "atlas_disagree", "snap_capped"]].any(axis=1)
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
    "Orb":  ("orbital",),
    "Occ":  ("occipital", "calcarine", r"\bcalc\b", r"\bcun\b", "cuneus"),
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
                subdivisions: dict | None = None) -> pd.DataFrame:
    """Primary label at each radius, to show how much the choice of 3 mm matters."""
    subs = subdivisions if subdivisions is not None else subdivide.build_all(atlas)
    snap_xyz = contacts[["x_snap", "y_snap", "z_snap"]].to_numpy(dtype=float)
    out = contacts[["patient", "contact", "surgeon_kept"]].copy()
    for radius in radii:
        labels, _, _, _ = _assign_block(atlas, snap_xyz, subs, radius)
        out[f"label_r{radius:g}"] = labels
    kept = out[out.surgeon_kept]
    base = f"label_r{radii[0]:g}"
    for radius in radii[1:]:
        agree = (kept[base] == kept[f"label_r{radius:g}"]).mean()
        out.attrs[f"agreement_r{radii[0]:g}_vs_r{radius:g}"] = float(agree)
    return out
