"""Output tables.

Every number a report states is computed here from the labelled frame, so nothing has to
be kept in sync by hand.  Prose elsewhere that quotes a count is a convenience copy; these
CSVs are the record.

Participant **initials never ship**: anything written here that could reach a figure or a
paper table carries ``display_id`` from ``main/figures_for_paper/participants.json``.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config, label as label_mod, relocate

#: Contact-level columns worth publishing, in a deliberate order.
#: Labels are native-space, so the native coordinates and the native relocation lead.  The
#: MNI coordinates are kept because the aggregate illustration figure needs a common space,
#: but no MNI-derived label appears here at all.
CONTACT_COLUMNS = [
    "display_id", "patient", "contact", "channel", "shank",
    "surgeon_kept", "is_ecog", "is_depth", "source",
    "x_native", "y_native", "z_native",
    "x_native_snap", "y_native_snap", "z_native_snap",
    "native_displacement_mm", "native_snap_method", "native_snap_capped",
    "primary_label", "primary_prob", "atlas_gray_frac", "split_distance_mm",
    "primary_label_raw", "point_label", "secondary_label",
    "legui_type",
    "x", "y", "z",                      # MNI, for the illustration figure only
    "flag_low_prob", "flag_near_split", "flag_unassigned", "flag_relocated",
    "flag_capped", "atlas_disagree", "flag_any",
    "usage", "exclusion_reason",
    "radius_mm",
]


def participants() -> pd.DataFrame:
    path = config.MAIN / "figures_for_paper" / "participants.json"
    rows = json.loads(path.read_text())["participants"]
    return pd.DataFrame(rows).rename(columns={"initials": "patient"})


def with_display_id(contacts: pd.DataFrame) -> pd.DataFrame:
    mapping = participants().set_index("patient")["display_id"]
    out = contacts.copy()
    out["display_id"] = out["patient"].map(mapping)
    if out["display_id"].isna().any():
        missing = sorted(out.loc[out["display_id"].isna(), "patient"].unique())
        raise KeyError(f"no display_id in participants.json for {missing}")
    return out


def contacts_table(contacts: pd.DataFrame) -> pd.DataFrame:
    out = with_display_id(contacts)
    columns = [c for c in CONTACT_COLUMNS if c in out.columns]
    return out[columns].sort_values(["display_id", "shank", "contact"]).reset_index(drop=True)


def analysis_set(contacts: pd.DataFrame) -> pd.DataFrame:
    """The contacts the analysis actually uses.

    One definition, used by every table and figure, so a coverage number and a figure can
    never disagree about which contacts are in.  See :data:`label.USAGE_ORDER` for the four
    states and why they rank in that order.
    """
    if "usage" in contacts.columns:
        return contacts[contacts.usage == label_mod.ANALYSIS]
    kept = contacts[contacts.surgeon_kept]                  # frames from before `usage`
    if "analysis_excluded" in kept.columns:
        kept = kept[~kept.analysis_excluded]
    return kept


def usage_summary(contacts: pd.DataFrame) -> pd.DataFrame:
    """How every localised contact is classified, per participant.

    This is the table that makes the figures auditable: `00_cohort_used` draws the
    `analysis` column, `01_cohort_unused` draws the other three, and the row totals have to
    match the localised count.
    """
    out = with_display_id(contacts)
    table = pd.crosstab(out["display_id"], out["usage"])
    for state in label_mod.USAGE_ORDER:
        if state not in table:
            table[state] = 0
    table = table[list(label_mod.USAGE_ORDER)]
    table["_total"] = table.sum(axis=1)
    total = table.sum(axis=0).to_frame().T
    total.index = ["ALL"]
    return pd.concat([table, total]).reset_index().rename(columns={"index": "display_id"})


def coverage(contacts: pd.DataFrame) -> pd.DataFrame:
    """Participants x ROI contact counts, over the analysis set."""
    kept = with_display_id(analysis_set(contacts))
    table = pd.crosstab(kept["display_id"], kept["primary_label"])
    table["_total"] = table.sum(axis=1)
    return table.reset_index()


def roi_summary(contacts: pd.DataFrame) -> pd.DataFrame:
    """One row per ROI: how many participants and contacts, for the methods section."""
    kept = with_display_id(analysis_set(contacts))
    grouped = kept.groupby("primary_label").agg(
        n_participants=("display_id", "nunique"),
        n_contacts=("contact", "size"),
        median_prob=("primary_prob", "median"),
        n_relocated=("flag_relocated", "sum"),
        n_flagged=("flag_any", "sum"),
    )
    return grouped.sort_values("n_contacts", ascending=False).reset_index()


def tissue_discordance(contacts: pd.DataFrame) -> pd.DataFrame:
    """The surgeons' grey/not-grey call against LeGUI's `ElecTypeProj`.

    Reported per participant and split sEEG vs ECoG.  Pooling the two buries the real
    sEEG disagreement under a segmentation artifact: a subdural contact sits outside the
    segmented volume, so SPM cannot classify it and returns `Unknown`.  That is the tissue
    call being *undefined*, not wrong, and it is why the ECoG rows are separated rather
    than averaged in.
    """
    rows = []
    for (patient, kept), group in contacts.groupby(["patient", "surgeon_kept"]):
        counts = group.legui_type.value_counts()
        n = len(group)
        gray = int(counts.get("Gray", 0))
        rows.append({
            "patient": patient,
            "modality": "ECoG" if patient in config.ECOG_PATIENTS else "sEEG",
            "surgeon": "kept (grey)" if kept else "excluded",
            "n": n,
            "legui_Gray": gray,
            "legui_White": int(counts.get("White", 0)),
            "legui_Unknown": int(counts.get("Unknown", 0)),
            "pct_disagree": round(100 * (n - gray) / n, 1) if kept and n else
                            (round(100 * gray / n, 1) if n else 0.0),
        })
    out = pd.DataFrame(rows)
    return with_display_id(out)[
        ["display_id", "patient", "modality", "surgeon", "n",
         "legui_Gray", "legui_White", "legui_Unknown", "pct_disagree"]
    ].sort_values(["surgeon", "modality", "display_id"]).reset_index(drop=True)


def native_label_disagreement(contacts: pd.DataFrame) -> str:
    """How often the native-space snapped position lands in a different parcel.

    The per-participant figures draw a contact at its **native** snapped position while
    colouring it by its **MNI** label.  The two relocations run in spaces related by a
    nonlinear warp, so near a parcel boundary they can disagree.  This counts how often
    rather than assuming it is negligible.
    """
    kept = contacts[contacts.surgeon_kept]
    if "native_label_after" not in kept.columns:
        return "native label comparison unavailable (re-run `cli extract`)"
    mni = kept["label_before"].where(kept["label_before"] != "", kept["label_after"])
    native = kept["native_label_before"].where(
        kept["native_label_before"] != "", kept["native_label_after"])
    both = (mni != "") & (native != "")
    disagree = int((mni[both] != native[both]).sum())
    return (f"native vs MNI parcel at the snapped position: "
            f"{disagree} of {int(both.sum())} comparable contacts differ "
            f"({disagree / max(int(both.sum()), 1):.1%})")


def excluded_regions_table(contacts: pd.DataFrame) -> pd.DataFrame:
    """Every contact set aside on anatomical grounds, with the reason and participant."""
    if "usage" not in contacts.columns:
        return pd.DataFrame(columns=["display_id", "patient", "contact",
                                     "primary_label", "exclusion_reason"])
    out = with_display_id(contacts[contacts.usage == label_mod.EXCLUDED_REGION])
    return (out[["display_id", "patient", "contact", "primary_label", "exclusion_reason"]]
            .sort_values(["exclusion_reason", "display_id", "contact"])
            .reset_index(drop=True))


def cohort_note() -> str:
    """The sentence every report needs so no reader infers a 13-participant cohort.

    Names the excluded contacts too: they are real recorded channels that simply have no
    localisation, and a coverage number that omits them without saying so is misleading.
    """
    included = ", ".join(config.patients())
    excluded = "; ".join(
        f"{p}: {', '.join(contacts)} ({config.EXCLUDED_REASON.get(p, 'not localised')})"
        for p, contacts in config.EXCLUDED_CONTACTS.items())
    # The denominator is everyone `config` knows about, not a number typed here -- it was
    # "13" for as long as three participants were deferred, and stayed 13 for a moment after
    # they joined.  A hand-written N is exactly the thing this function exists to prevent.
    note = f"N = {len(config.patients())} of {len(config.PATIENT_IMAGING)} participants: {included}."
    if config.DEFERRED:
        note += (" Deferred: "
                 + "; ".join(f"{p} ({why})" for p, why in config.DEFERRED.items()) + ".")
    if excluded:
        note += f" Recorded but unlocalised, so excluded: {excluded}."
    regions = "; ".join(f"{reason} ({', '.join(labels)})"
                        for reason, labels in config.EXCLUDED_REGIONS.items())
    if regions:
        note += (f" Regions set aside from the analysis on anatomical grounds: {regions}. "
                 f"Those contacts stay in nmm/contacts_labeled.csv flagged "
                 f"`analysis_excluded`, and are listed in nmm/excluded_regions.csv.")
    note += (" Labels are derived in each participant's native space (lwNMM.nii); "
             "no label comes from the MNI brain.")
    return note


def write_all(contacts: pd.DataFrame, outdir=None) -> dict[str, str]:
    """The primary-atlas tables.

    They go in `output/<primary atlas>/` because every one of them would change if the
    labels came from a different atlas.  `cohort.txt` is the exception and stays at the top
    of `output/`: it describes the participants, not the parcellation.
    """
    outdir = outdir or config.output_dir()
    outdir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, frame in [
        ("contacts_labeled.csv", contacts_table(contacts)),
        ("coverage.csv", coverage(contacts)),
        ("roi_summary.csv", roi_summary(contacts)),
        ("tissue_discordance.csv", tissue_discordance(contacts)),
        ("relocation_log.csv", relocate.relocation_log(contacts)),
        ("excluded_regions.csv", excluded_regions_table(contacts)),
        ("usage_summary.csv", usage_summary(contacts)),
    ]:
        path = outdir / name
        frame.to_csv(path, index=False)
        written[path.relative_to(config.OUTPUT).as_posix()] = str(path)
    (config.OUTPUT / "cohort.txt").write_text(cohort_note() + "\n", encoding="utf-8")
    written["cohort.txt"] = str(config.OUTPUT / "cohort.txt")
    return written
