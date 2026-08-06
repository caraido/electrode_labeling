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
CONTACT_COLUMNS = [
    "display_id", "patient", "contact", "channel", "shank",
    "surgeon_kept", "is_ecog", "is_depth", "source",
    "x", "y", "z", "x_snap", "y_snap", "z_snap",
    "displacement_mm", "snap_method", "snap_capped",
    "primary_label", "primary_prob", "atlas_gray_frac", "split_distance_mm",
    "primary_label_raw", "point_label", "anatmacro_label",
    "legui_type",
    "flag_low_prob", "flag_near_split", "flag_unassigned", "flag_relocated",
    "atlas_disagree", "flag_any",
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


def coverage(contacts: pd.DataFrame) -> pd.DataFrame:
    """Participants x ROI contact counts, over the surgeon-kept contacts only."""
    kept = with_display_id(contacts[contacts.surgeon_kept])
    table = pd.crosstab(kept["display_id"], kept["primary_label"])
    table["_total"] = table.sum(axis=1)
    return table.reset_index()


def roi_summary(contacts: pd.DataFrame) -> pd.DataFrame:
    """One row per ROI: how many participants and contacts, for the methods section."""
    kept = with_display_id(contacts[contacts.surgeon_kept])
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


def cohort_note() -> str:
    """The sentence every report needs so no reader infers a 13-participant cohort."""
    included = ", ".join(config.patients())
    deferred = "; ".join(f"{p} ({why})" for p, why in config.DEFERRED.items())
    return (f"N = {len(config.patients())} of 13 participants: {included}. "
            f"Deferred: {deferred}.")


def write_all(contacts: pd.DataFrame, outdir=None) -> dict[str, str]:
    outdir = outdir or config.OUTPUT
    outdir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, frame in [
        ("contacts_labeled.csv", contacts_table(contacts)),
        ("coverage.csv", coverage(contacts)),
        ("roi_summary.csv", roi_summary(contacts)),
        ("tissue_discordance.csv", tissue_discordance(contacts)),
        ("relocation_log.csv", relocate.relocation_log(contacts)),
    ]:
        path = outdir / name
        frame.to_csv(path, index=False)
        written[name] = str(path)
    (outdir / "cohort.txt").write_text(cohort_note() + "\n", encoding="utf-8")
    written["cohort.txt"] = str(outdir / "cohort.txt")
    return written
