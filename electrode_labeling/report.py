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

from . import config, label as label_mod, relocate, roi as roi_mod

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
    # `nmm_parcel` is the atlas's own word, `nmm_label` is it post-merge/post-subdivision,
    # `nmm_roi` is the shared vocabulary the figures and `channels.pkl` speak.  Three
    # columns because they answer three different questions and conflating them is how a
    # rename comes to look like a relabelling.
    "nmm_parcel", "nmm_label", "nmm_roi",
    "nmm_prob", "atlas_gray_frac", "split_distance_mm",
    "nmm_label_raw", "secondary_label",
    "legui_type",
    "x", "y", "z",                      # MNI, for the illustration figure only
    "flag_low_prob", "flag_near_split", "flag_unassigned", "flag_relocated",
    "flag_capped", "atlas_disagree", "flag_any",
    "usage_nmm", "exclusion_reason",
    "radius_mm",
]


def participants() -> pd.DataFrame:
    path = config.MAIN / "figures_for_paper" / "participants.json"
    rows = json.loads(path.read_text())["participants"]
    return pd.DataFrame(rows).rename(columns={"initials": "patient"})


def reported(contacts: pd.DataFrame) -> pd.DataFrame:
    """Narrow a labelled frame to the **reported** cohort.

    The parquet deliberately holds every participant with imaging, retired ones included --
    `writeback` refreshes their `channels.pkl` columns, so their labels have to exist (see
    `legui.extract`).  Nothing that is reported or drawn may show them, so every table and
    figure entry point passes its input through here first.

    Kept as one function rather than a filter repeated at each call site: this is the single
    place where "not reported" is enforced, and a retired participant leaking into a figure
    is exactly the kind of error that is invisible until someone counts the panels.
    """
    keep = set(config.patients())
    return contacts[contacts["patient"].isin(keep)].copy()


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


def analysis_set(contacts: pd.DataFrame, atlas: str) -> pd.DataFrame:
    """The contacts **this atlas's** analysis uses.

    One definition per atlas, used by every table and figure of that atlas, so a coverage
    number and a figure can never disagree about which contacts are in.  See
    :data:`label.USAGE_ORDER` for the four states and why they rank in that order.

    ``atlas`` is required and has no default.  It used to be implicit -- there was one
    `usage` column, NMM's, and the DK tables and figures were all filtered by it, so DK
    reported NMM's analysis set under DK's name.  A default here is exactly how that
    happened, which is why there is not one.
    """
    column = label_mod.USAGE_COLUMN[atlas]
    if column in contacts.columns:
        return contacts[contacts[column] == label_mod.ANALYSIS]
    kept = contacts[contacts.surgeon_kept]                  # frames from before `usage`
    if "analysis_excluded" in kept.columns and atlas == "nmm":
        kept = kept[~kept.analysis_excluded]
    return kept


def usage_summary(contacts: pd.DataFrame, atlas: str) -> pd.DataFrame:
    """How every localised contact is classified by this atlas, per participant.

    This is the table that makes the figures auditable: `00_cohort_used` draws the
    `analysis` column, `01_cohort_unused` draws the other three, and the row totals have to
    match the localised count.  Both atlases get one, and the two do **not** agree -- that
    disagreement is the result, not an inconsistency to reconcile.
    """
    out = with_display_id(contacts)
    table = pd.crosstab(out["display_id"], out[label_mod.USAGE_COLUMN[atlas]])
    for state in label_mod.USAGE_ORDER:
        if state not in table:
            table[state] = 0
    table = table[list(label_mod.USAGE_ORDER)]
    table["_total"] = table.sum(axis=1)
    total = table.sum(axis=0).to_frame().T
    total.index = ["ALL"]
    return pd.concat([table, total]).reset_index().rename(columns={"index": "display_id"})


def coverage(contacts: pd.DataFrame, atlas: str) -> pd.DataFrame:
    """Participants x ROI contact counts, over this atlas's analysis set.

    Crosstabbed on the **shared ROI vocabulary**, not the atlas's own label strings, so the
    two atlases' coverage tables have the same column names and can be read side by side.
    """
    kept = with_display_id(analysis_set(contacts, atlas))
    table = pd.crosstab(kept["display_id"], kept[label_mod.ROI_COLUMN[atlas]])
    table["_total"] = table.sum(axis=1)
    return table.reset_index()


def roi_summary(contacts: pd.DataFrame, atlas: str) -> pd.DataFrame:
    """One row per ROI: how many participants and contacts, for the methods section."""
    kept = with_display_id(analysis_set(contacts, atlas))
    prob = "nmm_prob" if atlas == "nmm" else "dk_prob"
    # `nmm_prob` is a voxel-count fraction and `dk_prob` a vertex-count fraction on a mesh of
    # non-uniform density.  Same column name here, deliberately different quantities: they
    # qualify their own atlas's label and are not comparable to each other as numbers.
    grouped = kept.groupby(label_mod.ROI_COLUMN[atlas]).agg(
        n_participants=("display_id", "nunique"),
        n_contacts=("contact", "size"),
        median_prob=(prob, "median"),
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


def excluded_regions_table(contacts: pd.DataFrame, atlas: str) -> pd.DataFrame:
    """Every contact this atlas sets aside on anatomical grounds, with the reason.

    Per atlas, and the two lists are **not** the same rows -- each atlas decides from its own
    label, so a contact NMM calls `aFus` and DK calls `parahippocampal` is excluded by one
    and not the other.  Those disagreements are the point; they are enumerated in
    `nmm_vs_dk_scope.csv`.
    """
    usage_column = label_mod.USAGE_COLUMN[atlas]
    label_column = "nmm_label" if atlas == "nmm" else "dk_label"
    roi_column = label_mod.ROI_COLUMN[atlas]
    columns = ["display_id", "patient", "contact", label_column, roi_column,
               "exclusion_reason"]
    if usage_column not in contacts.columns:
        return pd.DataFrame(columns=columns)
    out = with_display_id(contacts[contacts[usage_column] == label_mod.EXCLUDED_REGION]).copy()
    out["exclusion_reason"] = [roi_mod.exclusion_reason(v) for v in out[roi_column]]
    return (out[columns]
            .sort_values(["exclusion_reason", "display_id", "contact"])
            .reset_index(drop=True))


def cohort_note() -> str:
    """The sentence every report needs so no reader infers the wrong cohort.

    Names the excluded contacts too: they are real recorded channels that simply have no
    localisation, and a coverage number that omits them without saying so is misleading.
    A **retired** participant is named as well -- its data still exists and is still
    labelled, and a reader comparing this N against an older figure deserves to be told
    which name left rather than left to diff two lists.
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
    if config.RETIRED:
        note += (" Retired and not reported: "
                 + "; ".join(f"{p} ({why})" for p, why in config.RETIRED.items())
                 + ". Their data is still labelled and their pkl columns kept current.")
    if excluded:
        note += f" Recorded but unlocalised, so excluded: {excluded}."
    # Grouped from the ROI table rather than a second list kept in step by hand.  The scope
    # is one whitelist in the shared vocabulary and applies to both atlases, so this sentence
    # is true of each of them.
    groups: dict[str, list[str]] = {}
    for entry in roi_mod._TABLE:
        if entry.reason:
            groups.setdefault(entry.reason, []).append(entry.name)
    regions = "; ".join(f"{reason} ({', '.join(names)})" for reason, names in groups.items())
    if regions:
        note += (f" Regions set aside from the analysis on anatomical grounds: {regions}. "
                 f"Those contacts stay in each atlas's contacts_labeled.csv flagged "
                 f"`analysis_excluded`, and are listed in its excluded_regions.csv.")
    note += (f" The analysis vocabulary is {len(roi_mod.IN_ANALYSIS)} ROIs "
             f"({', '.join(roi_mod.IN_ANALYSIS)}); each atlas maps its own parcels onto it "
             f"and scopes itself, so the two analysis sets differ and both are reported.")
    note += (" NMM labels are derived in each participant's native space (lwNMM.nii); "
             "no NMM label comes from the MNI brain. DK labels come from the fsaverage "
             "surface via the MNI152->MNI305 affine.")
    return note


def write_all(contacts: pd.DataFrame, outdir=None) -> dict[str, str]:
    """The NMM tables.

    They go in that atlas's directory because every one of them would change if the labels
    came from a different atlas.  Two exceptions stay at the top of `output/`, both because
    they would be *byte-identical* under another atlas:

    `cohort.txt`               describes the participants, not the parcellation.
    `tissue_discordance.csv`   is the surgeons' grey call against LeGUI's `ElecTypeProj`.
                               :func:`tissue_discordance` reads `legui_type` and
                               `surgeon_kept` and nothing else -- no atlas column enters it.
                               (The *figure* `figures/nmm/05_cohort_tissue_discordance` does
                               belong to an atlas: it draws the analysis set, which is
                               atlas-defined.  The table and the figure are not the same
                               artifact and do not live in the same place.)
    """
    outdir = outdir or config.output_dir("nmm")
    outdir.mkdir(parents=True, exist_ok=True)
    contacts = reported(contacts)
    written = {}
    for name, frame in [
        ("contacts_labeled.csv", contacts_table(contacts)),
        ("coverage.csv", coverage(contacts, "nmm")),
        ("roi_summary.csv", roi_summary(contacts, "nmm")),
        # nmm-only, and by construction rather than by rank: DK labels the *unrelocated*
        # coordinate on purpose, so it has no relocation to log.
        ("relocation_log.csv", relocate.relocation_log(contacts)),
        ("excluded_regions.csv", excluded_regions_table(contacts, "nmm")),
        ("usage_summary.csv", usage_summary(contacts, "nmm")),
    ]:
        path = outdir / name
        frame.to_csv(path, index=False)
        written[path.relative_to(config.OUTPUT).as_posix()] = str(path)

    for name, frame in [("tissue_discordance.csv", tissue_discordance(contacts))]:
        path = config.OUTPUT / name
        frame.to_csv(path, index=False)
        written[name] = str(path)
    (config.OUTPUT / "cohort.txt").write_text(cohort_note() + "\n", encoding="utf-8")
    written["cohort.txt"] = str(config.OUTPUT / "cohort.txt")
    return written
