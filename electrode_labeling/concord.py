"""Backstage comparison of the atlas labels against the hand-assigned ones.

This is a sanity check, not a result.  The atlas labels are what the paper reports; the
manual `primary_roi` strings exist here only so that a disagreement between the two can be
noticed rather than discovered later.  Nothing in this module should end up in a figure.

The informative direction is what the manual catch-alls turn into: `ant depth`,
`post depth` and `frontal` account for ~690 of ~1660 manual label-rows and carry no
anatomy, so where those contacts actually land is the main thing the crosstab shows.
"""
from __future__ import annotations

import pandas as pd

from . import config, report

#: The manual vocabulary spells one region two ways.  Normalise before pooling or CP's
#: five contacts split into a phantom parcel that exists in no other participant.
ROI_NORMALIZE = {"temporo-occipital": "temporooccipital"}


def manual_labels(patients: list[str] | None = None) -> pd.DataFrame:
    """`(patient, contact) -> manual primary_roi` from `main/data/*channels.pkl`."""
    frames = []
    for patient in (patients or config.patients()):
        df = pd.read_pickle(config.channels_pkl(patient))
        frames.append(pd.DataFrame({
            "patient": patient,
            "contact": df["channel_name"].astype(str),
            "manual_roi": df["primary_roi"].astype(str).replace(ROI_NORMALIZE),
        }))
    return pd.concat(frames, ignore_index=True)


def join(contacts: pd.DataFrame) -> pd.DataFrame:
    kept = contacts[contacts.surgeon_kept]
    merged = kept.merge(manual_labels(), on=["patient", "contact"], how="left")
    if merged["manual_roi"].isna().any():
        n = int(merged["manual_roi"].isna().sum())
        raise ValueError(f"{n} surgeon-kept contacts have no manual primary_roi")
    return merged


def crosstab(contacts: pd.DataFrame) -> pd.DataFrame:
    merged = join(contacts)
    return pd.crosstab(merged["manual_roi"], merged["nmm_label"])


def pairs(contacts: pd.DataFrame) -> pd.DataFrame:
    """Every (manual, atlas) pairing with its count, commonest first."""
    merged = join(contacts)
    out = (merged.groupby(["manual_roi", "nmm_label"])
                 .size().reset_index(name="n")
                 .sort_values(["manual_roi", "n"], ascending=[True, False]))
    totals = out.groupby("manual_roi")["n"].transform("sum")
    out["pct_of_manual"] = (100 * out["n"] / totals).round(1)
    return out.reset_index(drop=True)


def agreement(contacts: pd.DataFrame) -> pd.DataFrame:
    """For each manual label, how concentrated its contacts are in one atlas label.

    High concentration means the hand label was picking out a real parcel; low means it
    was a catch-all.  This is the number that informs the ROI-vocabulary decision, so it
    is reported per manual label rather than as a single cohort-level score.
    """
    p = pairs(contacts)
    top = p.sort_values("n", ascending=False).groupby("manual_roi").head(1)
    return (top.rename(columns={"nmm_label": "modal_atlas_label",
                                "pct_of_manual": "pct_in_modal"})
               [["manual_roi", "modal_atlas_label", "n", "pct_in_modal"]]
               .merge(p.groupby("manual_roi")["n"].sum().rename("n_total"), on="manual_roi")
               .merge(p.groupby("manual_roi").size().rename("n_distinct_atlas_labels"),
                      on="manual_roi")
               .sort_values("n_total", ascending=False)
               .reset_index(drop=True))


def write_all(contacts: pd.DataFrame, outdir=None) -> dict[str, str]:
    """Concordance lives with the primary atlas: it is *those* labels against the hand ones."""
    outdir = outdir or config.output_dir("nmm")
    outdir.mkdir(parents=True, exist_ok=True)
    contacts = report.reported(contacts)
    written = {}
    for name, frame in [
        ("concordance_pairs.csv", pairs(contacts)),
        ("concordance_agreement.csv", agreement(contacts)),
        ("concordance_crosstab.csv", crosstab(contacts).reset_index()),
    ]:
        path = outdir / name
        frame.to_csv(path, index=False)
        written[path.relative_to(config.OUTPUT).as_posix()] = str(path)
    return written
