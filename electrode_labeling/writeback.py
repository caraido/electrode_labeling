"""Write the atlas labels back into ``main/data/{PAT}/{PAT}_*channels.pkl``.

This is the step that connects this project to `main/`.  Everything upstream produces tables
under `output/`; nothing in `main/` reads them, so until now the analysis there still ran on
the hand-assigned `primary_roi` strings this project exists to replace.

## The contract, because this writes outside the project

`main/data/` is **not version controlled** -- `main/` is a git repository but `data/` is not
in it -- so a bad write has no undo.  Three rules follow, and all three are enforced here
rather than left to care:

1. **A backup is written before the first modification** (`<name>.pkl.bak`), and is never
   overwritten.  A second run finds the `.bak` already there and leaves it alone, so the
   backup always holds the *original*, not the previous run's output.
2. **Only two columns are added.**  Every other column, every row, and the row order are
   passed through untouched.  A test reads the file back and asserts exactly that.
3. **Assignment is by ``channel_name`` lookup, never a merge.**  LH's picture-naming file
   has a genuine duplicate `A1` row -- two rows, same channel, differing only in `clean` --
   and a `DataFrame.merge` would reorder or duplicate rows around it.  A dict lookup cannot.

Re-running is idempotent: the two columns are recomputed and overwritten, nothing else moves.

## What the labels say -- every region, not just the ones in scope

``<region>``      the atlas's region for this contact.  **Always**, whatever the analysis
                  does with it: `aMTG`, but equally `Hippocampus`, `middle frontal`,
                  `insula`, `PrG precentral gyrus`.
``white matter``  no grey matter within the relocation cap (NMM), or no cortex within
                  `DK_MAX_DIST_MM` (DK)
``unassigned``    the contact has no localisation at all (EH's `W16`-`W18`)

**The scoping decision is deliberately not in these columns.**  An earlier version wrote
`other` for anything outside the analysis, which put 53% of rows into one bucket and
destroyed the distinction between a hippocampus contact and a precentral one.  Worse, it
made the column a function of the current scope: narrow the analysis and every label would
have to be re-derived from the atlas.

Which regions are in scope lives where a decision belongs, and is regenerated on every run:

* `output/region_scope.csv` -- region -> `in_analysis`, reason, contact count.  The direct
  companion to these columns; join on the region name.
* `output/nmm/contacts_labeled.csv` -- per contact, `usage` and `exclusion_reason`.
* `output/nmm/excluded_regions.csv` -- every set-aside contact, named, with its reason.
* `output/run_manifest.json` -- the rule itself, and `config.ANALYSIS_REGIONS` in code.

Note "white matter" can never come from the clinical side here: presence in `channels.pkl`
*is* the surgeon's grey call, so every row in these files was designated grey by a human.
The only white matter this column reports is the atlas disagreeing with that.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from . import config, label as label_mod, roi as roi_mod

#: The two columns added.  Nothing else is written.
NMM_COLUMN = "nmm_roi"
DK_COLUMN = "dk_roi"

#: Values that are not a region name.
OTHER = "other"
WHITE_MATTER = "white matter"
UNLOCALISED = "unassigned"

BACKUP_SUFFIX = ".bak"

#: Where a run writes, and how.  Three shapes, because the destinations differ in what is
#: safe to do to them.
#:
#: ``main``           `main/data/{PAT}/` -- edited **in place**, original copied to
#:                    `*.pkl.bak` first.  This is the project's own working copy.
#: ``share``          the lab's `PICKLE_SHARE` -- **nothing is modified**.  Each file gets a
#:                    sibling `<stem>_new.pkl`.  Additive, so it cannot disturb anyone.
#: ``share-inplace``  the same tree, edited **in place**, with a `*.pkl.bak` written first.
#:                    Other people's analyses read that tree, so this changes what they get
#:                    on their next run.  Spelled out in full rather than hidden behind a
#:                    flag on ``share``: the difference between the two is the difference
#:                    between adding a file and changing everyone's input.
TARGETS = {
    "main": dict(root="main", suffix="", backup=True),
    "share": dict(root="share", suffix="_new", backup=False),
    "share-inplace": dict(root="share", suffix="", backup=True),
}

NEW_SUFFIX = "_new"


def _root(target: str) -> Path:
    return (config.MAIN / "data" if TARGETS[target]["root"] == "main"
            else config.PICKLE_SHARE)


def channels_files(patient: str, target: str = "main") -> list[Path]:
    """Every `*channels.pkl` for a participant, both tasks where both exist.

    The two trees do **not** hold the same files: the share has auditory files for AA, AZ,
    LH and WBH that `main/data/` does not, and AA's single untasked `AA_channels.pkl` here
    is two task-named files there.  Globbing per tree rather than assuming a mirror is what
    makes that a non-issue.
    """
    directory = _root(target) / patient
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob(f"{patient}_*channels.pkl")
                  if not p.stem.endswith(NEW_SUFFIX))


def output_path(path: Path, suffix: str) -> Path:
    return path if not suffix else path.with_name(f"{path.stem}{suffix}{path.suffix}")


def task_coverage(target: str = "main") -> pd.DataFrame:
    """Which participants have which task files -- reported, never worked around.

    A participant with no auditory file is not an error and not something to synthesise; it
    is a fact about what was recorded, and the caller is told rather than left to notice.
    """
    # `imaged_patients()`, not `patients()`: a retired participant is not reported but its
    # pkl label columns are still kept current, which is the whole reason `config.RETIRED`
    # derives the cohort instead of deleting the name from the roster.
    rows = []
    for patient in config.imaged_patients():
        names = [f.name for f in channels_files(patient, target)]
        rows.append({
            "patient": patient,
            "picture_naming": any("picture" in n for n in names),
            "auditory_naming": any("auditory" in n for n in names),
            "untasked": any("picture" not in n and "auditory" not in n for n in names),
            "files": "; ".join(names) or "(none)",
        })
    return pd.DataFrame(rows)


def _label_map(contacts: pd.DataFrame, patient: str) -> tuple[dict, dict, dict]:
    """``channel_name -> ROI`` per atlas, plus which channels each atlas puts in its analysis.

    **The two atlases are read independently.**  Each column comes from its own `*_roi`
    column -- the shared vocabulary that :mod:`roi` produced from that atlas's own labels --
    and neither branch consults the other.  This used to be untrue in one place: when NMM
    could not assign a contact, *both* columns were written `white matter`, so `dk_roi` said
    "NMM found no grey matter" while its docstring claimed it meant "no cortex within
    DK_MAX_DIST_MM".  It affected one contact in the current cohort; the pattern was the
    problem, and it is gone rather than corrected.

    `white matter` means that atlas found nothing: no grey matter within the relocation cap
    for NMM, no cortex within `surface.DK_MAX_DIST_MM` for DK.  Everything else is a region.

    Analysis membership is returned **separately, and per atlas**.  It is not recoverable
    from the label columns -- which is the point: the columns say what a contact *is*, and
    `usage_nmm` / `usage_dk` say what each analysis does with it.  Conflating the two is what
    once made 53% of rows read `other`.
    """
    subset = contacts[contacts.patient == patient]
    names = {"nmm": {}, "dk": {}}
    analysis = {"nmm": set(), "dk": set()}
    for atlas in ("nmm", "dk"):
        roi_column = label_mod.ROI_COLUMN[atlas]
        usage_column = label_mod.USAGE_COLUMN[atlas]
        for row in subset.itertuples():
            value = str(getattr(row, roi_column, "") or "")
            names[atlas][row.contact] = (WHITE_MATTER
                                         if value in ("", label_mod.UNASSIGNED)
                                         else value)
            if getattr(row, usage_column, "") == label_mod.ANALYSIS:
                analysis[atlas].add(row.contact)
    return names["nmm"], names["dk"], analysis


def write_patient(contacts: pd.DataFrame, patient: str, dry_run: bool = False,
                  target: str = "main") -> list[dict]:
    """Add the two columns to every `channels.pkl` this participant has."""
    spec = TARGETS[target]
    nmm, dk, analysis = _label_map(contacts, patient)
    written = []
    for path in channels_files(patient, target):
        frame = pd.read_pickle(path)
        names = frame["channel_name"].astype(str)
        before = [c for c in frame.columns if c not in (NMM_COLUMN, DK_COLUMN)]
        destination = output_path(path, spec["suffix"])

        record = {
            # The target is on every row rather than in the filename.  One log covering all
            # three destinations only works if a row says which one it came from, and a log
            # per target meant three near-identical files each silently replaced by the next
            # run of its own target.
            "target": target,
            "patient": patient,
            "source": path.name,
            "written": destination.name,
            "rows": len(frame),
            # A channel in the pkl with no localisation at all -- EH's W16-W18.  Reported,
            # never silently blanked.
            "unlocalised": int((~names.isin(nmm)).sum()),
            "in_analysis_nmm": 0,
            "in_analysis_dk": 0,
            "backup": "",
        }
        new_nmm = [nmm.get(n, UNLOCALISED) for n in names]
        new_dk = [dk.get(n, UNLOCALISED) for n in names]
        # From `usage`, not from the label column -- the column no longer encodes scope,
        # which is the whole point of writing every region rather than `other`.
        # Per atlas, because the two analysis sets differ -- that difference is a result
        # (see `nmm_vs_dk_scope.csv`), not something to reconcile into one number here.
        record["in_analysis_nmm"] = int(names.isin(analysis["nmm"]).sum())
        record["in_analysis_dk"] = int(names.isin(analysis["dk"]).sum())

        if not dry_run:
            if spec["backup"]:
                backup = path.with_suffix(path.suffix + BACKUP_SUFFIX)
                if not backup.exists():
                    shutil.copy2(path, backup)   # never overwrite: the .bak is the original
                    record["backup"] = backup.name
            frame = frame[before].copy()
            frame[NMM_COLUMN] = new_nmm
            frame[DK_COLUMN] = new_dk
            frame.to_pickle(destination)

            check = pd.read_pickle(destination)
            if list(check.columns) != before + [NMM_COLUMN, DK_COLUMN] \
                    or len(check) != len(frame):
                raise RuntimeError(f"{destination} came back the wrong shape -- stop and "
                                   f"look before writing anything else")
            if spec["suffix"]:
                # Additive by construction, but assert it: the point of the `_new` mode is
                # that the file everyone else reads is still exactly where they left it.
                original = pd.read_pickle(path)
                if list(original.columns) != before or len(original) != len(check):
                    raise RuntimeError(f"{path} was modified; it must not have been")
        written.append(record)
    return written


def write_all(contacts: pd.DataFrame, dry_run: bool = False,
              target: str = "main") -> pd.DataFrame:
    rows = []
    for patient in config.imaged_patients():
        rows.extend(write_patient(contacts, patient, dry_run=dry_run, target=target))
    return pd.DataFrame(rows)


#: One log for every destination, at the top of `output/` -- it is about the write itself
#: (which files, where, how many rows), not about anything a parcellation produced.
LOG_PATH = config.OUTPUT / "writeback_log.csv"


def merge_log(written: pd.DataFrame, target: str, path: Path | None = None) -> pd.DataFrame:
    """Replace this target's rows in the log, leaving the other targets' rows alone.

    One file rather than `writeback_log_{target}.csv` per destination, which produced three
    near-identical files.  Merging rather than overwriting is the point: a `main` run must not
    erase the record that the share was written to, and the share rows are the only trace of a
    write into a tree this project does not own.
    """
    path = path or LOG_PATH
    if path.exists():
        previous = pd.read_csv(path)
        # `target` is absent in logs written before the consolidation; those files were all
        # single-target, so there is nothing to preserve from them.
        if "target" in previous.columns:
            written = pd.concat([previous[previous.target != target], written],
                                ignore_index=True)
    return written.sort_values(["target", "patient", "source"]).reset_index(drop=True)


def region_scope(contacts: pd.DataFrame) -> pd.DataFrame:
    """One row per region name that appears in `nmm_roi`, and whether it is in the analysis.

    **The companion to the label columns, and the reason they can stay unfiltered.**  The
    pkl says what a contact *is*; this says what the current analysis *does* with it.  Keep
    the two apart and re-scoping is an edit to `config.ANALYSIS_REGIONS` plus a regenerated
    table -- fold them together and it means re-deriving every label from the atlas again.

    Written next to the other run-level artifacts rather than under an atlas, because it
    describes a decision about the analysis rather than anything a parcellation produced.
    """
    rows = []
    kept = contacts[contacts.surgeon_kept]
    for atlas in ("nmm", "dk"):
        column = label_mod.ROI_COLUMN[atlas]
        if column not in contacts.columns:
            continue
        # Over **every localised contact**, not just the surgeon-kept ones: a region that
        # only ever appears on an excluded contact still has to be in the table, or a name
        # can be written into a pkl with nothing to join it against.
        for name, n in contacts[column].value_counts().items():
            if not name:
                continue
            if name == label_mod.UNASSIGNED:
                region, reason, inside = WHITE_MATTER, "this atlas found nothing", False
            else:
                region = str(name)
                # Both atlases get a real verdict now.  `in_analysis` used to be None for
                # every DK row, because scope was defined on NMM's vocabulary; it is defined
                # on the shared one, so the same question has an answer for each.
                reason = roi_mod.exclusion_reason(region)
                inside = (reason == "")
            rows.append({"atlas": atlas, "region": region,
                         "in_analysis": inside, "exclusion_reason": reason,
                         "n_localised": int(n),
                         "n_contacts": int((kept[column] == name).sum())})
    out = pd.DataFrame(rows)
    return out.sort_values(["atlas", "in_analysis", "n_contacts"],
                           ascending=[True, False, False]).reset_index(drop=True)


def summarise(written: pd.DataFrame, coverage: pd.DataFrame) -> str:
    missing_auditory = sorted(coverage.loc[~coverage.auditory_naming, "patient"])
    missing_picture = sorted(coverage.loc[~coverage.picture_naming, "patient"])
    # Per participant, not summed over files: six participants have two task files carrying
    # the same channels, so a row total counts them twice and would not match the analysis
    # set anybody else reports.
    unique = written.groupby("patient")[
        ["rows", "in_analysis_nmm", "in_analysis_dk"]].max().sum()
    renamed = int((written.source != written.written).sum())
    where = (f"{len(written)} new files beside the originals" if renamed
             else f"{len(written)} channels.pkl files")
    lines = [
        f"wrote {NMM_COLUMN} and {DK_COLUMN} into {where} "
        f"across {written.patient.nunique()} participants -- "
        f"{int(unique.rows)} distinct channels "
        f"({int(written.rows.sum())} rows written in total, since a participant with two "
        f"tasks has the same channels in both)",
        # Two numbers, never one: the atlases scope themselves independently, so there is no
        # single "in the analysis" count to report. Collapsing them would be the same error
        # the whole symmetry change removed.
        f"  in the analysis: {int(unique.in_analysis_nmm)} by NMM, "
        f"{int(unique.in_analysis_dk)} by DK -- the two sets differ, and which contacts "
        f"differ is in nmm_vs_dk_scope.csv",
    ]
    if renamed:
        lines.append("  nothing existing was modified -- every original is untouched")
    if int(written.unlocalised.sum()):
        lines.append(f"  {int(written.unlocalised.sum())} rows had no localisation and are "
                     f"written as {UNLOCALISED!r}")
    if missing_auditory:
        lines.append(f"  NO auditory-naming channels.pkl for: {', '.join(missing_auditory)}"
                     f"  -- nothing written for that task")
    if missing_picture:
        lines.append(f"  NO picture-naming channels.pkl for: {', '.join(missing_picture)}")
    untasked = sorted(coverage.loc[coverage.untasked, "patient"])
    if untasked:
        lines.append(f"  a single untasked file (applies to both tasks): "
                     f"{', '.join(untasked)}")
    return "\n".join(lines)
