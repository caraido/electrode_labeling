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

## What the labels say

Figure vocabulary, so the column and the figure agree:

``<region>``      the display name the figures use, when the contact is in the main analysis
``other``         a well-localised contact outside the analysis scope -- hippocampus,
                  frontal, occipital, medial, whatever it is.  The atlas label still exists
                  in `output/nmm/contacts_labeled.csv`; it is *this column* that is scoped.
``white matter``  the atlas found no grey matter within the relocation cap
``unassigned``    the contact has no localisation at all (EH's `W16`-`W18`)

Note "white matter" can never come from the clinical side here: presence in `channels.pkl`
*is* the surgeon's grey call, so every row in these files was designated grey by a human.
The only white matter this column reports is the atlas disagreeing with that.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from . import config, label as label_mod, palette

#: The two columns added.  Nothing else is written.
NMM_COLUMN = "nmm_roi"
DK_COLUMN = "dk_roi"

#: Values that are not a region name.
OTHER = "other"
WHITE_MATTER = "white matter"
UNLOCALISED = "unassigned"

BACKUP_SUFFIX = ".bak"

#: Where a run writes.  Two shapes, because the two destinations want different things.
#:
#: ``main``   `main/data/{PAT}/` -- edited **in place**, original copied to `*.pkl.bak`
#:            first.  This is the project's own working copy.
#: ``share``  the lab's `PICKLE_SHARE` -- **nothing is modified**.  Each file is read and a
#:            sibling `<stem>_new.pkl` is written beside it.  Other people's analyses read
#:            that tree; adding a file is additive, replacing one is not, and no amount of
#:            backing up makes the second safe to do on someone else's behalf.
TARGETS = {
    "main": dict(root=None, suffix="", backup=True),
    "share": dict(root=None, suffix="_new", backup=False),
}

NEW_SUFFIX = "_new"


def _root(target: str) -> Path:
    return config.MAIN / "data" if target == "main" else config.PICKLE_SHARE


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
    rows = []
    for patient in config.patients():
        names = [f.name for f in channels_files(patient, target)]
        rows.append({
            "patient": patient,
            "picture_naming": any("picture" in n for n in names),
            "auditory_naming": any("auditory" in n for n in names),
            "untasked": any("picture" not in n and "auditory" not in n for n in names),
            "files": "; ".join(names) or "(none)",
        })
    return pd.DataFrame(rows)


def _figure_name(label: str, scheme: str, named: set) -> str:
    """What the figure legend calls this label, or ``other`` if the figure greys it.

    "Figure vocabulary" has to mean exactly that.  A contact can be in the analysis --
    which is NMM-defined -- while DK calls it something outside the DK legend: two contacts
    in the current run are NMM-analysis but DK-`lingual` and DK-`postcentral`.  The DK
    figure draws those grey, so this column says `other` rather than inventing a legend
    entry that no figure shows.
    """
    return palette.display(label, scheme) if label in named else OTHER


def _label_map(contacts: pd.DataFrame, patient: str) -> tuple[dict, dict]:
    """``channel_name -> label`` for one participant, in figure vocabulary."""
    subset = contacts[contacts.patient == patient]
    nmm_named = set(palette.named())
    dk_named = set(palette.named(scheme="dk"))
    nmm, dk = {}, {}
    for row in subset.itertuples():
        analysis = row.usage == label_mod.ANALYSIS
        if row.primary_label == label_mod.UNASSIGNED:
            nmm[row.contact] = WHITE_MATTER
            dk[row.contact] = WHITE_MATTER
            continue
        nmm[row.contact] = (_figure_name(row.primary_label, "nmm", nmm_named)
                            if analysis else OTHER)
        dk_label = getattr(row, "dk_label", "")
        dk[row.contact] = (_figure_name(dk_label, "dk", dk_named)
                           if analysis and dk_label else OTHER)
    return nmm, dk


def write_patient(contacts: pd.DataFrame, patient: str, dry_run: bool = False,
                  target: str = "main") -> list[dict]:
    """Add the two columns to every `channels.pkl` this participant has."""
    spec = TARGETS[target]
    nmm, dk = _label_map(contacts, patient)
    written = []
    for path in channels_files(patient, target):
        frame = pd.read_pickle(path)
        names = frame["channel_name"].astype(str)
        before = [c for c in frame.columns if c not in (NMM_COLUMN, DK_COLUMN)]
        destination = output_path(path, spec["suffix"])

        record = {
            "patient": patient,
            "source": path.name,
            "written": destination.name,
            "rows": len(frame),
            # A channel in the pkl with no localisation at all -- EH's W16-W18.  Reported,
            # never silently blanked.
            "unlocalised": int((~names.isin(nmm)).sum()),
            "in_analysis": 0,
            "backup": "",
        }
        new_nmm = [nmm.get(n, UNLOCALISED) for n in names]
        new_dk = [dk.get(n, UNLOCALISED) for n in names]
        record["in_analysis"] = int(sum(v not in (OTHER, WHITE_MATTER, UNLOCALISED)
                                        for v in new_nmm))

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
    for patient in config.patients():
        rows.extend(write_patient(contacts, patient, dry_run=dry_run, target=target))
    return pd.DataFrame(rows)


def summarise(written: pd.DataFrame, coverage: pd.DataFrame) -> str:
    missing_auditory = sorted(coverage.loc[~coverage.auditory_naming, "patient"])
    missing_picture = sorted(coverage.loc[~coverage.picture_naming, "patient"])
    # Per participant, not summed over files: six participants have two task files carrying
    # the same channels, so a row total counts them twice and would not match the analysis
    # set anybody else reports.
    unique = written.groupby("patient")[["rows", "in_analysis"]].max().sum()
    renamed = int((written.source != written.written).sum())
    where = (f"{len(written)} new files beside the originals" if renamed
             else f"{len(written)} channels.pkl files")
    lines = [
        f"wrote {NMM_COLUMN} and {DK_COLUMN} into {where} "
        f"across {written.patient.nunique()} participants -- "
        f"{int(unique.rows)} distinct channels, {int(unique.in_analysis)} in the main "
        f"analysis ({int(written.rows.sum())} rows written in total, since a participant "
        f"with two tasks has the same channels in both)",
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
