"""Writing labels back into ``main/data/*channels.pkl``.

This is the only code in the project that writes outside it, into a directory that is **not
version controlled** -- `main/` is a git repository but `data/` is not in it -- so a bad
write has no undo but the backup this module makes.  The tests are correspondingly blunt:
they read the files back off disk and compare against the `.bak`, rather than trusting the
in-memory frame the writer returned.

Nothing here writes.  The round-trip tests run against a temporary copy; the on-disk tests
only read, and skip when the write-back has not been run.
"""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

from electrode_labeling import config, label as label_mod, palette, writeback


def _pristine_copy(patient, tmp_path, monkeypatch):
    """Stage a participant's files in a temp dir, starting from the untouched original.

    Once `cli writeback --write` has run for real, the live files already carry the two
    columns.  Copying *those* would make the round-trip test assert against an already-
    written file and quietly stop testing the append.  The `.bak` is the original by
    construction -- it is written once and never overwritten -- so it is the right source.
    """
    source = writeback.channels_files(patient)
    if not source:
        pytest.skip("main/data not available")
    fake_main = tmp_path / "main"
    (fake_main / "data" / patient).mkdir(parents=True)
    for path in source:
        backup = path.with_suffix(path.suffix + writeback.BACKUP_SUFFIX)
        shutil.copy2(backup if backup.exists() else path,
                     fake_main / "data" / patient / path.name)
    monkeypatch.setattr(config, "MAIN", fake_main)
    monkeypatch.setattr(config, "PATIENT_IMAGING", {patient: "x"})
    return writeback.channels_files(patient)


# ------------------------------------------------------------------ what it should write

def test_label_values_are_figure_vocabulary(labeled_contacts):
    """The column and the figure must agree, or the pkl is a third source of truth."""
    named = set(palette.named()) | set(palette.named(scheme="dk"))
    display = {palette.display(n) for n in named} | {palette.display(n, "dk") for n in named}
    special = {writeback.OTHER, writeback.WHITE_MATTER, writeback.UNLOCALISED}

    for patient in config.patients():
        nmm, dk = writeback._label_map(labeled_contacts, patient)
        for value in set(nmm.values()) | set(dk.values()):
            assert value in display | special, f"{patient}: {value!r} is not a figure name"


def test_only_analysis_contacts_get_a_region_name(labeled_contacts):
    special = {writeback.OTHER, writeback.WHITE_MATTER, writeback.UNLOCALISED}
    for patient in config.patients():
        nmm, _ = writeback._label_map(labeled_contacts, patient)
        subset = labeled_contacts[labeled_contacts.patient == patient]
        for row in subset.itertuples():
            value = nmm[row.contact]
            if row.usage == label_mod.ANALYSIS:
                assert value not in special, f"{patient} {row.contact} is in the analysis " \
                                             f"but got {value!r}"
            else:
                assert value in special, f"{patient} {row.contact} is not in the analysis " \
                                         f"but got the region name {value!r}"


def test_no_grey_matter_reads_as_white_matter(labeled_contacts):
    """The one place "white matter" can come from.

    Presence in `channels.pkl` *is* the surgeon's grey call, so the clinical side can never
    put white matter in this column; only the atlas disagreeing with it can.
    """
    unassigned = labeled_contacts[labeled_contacts.primary_label == label_mod.UNASSIGNED]
    assert len(unassigned), "expected a few contacts with no grey matter within the cap"
    for patient, group in unassigned.groupby("patient"):
        nmm, _ = writeback._label_map(labeled_contacts, patient)
        for contact in group.contact:
            assert nmm[contact] == writeback.WHITE_MATTER


# --------------------------------------------------------------------- the write contract

def test_writing_preserves_every_original_column_and_row(tmp_path, labeled_contacts,
                                                         monkeypatch):
    """Read back from disk, not from the frame the writer returned.

    Row order matters as much as content: LH's picture file has two rows for `A1` differing
    only in `clean`, so a `merge`-based implementation would reorder or duplicate around it.
    """
    staged = _pristine_copy("LH", tmp_path, monkeypatch)
    original = {p.name: pd.read_pickle(p) for p in staged}
    patient = "LH"
    writeback.write_all(labeled_contacts, dry_run=False)

    for path in writeback.channels_files(patient):
        after = pd.read_pickle(path)
        before = original[path.name]
        assert len(after) == len(before)
        assert list(after.columns) == list(before.columns) + [writeback.NMM_COLUMN,
                                                              writeback.DK_COLUMN]
        for column in before.columns:
            pd.testing.assert_series_equal(after[column], before[column],
                                           check_names=False)
        assert after[writeback.NMM_COLUMN].notna().all()
        assert after[writeback.DK_COLUMN].notna().all()
        # the duplicate channel gets the same label in both rows
        duplicated = after[after.channel_name.duplicated(keep=False)]
        if len(duplicated):
            assert duplicated[writeback.NMM_COLUMN].nunique() == 1


def test_the_backup_holds_the_original_not_the_previous_run(tmp_path, labeled_contacts,
                                                            monkeypatch):
    """Two runs must not leave a `.bak` that is itself already modified."""
    patient = "VB"
    _pristine_copy(patient, tmp_path, monkeypatch)
    original = pd.read_pickle(writeback.channels_files(patient)[0])
    writeback.write_all(labeled_contacts, dry_run=False)
    writeback.write_all(labeled_contacts, dry_run=False)      # again

    live = writeback.channels_files(patient)[0]
    backup = live.with_suffix(live.suffix + writeback.BACKUP_SUFFIX)
    restored = pd.read_pickle(backup)
    assert list(restored.columns) == list(original.columns), \
        "the backup was overwritten by a second run and no longer holds the original"
    pd.testing.assert_frame_equal(restored, original)
    # and re-running did not duplicate the columns
    assert list(pd.read_pickle(live).columns).count(writeback.NMM_COLUMN) == 1


def test_dry_run_writes_nothing(tmp_path, labeled_contacts, monkeypatch):
    patient = "VB"
    _pristine_copy(patient, tmp_path, monkeypatch)
    before = pd.read_pickle(writeback.channels_files(patient)[0])
    report = writeback.write_all(labeled_contacts, dry_run=True)
    assert len(report), "a dry run should still report what it would do"
    after = pd.read_pickle(writeback.channels_files(patient)[0])
    pd.testing.assert_frame_equal(after, before)
    assert not list((tmp_path / "main").rglob(f"*{writeback.BACKUP_SUFFIX}"))


# -------------------------------------------------------- the share target, `_new` files

def test_share_target_writes_new_files_and_modifies_nothing(tmp_path, labeled_contacts,
                                                            monkeypatch):
    """The lab share gets *additions*, never edits.

    Other people's analyses read that tree. Adding a file is additive; replacing one is not,
    and no amount of backing up makes the second safe to do on someone else's behalf. This
    asserts the originals come back byte-identical after a write, and after a second write.
    """
    patient = "VB"
    source = writeback.channels_files(patient)
    if not source:
        pytest.skip("main/data not available")

    fake_share = tmp_path / "share" / patient
    fake_share.mkdir(parents=True)
    for path in source:
        backup = path.with_suffix(path.suffix + writeback.BACKUP_SUFFIX)
        shutil.copy2(backup if backup.exists() else path, fake_share / path.name)
    monkeypatch.setattr(config, "PICKLE_SHARE", tmp_path / "share")
    monkeypatch.setattr(config, "PATIENT_IMAGING", {patient: "x"})

    staged = writeback.channels_files(patient, "share")
    original = {p.name: pd.read_pickle(p) for p in staged}

    writeback.write_all(labeled_contacts, dry_run=False, target="share")
    writeback.write_all(labeled_contacts, dry_run=False, target="share")   # again

    for path in staged:
        pd.testing.assert_frame_equal(pd.read_pickle(path), original[path.name])
        new = writeback.output_path(path, writeback.NEW_SUFFIX)
        assert new.exists() and new != path
        after = pd.read_pickle(new)
        assert list(after.columns) == list(original[path.name].columns) + [
            writeback.NMM_COLUMN, writeback.DK_COLUMN]
        assert len(after) == len(original[path.name])

    # no backups: nothing was overwritten, so there is nothing to back up
    assert not list((tmp_path / "share").rglob(f"*{writeback.BACKUP_SUFFIX}"))


def test_a_new_file_is_never_used_as_a_source(tmp_path, labeled_contacts, monkeypatch):
    """Re-running must not label the labelled, producing `*_new_new.pkl`."""
    patient = "VB"
    source = writeback.channels_files(patient)
    if not source:
        pytest.skip("main/data not available")
    fake_share = tmp_path / "share" / patient
    fake_share.mkdir(parents=True)
    for path in source:
        backup = path.with_suffix(path.suffix + writeback.BACKUP_SUFFIX)
        shutil.copy2(backup if backup.exists() else path, fake_share / path.name)
    monkeypatch.setattr(config, "PICKLE_SHARE", tmp_path / "share")
    monkeypatch.setattr(config, "PATIENT_IMAGING", {patient: "x"})

    writeback.write_all(labeled_contacts, dry_run=False, target="share")
    n_first = len(writeback.channels_files(patient, "share"))
    writeback.write_all(labeled_contacts, dry_run=False, target="share")
    assert len(writeback.channels_files(patient, "share")) == n_first
    assert not list((tmp_path / "share").glob(f"**/*{writeback.NEW_SUFFIX}"
                                              f"{writeback.NEW_SUFFIX}*"))


# ------------------------------------------------------------------------ task coverage

def test_task_coverage_names_who_is_missing_a_task():
    """Reported, never worked around -- a missing auditory file is a fact about the
    recording, not something to synthesise."""
    coverage = writeback.task_coverage()
    assert set(coverage.patient) == set(config.patients())
    assert coverage.picture_naming.sum() + coverage.untasked.sum() >= len(coverage) - 1
    # AA is the one participant whose file carries no task segment
    assert bool(coverage.loc[coverage.patient == "AA", "untasked"].iloc[0])
