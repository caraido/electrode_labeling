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

from electrode_labeling import config, label as label_mod, palette, roi, writeback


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

def test_every_contact_gets_its_real_region_not_other(labeled_contacts):
    """The columns say what a contact **is**, never what the analysis does with it.

    An earlier version wrote `other` for anything out of scope, which put 53% of rows in one
    bucket and made the column a function of the current analysis: narrow the scope and every
    label would have to be re-derived.  Scope belongs in `region_scope.csv` and in `usage`.
    """
    for patient in config.patients():
        nmm, dk, _ = writeback._label_map(labeled_contacts, patient)
        assert writeback.OTHER not in set(nmm.values()) | set(dk.values()), \
            f"{patient}: the label columns must not collapse regions to 'other'"

    # and the set-aside regions are present under their own names
    nmm_all = {}
    for patient in config.patients():
        nmm_all.update(writeback._label_map(labeled_contacts, patient)[0])
    values = set(nmm_all.values())
    for expected in ("Hippocampus", "insula", "middle frontal", "precentral"):
        assert expected in values, f"{expected!r} missing -- it should be labelled, not hidden"


def test_analysis_membership_is_carried_separately(labeled_contacts):
    """It is no longer recoverable from the label column, so it has its own return value."""
    for patient in config.patients():
        _, _, analysis = writeback._label_map(labeled_contacts, patient)
        subset = labeled_contacts[labeled_contacts.patient == patient]
        # Per atlas, because the two analysis sets genuinely differ now.
        for atlas in ("nmm", "dk"):
            column = label_mod.USAGE_COLUMN[atlas]
            expected = set(subset.loc[subset[column] == label_mod.ANALYSIS, "contact"])
            assert analysis[atlas] == expected, f"{patient} / {atlas}"


def test_region_scope_is_the_companion_to_the_columns(labeled_contacts):
    """Every region name written into `nmm_roi` must be resolvable in `region_scope.csv`.

    That join is the only way a reader of `channels.pkl` can tell an in-scope region from a
    set-aside one, so a name appearing in one and not the other would break the contract the
    columns rely on.
    """
    scope = writeback.region_scope(labeled_contacts)
    nmm_scope = set(scope.loc[scope.atlas == "nmm", "region"])
    assert (scope.loc[scope.atlas == "nmm", "in_analysis"]).any()
    assert not (scope.loc[scope.atlas == "nmm", "in_analysis"]).all(), \
        "some regions must be out of scope, or the table conveys nothing"

    for patient in config.patients():
        nmm, _, _ = writeback._label_map(labeled_contacts, patient)
        for value in set(nmm.values()) - {writeback.UNLOCALISED}:
            assert value in nmm_scope, f"{value!r} is written but absent from region_scope"


def test_the_named_regions_use_the_figure_spelling(labeled_contacts):
    """Where a region appears in both, `channels.pkl` and the legend must agree on its name.

    Checked against **both** columns together, not `nmm_roi` alone.  One palette now serves
    both figure sets, so a legend entry only has to be reachable from *one* atlas: `pSTS` is
    DK-only -- NMM has no parcel for the STS banks -- so it is legend-named and can never
    appear in `nmm_roi`. Requiring every named region in the NMM column would make a real
    property of the atlases look like a bug.
    """
    written = set()
    for patient in config.patients():
        nmm, dk, _ = writeback._label_map(labeled_contacts, patient)
        written |= set(nmm.values()) | set(dk.values())
    for label in palette.named():
        assert palette.display(label) in written, \
            f"{label} is in the legend as {palette.display(label)!r} but written by neither atlas"


def test_one_spelling_per_region_per_side(labeled_contacts):
    """`PP planum polare` beside `planum polare` would count as two regions downstream.

    Grouped by ``(side, region)``, not by region alone.  **Left is the default and carries
    no prefix; a right-hemisphere region is written `Right <roi>`** -- so `Hippocampus` and
    `Right Hippocampus` are two regions on purpose, and merging them would put the one
    bilateral participant's right contacts into a left region's counts. What must never
    happen is two spellings of the same region *on the same side*, which is what the
    hemisphere-agnostic index in `roi._index` prevents.
    """
    seen = {}
    for patient in config.patients():
        nmm, _, _ = writeback._label_map(labeled_contacts, patient)
        subset = labeled_contacts[labeled_contacts.patient == patient].set_index("contact")
        for contact, value in nmm.items():
            raw = str(subset.loc[contact, "nmm_label"])
            if raw == label_mod.UNASSIGNED:
                continue
            side = "right" if raw.startswith(roi.RIGHT_PREFIX) else "left"
            seen.setdefault((side, roi.strip_hemisphere(raw)), set()).add(value)
    collisions = {k: v for k, v in seen.items() if len(v) > 1}
    assert not collisions, collisions


def test_the_two_sides_are_never_merged(labeled_contacts):
    """A right-hemisphere contact must not be counted inside a left-hemisphere region."""
    written = {}
    for patient in config.patients():
        nmm, _, _ = writeback._label_map(labeled_contacts, patient)
        subset = labeled_contacts[labeled_contacts.patient == patient].set_index("contact")
        for contact, value in nmm.items():
            raw = str(subset.loc[contact, "nmm_label"])
            if raw.startswith(roi.RIGHT_PREFIX):
                written[raw] = value
    for raw, value in written.items():
        assert value.startswith(roi.RIGHT_PREFIX), \
            f"{raw!r} was written as {value!r}, merging it into the left-hemisphere region"


def test_no_grey_matter_reads_as_white_matter(labeled_contacts):
    """The one place "white matter" can come from.

    Presence in `channels.pkl` *is* the surgeon's grey call, so the clinical side can never
    put white matter in this column; only the atlas disagreeing with it can.
    """
    unassigned = labeled_contacts[labeled_contacts.nmm_label == label_mod.UNASSIGNED]
    assert len(unassigned), "expected a few contacts with no grey matter within the cap"
    for patient, group in unassigned.groupby("patient"):
        nmm, _, _ = writeback._label_map(labeled_contacts, patient)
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


# ---------------------------------------------------------------------------- the log

def test_the_log_keeps_the_other_targets_rows(tmp_path):
    """One log for three destinations, merged per target rather than overwritten.

    The share rows are the only on-disk trace of a write into a tree this project does not
    own, and `--target main` is the target that gets re-run.  If a `main` run replaced the
    whole file, that record would be gone with nothing to reconstruct it from.
    """
    path = tmp_path / "writeback_log.csv"
    share = pd.DataFrame([{"target": "share", "patient": "VB", "source": "a.pkl",
                           "written": "a_new.pkl", "rows": 50}])
    share.to_csv(path, index=False)

    main = pd.DataFrame([{"target": "main", "patient": "VB", "source": "a.pkl",
                          "written": "a.pkl", "rows": 50}])
    merged = writeback.merge_log(main, "main", path=path)
    assert set(merged.target) == {"main", "share"}, "a main run erased the share record"

    # ...and re-running the same target replaces its own rows rather than duplicating them.
    merged.to_csv(path, index=False)
    again = writeback.merge_log(main, "main", path=path)
    assert len(again) == 2 and int((again.target == "main").sum()) == 1


def test_every_written_row_says_which_target_it_came_from(labeled_contacts):
    """Without it the consolidated log cannot be read, and merging it would be guesswork."""
    for target in sorted(writeback.TARGETS):
        written = writeback.write_all(labeled_contacts, dry_run=True, target=target)
        if written.empty:
            continue
        assert set(written.target) == {target}


# ------------------------------------------------------------------------ task coverage

def test_task_coverage_names_who_is_missing_a_task():
    """Reported, never worked around -- a missing auditory file is a fact about the
    recording, not something to synthesise."""
    coverage = writeback.task_coverage()
    # `imaged_patients()`, not `patients()`: write-back covers the retired participant too
    # -- retired means not reported, not that its pkl columns go stale.
    assert set(coverage.patient) == set(config.imaged_patients())
    assert "CP" in set(coverage.patient)
    assert coverage.picture_naming.sum() + coverage.untasked.sum() >= len(coverage) - 1
    # AA is the one participant whose file carries no task segment
    assert bool(coverage.loc[coverage.patient == "AA", "untasked"].iloc[0])
