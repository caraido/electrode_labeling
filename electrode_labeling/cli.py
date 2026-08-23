"""Command line entry point.

    python -m electrode_labeling.cli run          # everything, in order
    python -m electrode_labeling.cli extract      # share -> output/contacts_raw.parquet
    python -m electrode_labeling.cli label        # relocate + label + tables
    python -m electrode_labeling.cli dk           # the DK surface comparison (secondary)
    python -m electrode_labeling.cli figures      # cohort + per-participant figures
    python -m electrode_labeling.cli crosscheck   # validate against LeGUI's own numbers
    python -m electrode_labeling.cli writeback    # labels -> main/data/*channels.pkl

Every stage after `extract` reads the staged parquet, so only `extract` and the
per-participant figures need the share mounted.  `dk` is the one stage that reaches the
network, to cache four fsaverage files (~8.7 MB) the first time it runs.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys

import pandas as pd

from . import (concord, config, crosscheck as crosscheck_mod, label as label_mod,
               legui, palette, relocate, report, roi, subdivide, surface, viz,
               writeback)
from .atlas import Atlas

RAW = "contacts_raw.parquet"
LABELED = "contacts_labeled.parquet"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=config.PROJECT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unavailable"


def _manifest(contacts: pd.DataFrame, radius_mm: float, subdivision_axis: str) -> dict:
    """Everything needed to reproduce this run, written beside its output.

    A relocation is only reproducible if the parameters that produced it are recorded
    next to the coordinates it produced, so this is written on every run rather than
    documented in prose.
    """
    kept = contacts[contacts.surgeon_kept]
    moved = kept[kept.native_snap_method.isin([relocate.SHANK, relocate.NEAREST])]
    _, lut = config.LEGUI_ATLASES["NMM"]
    return {
        "cohort": {
            "n_participants": len(config.patients()),
            "participants": config.patients(),
            # Recorded so the manifest explains the gap between the reported cohort and the
            # participants the parquet and the pkl write-back actually cover.
            "n_imaged": len(config.imaged_patients()),
            "imaged_participants": config.imaged_patients(),
            "retired": dict(config.RETIRED),
            "deferred": config.DEFERRED,
            "excluded_contacts": {p: list(c) for p, c in config.EXCLUDED_CONTACTS.items()},
            "excluded_reason": config.EXCLUDED_REASON,
            "n_contacts_localised": int(len(contacts)),
            "n_contacts_surgeon_kept": int(len(kept)),
            "n_contacts_analysis": int(len(report.analysis_set(contacts, "nmm"))),
        },
        "excluded_regions": {
            "rule": "well-localised contacts set aside on anatomical grounds; flagged as "
                    "`analysis_excluded` in nmm/contacts_labeled.csv and listed in "
                    "nmm/excluded_regions.csv, never dropped from the table",
            "regions": {r.name: r.reason for r in roi._TABLE if r.reason},
            "n_excluded": {
                reason: int((kept.exclusion_reason == reason).sum())
                for reason in sorted({r.reason for r in roi._TABLE if r.reason})
            } if "exclusion_reason" in kept.columns else {},
            "note": "lingual gyrus is counted as occipital (DK/NMM convention) though it "
                    "abuts fusiform; moving it is a one-line change in config",
        },
        "atlas": {
            "primary": "NMM (Neuromorphometrics, = SPM12 labels_Neuromorphometrics)",
            "volume": "lwNMM.nii -- the atlas LeGUI warped into each participant's own "
                      "brain; one file per participant, beside their ChannelMap.mat",
            "lut": str(lut),
            "space": "PARTICIPANT NATIVE. Labels are never taken from the MNI brain. "
                     "MNI coordinates are used only to position the aggregate "
                     "illustration figure.",
            "why": "Electrode localisation from CT is ~1 mm while normalisation error is "
                   "larger, so warping the atlas leaves the contact where it was measured "
                   "rather than moving it. Measured on this cohort, far fewer contacts "
                   "fall off grey matter and far fewer need relocating in native space.",
        },
        "assignment": {
            "rule": "argmax over grey-matter labels within a sphere; share taken among "
                    "grey voxels",
            "radius_mm": radius_mm,
            "radii_sensitivity": list(config.RADII_SENSITIVITY),
            "non_grey_tokens": list(config.NON_GRAY),
        },
        "relocation": {
            "space": "native (the space the labels come from)",
            "rule_seeg": "constrained to the shank axis (PC1 of the shank's contacts)",
            "rule_ecog": "nearest grey-matter voxel in 3-D",
            "max_mm": config.SNAP_MAX_MM,
            "step_mm": config.SNAP_STEP_MM,
            "n_relocated": int(len(moved)),
            "n_unassignable_within_cap": int(kept.native_snap_capped.astype(bool).sum()),
            "displacement_mm": {
                "median": float(moved.native_displacement_mm.median()) if len(moved) else None,
                "p90": float(moved.native_displacement_mm.quantile(0.9)) if len(moved) else None,
                "max": float(moved.native_displacement_mm.max()) if len(moved) else None,
            },
        },
        "subdivision": {
            "rule": "split at the centroid of the parcel's own voxels, in EACH "
                    "PARTICIPANT'S warped atlas -- so the anterior/posterior boundary is "
                    "patient-specific. Every plane is written to nmm/subdivision_planes.csv.",
            "axis": subdivision_axis,
            "parcels": {k: v["labels"] for k, v in subdivide.SUBDIVISIONS.items()},
        },
        "provenance": {
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "pandas": pd.__version__,
        },
    }


# ------------------------------------------------------------------------- stages

def do_extract(args) -> pd.DataFrame:
    contacts = legui.extract()
    print(f"extracted {len(contacts)} contacts "
          f"({int(contacts.surgeon_kept.sum())} surgeon-kept) "
          f"from {contacts.patient.nunique()} participants")

    # Native-space relocation runs here because this is the stage that already holds the
    # share open -- the per-participant atlases sit beside the ChannelMap files.
    print("relocating in native space (per-participant warped atlas)...")
    contacts = pd.concat(
        [relocate.relocate_native(contacts, patient)
         for patient in config.imaged_patients()],
        ignore_index=True)

    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    contacts.to_parquet(config.OUTPUT / RAW)
    print(f"-> {RAW}")
    return contacts


def do_label(args) -> pd.DataFrame:
    contacts = pd.read_parquet(config.OUTPUT / RAW)

    # The MNI relocation produces no labels.  It is kept only so the native-vs-MNI
    # comparison can be regenerated, since that comparison is the evidence for labelling
    # natively in the first place.
    contacts = relocate.relocate(contacts, Atlas.legui("NMM"), radius_mm=args.radius)
    print(relocate.summarise(contacts, space="native"))
    print()
    print(relocate.native_agreement(contacts))

    print("\nlabelling each participant in their own brain...", flush=True)
    contacts, planes, sweep = label_mod.label_native(
        contacts, radius_mm=args.radius, subdivision_axis=args.subdivision_axis,
        secondary_name=None if args.no_secondary else "AnatMacro")
    contacts.to_parquet(config.OUTPUT / LABELED)
    primary = config.output_dir("nmm")
    primary.mkdir(parents=True, exist_ok=True)
    planes.to_csv(primary / "subdivision_planes.csv", index=False)

    written = {**report.write_all(contacts), **concord.write_all(contacts)}

    # How much the choice of 3 mm actually matters.  Reported rather than asserted: a
    # radius is a free parameter, and a reader is entitled to see what moving it does.
    sweep.to_csv(primary / "radius_sensitivity.csv", index=False)
    written["nmm/radius_sensitivity.csv"] = \
        str(primary / "radius_sensitivity.csv")
    agreement = label_mod.radius_agreement(sweep)
    print("\nradius sensitivity (label agreement vs the 3 mm primary):")
    for key, value in agreement.items():
        print(f"  {key}: {value}")

    manifest = _manifest(contacts, args.radius, args.subdivision_axis)
    manifest["assignment"]["radius_agreement"] = agreement
    (config.OUTPUT / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    kept = contacts[contacts.surgeon_kept]
    print(f"\n{report.cohort_note()}")
    print(f"labels: {kept.nmm_label.nunique()} distinct, "
          f"{int((kept.nmm_label == label_mod.UNASSIGNED).sum())} unassigned "
          f"(was {int((kept.nmm_label_raw == label_mod.UNASSIGNED).sum())} before relocation)")
    for name in sorted(written):
        print(f"  wrote {name}")
    print("  wrote run_manifest.json")
    return contacts


#: The five label-dependent cohort figures, drawn once per atlas -- each over that
#: atlas's own analysis set, in the shared ROI colours.
_COHORT_FIGURES = [
    ("used        ", viz.cohort_mni),
    ("unused      ", viz.cohort_unused),
    ("all         ", viz.cohort_all),
    ("region facet", viz.cohort_regions_facet),
    ("by particip.", viz.cohort_by_participant),
]


def do_figures(args):
    # Reported cohort only.  The parquet holds every imaged participant so `writeback` can
    # refresh a retired one's pkl columns; nothing drawn may show them.
    contacts = report.reported(pd.read_parquet(config.OUTPUT / LABELED))

    for label, fn in _COHORT_FIGURES:
        print(f"{label}: {fn(contacts)[0]}")
    # Tissue QC has no label colour at all, so it has no DK counterpart.
    print(f"tissue QC   : {viz.cohort_tissue_discordance(contacts)[0]}")

    angles = viz.all_patients_native(contacts)
    outdir = config.figures_dir("nmm") / "patient_native"
    angles.to_csv(outdir / "view_angles.csv", index=False)
    print(f"per-participant: {len(angles)} figures -> {outdir}")

    if "dk_label" in contacts.columns:
        print("\nDesikan-Killiany mirror (secondary labels, same contacts):")
        dk_dir = config.figures_dir("dk")
        for label, fn in _COHORT_FIGURES:
            print(f"  {label}: {fn(contacts, outdir=dk_dir, atlas='dk')[0]}")
        print(f"  agreement   : {viz.cohort_agreement(contacts)[0]}")
        # Same viewing angle per participant as the NMM panels, so the two are comparable
        # by eye; the angle maximises separation of the dots and does not depend on colour.
        views = {row.patient: (row.azim_deg, row.elev_deg)
                 for row in angles.itertuples()}
        dk_angles = viz.all_patients_native(contacts, outdir=dk_dir / "patient_native",
                                            atlas="dk", views=views)
        (dk_dir / "patient_native").mkdir(parents=True, exist_ok=True)
        dk_angles.to_csv(dk_dir / "patient_native" / "view_angles.csv", index=False)
        print(f"  per-participant: {len(dk_angles)} figures -> {dk_dir / 'patient_native'}")
    else:
        print("\n(no dk_label column -- run `cli dk` for the Desikan-Killiany figures)")

    print()
    print(report.native_label_disagreement(contacts))


def do_writeback(args):
    """Add `nmm_roi` / `dk_roi` to every `channels.pkl` in `main/data/`.

    The one stage that writes outside this project -- see `writeback.py` for the contract it
    holds to.  Runs dry by default: it prints exactly what it would write and touches
    nothing without ``--write``, the same shape as `repin`, because neither destination is
    version controlled.

    ``--target share`` writes to the lab's shared pickled-data tree instead, and writes
    **new files** (`<stem>_new.pkl`) rather than editing anything.  Other people's analyses
    read that tree; adding a file is additive, replacing one is not.
    """
    contacts = pd.read_parquet(config.OUTPUT / LABELED)
    root = writeback._root(args.target)
    if not root.exists():
        raise SystemExit(f"{args.target} tree not reachable: {root}")
    coverage = writeback.task_coverage(args.target)
    written = writeback.write_all(contacts, dry_run=not args.write, target=args.target)
    if written.empty:
        raise SystemExit(f"no channels.pkl found under {root}")

    print(f"target: {args.target}  ->  {root}")
    print(writeback.summarise(written, coverage))
    print()
    print(written.to_string(index=False))
    scope = writeback.region_scope(contacts)
    nmm_scope = scope[scope.atlas == "nmm"]
    print()
    print(f"region scope: {len(nmm_scope)} NMM regions appear in `{writeback.NMM_COLUMN}`, "
          f"of which {int((nmm_scope.in_analysis == True).sum())} are in the analysis. "  # noqa: E712
          f"The label columns carry ALL of them; which are in scope is recorded in "
          f"region_scope.csv, not baked into the pkl.")

    if args.write:
        # Top level, not under an atlas: these are about the write itself -- which files,
        # where, how many rows -- and about a decision over the analysis, not about anything
        # a parcellation produced.
        #
        # One log for all three targets, merged rather than overwritten: a `main` run must not
        # erase the record that the share was written to.
        path = writeback.LOG_PATH
        writeback.merge_log(written, args.target).to_csv(path, index=False)
        scope_path = config.OUTPUT / "region_scope.csv"
        scope.to_csv(scope_path, index=False)
        print(f"wrote {scope_path.relative_to(config.OUTPUT).as_posix()}")
        print(f"\nwrote {path.relative_to(config.OUTPUT).as_posix()}")
    elif args.target == "share":
        print(f"\n(nothing written -- re-run with --write. Every original stays exactly "
              f"as it is; each gets a sibling `*{writeback.NEW_SUFFIX}.pkl`.)")
    elif args.target == "share-inplace":
        print(f"\n(nothing written -- re-run with --write. This EDITS the shared tree that "
              f"other analyses read; each original is copied to *.pkl{writeback.BACKUP_SUFFIX} "
              f"first, and that backup is the only undo.)")
    else:
        print(f"\n(nothing written -- re-run with --write. Originals are backed up to "
              f"*.pkl{writeback.BACKUP_SUFFIX} on the first write and never overwritten.)")


def do_crosscheck(args):
    contacts = pd.read_parquet(config.OUTPUT / RAW)
    result = crosscheck_mod.compare(contacts)
    # Validates the NMM lookup specifically -- LeGUI computed its numbers on NMM -- so it
    # belongs with the primary atlas, not at the top of `output/`.
    outdir = config.output_dir("nmm")
    outdir.mkdir(parents=True, exist_ok=True)
    result.to_csv(outdir / "crosscheck_legui.csv", index=False)
    print(crosscheck_mod.summarise(result))


def do_repin(args):
    """Recompute which regions get their own colour, and show what would change.

    Writes nothing without ``--write``.  Re-pinning has to stay a deliberate act -- colour
    follows the region, never its rank -- but the cohort is still growing, so it should not
    also be a hand-edit.

    There is **one palette** now, keyed on the shared ROI vocabulary, so this re-pins the
    colours both figure sets use.  A region cannot be named in one atlas's figures and grey
    in the other, which `--scheme` used to allow.
    """
    contacts = pd.read_parquet(config.OUTPUT / LABELED)
    # Rank over the analysis set: a region excluded on anatomical grounds must not
    # influence which of the remaining regions get a colour, nor the coverage denominator.
    # Ranked over **both** atlases' analysis sets, because one palette now serves both
    # figure sets.  Ranking on either alone would let that atlas decide the other's colours,
    # which is how `entorhinal` and `parahippocampal` came to hold named colours in the DK
    # palette while NMM's scope excluded them.
    #
    # Counted over `roi.PALETTE_SCOPE` (23) rather than the analysis set (18), because the
    # palette must carry a colour for every region *any* supported scope can select -- a
    # `tpfm` figure drew its frontal regions in the reserved `other` grey while the pinned
    # set stopped at the analysis.  What keeps a narrower figure from *naming* a region it
    # did not draw is `palette.legend_entries(regions=...)`, at draw time.
    scope = frozenset(roi.PALETTE_SCOPE)
    counts: dict = {}
    for atlas in config.ATLASES:
        column = label_mod.ROI_COLUMN[atlas]
        if column not in contacts.columns:
            continue
        subset = contacts[contacts[column].isin(scope)]
        for name, n in subset[column].value_counts().items():
            counts[name] = max(counts.get(name, 0), int(n))
    if not counts:
        raise SystemExit(f"no ROI columns in {LABELED}; run `cli label` then `cli dk`")
    kept = counts

    proposed, warnings = palette.propose(counts, n_named=args.n_named)
    print(f"proposed {sum(len(m) for m in proposed.values())} named regions "
          f"from {len(counts)} ROIs across both atlases\n")
    for line in palette.diff(proposed):
        print(line)
    if warnings:
        print("\nwarnings:")
        for w in warnings:
            print(f"  ! {w}")

    named = sum(len(m) for m in proposed.values())
    print(f"\n{named} of {len(counts)} ROIs are named; the rest draw as grey")

    if args.write:
        path = palette.write_pinned(proposed)
        print(f"\nwrote {path}")
    else:
        print("\n(nothing written -- re-run with --write to pin)")


def do_dk(args):
    """The Desikan-Killiany surface comparison.

    Adds the ``dk_*`` columns to the labelled frame in place and writes the comparison
    tables.  Kept as its own stage rather than folded into `label` because it is a
    *secondary* labelling -- it must be possible to see, in the stage list, that the primary
    labels do not depend on it.
    """
    contacts = pd.read_parquet(config.OUTPUT / LABELED)
    surface.fetch(refetch=args.refetch)

    print("checking the MNI152 <-> MNI305 transform against NMM ...", flush=True)
    check = surface.transform_check()
    for key, value in check.items():
        print(f"  {key}: {value}")
    if not (check["in_nmm_grey_305_to_152"] > check["in_nmm_grey_identity"]
            > check["in_nmm_grey_152_to_305"]):
        raise SystemExit(
            "the transform-direction check failed: bringing fsaverage into MNI152 should "
            "put MORE of its surface inside NMM's cortical ribbon than leaving it alone, "
            "and the reverse direction fewer. Do not trust the DK labels until this holds.")

    print("\nlabelling against the fsaverage DK surface ...", flush=True)
    contacts = surface.label_dk(contacts, radius_mm=args.radius,
                               subdivision_axis=args.subdivision_axis)
    contacts.to_parquet(config.OUTPUT / LABELED)

    # The parquet keeps every imaged participant -- `writeback` refreshes a retired one's
    # `dk_roi` column too -- but everything *reported* below is the reported cohort only.
    shown = report.reported(contacts)

    # Laid out by atlas, mirroring `output/figures/`: what DK alone produces goes in
    # `output/dk/` under the same names the NMM tables use, and a comparison between the two
    # belongs to neither so it stays at the top level.
    dk_dir = config.output_dir("dk")
    dk_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for directory, name, frame in [
        (dk_dir, "contacts_labeled.csv", surface.labels_table(shown)),
        (dk_dir, "roi_summary.csv", surface.dk_summary(shown)),
        (dk_dir, "coverage.csv", report.coverage(shown, "dk")),
        (dk_dir, "usage_summary.csv", report.usage_summary(shown, "dk")),
        (dk_dir, "subdivision_planes.csv", surface.planes_table(axis=args.subdivision_axis)),
        (dk_dir, "excluded_regions.csv", report.excluded_regions_table(shown, "dk")),
        (config.OUTPUT, "nmm_vs_dk_scope.csv", surface.scope_divergence(shown)),
        (config.OUTPUT, "nmm_vs_dk_crosstab.csv", surface.crosstab(shown)),
        (config.OUTPUT, "nmm_vs_dk_anterior_posterior.csv", surface.ap_agreement(shown)),
        (config.OUTPUT, "three_condition_labels.csv", surface.three_condition_table(shown)),
    ]:
        path = directory / name
        frame.to_csv(path, index=False)
        written[path.relative_to(config.OUTPUT).as_posix()] = str(path)

    summary = surface.agreement_summary(shown)
    agreement_path = config.OUTPUT / "nmm_vs_dk_agreement.txt"
    agreement_path.write_text(summary + "\n", encoding="utf-8")
    written["nmm_vs_dk_agreement.txt"] = str(agreement_path)

    manifest_path = config.OUTPUT / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["dk_surface"] = _dk_manifest(shown, check, args)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    print(summary)
    print()
    for name in sorted(written):
        print(f"  wrote {name}")
    return contacts


def _dk_manifest(contacts: pd.DataFrame, check: dict, args) -> dict:
    analysis = surface.comparison_set(contacts)
    comparable = analysis[analysis.dk_comparable]
    return {
        "role": "SECONDARY, comparison only. The primary label is the native-space NMM "
                "one; nothing downstream of `label` depends on these columns.",
        "atlas": "Desikan-Killiany (aparc), FreeSurfer fsaverage, 164k vertices per "
                 "hemisphere, via TemplateFlow tpl-fsaverage desc-original",
        "files": surface.FSAVERAGE_FILES,
        "space": "MNI305. Contacts are taken from their MNI152 coordinate through the "
                 "FreeSurfer MNI152->MNI305 affine. NOT icbm_spm2tal and NOT mni2tal: "
                 "both of those target Talairach, and applying one before an MNI305 "
                 "lookup adds error rather than removing it.",
        "space_limitation": "the affine relates FSL's MNI152 to MNI305; our coordinates "
                            "are in SPM's MNI152 (IXI549), ~1-2 mm away. That residual is "
                            "uncorrected.",
        "surface": "pial. White, pial and midthickness share vertex indices, so the "
                   "parcel field is identical on all three; only the geometry, and "
                   "therefore dk_dist_to_surface_mm, would change.",
        "position": "the UNRELOCATED MNI coordinate. Relocation was defined against NMM "
                    "grey matter, and reusing it here would make DK partly a function of "
                    "NMM instead of an independent second opinion.",
        "assignment": {
            "rule": "argmax over cortical vertices within a sphere; when the sphere is "
                    "empty the same-width sphere is recentred on the nearest cortex "
                    "(radius d + r); past DK_MAX_DIST_MM there is no label",
            "radius_mm": args.radius,
            "max_dist_mm": surface.DK_MAX_DIST_MM,
            "prob_is": "a VERTEX-COUNT fraction on a mesh of non-uniform density -- not "
                       "comparable as a number to NMM's voxel-count nmm_prob",
        },
        "subdivision": {
            "rule": "same centroid split as NMM, but computed once on fsaverage rather "
                    "than per participant -- there is no participant-specific DK surface "
                    "without a FreeSurfer reconstruction, which we do not have",
            "axis": args.subdivision_axis,
            "parcels": {k: v["labels"] for k, v in surface.DK_SUBDIVISIONS.items()},
        },
        "merges": {k: list(v) for k, v in surface.DK_MERGES.items()},
        "transform_check": check,
        "agreement": {
            "n_analysis": int(len(analysis)),
            "n_comparable": int(len(comparable)),
            "n_agree": int(comparable.dk_agrees.sum()),
            "rate": round(float(comparable.dk_agrees.mean()), 4) if len(comparable) else None,
            "n_far_from_surface": int(analysis.dk_far_from_surface.sum()),
            "n_unrepresentable": int(analysis.dk_unrepresentable.sum()),
            "boundary_margin_mm_median": round(float(analysis.dk_boundary_margin_mm.median()), 3),
        },
        "validation_limitation":
            "there is no equivalent of the LeGUI cross-check here. The NMM path reproduces "
            "LeGUI's own MATLAB ElecAtlasProbProj exactly (1547/1547); this path rests on "
            "the transform-direction check, ground-truth coordinates, and internal "
            "consistency. The two labellings are not equally verified.",
    }


def do_run(args):
    do_extract(args)
    do_crosscheck(args)
    do_label(args)
    do_dk(args)
    do_figures(args)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="electrode_labeling")
    parser.add_argument("--radius", type=float, default=config.RADIUS_MM,
                        help="assignment sphere radius, mm (default %(default)s)")
    parser.add_argument("--subdivision-axis", default="y", choices=["y", "z", "pc1"],
                        help="axis for anterior/posterior parcel splits (default %(default)s)")
    parser.add_argument("--no-secondary", action="store_true",
                        help="skip the second atlas used only for the atlas_disagree flag; "
                             "halves the label stage, which loads one ~230 MB volume per "
                             "participant per atlas from the share")
    parser.add_argument("--refetch", action="store_true",
                        help="re-download the cached fsaverage files even if present")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in [("run", do_run), ("extract", do_extract), ("label", do_label),
                     ("dk", do_dk), ("figures", do_figures), ("crosscheck", do_crosscheck),
                     ("repin", do_repin), ("writeback", do_writeback)]:
        sub.add_parser(name).set_defaults(func=fn)
    sub.choices["repin"].add_argument(
        "--write", action="store_true",
        help="actually update the pinned palette file (default: show the diff only)")
    sub.choices["writeback"].add_argument(
        "--write", action="store_true",
        help="actually write (default: show what would change)")
    sub.choices["writeback"].add_argument(
        "--target", default="main", choices=sorted(writeback.TARGETS),
        help="`main` edits main/data/*channels.pkl in place, backing each original up to "
             "*.pkl.bak first. `share` writes NEW files (*_new.pkl) into the lab's shared "
             "pickled-data tree and modifies nothing there.")
    sub.choices["repin"].add_argument("--n-named", type=int, default=16)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
