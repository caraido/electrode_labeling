"""Command line entry point.

    python -m electrode_labeling.cli run          # everything, in order
    python -m electrode_labeling.cli extract      # share -> output/contacts_raw.parquet
    python -m electrode_labeling.cli label        # relocate + label + tables
    python -m electrode_labeling.cli figures      # cohort + per-participant figures
    python -m electrode_labeling.cli crosscheck   # validate against LeGUI's own numbers

Every stage after `extract` reads the staged parquet, so only `extract` and the
per-participant figures need the share mounted.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys

import pandas as pd

from . import (concord, config, crosscheck as crosscheck_mod, label as label_mod,
               legui, palette, relocate, report, subdivide, viz)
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
            "deferred": config.DEFERRED,
            "excluded_contacts": {p: list(c) for p, c in config.EXCLUDED_CONTACTS.items()},
            "excluded_reason": config.EXCLUDED_REASON,
            "n_contacts_localised": int(len(contacts)),
            "n_contacts_surgeon_kept": int(len(kept)),
            "n_contacts_analysis": int(len(report.analysis_set(contacts))),
        },
        "excluded_regions": {
            "rule": "well-localised contacts set aside on anatomical grounds; flagged as "
                    "`analysis_excluded` in contacts_labeled.csv and listed in "
                    "excluded_regions.csv, never dropped from the table",
            "regions": {r: list(v) for r, v in config.EXCLUDED_REGIONS.items()},
            "n_excluded": {
                reason: int((kept.exclusion_reason == reason).sum())
                for reason in config.EXCLUDED_REGIONS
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
                    "patient-specific. Every plane is written to subdivision_planes.csv.",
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
        [relocate.relocate_native(contacts, patient) for patient in config.patients()],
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
    planes.to_csv(config.OUTPUT / "subdivision_planes.csv", index=False)

    written = {**report.write_all(contacts), **concord.write_all(contacts)}

    # How much the choice of 3 mm actually matters.  Reported rather than asserted: a
    # radius is a free parameter, and a reader is entitled to see what moving it does.
    sweep.to_csv(config.OUTPUT / "radius_sensitivity.csv", index=False)
    written["radius_sensitivity.csv"] = str(config.OUTPUT / "radius_sensitivity.csv")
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
    print(f"labels: {kept.primary_label.nunique()} distinct, "
          f"{int((kept.primary_label == label_mod.UNASSIGNED).sum())} unassigned "
          f"(was {int((kept.primary_label_raw == label_mod.UNASSIGNED).sum())} before relocation)")
    for name in sorted(written):
        print(f"  wrote {name}")
    print("  wrote run_manifest.json")
    return contacts


def do_figures(args):
    contacts = pd.read_parquet(config.OUTPUT / LABELED)
    for label, fn in [("used        ", viz.cohort_mni),
                      ("unused      ", viz.cohort_unused),
                      ("all         ", viz.cohort_all),
                      ("region facet", viz.cohort_regions_facet),
                      ("by particip.", viz.cohort_by_participant),
                      ("tissue QC   ", viz.cohort_tissue_discordance)]:
        print(f"{label}: {fn(contacts)[0]}")
    angles = viz.all_patients_native(contacts)
    outdir = config.OUTPUT / "figures" / "patient_native"
    angles.to_csv(outdir / "view_angles.csv", index=False)
    print(f"per-participant: {len(angles)} figures -> {outdir}")
    print()
    print(report.native_label_disagreement(contacts))


def do_crosscheck(args):
    contacts = pd.read_parquet(config.OUTPUT / RAW)
    result = crosscheck_mod.compare(contacts)
    result.to_csv(config.OUTPUT / "crosscheck_legui.csv", index=False)
    print(crosscheck_mod.summarise(result))


def do_repin(args):
    """Recompute which regions get their own colour, and show what would change.

    Writes nothing without ``--write``.  Re-pinning has to stay a deliberate act -- colour
    follows the region, never its rank -- but the cohort is still growing, so it should not
    also be a hand-edit.
    """
    contacts = pd.read_parquet(config.OUTPUT / LABELED)
    # Rank over the analysis set: a region excluded on anatomical grounds must not
    # influence which of the remaining regions get a colour, nor the coverage denominator.
    kept = report.analysis_set(contacts)
    counts = kept.primary_label.value_counts().to_dict()

    proposed, warnings = palette.propose(counts, n_named=args.n_named)
    print(f"proposed {sum(len(m) for m in proposed.values())} named regions "
          f"from {len(counts)} labels over {len(kept)} contacts\n")
    for line in palette.diff(proposed):
        print(line)
    if warnings:
        print("\nwarnings:")
        for w in warnings:
            print(f"  ! {w}")

    covered = sum(counts.get(m, 0) for members in proposed.values() for m in members)
    print(f"\nnamed regions cover {covered}/{len(kept)} contacts "
          f"({covered / len(kept):.1%}); the rest are grey")

    if args.write:
        path = palette.write_pinned(proposed)
        print(f"\nwrote {path}")
    else:
        print("\n(nothing written -- re-run with --write to pin)")


def do_run(args):
    do_extract(args)
    do_crosscheck(args)
    do_label(args)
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
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in [("run", do_run), ("extract", do_extract), ("label", do_label),
                     ("figures", do_figures), ("crosscheck", do_crosscheck),
                     ("repin", do_repin)]:
        sub.add_parser(name).set_defaults(func=fn)
    sub.choices["repin"].add_argument(
        "--write", action="store_true",
        help="actually update region_palette.json (default: show the diff only)")
    sub.choices["repin"].add_argument("--n-named", type=int, default=16)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
