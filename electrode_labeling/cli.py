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
               legui, relocate, report, subdivide, viz)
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
    moved = kept[kept.snap_method.isin([relocate.SHANK, relocate.NEAREST])]
    nii, lut = config.LEGUI_ATLASES["NMM"]
    return {
        "cohort": {
            "n_participants": len(config.patients()),
            "participants": config.patients(),
            "deferred": config.DEFERRED,
            "n_contacts_localised": int(len(contacts)),
            "n_contacts_surgeon_kept": int(len(kept)),
        },
        "atlas": {
            "primary": "NMM (Neuromorphometrics, = SPM12 labels_Neuromorphometrics)",
            "nii": str(nii),
            "lut": str(lut),
            "space": "MNI152 / SPM IXI549 -- the same space as ElecXYZMNIProj, unresampled",
        },
        "assignment": {
            "rule": "argmax over grey-matter labels within a sphere; share taken among "
                    "grey voxels",
            "radius_mm": radius_mm,
            "radii_sensitivity": list(config.RADII_SENSITIVITY),
            "non_grey_tokens": list(config.NON_GRAY),
        },
        "relocation": {
            "rule_seeg": "constrained to the shank axis (PC1 of the shank's contacts)",
            "rule_ecog": "nearest grey-matter voxel in 3-D",
            "max_mm": config.SNAP_MAX_MM,
            "step_mm": config.SNAP_STEP_MM,
            "n_relocated": int(len(moved)),
            "n_unassignable_within_cap": int(kept.snap_capped.sum()),
            "displacement_mm": {
                "median": float(moved.displacement_mm.median()) if len(moved) else None,
                "p90": float(moved.displacement_mm.quantile(0.9)) if len(moved) else None,
                "max": float(moved.displacement_mm.max()) if len(moved) else None,
            },
        },
        "subdivision": {
            "rule": "split at the centroid of the parcel's own voxels in the atlas volume",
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
    nmm = Atlas.legui("NMM")
    secondary = Atlas.legui("AnatMacro")
    subs = subdivide.build_all(nmm, axis_override=args.subdivision_axis)

    contacts = relocate.relocate(contacts, nmm, radius_mm=args.radius)
    print(relocate.summarise(contacts))

    contacts = label_mod.label_contacts(contacts, nmm, radius_mm=args.radius,
                                        subdivisions=subs, secondary=secondary)
    contacts.to_parquet(config.OUTPUT / LABELED)

    written = {**report.write_all(contacts), **concord.write_all(contacts)}

    # How much the choice of 3 mm actually matters.  Reported rather than asserted: a
    # radius is a free parameter, and a reader is entitled to see what moving it does.
    sens = label_mod.sensitivity(contacts, nmm, subdivisions=subs)
    sens.to_csv(config.OUTPUT / "radius_sensitivity.csv", index=False)
    written["radius_sensitivity.csv"] = str(config.OUTPUT / "radius_sensitivity.csv")
    agreement = {k: round(v, 4) for k, v in sens.attrs.items()}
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
    for label, fn in [("by region   ", viz.cohort_mni),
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
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in [("run", do_run), ("extract", do_extract), ("label", do_label),
                     ("figures", do_figures), ("crosscheck", do_crosscheck)]:
        sub.add_parser(name).set_defaults(func=fn)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
