"""Validate the lookup engine against LeGUI's own, independently computed, numbers.

``ElecAtlasProbProj`` was produced by LeGUI in MATLAB: a 10 mm sphere query against the
atlas LeGUI warped into the patient's native space (``lwNMM.nii``), centred on the
contact's native coordinate (``ElecXYZProj``).  Reproducing it here exercises the whole
coordinate -> affine -> voxel -> stencil -> label -> normalisation chain against an
outside implementation, which no hand-picked ground-truth point can do.

The comparison must be run in **native** space.  A query against the MNI volume is not
comparable: the normalisation is nonlinear, so a 10 mm sphere in native space is not a
10 mm sphere in MNI space.  Once the engine is verified here, the same code is applied
to the MNI volume for the actual labelling.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .atlas import Atlas


def compare_patient(contacts: pd.DataFrame, patient: str, atlas_name: str = "NMM",
                    normalise: str = "sphere") -> pd.DataFrame:
    """Per-contact agreement between our sphere query and LeGUI's stored probabilities."""
    atlas = Atlas.patient_native(patient, atlas_name)
    rows = []
    subset = contacts[contacts.patient == patient]
    for _, c in subset.iterrows():
        theirs = dict(json.loads(c[f"{atlas_name.lower()}_probs"]))
        ours = atlas.lookup_sphere(
            np.array([c.x_native, c.y_native, c.z_native]),
            radius_mm=float(c.prob_radius_mm),
            normalise=normalise,
        )
        labels = set(theirs) | set(ours)
        diffs = {k: abs(ours.get(k, 0.0) - theirs.get(k, 0.0)) for k in labels}
        top_theirs = max(theirs, key=theirs.get) if theirs else ""
        top_ours = max(ours, key=ours.get) if ours else ""
        rows.append({
            "patient": patient,
            "contact": c.contact,
            "n_labels_legui": len(theirs),
            "n_labels_ours": len(ours),
            "max_abs_diff": max(diffs.values()) if diffs else 0.0,
            "top_label_agrees": top_theirs == top_ours,
            "top_legui": top_theirs,
            "top_ours": top_ours,
            "sum_legui": sum(theirs.values()),
            "sum_ours": sum(ours.values()),
        })
    return pd.DataFrame(rows)


def compare(contacts: pd.DataFrame, atlas_name: str = "NMM",
            normalise: str = "sphere") -> pd.DataFrame:
    return pd.concat(
        # Every participant whose labels are *written*, not just those reported: this is
        # the check that the labels are right, and `writeback` puts a retired
        # participant's labels on the lab share too.  The `patient` column is kept so the
        # table can be narrowed to the reported cohort by anyone who needs that.
        [compare_patient(contacts, p, atlas_name, normalise)
         for p in config.imaged_patients()],
        ignore_index=True,
    )


def summarise(result: pd.DataFrame) -> str:
    q = result.max_abs_diff.quantile([0.5, 0.9, 0.99, 1.0])
    return "\n".join([
        f"contacts compared            : {len(result)}",
        f"top-label agreement          : {result.top_label_agrees.mean():.4f} "
        f"({int(result.top_label_agrees.sum())}/{len(result)})",
        f"max |prob difference| median : {q[0.5]:.2e}",
        f"                        p90  : {q[0.9]:.2e}",
        f"                        p99  : {q[0.99]:.2e}",
        f"                        max  : {q[1.0]:.2e}",
        f"label-set size mismatch      : {int((result.n_labels_legui != result.n_labels_ours).sum())}",
    ])
