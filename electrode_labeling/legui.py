"""Readers for LeGUI 1.2 output, and the extract stage.

Two file formats are involved and they are not the same MATLAB version:

* ``ChannelMap.mat`` is **v7.3 / HDF5** -- ``scipy.io.loadmat`` refuses it, ``h5py`` is
  required, and h5py returns MATLAB arrays **transposed** (a MATLAB ``(n, 3)`` reads as
  ``(3, n)``).  Char data arrives as ``uint16`` codepoints.  Cell arrays arrive as object
  arrays of HDF5 references needing a second dereference through the open file.
* ``Surfaces.mat`` is **v5** -- plain ``scipy.io.loadmat``, structs with ``vertices``
  ``(n, 3)`` float and ``faces`` ``(m, 3)`` int, the latter **1-indexed** as MATLAB
  writes it.

Variable meanings are LeGUI's own, from ``Registered/ReadMe.txt``.  ``*Proj`` denotes the
projected version, which is what is mapped to recorded data channels and is what should be
used for analysis.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio

from . import config

#: LeGUI writes this literal string into LabelMap cells that pad the 2-D layout.
_PAD = "NaN"


# --------------------------------------------------------------------- h5 helpers

def _text(f: h5py.File, obj) -> str:
    """Decode a MATLAB char array, following an HDF5 reference if given one."""
    if isinstance(obj, h5py.Reference):
        obj = f[obj]
    a = np.asarray(obj)
    if a.dtype.kind in "iu":
        return "".join(chr(int(c)) for c in a.ravel())
    return _PAD


def _cell_strings(f: h5py.File, ref) -> list[str]:
    """A MATLAB cell of char arrays -> list of str."""
    return [_text(f, r) for r in np.asarray(f[ref]).ravel()]


def _prob_table(f: h5py.File, ref) -> list[tuple[str, float]]:
    """One ``ElecAtlasProbProj`` cell -> ``[(label, probability), ...]``.

    Stored as a MATLAB ``(n_labels, k)`` cell where column 0 is the label, the last
    column is the probability, and an intervening column (AnatMacro only) is the lobe.
    h5py hands it back transposed.  An *empty* MATLAB cell surfaces as a small
    ``uint64`` array rather than an object array -- that is the "no labels within the
    search radius" case, not a parse failure.
    """
    arr = np.asarray(f[ref])
    if arr.dtype != object:
        return []
    entries = arr.T if arr.ndim == 2 else arr.reshape(-1, 1)
    out: list[tuple[str, float]] = []
    for row in range(entries.shape[0]):
        label = _text(f, entries[row, 0])
        prob = float(np.asarray(f[entries[row, -1]]).ravel()[0])
        out.append((label, prob))
    return out


# ------------------------------------------------------------------- ChannelMap.mat

def read_channel_map(path: str | Path, patient: str) -> pd.DataFrame:
    """One row per localised contact.

    The returned frame is keyed by ``contact`` (the electrode label, e.g. ``"T4"``),
    which is what joins to ``channel_name`` in ``main``'s ``*channels.pkl``.
    ``channel`` is the recorded channel number from ``ChannelMap1``.
    """
    with h5py.File(str(path), "r") as f:
        label_map = np.asarray(f["LabelMap"])
        chan_map = np.asarray(f["ChannelMap1"])

        contacts: list[str] = []
        channels: list[int] = []
        for i in range(label_map.shape[0]):
            for j in range(label_map.shape[1]):
                label = _text(f, label_map[i, j])
                # Padding cells carry the string "NaN"; a *drawn* electrode with no
                # recorded channel carries a real label but a NaN channel number
                # (seen in EM).  Both are skipped, and only the second is surprising.
                if label == _PAD or not np.isfinite(chan_map[i, j]):
                    continue
                contacts.append(label)
                channels.append(int(chan_map[i, j]))

        atlas_names = [_text(f, r) for r in np.asarray(f["AtlasNames"]).ravel()]
        mni = np.asarray(f["ElecXYZMNIProj"]).T        # h5py transposes -> (n, 3)
        native = np.asarray(f["ElecXYZProj"]).T
        etype = np.asarray(f["ElecTypeProj"])
        winners = np.asarray(f["ElecAtlasProj"])
        probs = np.asarray(f["ElecAtlasProbProj"])
        prob_radius = float(np.asarray(f["ProbRadius"]).ravel()[0])
        depth = set(np.asarray(f["DepthElec"]).ravel().astype(int).tolist())

        rows = []
        for contact, chan in zip(contacts, channels):
            k = chan - 1                                # MATLAB channel -> row index
            row = {
                "patient": patient,
                "contact": contact,
                "channel": chan,
                "shank": _shank(contact),
                "x": mni[k, 0], "y": mni[k, 1], "z": mni[k, 2],
                "x_native": native[k, 0],
                "y_native": native[k, 1],
                "z_native": native[k, 2],
                # NOT `gray_white`: this is SPM's segmentation threshold, not the
                # clinical tissue call.  See AGENTS.md "Tissue type".
                "legui_type": _text(f, etype[0, k]),
                "is_depth": chan in depth,
                "prob_radius_mm": prob_radius,
            }
            for ai, name in enumerate(atlas_names):
                # Some patients carry a fourth "atlas" that is the ICBM brain mask, not
                # a parcellation.  Skipping it keeps the frame rectangular across the
                # cohort instead of adding all-NaN columns for the patients without it.
                if name not in config.LEGUI_ATLASES:
                    continue
                key = name.lower()
                winner = _cell_strings(f, winners[ai, k])
                row[f"{key}_point"] = winner[0] if winner else ""
                row[f"{key}_probs"] = json.dumps(_prob_table(f, probs[ai, k]))
            rows.append(row)

    return pd.DataFrame(rows)


def read_electrodes_raw(path: str | Path, patient: str) -> pd.DataFrame:
    """Contacts as ``Electrodes.mat`` stores them -- indexed by **draw order**.

    ``ChannelMap.mat`` is indexed by *recorded channel*, so a contact LeGUI localised but
    never assigned a channel number simply has no row there: EM's whole ``L`` shank
    (L1-L8) is missing from its 114-channel arrays even though the LabelMap names it, and
    five of those contacts (L3-L7, labelled pSTG) are live analysis channels in ``main``.

    ``Electrodes.mat`` carries all 122 in draw order with full coordinates and atlas
    assignments, so it recovers them.  Returned rows have ``channel`` set to <NA>: LeGUI
    holds no channel number for them, and inventing one would be fabrication.
    """
    with h5py.File(str(path), "r") as f:
        elec_map = np.asarray(f["ElecMapRaw"])           # (3, n): label, chan1, chan2
        mni = np.asarray(f["ElecXYZMNIProjRaw"]).T
        native = np.asarray(f["ElecXYZProjRaw"]).T
        etype = np.asarray(f["ElecTypeProjRaw"])
        winners = np.asarray(f["ElecAtlasProjRaw"])
        probs = np.asarray(f["ElecAtlasProbProjRaw"])
        atlas_names = [_text(f, r) for r in np.asarray(f["AtlasNames"]).ravel()]
        prob_radius = float(np.asarray(f["ProbRadius"]).ravel()[0])
        depth = set(np.asarray(f["DepthElecRaw"]).ravel().astype(int).tolist())

        rows = []
        for k in range(elec_map.shape[1]):
            contact = _text(f, elec_map[0, k])
            if contact == _PAD:
                continue
            row = {
                "patient": patient,
                "contact": contact,
                "channel": pd.NA,
                "shank": _shank(contact),
                "x": mni[k, 0], "y": mni[k, 1], "z": mni[k, 2],
                "x_native": native[k, 0],
                "y_native": native[k, 1],
                "z_native": native[k, 2],
                "legui_type": _text(f, etype[0, k]),
                "is_depth": (k + 1) in depth,
                "prob_radius_mm": prob_radius,
            }
            for ai, name in enumerate(atlas_names):
                if name not in config.LEGUI_ATLASES:
                    continue
                key = name.lower()
                winner = _cell_strings(f, winners[ai, k])
                row[f"{key}_point"] = winner[0] if winner else ""
                row[f"{key}_probs"] = json.dumps(_prob_table(f, probs[ai, k]))
            rows.append(row)

    return pd.DataFrame(rows)


def _shank(contact: str) -> str:
    """Leading non-numeric run of a contact label -- ``"AC12" -> "AC"``.

    Contacts sharing a shank share a straight physical trajectory, which is what
    constrains relocation for depth electrodes.
    """
    out = []
    for ch in contact:
        if ch.isdigit():
            break
        out.append(ch)
    return "".join(out)


# --------------------------------------------------------------------- Surfaces.mat

def read_surfaces(path: str | Path, which: str = "BrainSurfRaw") -> tuple[np.ndarray, np.ndarray]:
    """``(vertices, faces)`` of a patient's own brain surface, in **native** space.

    Faces are returned 0-indexed.  ``BrainSurfRaw`` is the full surface; LeGUI also
    stores ``ProjSurfRaw``, the smoothed surface it uses to project contacts.
    """
    path = Path(path)
    try:
        m = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
        surf = m[which]
        vertices = np.asarray(surf.vertices, dtype=float)
        faces = np.asarray(surf.faces, dtype=int) - 1        # MATLAB is 1-indexed
    except NotImplementedError:
        # A v7.3 Surfaces.mat has not been seen on this share, but the format is not
        # guaranteed, so fall back rather than fail with a confusing scipy error.
        with h5py.File(str(path), "r") as f:
            g = f[which]
            vertices = np.asarray(g["vertices"]).T
            faces = np.asarray(g["faces"]).T.astype(int) - 1
    return vertices, faces


# --------------------------------------------------------------------- extract stage

def surgeon_kept(patient: str) -> set[str]:
    """Contacts the surgeons/epileptologists retained as grey matter.

    The clinical call is not stored as a column -- it is presence in
    ``main/data/{PAT}/{PAT}_*channels.pkl``.  Contacts LeGUI localised that are absent
    from that table were hand-excluded as white matter (or reference/DC).  Verified
    against AA's ``elecs2exclude`` list; see AGENTS.md and ``tests/``.

    ``config.EXCLUDED_CONTACTS`` is then subtracted: those are recorded channels LeGUI
    never localised, so they have no coordinate to label.  They are dropped by name and
    reported, never silently.
    """
    df = pd.read_pickle(config.channels_pkl(patient))
    kept = set(df["channel_name"].astype(str))
    return kept - set(config.EXCLUDED_CONTACTS.get(patient, ()))


def extract(patients: list[str] | None = None) -> pd.DataFrame:
    """Read every patient's ChannelMap.mat and stage it locally.

    After this stage nothing downstream needs the share mounted, except the
    per-patient figure, which needs ``Surfaces.mat``.

    Defaults to :func:`config.imaged_patients` -- **everyone with imaging, retired
    participants included** -- not to the reported cohort.  A retired participant is not
    reported, but its `channels.pkl` columns are still refreshed by `writeback`, and a
    participant absent from this frame can never be labelled at all.  Reporting and figures
    narrow to `config.patients()` at their own entry points (`report.reported`).
    """
    patients = patients or config.imaged_patients()
    frames = []
    for patient in patients:
        df = read_channel_map(config.channel_map(patient), patient)
        df["source"] = "ChannelMap"
        kept = surgeon_kept(patient)

        # A contact can be localised but carry no recorded-channel number, in which case
        # it has no row in the channel-indexed arrays.  Recover those from the draw-order
        # arrays rather than dropping live analysis channels (EM's L3-L7, pSTG).
        missing = kept - set(df["contact"])
        if missing:
            raw = read_electrodes_raw(config.imaging_dir(patient) / "Electrodes.mat", patient)
            recovered = raw[raw["contact"].isin(missing)].copy()
            recovered["source"] = "Electrodes"
            df = pd.concat([df, recovered], ignore_index=True)

        df["surgeon_kept"] = df["contact"].isin(kept)
        df["is_ecog"] = patient in config.ECOG_PATIENTS

        # Every contact in the hand-labelled table must now be localised, or the join is
        # silently dropping analysis channels.  EH fails this (W16-W18 appear in neither
        # file) and is deferred for exactly that reason; anything else is a regression.
        still_missing = sorted(kept - set(df["contact"]))
        if still_missing:
            raise ValueError(
                f"{patient}: {len(still_missing)} channel(s) in "
                f"{config.channels_pkl(patient).name} have no LeGUI localisation in either "
                f"ChannelMap.mat or Electrodes.mat: {still_missing}"
            )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
