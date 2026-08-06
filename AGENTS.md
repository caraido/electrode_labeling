# electrode_labeling — atlas-based anatomical labels for intracranial contacts

Shared instructions for every coding agent working in this repository (Claude Code reads
this through `CLAUDE.md`; Codex reads it natively). This file is authoritative.

This project is a **sibling of `main/`**, not part of it. It reads `main/` (read-only) and
will eventually feed labels back into it. `main/AGENTS.md` governs anything touching `main/`
and its rules are inherited here — in particular the scientific-integrity rules, which are
not restated below.

## Purpose

ROIs in `main/` are hand-assigned strings. `main/data/{PAT}/{PAT}_*channels.pkl` carries a
`primary_roi` column with 19 labels, ~690 of ~1660 label-rows of which are non-anatomical
catch-alls (`ant depth`, `frontal`, `post depth`). This project replaces them with labels
computed from each contact's MNI coordinate against a parcellation atlas, so the paper's ROI
definitions are reproducible and citable.

The manual labels survive only as a **backstage concordance check**. They are never a
reported result.

## Critical boundaries

- **Labels are derived in each participant's native space, never from the MNI brain.** The
  atlas is `lwNMM.nii`, the one LeGUI warped into that participant's anatomy, queried at
  the recorded native coordinate. MNI coordinates exist only to position the aggregate
  illustration figure. Reintroducing an MNI-derived label column is a correctness
  regression, and a test checks for it.
- **`main/` is read-only from here.** Never write into `main/data/` (raw and read-only even
  within `main/`), and do not modify `main/` source as a side effect of work here. Wiring
  these labels into `main/_elec_to_region` is a separate, explicitly-scoped change.
- **`ElecTypeProj` is not the tissue authority.** See "Tissue type" below. Using it to
  decide grey vs. not-grey is a correctness bug, not a style choice.
- **Never overwrite a coordinate.** Relocation writes `*_snap` columns alongside the
  originals, never in place. Any transformation that moves a contact must be recorded in
  `output/relocation_log.csv` and parameterised in `output/run_manifest.json`.
- **Never report a bare "all patients".** The cohort is 12; AZ, SE and PV are deferred and
  must be named wherever an N is stated, as must EH's three unlocalised contacts and the
  regions excluded on anatomical grounds. `report.cohort_note()` assembles all of it —
  use it rather than writing an N by hand.
- **Participant initials never ship.** `AA`, `WBH` … are internal keys. Figures, captions and
  any shipped table use `display_id` (`NUEx041`) from
  `main/figures_for_paper/participants.json`, which also fixes each participant's plotting
  colour. Resolve from that file; never hard-code a mapping or a palette.
- **Never fabricate or extrapolate a number.** Every count in a report must come from a run.
  Prose in this file that quotes a number is a convenience copy — the artifact wins.
- **Never commit or push without an explicit ask.**

## Non-obvious project facts

- **Environment:** conda env `Speech` — `conda run -n Speech python …`. Python 3.9, so no
  PEP 604 (`str | None`) at runtime; every module uses `from __future__ import annotations`.
  matplotlib is 3.3.4: **`fig.supxlabel` / `fig.supylabel` do not exist**, use `fig.text`.
- **LeGUI `.mat` files are v7.3 / HDF5.** `scipy.io.loadmat` refuses them; use `h5py`. h5py
  returns MATLAB arrays **transposed** — `ElecXYZMNIProj` is `(3, n)` and needs `.T`. Char
  data arrives as `uint16` and needs `"".join(chr(int(c)) …)`. `ElecAtlasProj` and
  `ElecAtlasProbProj` are object arrays of HDF5 references needing a second dereference.
- **`ChannelMap1` contains NaN** where a drawn electrode has no recorded channel (seen in
  EM). `LabelMap` uses the literal string `"NaN"` for padding cells. Skip both; do not
  `int()` a NaN.
- **Imaging paths are pinned, never globbed** (`config.PATIENT_IMAGING`). Directory naming on
  the share is inconsistent (`AA_Imaging`, `DR_imaging`, a bare `Imaging` for RB) and VB has
  four copies of `ChannelMap.mat`, only one of which is a complete LeGUI output.
- **The atlases are already in the right space.** LeGUI ships `NMM.nii` (= SPM12's
  `labels_Neuromorphometrics.nii`, 1.5 mm MNI152), `Anat.nii` and `AnatMacro.nii` (1 mm).
  These are natively in the same SPM/IXI549 space as `ElecXYZMNIProj`, so **no resampling and
  no MNI305 transform is involved**. Atlases fetched through nilearn are in FSL's MNI152,
  ~1–2 mm away; that offset is a stated limitation, never silently resampled away.
- **Build sphere stencils in world mm, not voxel counts.** NMM is 1.5 mm and Anat/AnatMacro
  are 1 mm, so a voxel-count radius means a different physical radius per atlas.
- **All contacts are left-hemisphere** (x ∈ [−73, −3]). A right-hemisphere label is a bug.
- **`main/data/` is behind OneDrive Files-On-Demand.** Prefer same-volume renames; a `cp` or
  a checksum over that tree hydrates it.

## Tissue type — grey vs. not-grey

The clinical grey/not-grey call was made by the surgeons and epileptologists, and is in the
data as **presence vs. absence**: every contact present in `{PAT}_*channels.pkl` is
surgeon-designated grey; every LeGUI contact missing from it was hand-excluded.

Verified against `2025-07-16 AA/step1_data_labeling_v4_aa_czc_v3.m:291`, whose
`elecs2exclude` list — under the comment *"Remove pre-defined exclusion channels (white
matter, ref, etc.)"* — is identical to the 24 contacts LeGUI localised that are absent from
`AA_channels.pkl`. A test asserts this.

`ElecTypeProj` is a threshold on SPM's segmentation (`GrayWhiteThresh` = 0.1) and disagrees
with the clinical call on ~30% of kept contacts. It is retained **only** to regenerate
`output/tissue_discordance.csv`, which is why the extracted column is named `legui_type` and
not `gray_white`. Two mechanisms drive the disagreement and must not be pooled: for the ECoG
grids (MM, VB) the tissue call is *undefined* rather than wrong, because surface contacts sit
outside the segmented volume; for sEEG the disagreement is real, and LeGUI's segmentation
threshold contradicts LeGUI's own atlas lookup on the same contacts.

The distinction available is binary. The exclusion list is flat and untyped, so a three-way
white / reference / outside-brain split is **not** recoverable and is not attempted.

## Relocation

17% of surgeon-kept contacts get no cortical label from a point lookup. They are moved to the
nearest grey matter — sEEG **only along the contact's own shank axis** (a depth electrode is
a straight line), ECoG by nearest cortical voxel in 3-D (a grid has no shank, and LeGUI has
already surface-projected those contacts).

Relocation is capped (`config.SNAP_MAX_MM`). Uncapped, "nearest grey matter" always succeeds
and manufactures coverage. A contact needing more than the cap stays put and is flagged.

Both label sets are always carried: `primary_label_raw` (unmoved) and `primary_label`
(after). Reporting one without the other overstates coverage — the honest defence of
relocation is the displacement distribution, not an assertion that it is small.

## Merging and subdivision

`subdivide.MERGES` collapses several atlas parcels into one ROI; `SUBDIVISIONS` splits one
parcel into two. **A parcel may be one or the other, never both** — merging runs first, so a
merged parcel never reaches the subdivision step. A test asserts the two sets are disjoint.

Group by anatomy, not by the label string. `OrIFG` reads as "orbital part of ..." but is the
pars orbitalis of the **inferior frontal gyrus**; grouping it with the orbital parcels would
put 14 contacts in the wrong ROI. Include parcels that carry no contacts yet (`AOrG`,
`MCgG`): leaving them out means a future participant's contacts fall silently to grey.

## Usage: one taxonomy, four states

`label.usage` classifies every localised contact as `clinical_white_matter`,
`no_grey_label`, `excluded_region` or `analysis`, in that precedence, and
`report.analysis_set()` is defined as `usage == "analysis"`. **Every table and figure must
go through it.** Two independent notions of "which contacts are in" is how a coverage count
and a figure come to disagree without anyone noticing.

`no_grey_label` ranks above `excluded_region` on purpose: it is the atlas reporting white
matter, not a region anyone chose to drop, and merging the two would blur different facts.

## Subdivision boundaries are per participant

Because subdivisions are built from each participant's own warped atlas, the
anterior/posterior split plane is that participant's parcel centroid. `aMTG` therefore
denotes a slightly different division in each brain — the same anatomical landmark
expressed in each anatomy. A cross-participant a/p contrast rests on each participant's own
centroid, not one shared plane, and that has to be said wherever such a contrast is
reported. Every plane is written to `output/subdivision_planes.csv`; a test asserts they
actually differ between participants, since identical planes would mean the geometry was
not rebuilt.

## Figure colour

**The named regions live in `region_palette.json` and are never derived from contact counts
at render time.** Colour follows the region, not its rank: recomputing "the top N" while
rendering means adding a participant silently repaints regions and invalidates every figure
already produced.

Re-pinning is a command — `python -m electrode_labeling.cli repin [--write]` — because the
cohort is still growing. It prints what would enter and leave and writes nothing without
`--write`. What keeps it safe to repeat: **families are fixed in code, membership is data.**
A region entering the named set joins its anatomical family and takes that family's hue, so
a surviving region never changes hue; only its shade can shift if the family gains a member.
A region with no entry in `palette.LABEL_FAMILY` cannot be named — `repin` warns instead of
inventing a family, so growing the palette stays a decision someone makes on purpose.

The palette is **not** colourblind-safe and must never be described as if it were — a brain
scatter is an all-pairs form and no 16-category palette clears the floors. Two things carry
the difference instead, and both must survive any redesign: confusable hues are assigned to
anatomically *distant* families, and the facet figure plus the coverage tables give a
colour-free route to the same information.

Brain surfaces come from the volume the labels come from — the NMM atlas for MNI, the
participant's own `BrainSurfRaw` for native. Do not substitute fsaverage or another
template: that would draw the brain in MNI305 while the contacts are in MNI152.

## Validation

`docs/`-free by design; the checks live in `tests/` and run under `pytest`.

1. **The cross-check that matters:** our own 10 mm sphere query on `NMM.nii` must reproduce
   LeGUI's `ElecAtlasProbProj`, which was computed independently in MATLAB. This validates
   the whole coordinate → affine → voxel → label → sphere chain against an outside
   implementation.
2. Sphere invariants: radius 0 ≡ point lookup; label count monotone in radius; probabilities
   sum to 1.
3. Join integrity: the per-patient matched-contact counts are asserted, not assumed. A
   regression there means a silently changed cohort.
4. Relocation: displacement collinear with the shank axis, never over the cap, `label_before`
   non-cortical and `label_after` cortical, idempotent on re-run.
5. Subdivision: a parcel's halves partition it exactly; centroid y of `a*` > `p*`.

State what was run and what it printed, including checks that were skipped.
