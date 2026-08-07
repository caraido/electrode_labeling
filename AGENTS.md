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
- **The `dk_*` columns are secondary and nothing may come to depend on them.** They are a
  comparison (see "The DK surface path" below), computed from the MNI coordinate against a
  template surface. `usage`, `analysis_set()`, the coverage tables and the primary label all
  stay NMM-defined. If a DK column starts driving an inclusion decision, that is a
  regression, not a feature.
- **`main/` is read-only from here, with exactly two authorised exceptions.** Do not modify
  `main/` source as a side effect of work here; wiring these labels into
  `main/_elec_to_region` is still a separate, explicitly-scoped change. The exceptions,
  both granted explicitly on 2026-08-07:
  - `cli writeback` adds `nmm_roi` and `dk_roi` to `main/data/{PAT}/{PAT}_*channels.pkl`.
    **Nothing else about those files may change** — see "Writing back" below. `main/data/`
    is not version controlled, so the `.pkl.bak` this makes is the only undo.
  - `main/figures_for_paper/participants.json` gains a row when a participant enters the
    cohort. It is the single source of truth for `display_id` and plotting colour, and a
    participant cannot appear in a figure without one.
- **The scope is a whitelist.** `config.ANALYSIS_REGIONS` decides what is in the analysis;
  `config.EXCLUDED_REGIONS` only supplies the *reason* something was dropped. A region in
  neither is excluded and reported as `not_temporal_parietal`. Do not invert this into a
  pure blacklist: a new participant can carry parcels nobody has hit before, and under a
  blacklist those enter the analysis silently. That is not hypothetical — SE arrived with
  six supplementary-motor contacts on the day the whitelist went in.
- **Merging renames a label, and `exclusion_reason` sees the merged name.** Adding the
  parcels to an exclusion group without the merged ROI name is a silent miss; a test checks
  every merged name resolves to a deliberate answer rather than to the unscoped fallback.
- **`ElecTypeProj` is not the tissue authority.** See "Tissue type" below. Using it to
  decide grey vs. not-grey is a correctness bug, not a style choice.
- **Never overwrite a coordinate.** Relocation writes `*_snap` columns alongside the
  originals, never in place. Any transformation that moves a contact must be recorded in
  `output/nmm/relocation_log.csv` and parameterised in `output/run_manifest.json`.
- **Output is laid out by atlas, and paths are built by `config.output_dir(atlas)` /
  `config.figures_dir(atlas)` — never by hand.** The rule: anything whose content would
  change if you changed the atlas goes in that atlas's directory (`nmm/`, `dk/`); anything
  about the cohort, the run or the staged data stays at the top of `output/`; and a
  *comparison* between two atlases belongs to neither, so it stays at the top too. Names
  inside an atlas directory carry no atlas prefix — the directory already does. Adding a
  third atlas must be a new directory, not a rename of the other two.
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
  ~1–2 mm away; that offset is a stated limitation, never silently resampled away. The one
  exception is `surface.py`, which *is* in MNI305 and says so at every step.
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
`output/nmm/tissue_discordance.csv`, which is why the extracted column is named `legui_type` and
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
`surface.DK_MERGES` / `DK_SUBDIVISIONS` do the same job for the DK vocabulary, through the
same functions, and carry the same invariant.

Group by anatomy, not by the label string. `OrIFG` reads as "orbital part of ..." but is the
pars orbitalis of the **inferior frontal gyrus**; grouping it with the orbital parcels would
put 14 contacts in the wrong ROI. Include parcels that carry no contacts yet (`AOrG`,
`MCgG`): leaving them out means a future participant's contacts fall silently to grey.

## Writing back into `main/data/*channels.pkl`

The only code here that writes outside the project, into directories with no version control
behind them. **Two destinations, and they are not the same tree.**

`--target main` edits `main/data/{PAT}/*channels.pkl` in place. `--target share` writes to
`config.PICKLE_SHARE` and **modifies nothing there** — each file gets a sibling
`<stem>_new.pkl`. Other people's analyses read that tree; adding a file is additive,
replacing one is not, and no amount of backing up makes the second safe to do on someone
else's behalf. Do not add an in-place mode for the share without being asked for one.

**Never mirror `main/data/` onto the share.** The share has 25 `*channels.pkl` against 21
locally — AA, AZ, LH and WBH have auditory files that do not exist in `main/data/` at all —
and where the two differ the share is cleaner (its LH picture file has 108 rows against the
local 109, the local copy having picked up a duplicate `A1`) and often newer. Copying across
would push that duplicate over, skip five files, and revert newer content. `channels_files()`
globs per tree for this reason; it does not assume the two match.

Four rules, all enforced in `writeback.py` rather than trusted:

- **Two columns, `nmm_roi` and `dk_roi`, and nothing else.** Every other column, every row
  and the row order pass through untouched. The test reads the file back off disk and
  compares against the `.bak` — not against the frame the writer returned.
- **The `.bak` is written once and never overwritten**, so it always holds the original
  rather than the previous run's output. A second run must not destroy the only undo.
- **Assign by `channel_name` lookup, never `DataFrame.merge`.** LH's picture file has two
  rows for `A1` differing only in `clean`; a merge reorders or duplicates around it.
- **Dry by default.** `--write` is required, the same shape as `repin`.

Values are **figure vocabulary** — the legend name when the contact is in the analysis,
`other` when it is not, `white matter` for the atlas finding none, `unassigned` for a
contact with no localisation. `white matter` can only ever come from the atlas: presence in
`channels.pkl` *is* the surgeon's grey call.

A participant with no auditory `channels.pkl` is a fact about what was recorded. Report it;
never synthesise a file.

## Usage: one taxonomy, four states

`label.usage` classifies every localised contact as `clinical_white_matter`,
`no_grey_label`, `excluded_region` or `analysis`, in that precedence, and
`report.analysis_set()` is defined as `usage == "analysis"`. **Every table and figure must
go through it.** Two independent notions of "which contacts are in" is how a coverage count
and a figure come to disagree without anyone noticing.

`no_grey_label` ranks above `excluded_region` on purpose: it is the atlas reporting white
matter, not a region anyone chose to drop, and merging the two would blur different facts.

## The DK surface path

`surface.py` labels every contact a second time, against the Desikan–Killiany annotation on
FreeSurfer's `fsaverage` pial surface. It is a **comparison**, and four things about it must
survive any change:

- **It is not the primary label and nothing downstream may treat it as one.** See "Critical
  boundaries" above.
- **The transform is FreeSurfer's MNI152↔MNI305 affine, and only that.** `icbm_spm2tal` and
  Brett's `mni2tal` both target *Talairach*; MNI305 was built to approximate Talairach, so
  applying either before an fsaverage lookup adds several millimetres rather than removing
  any. `transform_check()` runs at the start of every `cli dk` and **fails the stage** if
  pushing fsaverage into MNI152 does not put more of it inside NMM's cortical ribbon than
  leaving it alone. Do not weaken that to a warning.
- **The nearest-cortex fallback must stay capped.** The insula is the deepest cortical sheet
  in the brain, so an uncapped "nearest cortex" rule labels deep white-matter contacts insula
  from 15–20 mm away — silently, and plausibly enough that nobody checks. Same failure mode
  as an uncapped relocation, same fix.
- **Never read a surface annotation positionally.** FreeSurfer writes `-1` for a vertex with
  no label — 8.5% of fsaverage vertices, the medial wall — and it is *not* the table's
  `unknown` row, which never occurs in the data. `names[-1]` is the last row of the DK table,
  `insula`, so a positional lookup invents ~13 900 insula vertices with no symptom
  whatsoever: every contact still gets a label and every count stays plausible. Map through
  the table's own **keys**, and send anything outside the table to `UNLABELLED`. This bug was
  in the first working version and cost 0.7 points of agreement; a test now reads the raw
  file and asserts the mapping, because nothing downstream can catch it.
- **`dk_prob` is a vertex-count fraction, `primary_prob` a voxel-count fraction.** The
  fsaverage mesh is denser in sulci. Comparing the two as numbers is meaningless.
- **Two DK parcels must never resolve to the same structure unless it is declared.** A
  shared canonical key turns a boundary disagreement into an agreement, and usually only in
  one direction, which is what makes it invisible. This is not hypothetical: DK's
  `inferiorparietal` is *not* the classical inferior parietal lobule — supramarginal is a
  separate, disjoint parcel and what keeps the name is essentially the angular gyrus, 28 mm
  posterior — and encoding the classical containment silently excused one crossing while
  penalising its mirror image. Every real exception is in `surface.DK_MAY_SHARE` with a
  reason, and a test rejects anything not on that list. Do not add to it to make a number
  move; DK parcel names are not reliable descriptions of DK parcel extents.

There is **no outside cross-check for this path** — nothing has computed DK labels for these
electrodes but us. Do not present the two labellings as equally verified.

## Subdivision boundaries are per participant

Because subdivisions are built from each participant's own warped atlas, the
anterior/posterior split plane is that participant's parcel centroid. `aMTG` therefore
denotes a slightly different division in each brain — the same anatomical landmark
expressed in each anatomy. A cross-participant a/p contrast rests on each participant's own
centroid, not one shared plane, and that has to be said wherever such a contrast is
reported. Every plane is written to `output/nmm/subdivision_planes.csv`; a test asserts they
actually differ between participants, since identical planes would mean the geometry was
not rebuilt.

**DK's split is not.** `fsaverage` is a template, so there is one plane for the whole
cohort, written to `output/dk/subdivision_planes.csv` — one row per parcel, not one per
participant per parcel. The two `aMTG`s therefore do not mean quite the same thing, and any
a/p comparison across the two label sets has to carry that caveat rather than assume it away.

`subdivide.build()` takes a **point cloud**, not an atlas, which is what lets one piece of
geometry serve voxels and surface vertices. The two clouds have different density — voxels
are a uniform grid, vertices are denser in sulci — so a volume centroid and an area centroid
are different quantities even when they land close together.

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
scatter is an all-pairs form and no 22-category palette clears the floors. Two things carry
the difference instead, and both must survive any redesign: confusable hues are assigned to
anatomically *distant* families, and the facet figure plus the coverage tables give a
colour-free route to the same information.

**A family holds at most three members, and that — not the choice of hues — is what sets the
worst pair.** Measured with CIEDE2000: four-member `frontal` and `parietal` families put all
four of the palette's worst pairs inside themselves (worst 4.11); splitting each into a
ventral and a dorsal family took the worst pair to 7.84 (DK) / 9.15 (NMM) *and* improved
protan, 2.86 → 3.41. Two things that were tried and did not work, so they are not retried:
dropping the colourblind constraint entirely and re-deriving the shades along an LCh arc
reached only 5.01 while collapsing protan to 1.59, and adding red as an extra *hue* to the
four-member families made it **worse** (4.57), because red is perceptually adjacent to the
parietal orange. A test pins the achieved separation and another caps family size.

**Region uses hue; QC uses lightness.** `viz.USAGE_COLORS` and `viz.AGREEMENT_COLORS` are
achromatic ramps because there is no hue left for them to borrow — red now means dorsal
frontal in the coverage figures, and a reader sees those beside the QC ones. Do not
reintroduce a chromatic QC colour; a test asserts the ΔE 8 margin.

Brain surfaces come from the volume the labels come from — the NMM atlas for MNI, the
participant's own `BrainSurfRaw` for native. Do not substitute fsaverage or another
template: that would draw the brain in MNI305 while the contacts are in MNI152. (The
fsaverage surface in `surface.py` is queried, never drawn, for exactly this reason.)

There are **two palette schemes**, `nmm` and `dk`, differing only in which label strings
belong to which family. `FAMILY_HUES` is shared and must stay shared — a region drawn blue
in one figure set must be blue in the other, or the two cannot be read together. Shades may
differ where a family has a different number of members; hues may not, and a test asserts it.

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
