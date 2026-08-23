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
- **Neither atlas may depend on the other's labels.** NMM and DK are **peers**, as of
  2026-08-08. Each labels every contact in its own vocabulary, maps that vocabulary into the
  shared ROI names in `roi.py`, and scopes and classifies itself from its own information
  only. There is no primary: `config.PRIMARY_ATLAS` is gone and `output_dir()` /
  `figures_dir()` / `analysis_set()` take the atlas explicitly, with no default — a default
  is how DK came to be reported against NMM's analysis set without anything saying so.

  This replaces the older rule that the `dk_*` columns were *secondary*. It is the stronger
  statement and it binds in both directions: a DK column driving an NMM decision is a
  regression, and so is an NMM column driving a DK one. The latter is not hypothetical —
  `writeback` used to force `dk_roi` to `white matter` whenever NMM found no grey matter, so
  the column said something about NMM while its docstring claimed it was about DK.

  **They are peers in design, not in evidence, and that distinction must survive.** The NMM
  path reproduces LeGUI's independently-written MATLAB `ElecAtlasProbProj` exactly
  (1547/1547). Nothing outside this project has ever computed DK labels for these
  electrodes, so that path rests on `transform_check()`, ground-truth coordinates and
  internal consistency. Do not present the two labellings as equally verified.
- **The two analysis sets differ, and that is a result.** Each atlas applies the shared
  whitelist through its own map, so they disagree about membership: 742 contacts for NMM,
  940 for DK, 734 in both, out of 1246 surgeon-kept. Cross-atlas artifacts run over the
  **union** (948) with `in_nmm_analysis` / `in_dk_analysis` flags, never over one atlas's
  set — running the comparison over NMM's would show DK only where NMM already agreed it
  belonged. `nmm_vs_dk_scope.csv` names every one-sided contact. Every N
  must say which set it came from.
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
- **The scope is a whitelist, and it lives in `roi.py`.** `roi.IN_ANALYSIS` — 18 ROIs in the
  shared vocabulary since the 2026-08-23 `tp` -> `tpm` widening — decides what is in the
  analysis, for **both** atlases. `roi.PALETTE_SCOPE` (23) is a different thing and must not
  be confused with it: it is what the *palette* pins, deliberately wider so a `tpfm` figure
  has real colours. Each `roi.ROI`
  row carries the `reason` it was dropped. A region in neither is excluded and reported as
  `not_temporal_parietal`. Do not invert this into a pure blacklist: a new participant can
  carry parcels nobody has hit before, and under a blacklist those enter the analysis
  silently. That is not hypothetical — SE arrived with six supplementary-motor contacts on
  the day the whitelist went in.

  It used to be `config.ANALYSIS_REGIONS` / `config.EXCLUDED_REGIONS`, written in NMM's own
  label strings — which is what made it NMM's scope rather than the analysis's. DK had only
  a reporting-only blacklist and was filtered by NMM's verdict. Both are gone; do not
  reintroduce a per-atlas scope list.
- **An unsplit parent parcel is not an ROI.** The vocabulary is `aMTG`/`pMTG`, so
  `MTG middle temporal gyrus` maps to nothing and is out of scope. This is load-bearing:
  `subdivide.SUBDIVISIONS` is keyed on `Left …`, so a right-hemisphere parcel skips
  subdivision, and under the old whitelist `strip_hemisphere` made it match anyway and
  return an *empty* exclusion reason. Only the clinical exclusion kept those 27 contacts out.
- **Left is the default side and carries no prefix; a right-hemisphere region is written
  `Right <roi>`.** The cohort is left-only, so a bare name means left and the prefix appears
  only where there is something to flag. A `Right …` name is deliberately absent from the ROI
  table, so it is excluded and visibly so — right-hemisphere contacts cannot enter the
  analysis by accident. Supporting them means adding those regions on purpose, not relaxing
  `roi.roi_of`. Never merge the two sides: that would put PV's right contacts into a
  left-hemisphere region's counts. Equally, never let one region acquire two spellings —
  `roi._index` keys hemisphere-agnostically so `Right PP planum polare` resolves to
  `Right planum polare` rather than falling through to the raw atlas string.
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
- **Never report a bare "all patients", and never use one cohort number for both jobs.**
  `config.patients()` is the **reported** cohort (**14**); `config.imaged_patients()` is
  everyone with imaging (**15**). CP is the difference: retired 2026-08-12 by group consensus,
  not reported, but still labelled — `writeback` keeps its `channels.pkl` columns current on
  the lab share, and a participant deleted from `PATIENT_IMAGING` could never be labelled at
  all. So **the labelling stages (`legui.extract`, relocate, `label_native`, `crosscheck`) run
  over `imaged_patients()`, and everything reported or drawn passes through
  `report.reported()` first.** Adding a stage means choosing which side of that line it is on.
  `config.DEFERRED` is empty — AZ, SE and PV joined on 2026-08-07; the deferral machinery
  stays for the next participant who arrives incomplete. EH's three unlocalised contacts, PV's
  sixteen right-hemisphere ones, and the regions excluded on anatomical grounds must be named
  wherever an N is stated. `report.cohort_note()` assembles all of it — use it rather than
  writing an N by hand, and state **which atlas's** analysis set any count came from.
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

Both label sets are always carried: `nmm_label_raw` (unmoved) and `nmm_label`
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
behind them. **Three destinations across two trees.**

`--target main` edits `main/data/{PAT}/*channels.pkl` in place. `--target share` writes to
`config.PICKLE_SHARE` and **modifies nothing there** — each file gets a sibling
`<stem>_new.pkl`. Other people's analyses read that tree; adding a file is additive,
replacing one is not, and no amount of backing up makes the second safe to do on someone
else's behalf.

`--target share-inplace` edits that shared tree in place, backing each original up first. It
**was asked for explicitly** and has been run; this paragraph records that rather than
forbidding it. It remains the one mode that changes what other people's next run reads, so
it is spelled out in full rather than hidden behind a flag on `share` — the difference
between the two is the difference between adding a file and changing everyone's input. Do
not add a fourth mode without being asked.

Every run appends to a single `output/writeback_log.csv`, keyed by `target`, **merged rather
than overwritten**: a `main` run must not erase the record that the share was written to.

**Never mirror `main/data/` onto the share.** The two trees are not the same, and the counts
move — take them from `writeback_log.csv` after a run rather than from prose. As of
2026-08-08 it is 26 files under `main/data/` against 25 on the share; `main/data/AA/` holds
`AA_channels.pkl` *and* both task files. AZ, LH and WBH have auditory files the share has and
`main/data/` does not, and where the two differ the share is often cleaner (its LH picture
file has 108 rows against the local 109, the local copy having picked up a duplicate `A1`)
and newer. Copying across would push that duplicate over and revert newer content.
`channels_files()` globs per tree for this reason; it does not assume the two match.

Four rules, all enforced in `writeback.py` rather than trusted:

- **Two columns, `nmm_roi` and `dk_roi`, and nothing else.** Every other column, every row
  and the row order pass through untouched. The test reads the file back off disk and
  compares against the `.bak` — not against the frame the writer returned.
- **The `.bak` is written once and never overwritten**, so it always holds the original
  rather than the previous run's output. A second run must not destroy the only undo.
- **Assign by `channel_name` lookup, never `DataFrame.merge`.** LH's picture file has two
  rows for `A1` differing only in `clean`; a merge reorders or duplicates around it.
- **Dry by default.** `--write` is required, the same shape as `repin`.

Values are **the shared ROI name, always** — `aMTG`, but equally `Hippocampus`,
`middle frontal`, `precentral`, and `Right planum polare` for the one bilateral participant.
`white matter` where that atlas found nothing, `unassigned` where the contact has no
localisation at all. `white matter` can only ever come from the atlas: presence in
`channels.pkl` *is* the surgeon's grey call.

**The scoping decision is deliberately not in these columns.** An earlier version wrote
`other` for anything out of scope, which put 53% of rows into one bucket, destroyed the
distinction between a hippocampus contact and a precentral one, and made the column a
function of the current scope — narrow the analysis and every label would have to be
re-derived. Which regions are in scope lives in `output/region_scope.csv` (join on the
region name), in the `usage_nmm` / `usage_dk` and `exclusion_reason` columns of each atlas's
`contacts_labeled.csv`, and in `roi.IN_ANALYSIS`.

A participant with no auditory `channels.pkl` is a fact about what was recorded. Report it;
never synthesise a file.

## Usage: one taxonomy, four states, computed once **per atlas**

`label.usage_for(frame, atlas)` classifies every localised contact as
`clinical_white_matter`, `no_grey_label`, `excluded_region` or `analysis`, in that
precedence, writing `usage_nmm` and `usage_dk`. `report.analysis_set(contacts, atlas)` is
defined as that atlas's column being `analysis`. **Every table and figure must go through
it, naming its atlas.** Two independent notions of "which contacts are in" is how a coverage
count and a figure come to disagree without anyone noticing.

`clinical_white_matter` is the only shared input: presence in `channels.pkl` is the
surgeons' call, a clinical fact rather than a parcellation's opinion, so it outranks both
atlases. Everything below it is computed from that atlas's own ROI column.

`no_grey_label` ranks above `excluded_region` on purpose: it is the atlas reporting it has
nothing to say, not a region anyone chose to drop, and merging the two would blur different
facts. What it *means* differs by atlas, and each says it in its own terms — for NMM, no
grey matter within the relocation cap; for DK, no cortex within `DK_MAX_DIST_MM`.
`roi.exclusion_reason` recognises the `unassigned` sentinel for the same reason: "the atlas
found white matter" must never be reported as "this region is out of scope".

## The DK surface path

`surface.py` labels every contact a second time, against the Desikan–Killiany annotation on
FreeSurfer's `fsaverage` pial surface. It is a **comparison**, and four things about it must
survive any change:

- **It is a peer, not a subordinate — and not a primary either.** See "Critical boundaries"
  above. It scopes and classifies itself; nothing about it may be defined in terms of NMM's
  labels, and nothing of NMM's in terms of its.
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
- **`dk_prob` is a vertex-count fraction, `nmm_prob` a voxel-count fraction.** The fsaverage
  mesh is denser in sulci. Comparing the two as numbers is meaningless — they appear under
  one `median_prob` column in the two `roi_summary.csv` files and are still not the same
  quantity.
- **`dk_far_from_surface` (> `DK_FAR_MM`, 5 mm) is a flag, never a filter.**
  `dk_dist_to_surface_mm` is the gap to the *fsaverage template* surface, so it mixes genuine
  depth with normalisation error and with fsaverage not being this participant's brain. The
  ECoG grids sit on the cortex by construction and still read a 3.43 mm median, with 34 of
  118 over 5 mm. Excluding on it would drop contacts for a registration reason — one ECoG
  participant alone would lose 27. `DK_MAX_DIST_MM` (10 mm) is the structural cap and binds
  on nobody today; report the distribution beside every DK number rather than trimming it.
- **Two parcels must never resolve to the same ROI unless it is declared.** This is now
  structural — the ROI each parcel maps to is written down in `roi._TABLE`, and `_index`
  raises if two rows claim one label — but the reason still holds: a shared name turns a
  boundary disagreement into an agreement, usually in only one direction, which is what
  makes it invisible. This is not hypothetical: DK's
  `inferiorparietal` is *not* the classical inferior parietal lobule — supramarginal is a
  separate, disjoint parcel and what keeps the name is essentially the angular gyrus, 28 mm
  posterior — and encoding the classical containment silently excused one crossing while
  penalising its mirror image. `supramarginal` and `angular` are therefore deliberately
  *not* related to each other in `roi.RELATED`: both atlases draw that boundary, they just
  draw it in different places, so a crossing is a real disagreement of the aMTG/pMTG kind.
  Every genuine containment is in `roi.RELATED` with a reason. Do not add to it to make a
  number move; DK parcel names are not reliable descriptions of DK parcel extents.
- **A region only one atlas can express is `not comparable`, never a disagreement.** DK's
  `pSTS` (the STS banks, which NMM divides between STG and MTG) and NMM's
  `frontal operculum` (which DK splits between `parsopercularis` and `insula`) are excused
  structurally — `roi.comparable` requires both ROIs to be expressible by both atlases — so
  neither needs listing as a special case. "The other atlas has no such parcel" and "the two
  atlases disagree" are different facts and are never pooled; both counts are reported.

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

**The pinned set is `roi.PALETTE_SCOPE` (23), not `roi.IN_ANALYSIS` (18), and the two must not
be conflated.** Pinning only the analysis meant a `tpfm` figure drew its five frontal regions
in the reserved `other` grey — the scope said "include these" and the palette had nothing to
offer. Widening it costs nothing measurable: the worst CIEDE2000 pair is 7.84 (`pSTG`/`pSTS`)
at 13, 18 and 23 regions alike. What stops a figure *naming* a region it did not draw is now
`palette.legend_entries(regions=...)`, called by the figure with what it actually plotted —
the guarantee moved from pin time to draw time on purpose, because pin time could only guess
which scope a future figure would use. `viz._drawn_regions` mirrors `viz._region_colors`
exactly, so the legend cannot disagree with the dots. This is visible in the output: the NMM
cohort figure lists 17 regions and the DK one 18, differing by `pSTS`, which NMM has no parcel
for.

Regions outside every scope — occipital, sensorimotor, auditory belt, subcortical — stay
unpinnable, and a test asserts it in both directions.

The palette is **not** colourblind-safe and must never be described as if it were — a brain
scatter is an all-pairs form and no 22-category palette clears the floors. Two things carry
the difference instead, and both must survive any redesign: confusable hues are assigned to
anatomically *distant* families, and the facet figure plus the coverage tables give a
colour-free route to the same information.

**Adding a region to an existing family re-runs the shade ladder and can move a colour that
was already published.** This is the trap the 2026-08-23 re-pin hit: `precuneus` joining
`dorsal parietal` beside `superior parietal` pushed the latter off `#7f5539` — onto precuneus,
so a region would have inherited the exact colour a *different* region had in every prior
figure. Precuneus was given its own family instead (`medial parietal`, `#00746a`, chosen by
search: 23.02 ΔE from every other colour and from the reserved greys, L 44 so it reads as a
dot on a light brain). All 13 original hexes came through the re-pin byte-identical, and that
was checked rather than assumed. Prefer a new hue over a new family member whenever an
existing colour would otherwise shift.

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

There is **one palette**, keyed on the shared ROI vocabulary and used by both figure sets.
A region is the same colour in the `nmm` and `dk` figures because it is the same entry, not
because a test checks that two tables agree. Family and rank live on `roi.ROI`, so adding a
region colours it in both sets at once and cannot colour it in only one.

This replaced two schemes (`region_palette_dk.json`, `LABEL_FAMILY_DK`, a `scheme` parameter
threaded through `palette.py` and `viz.py`). That design had a real defect, not just
duplication: `repin --scheme dk` ranked DK regions over **NMM's** analysis set, and the
excluded-region filter was NMM-only because `exclusion_reason` did not speak DK's names — so
`entorhinal` and `parahippocampal` held named colours in the DK palette while the scope
excluded them. Do not reintroduce a per-atlas palette.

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
6. **The ROI map is a re-expression, not a re-scoping.** Over the reported cohort NMM's
   analysis set is 742 and the surgeon-kept count 1246; both are asserted, alongside the
   labelling-frame totals (1340 kept / 2025 localised over 15 participants) so neither can
   drift unnoticed. Mapping NMM's parcels into the shared vocabulary was 1:1, so any change
   to either number is a bug in `roi._TABLE`, not a result. DK's 940 is asserted for the same
   reason — to catch a silent scope change.
7. Symmetry: agreement and comparability are the same in both directions; no atlas label
   maps to two ROIs; a right-hemisphere region never merges into its left counterpart and
   never enters the analysis.

State what was run and what it printed, including checks that were skipped. **A skipped
test is not a passing one** — `conftest._share_available()` swallows `OSError`, so a
transient `N:` dropout silently converts ~45 tests into skips and reads as "share not
mounted". If a run reports unexpected skips, re-run before concluding anything.
