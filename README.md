# electrode_labeling

Atlas-based anatomical labels for intracranial electrode contacts, computed from MNI
coordinates instead of assigned by hand.

Sibling project to `main/`. It reads `main/` read-only and produces a labelled contact
table that `main/` can later consume. Rules for agents working here: `AGENTS.md`.

## Why

`main/data/{PAT}/{PAT}_*channels.pkl` carries a hand-assigned `primary_roi` per channel.
Roughly 690 of ~1660 label-rows fall into catch-alls with no anatomy in them — `ant depth`,
`frontal`, `post depth` — and the vocabulary also carries a spelling split
(`temporo-occipital` vs `temporooccipital`). Nothing in `main/` has ever held a coordinate.

This project labels each contact from its MNI coordinate against a parcellation atlas, so
ROI definitions are reproducible and citable rather than remembered.

## Quick start

```bash
conda run -n Speech python -m electrode_labeling.cli run
```

Stages, if you want them separately:

| Command | Does | Needs the `N:` share |
|---|---|---|
| `cli extract` | LeGUI `.mat` → `output/contacts_raw.parquet` | yes |
| `cli crosscheck` | validates the lookup engine against LeGUI's own numbers | yes |
| `cli label` | relocate + label + all CSVs + `run_manifest.json` | no |
| `cli figures` | cohort MNI figure, per-participant native figures | yes (surfaces) |

`--radius` sets the assignment sphere (default 3 mm); `--subdivision-axis y|z|pc1` sets how
parcels are split anterior/posterior.

Tests: `conda run -n Speech python -m pytest tests/ -q` (56 tests; those needing the share
skip rather than fail when it is not mounted).

## Cohort

**11 of 13 participants, 942 surgeon-kept contacts, 1406 localised.** All left-hemisphere.

Deferred, and named in every report rather than quietly dropped:

- **AZ** — LeGUI normalisation finished but electrode assignment never ran, so there is no
  `ChannelMap.mat`. Alec is running it.
- **EH** — `W16`/`W17`/`W18` appear in `main/` but in neither LeGUI file. Alec is
  investigating.

Both are `None` in `config.PATIENT_IMAGING` with the reason inline; adding either back is a
one-line change.

## What the pipeline does

```
extract → crosscheck → relocate → label → subdivide → report + figures
```

**Coordinates.** `ElecXYZMNIProj` from LeGUI (SPM12 normalisation, MNI152). Contacts join to
`main`'s `channel_name` exactly. Five of EM's channels (`L3`–`L7`, hand-labelled pSTG) have
no recorded-channel number and so do not exist in `ChannelMap.mat` at all; they are
recovered from the draw-order arrays in `Electrodes.mat`, with `channel` left as `<NA>`
because LeGUI holds no channel number for them.

**Atlas.** NMM (Neuromorphometrics, 136 regions) as shipped with LeGUI — identical to
SPM12's `labels_Neuromorphometrics.nii`, and natively in the same MNI152/IXI549 space as the
coordinates, so nothing is resampled. AnatMacro is queried alongside as an independent
second opinion.

**Assignment.** Highest-occupancy grey-matter label within a 3 mm sphere. The sphere rather
than the centre voxel because a depth contact often sits just off a gyral bank; the
unmodified point label is kept alongside. `primary_prob` is the winner's share *of the grey
matter in range*, not of the whole sphere — the latter would score a contact sitting cleanly
in one gyrus at ~0.4 merely because the rest of its sphere is white matter.

Grey matter here includes hippocampus, amygdala and the deep nuclei: they are recording
targets in this cohort (~95 contacts), so the test is exclusion-based, not a cortical
whitelist.

The 3 mm radius is a free parameter, so `radius_sensitivity.csv` reports what moving it
does rather than leaving it asserted: **96.5%** of kept contacts keep the same label at
5 mm, **89.1%** at 10 mm.

**Relocation.** 90 of 942 contacts get no grey-matter label where they sit. They are moved
to the nearest grey matter — sEEG **only along its own shank axis** (a depth electrode is a
straight line), ECoG by nearest voxel in 3-D (a grid has no shank). Capped at 5 mm;
uncapped, "nearest grey matter" always succeeds and manufactures coverage.

Result: 77 relocated (8.2% of kept), median displacement 2.0 mm, max 5.0 mm; 13 remain
unassignable and are reported as `unassigned` rather than dropped.

Relocation also runs a **second time in each participant's native space**, against the atlas
LeGUI warped into that space (`lwNMM.nii`), producing `x_native_snap/…`. The per-participant
figures are drawn in native space, so plotting a recorded coordinate there while the label
came from a snapped one would show a different position than the label describes.

That second run is also a robustness check on the nonlinear warp, and it says something
worth knowing: **77 contacts need relocating in MNI space but only 33 in native space**
(Jaccard 0.31). The warped atlas is aligned to the participant's own anatomy, so fewer
contacts fall off grey matter — i.e. some of the MNI relocation is compensating for
template mismatch rather than for genuine electrode-to-cortex offset. Where the two
snapped positions can both be labelled, they land in different parcels for 25 of 929
contacts (2.7%).

**Nothing is overwritten.** `x/y/z` stay as recorded; `x_snap/y_snap/z_snap` hold the moved
position, with `displacement_mm`, `snap_method`, `snap_axis`, `label_before`, `label_after`.
`output/relocation_log.csv` lists only the moved contacts, and `run_manifest.json` records
the cap, step, radius, atlas paths and code version. Both label sets are carried forward —
`primary_label_raw` (unmoved) and `primary_label` — because reporting one alone overstates
coverage.

**Subdivision.** NMM gives one `Left MTG`; the analysis needs `aMTG`/`pMTG`. Parcels are
split at the centroid of **their own voxels in the atlas volume**, never at the centroid of
the contacts that land in them, so the boundary is patient-independent and reproducible from
the atlas file alone. Each contact carries its signed distance to the split plane. MTG, STG,
ITG, fusiform and parahippocampal gyrus are split; `--subdivision-axis pc1` is the
sensitivity analysis (the temporal gyri run ~28° below horizontal, which raw `y` ignores).

## Validation

The engine is checked against an implementation nobody here wrote. LeGUI computed
`ElecAtlasProbProj` in MATLAB as a 10 mm sphere query on the atlas warped into each
participant's native space. Re-computing it here reproduces it **exactly**:

```
contacts compared            : 1406
top-label agreement          : 1.0000 (1406/1406)
max |prob difference|   max  : 0.00e+00
label-set size mismatch      : 0
```

That covers affine handling, world-mm stencil construction, label lookup and the
normalisation convention in one test, which no hand-picked ground-truth coordinate can do.
`tests/` adds sphere invariants, ground-truth coordinates, subdivision partition exactness,
relocation collinearity and cap, join integrity, and the exclusion-list provenance check.

## Tissue type: grey vs not-grey

**The clinical call comes from the surgeons and epileptologists, not from LeGUI**, and it is
in the data as *presence vs absence*: a contact in `{PAT}_*channels.pkl` is grey; a localised
contact missing from it was hand-excluded. Verified against AA's preprocessing script, whose
`elecs2exclude` list is exactly the set of localised-but-absent contacts — asserted by a test
so the convention cannot drift.

`ElecTypeProj` is a threshold on SPM's segmentation and is **not** used for tissue type. It
disagrees with the clinical call on 282 of 942 kept contacts, for two reasons that must not
be pooled:

| | n | LeGUI Gray | White | Unknown |
|---|---|---|---|---|
| sEEG | 824 | 637 | 185 | 2 |
| ECoG | 118 | 23 | 0 | **95** |

For the ECoG grids the tissue call is *undefined*, not wrong — a subdural contact sits
outside the segmented volume. For sEEG the disagreement is real, and LeGUI's own segmentation
contradicts LeGUI's own atlas lookup on those contacts. Kept in
`output/tissue_discordance.csv` and coloured in `01_cohort_mni_tissue_discordance`.

A three-way white/reference/outside split is **not** recoverable: the exclusion lists are
flat and untyped, and only AA's is annotated.

## Output

| File | Contents |
|---|---|
| `contacts_labeled.csv` | one row per contact, keyed `(display_id, contact)` — the deliverable |
| `coverage.csv` | participants × ROI counts |
| `roi_summary.csv` | one row per ROI: participants, contacts, median confidence, flags |
| `relocation_log.csv` | **only** the contacts whose position was altered |
| `run_manifest.json` | every parameter needed to reproduce the run |
| `tissue_discordance.csv` | clinical vs LeGUI tissue call, split by modality |
| `concordance_*.csv` | atlas vs hand-assigned labels — **backstage only** |
| `crosscheck_legui.csv` | per-contact agreement with LeGUI's probabilities |
| `figures/00_cohort_mni_3view` | all 942 contacts on one translucent MNI brain, 3 views, **coloured by region** |
| `figures/01_cohort_mni_regions_facet` | one panel per named region — see "Colour" below |
| `figures/02_cohort_mni_by_participant` | the same coverage coloured by participant |
| `figures/03_cohort_mni_tissue_discordance` | the same, coloured by tissue-call agreement |
| `figures/patient_native/{display_id}_native` | per participant, own surface, native space |

Figures are `.png` and `.pdf` every time, and each writes the arrays it plotted to
`figures/source_data/*.csv`. Participant colours come from
`main/figures_for_paper/participants.json`; labels are `display_id` and initials never ship.
`patient_native/view_angles.csv` records the angle each figure used, so they regenerate
rather than being hand-tuned.

### How the brain is drawn

A real triangulated surface, shaded and translucent — the equivalent of
`ft_plot_mesh(m,'FaceAlpha',0.2); material dull; lighting gouraud; camlight`. The light is a
headlight (direction = view direction), the material is diffuse-only, and each panel draws
the back-facing shell, then the contacts, then the front-facing shell at α 0.2, so contacts
read as being *inside* the head.

The MNI surface is an isosurface of the **NMM atlas volume** with cerebellum and brainstem
removed, not a generic template: it is the same volume the labels come from, so it is in
exactly the coordinate space of the contacts and nothing is resampled. Borrowing fsaverage
would put the brain in MNI305 and the contacts in MNI152. Removing the cerebellum is not
cosmetic either — in the inferior view it would sit directly over the ventral-temporal
contacts, which is where the fusiform coverage is. Per-participant figures use that
participant's own `BrainSurfRaw`.

Each shell is composited **once, as an image**. Drawing ~36k translucent triangles directly
does not work: every interior edge is covered by two antialiased polygons, so alpha
composites twice there and the surface reads as a wireframe lattice. Rendering the shell
opaque offscreen and applying transparency to the resulting image removes that, and keeps
the PDFs at 0.2–0.9 MB.

### Colour, and what it does not achieve

Sixteen regions are named and pinned in `palette.py`; the other 34 labels are grey `other`.
The named set and its hues are **literals, not the top-16 by count** — colour has to follow
the region, not its rank, or adding AZ/EH later would silently repaint every figure already
produced. A test asserts the pinned set.

Nine hue families, grouped anatomically, with lighter = anterior within a family.

**The palette is not colourblind-safe, and the figure should not be read as if it were.** A
brain scatter is an all-pairs form — every colour is on screen at once — and `dataviz`'s
validator fails such a form past about three hues no matter how they are chosen. On the nine
base hues actually used:

```
[PASS] Lightness band     all 9 inside L 0.43–0.77
[PASS] Chroma floor       all 9 >= 0.1
[FAIL] CVD separation     worst all-pairs #008300↔#eb6834 ΔE 3.2 (protan) · tritan 5.8
[FAIL] Normal-vision      worst all-pairs #00b8d4↔#1baf7a ΔE 12.7
[WARN] Contrast vs surface  below 3:1 for 4 hues — relief required
```

Two candidate hues were dropped outright for failing the chroma floor (brown `#8c564b`,
mauve `#b07aa1` read as grey, which is reserved for `other`). What *is* controllable is
where the confusable hues land: green and orange sit on parietal and medial temporal, aqua
and cyan on superior temporal and frontal, so each bad pair is separated by most of a
hemisphere and position resolves what hue cannot. An earlier assignment had green on
fusiform beside orange on medial temporal — adjacent ventral structures, the worst case.

Note also that the figure draws **16 shades**, not 9 hues, and lightening a hue moves it
towards its neighbours as well as towards white. The standard light step turned crimson
into a pale pink almost identical to the insula's magenta — two *different* families
reading as one colour — so fusiform is lightened less (`_BLEND_OVERRIDE`). Expect to have
to check for that again if the family assignment changes.

The relief the method requires is shipped rather than claimed: the **facet figure**
(`01_cohort_mni_regions_facet`) shows one region per panel against grey, which is how a
reader actually resolves "where is pFus"; and the **table view** already exists as
`coverage.csv` / `roi_summary.csv`.

## Concordance with the hand labels — backstage

Not a result. It exists so a disagreement gets noticed, and to inform the still-open choice
of final ROI vocabulary. `concordance_agreement.csv` shows how concentrated each manual label
is in one atlas parcel:

- The catch-alls behave like catch-alls. `ant depth` (174 contacts) spreads over **17**
  atlas labels with only 18% in its modal one; `frontal` (173) over 15, modal 38%.
- The named ROIs hold up. `SPL` 92% in one parcel, `postcentral` 88%, `pFus` 71%, `IPL` 67%,
  `pITG` 62%, `aMTG` 60%.
- Worth a look before the vocabulary is fixed: manual `aPHG` lands modally in **fusiform**
  (64%), and `aSTG` modally in planum polare — the latter is containment rather than
  contradiction, the former may not be.

## Known limitations

- The shank axis is fitted in MNI space, where a physically straight electrode is very
  slightly curved because normalisation is nonlinear. Over ≤5 mm the residual is far below
  the 1.5 mm voxel; fitting in native space would need the deformation field for no real gain.
- Atlases fetched through nilearn (Schaefer, Yeo, Harvard-Oxford) are in FSL's MNI152,
  ~1–2 mm from the SPM space these coordinates live in. NMM/Anat/AnatMacro have no such
  offset. Not yet added; when they are, that offset is a stated limitation, not something to
  resample away.
- Relocation biases towards finding grey matter — that is its purpose. The defence is the
  displacement distribution and the raw/relocated pair, not a claim that the movement is small.
- `atlas_disagree` is a prompt to look, not a verdict: NMM and AnatMacro differ in granularity
  as well as in wording.

## Out of scope

Wiring these labels into `main/` (`_elec_to_region`, region knockout, figure regeneration);
choosing the final ROI vocabulary; AZ and EH.
