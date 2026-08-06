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
| `cli figures` | three cohort figures + per-participant native figures | yes (surfaces) |
| `cli repin` | recompute the named-region set (writes only with `--write`) | no |

`--radius` sets the assignment sphere (default 3 mm); `--subdivision-axis y|z|pc1` sets how
parcels are split anterior/posterior.

Tests: `conda run -n Speech python -m pytest tests/ -q` (105 tests; those needing the
share skip rather than fail when it is not mounted).

`cli repin [--write]` recomputes which regions get a colour — see "Colour" below.

## Cohort

**12 of 13 participants, 1050 surgeon-kept contacts, 1547 localised.** All left-hemisphere.

- **Three participants are deferred**, each `None` in `config.PATIENT_IMAGING` with the
  reason inline; adding any back is a one-line change plus a re-pin.
  - **AZ** — re-checked 2026-08-06. `AZ_Imaging/Registered` had been rebuilt the day before
    with `MR.nii`, `y_MR.nii`, `iy_MR.nii` and all five segmentations, but still has no
    `ChannelMap.mat`, `Electrodes.mat`, `Surfaces.mat` or `lw*.nii`. The normalisation
    re-ran; the electrode-assignment step did not.
  - **SE and PV** — LeGUI output is complete. What is missing is on the `main/` side: no
    `main/data/<PAT>/`, so no `*channels.pkl` and therefore no clinical grey/white call,
    and no `display_id` in `participants.json`, so nothing that could be labelled in a
    figure.
- **EH contributes 108 of its 111 channels.** `W16`, `W17` and `W18` are excluded: they are
  real recorded channels — present in `EH_picture_naming_df.pkl`'s `channel_names`,
  hand-labelled `IPL`, `clean=True` — but LeGUI's `W` shank stops at `W15` in *both*
  `ChannelMap.mat` and `Electrodes.mat`, so there is no coordinate to label them from.
  Localising them means assigning the distal `W` contacts in LeGUI.

Exclusions are listed by name in `config.EXCLUDED_CONTACTS` with a reason, and every
coverage report names them. The join check still raises for anything else missing — it
exists to stop analysis channels vanishing unnoticed, and a named exclusion is the opposite
of unnoticed.

### Regions excluded from the analysis

Four territories are set aside on anatomical grounds, taking the analysis set to
**948 contacts**:

| reason | regions | n |
|---|---|---|
| `sensorimotor` | precentral, postcentral, central operculum | 31 |
| `occipital` | lingual, middle/inferior/superior occipital, calcarine, cuneus | 29 |
| `auditory_belt` | planum polare, planum temporale, Heschl's | 29 |
| `basal_ganglia` | putamen, caudate, pallidum, accumbens, thalamus | 10 |

Only putamen currently has contacts in the basal-ganglia group; the rest are listed so a
future participant does not land in the analysis unnoticed. **Hippocampus and amygdala are
deliberately not in it** — they are deep grey matter that stays in, and a test asserts so.

**The auditory-belt exclusion is worth arguing rather than just doing.** It removes 29
contacts of auditory cortex from a speech paper. That is a defensible scope decision, but
it is the sort of thing a reviewer asks about, so the methods should say why.

These are **well-localised contacts set aside deliberately** — a different thing from the
EH channels above, which have no coordinate at all. They stay in `contacts_labeled.csv`
flagged `analysis_excluded` with an `exclusion_reason`, and are listed individually in
`excluded_regions.csv`; only the coverage tables and figures omit them. Matching ignores the
hemisphere prefix, so a future right-hemisphere participant needs no edit.

**`lingual gyrus` is the judgement call.** DK and NMM both place it in the occipital lobe,
but it is ventromedial and abuts fusiform, which this paper is about. It is 10 of the 29
occipital contacts (VB 4, LH 4, RB 2). Moving it out of `config.EXCLUDED_REGIONS` is a
one-line change. A test guards the other direction — fusiform and ITG can never be swept up
as occipital.

## What the pipeline does

```
extract → crosscheck → relocate → label → subdivide → report + figures
```

**Coordinates.** `ElecXYZMNIProj` from LeGUI (SPM12 normalisation, MNI152). Contacts join to
`main`'s `channel_name` exactly. Five of EM's channels (`L3`–`L7`, hand-labelled pSTG) have
no recorded-channel number and so do not exist in `ChannelMap.mat` at all; they are
recovered from the draw-order arrays in `Electrodes.mat`, with `channel` left as `<NA>`
because LeGUI holds no channel number for them.

**Atlas — and the space it is queried in.** NMM (Neuromorphometrics, 136 regions), but
**each participant is labelled in their own brain**: the volume is `lwNMM.nii`, the atlas
LeGUI warped into that participant's anatomy, queried at the recorded native coordinate.
Nothing is labelled from the MNI brain.

The reason is where the error goes. Electrode localisation from CT is roughly
millimetre-accurate; spatial normalisation is the larger error source. Warping the *atlas*
leaves the contact where it was measured; warping the *electrode* moves it. Measured on
this cohort:

| | MNI | native |
|---|---|---|
| no grey label at the **recorded** position | 90 | **36** |
| contacts needing relocation | 77 | **33** |
| still unassigned after relocation | 13 | **3** |
| parcel agreement where both assign | 904 / 929 = 97.3% | |

That first row is the argument: the warped atlas already sits on grey matter for 60% more
contacts, so much of the MNI relocation was compensating for template mismatch rather than
for electrode-to-cortex offset. Supporting points: LeGUI's own `ElecAtlasProj` is computed
this way, and the cross-check that reproduced it exactly *was* a native-space query, so this
is the validated path. Pooling across participants needs a common label **vocabulary**, not
a common coordinate space — `lwNMM` gives everyone the identical 136 labels.

MNI coordinates survive only to position the aggregate illustration figure.
`output/native_vs_mni_labels.csv` keeps the per-contact comparison as a validation artifact.

AnatMacro is queried alongside, also natively, as an independent second opinion.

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

**Relocation.** Some contacts get no grey-matter label where they sit. They are moved to the
nearest grey matter — sEEG **only along its own shank axis** (a depth electrode is a straight
line), ECoG by nearest voxel in 3-D (a grid has no shank). Capped at 5 mm; uncapped,
"nearest grey matter" always succeeds and manufactures coverage.

In native space that is **42 contacts (4.0% of kept)**, median displacement 2.0 mm, leaving
**3** unassignable — reported as `unassigned` rather than dropped. The MNI relocation is
still computed, purely so the comparison above can be regenerated; it moves 94.

Where both snapped positions can be labelled they land in different parcels for 33 of 1035
contacts (3.2%) — worth knowing because the per-participant figures draw the native position
while the palette colours by the native label, so the two agree by construction there.

**Nothing is overwritten.** `x/y/z` stay as recorded; `x_snap/y_snap/z_snap` hold the moved
position, with `displacement_mm`, `snap_method`, `snap_axis`, `label_before`, `label_after`.
`output/relocation_log.csv` lists only the moved contacts, and `run_manifest.json` records
the cap, step, radius, atlas paths and code version. Both label sets are carried forward —
`primary_label_raw` (unmoved) and `primary_label` — because reporting one alone overstates
coverage.

**Merging.** NMM is finer than the analysis needs in places — six separate orbital parcels,
three parts of the inferior frontal gyrus — and naming each one costs a hue the palette does
not have. `subdivide.MERGES` collapses them: `orbitofrontal`, `IFG`, `cingulate`,
`parahippocampal`, `insula`. A parcel is merged **or** subdivided, never both; merging runs
first, so a merged parcel never reaches the subdivision step. A test asserts the two sets
are disjoint.

Two entries in that map are worth reading twice. **`OrIFG` belongs to `IFG`, not
`orbitofrontal`**, despite reading as "orbital part of…" — it is the pars orbitalis of the
inferior frontal gyrus, and grouping it by name would have put 14 contacts in the wrong ROI.
And **`AOrG` and `MCgG` carry no contacts today** but are listed anyway, so a future
participant's contacts land in the right ROI rather than falling through to grey.

**Subdivision.** NMM gives one `Left MTG`; the analysis needs `aMTG`/`pMTG`. Parcels are
split at the centroid of **their own voxels**, never at the centroid of the contacts that
land in them — a contact-derived boundary would move whenever the cohort changed.

Since labelling is native, the split is computed from **each participant's own warped
parcel**. That is more faithful to the individual anatomy, and the consequence has to be
stated rather than glossed: `aMTG` denotes a slightly different division in each brain — the
same anatomical landmark expressed in each anatomy — so a cross-participant a/p contrast
rests on each participant's own centroid, not one shared plane. Every plane is written to
`output/subdivision_planes.csv` so the boundary actually used is checkable.

Each contact carries its signed distance to that plane. MTG, STG, ITG, fusiform and
parahippocampal gyrus are split; `--subdivision-axis pc1` is the sensitivity analysis (the
temporal gyri run obliquely, which raw `y` ignores).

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
| `subdivision_planes.csv` | **the a/p split plane used for each participant** |
| `relocation_log.csv` | **only** the contacts whose position was altered |
| `run_manifest.json` | every parameter needed to reproduce the run |
| `tissue_discordance.csv` | clinical vs LeGUI tissue call, split by modality |
| `native_vs_mni_labels.csv` | per-contact native-vs-MNI comparison — validation only |
| `concordance_*.csv` | atlas vs hand-assigned labels — **backstage only** |
| `crosscheck_legui.csv` | per-contact agreement with LeGUI's probabilities |
| `usage_summary.csv` | **how every localised contact is classified**, per participant |
| `figures/00_cohort_used` | the contacts the analysis uses, **coloured by region** |
| `figures/01_cohort_unused` | the ones it does not, **coloured by why** |
| `figures/02_cohort_all` | everything — analysis by region, the rest grey |
| `figures/03_cohort_regions_facet` | one panel per named region — see "Colour" below |
| `figures/04_cohort_by_participant` | the same coverage coloured by participant |
| `figures/05_cohort_tissue_discordance` | coloured by tissue-call agreement |
| `figures/patient_native/{display_id}_native` | per participant, **every** contact, native space |

### What "used" means — one taxonomy, four states

Computed once in `label.py` as a `usage` column and consumed by every table and figure, so
a coverage count and a figure can never disagree about which contacts are in. Precedence:

1. `clinical_white_matter` — not `surgeon_kept`; the surgeons' own call, which stands
   whatever the atlas later says
2. `no_grey_label` — no grey matter within the relocation cap, i.e. the atlas reporting
   white matter
3. `excluded_region` — one of the four territories above
4. `analysis` — everything else

`01_cohort_unused` colours by *which* of the first three, because "this shank was clinically
excluded" and "this contact is in occipital cortex we chose to drop" are different facts and
one flat grey hides which is which. The per-participant panels draw **every** localised
contact, region-coloured if used and grey if not — an electrode in white matter is still
part of what was implanted, and a panel that hides it misrepresents the coverage.

Per-participant panels put **anterior on the left**. The viewing angle is still chosen by
search — maximising contact separation — but only among views where the image's horizontal
axis is predominantly anterior-posterior and the camera sits on the left. The image is never
mirrored to achieve that: negating the right vector flips the basis handedness, which is the
same as viewing the brain from the other side and would show the wrong hemisphere. Chosen
angles are recorded in `patient_native/view_angles.csv`.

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
the PDFs small.

**Opacity follows path length, not a constant.** A ray hitting the surface head-on crosses
one shell thickness; one grazing the silhouette crosses many, so Beer–Lambert gives

```
alpha = 1 − (1 − a₀) ** (1 / |n·v|)
```

≈ 0.13 face-on and ≈ 0.47 at the rim. The shell is thin exactly where you are looking
through it, so contacts stay legible, and dense at the edge, which is what makes it read as
solid. A constant alpha gives neither — raise it and the interior disappears, lower it and
the brain stops having a shape. Implementing it needs a second offscreen pass carrying
`|n·v|` as a greyscale image, because a per-polygon alpha would reintroduce the
double-blending the single composite exists to avoid.

Shading is a headlight plus a weaker fill offset up and to the left, with a low ambient
floor, so the gradient across the surface describes curvature rather than reading as a flat
disc. Still diffuse-only — `material dull`, no specular.

### Colour, and what it does not achieve

The named regions live in **`region_palette.json`**; everything else is grey `other`. The
set is read from that file, never recomputed from contact counts at render time — colour has
to follow the region, not its rank, or adding a participant would silently repaint every
figure already produced.

Because the cohort is still growing, re-pinning is a command rather than a hand-edit:

```bash
python -m electrode_labeling.cli repin           # show what would change
python -m electrode_labeling.cli repin --write   # actually pin it
```

What keeps that safe to repeat: **families are fixed in code, membership is data.** A region
entering the named set joins its anatomical family and takes that family's hue, so a
surviving region never changes hue; only its shade can shift if the family gains a member,
and `repin` reports exactly that. A region with no entry in `palette.LABEL_FAMILY` cannot be
named — `repin` warns instead of inventing a family.

Nine hue families, grouped anatomically, with lighter = anterior within a family.

**The palette is not colourblind-safe, and the figure should not be read as if it were.** A
brain scatter is an all-pairs form — every colour is on screen at once — and `dataviz`'s
validator fails such a form past about three hues no matter how they are chosen. On the ten
base hues actually used:

```
[PASS] Lightness band     all 9 inside L 0.43–0.77
[PASS] Chroma floor       all 9 >= 0.1
[PASS] Lightness band     all 10 inside L 0.43–0.77
[PASS] Chroma floor       all 10 >= 0.1
[FAIL] CVD separation     worst all-pairs #eb6834↔#008300 ΔE 3.2 (protan) · tritan 5.8
[FAIL] Normal-vision      worst all-pairs #00b8d4↔#1baf7a ΔE 12.7
[WARN] Contrast vs surface  below 3:1 for 4 hues — relief required
```

Two candidate hues were dropped outright for failing the chroma floor (brown `#8c564b`,
mauve `#b07aa1` read as grey, which is reserved for `other`). What *is* controllable is
where the confusable hues land: green and orange sit on parietal and medial temporal, aqua
and cyan on superior temporal and frontal, so each bad pair is separated by most of a
hemisphere and position resolves what hue cannot. An earlier assignment had green on
fusiform beside orange on medial temporal — adjacent ventral structures, the worst case.

The cingulate hue was picked by testing candidates against the validator rather than by
eye. A purple `#7b3fd4` became the new worst normal-vision pair (ΔE 11.2 against the ITG
violet); `#9b30b5` introduces no new worst pair at all, leaving the pre-existing constraints
binding. A sienna `#a0522d` looked plausible and would have been a deutan ΔE of **1.4**
against green.

Note also that the figure draws **23 shades**, not 10 hues, and lightening a hue moves it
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
