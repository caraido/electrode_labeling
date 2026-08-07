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
| `cli dk` | the Desikan–Killiany surface comparison — **secondary** | no (network once) |
| `cli figures` | cohort figures + per-participant native figures, both palettes | yes (surfaces) |
| `cli repin [--scheme dk]` | recompute the named-region set (writes only with `--write`) | no |

`--radius` sets the assignment sphere (default 3 mm); `--subdivision-axis y|z|pc1` sets how
parcels are split anterior/posterior.

`cli dk` is the only stage that reaches the network. It caches four fsaverage files
(~8.7 MB) from TemplateFlow under `atlases/fsaverage/` and verifies their SHA-256 against
hashes pinned in `surface.py`; after the first run it is offline.

Tests: `conda run -n Speech python -m pytest tests/ -q` (147 tests; those needing the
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
**847 contacts**:

| reason | regions | n |
|---|---|---|
| `subcortical` | hippocampus, amygdala, putamen, caudate, pallidum, accumbens, thalamus, basal forebrain | 111 |
| `sensorimotor` | precentral, postcentral, central operculum | 31 |
| `occipital` | lingual, middle/inferior/superior occipital, calcarine, cuneus | 29 |
| `auditory_belt` | planum polare, planum temporale, Heschl's | 29 |

Only hippocampus (72), amygdala (29) and putamen (10) carry contacts in the subcortical
group; the rest are listed so a future participant does not land in the analysis unnoticed.

**`subcortical` is the newest and largest of the four, and it changed the cohort.**
Hippocampus and amygdala were in the analysis until the DK surface comparison was added.
They leave because `aparc` is a *surface* parcellation and has no parcel for either — they
live in FreeSurfer's volumetric `aseg` — so keeping them would mean comparing two atlases on
a set only one of them can represent. What remains is entirely cortical, which is what makes
the NMM/DK comparison run over an identical set of contacts rather than a subset.

Entorhinal, parahippocampal and insula **stay**: all three are cortex, all three have DK
surface parcels. Note also that these structures remain *grey matter* for the assignment
rule — `config.NON_GRAY` does not list them, so a contact in hippocampus is still labelled
hippocampus rather than falling through to `unassigned` and being relocated somewhere it is
not. Grey-ness and inclusion are separate decisions recorded in separate places.

**The auditory-belt exclusion is worth arguing rather than just doing.** It removes 29
contacts of auditory cortex from a speech paper. That is a defensible scope decision, but
it is the sort of thing a reviewer asks about, so the methods should say why.

These are **well-localised contacts set aside deliberately** — a different thing from the
EH channels above, which have no coordinate at all. They stay in `nmm/contacts_labeled.csv`
flagged `analysis_excluded` with an `exclusion_reason`, and are listed individually in
`nmm/excluded_regions.csv`; only the coverage tables and figures omit them. Matching ignores the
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
| contacts needing relocation | 94 | **42** |
| still unassigned after relocation | 13 | **3** |
| parcel agreement where both assign | 1002 / 1035 = 96.8% | |

That first row is the argument: the warped atlas already sits on grey matter for 60% more
contacts, so much of the MNI relocation was compensating for template mismatch rather than
for electrode-to-cortex offset. Supporting points: LeGUI's own `ElecAtlasProj` is computed
this way, and the cross-check that reproduced it exactly *was* a native-space query, so this
is the validated path. Pooling across participants needs a common label **vocabulary**, not
a common coordinate space — `lwNMM` gives everyone the identical 136 labels.

MNI coordinates survive only to position the aggregate illustration figure.
`output/nmm/native_vs_mni_labels.csv` keeps the per-contact comparison as a validation artifact.

AnatMacro is queried alongside, also natively, as an independent second opinion.

**Assignment.** Highest-occupancy grey-matter label within a 3 mm sphere. The sphere rather
than the centre voxel because a depth contact often sits just off a gyral bank; the
unmodified point label is kept alongside. `primary_prob` is the winner's share *of the grey
matter in range*, not of the whole sphere — the latter would score a contact sitting cleanly
in one gyrus at ~0.4 merely because the rest of its sphere is white matter.

Grey matter here includes hippocampus, amygdala and the deep nuclei: they are recording
targets in this cohort (~111 contacts), so the test is exclusion-based, not a cortical
whitelist. They are dropped later, by `EXCLUDED_REGIONS["subcortical"]`, not here — see
above for why the two decisions are kept apart.

The 3 mm radius is a free parameter, so `radius_sensitivity.csv` reports what moving it
does rather than leaving it asserted: **97.0%** of kept contacts keep the same label at
5 mm, **88.7%** at 10 mm.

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
`output/nmm/relocation_log.csv` lists only the moved contacts, and `run_manifest.json` records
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
`output/nmm/subdivision_planes.csv` so the boundary actually used is checkable.

Each contact carries its signed distance to that plane. MTG, STG, ITG, fusiform and
parahippocampal gyrus are split; `--subdivision-axis pc1` is the sensitivity analysis (the
temporal gyri run obliquely, which raw `y` ignores).

## Desikan–Killiany on the fsaverage surface — a second opinion, not a second primary

`cli dk` adds a `dk_*` column family beside the NMM ones. **Nothing downstream of `label`
depends on it.** `usage` stays NMM-defined, so the DK figures recolour exactly the contacts
the NMM figures draw — which is what makes them comparable: a contact NMM calls MFG and DK
calls precentral shows up as a colour change between two figures over the same dots, not as
a different denominator.

Why add it at all: DK is the vocabulary most iEEG papers report in, and a parcellation
computed a *different way* — on a folded surface rather than in a volume — is a stronger
check on the primary labels than a second volumetric atlas would be.

**Three things make this path weaker than the primary one, and all three are load-bearing.**

1. **It is template-based.** `aparc.annot` lives on `fsaverage`, so every contact is
   labelled against one average brain. A participant-specific DK needs a full FreeSurfer
   reconstruction each (~10 h); LeGUI runs SPM and produces no surfaces. DK therefore cannot
   become primary here even in principle.
2. **It needs a coordinate transform.** fsaverage is MNI305; our coordinates are MNI152.
3. **There is no outside cross-check** — see below.

### The transform, and the one the source proposal had wrong

The proposal this was built from applied `icbm_spm2tal`. That maps MNI152 → **Talairach**,
and MNI305 was constructed to *approximate* Talairach — which is precisely why the Brett and
Lancaster transforms exist. Applying one and then looking up in MNI305 adds several
millimetres rather than removing any. The transform used here is FreeSurfer's published
MNI152↔MNI305 affine, and both directions are asserted to be inverses in a test.

Measured on this cohort the shift is **2.21 mm median, 2.61 mm p90** — the right order for
MNI152↔MNI305, and unmistakably not a Talairach correction.

The residual that is **not** corrected: that affine relates *FSL's* MNI152 to MNI305, and
these coordinates are in *SPM's* MNI152 (IXI549), ~1–2 mm away. Stated, not resampled away.

### What stands in for the cross-check

The NMM path reproduces LeGUI's own MATLAB `ElecAtlasProbProj` exactly, 1547/1547. Nothing
outside this project has ever computed DK labels for these electrodes, so no equivalent
exists. What is asserted instead — `transform_check()`, run at the start of every `cli dk`
and failing the stage if it does not hold — pushes all 163 842 fsaverage pial vertices
through each candidate direction and counts how many land inside NMM's cortical ribbon:

```
in NMM grey, identity (no transform)   0.8537
in NMM grey, MNI305 -> MNI152          0.8808     <- the direction that fits
in NMM grey, MNI152 -> MNI305          0.7326
```

163k points give this the power the 1050 contacts do not: contact-to-pial distance is
~2.5 mm median while the two candidate directions differ by only ~4.4 mm, so the obvious
test on the contacts themselves **cannot** separate them, and reporting that it "confirmed"
the direction would be overclaiming. Note also that this validates the *transform*, not the
labelling. The two labellings are not equally verified and should not be presented as if
they were.

### Assignment, and the millimetres that qualify it

Same rule as the volumetric one — argmax over cortical vertices within a 3 mm sphere, share
recorded. Two differences worth stating:

- A contact inside a gyrus is often further than 3 mm from the *pial* surface, because the
  pial mesh is the outer boundary of the ribbon and the contact sits in it. 374 of the 847
  analysis contacts have an empty 3 mm sphere. Rather than fall back to one nearest vertex,
  the sphere keeps its width and is **recentred** on the nearest cortex (`d + r`);
  `dk_method` records which happened. Past 10 mm there is no label at all — uncapped,
  "nearest cortex" always succeeds, and since the insula is the deepest cortical sheet in
  the brain a deep white-matter contact would be labelled insula from 15–20 mm away.
- `dk_prob` is a **vertex-count** fraction on a mesh whose density varies with folding.
  `primary_prob` is a voxel-count fraction on a uniform grid. Not the same quantity; do not
  compare them as numbers.

Three distances are written per contact because they are the only quantitative handle on
error this method offers: `dk_dist_to_surface_mm` (median 2.59, p90 5.90, max 9.38 — 147 of
847 are more than 5 mm out and flagged, 0 exceed the cap), `dk_boundary_margin_mm` (how far
the contact would have to move before its label changed), and `dk_transform_mm`.

### Vocabulary

`surface.DK_MERGES` lands DK on essentially NMM's ROI list: `orbitofrontal`, `IFG`,
`middlefrontal`, `cingulate`. The same four gyri are split anterior/posterior with the same
names (`aMTG`…`pFus`), through the same `subdivide.build()` — which now takes a **point
cloud**, so voxels serve the volume and vertices serve the surface with no second copy of
the geometry.

**`inferiorparietal` is a trap, and it caught this project once.** Classically the inferior
parietal lobule *is* supramarginal + angular — but DK carves supramarginal out as its own
parcel, and what keeps the name `inferiorparietal` is disjoint from it (0 shared vertices)
with a centroid 28 mm further posterior: (−40, **−66**, 30) against (−51, −38, 34) in
MNI152. It is essentially the angular gyrus. Encoding the classical containment made
`agrees()` asymmetric — an NMM-supramarginal contact that DK called `inferiorparietal`
scored as agreement, while the mirror-image crossing scored as disagreement. Both atlases
draw an SMG/angular boundary; they just draw it in different places, so a crossing is a real
boundary disagreement of the same kind as aMTG/pMTG. Fixed, and
`surface.DK_MAY_SHARE` now lists every pair of DK ROIs allowed to resolve to the same
structure, each with its reason, with a test rejecting any undeclared sharing.

Two contacts changed verdict, in opposite directions, so the headline agreement was unmoved: NUEx045 `W11` (NMM supramarginal / DK inferiorparietal) went agree → disagree,
and NUEx047 `S3` (NMM parahippocampal / DK entorhinal) went disagree → agree, since
entorhinal cortex genuinely sits *on* the parahippocampal gyrus and that containment was
only being scored in one direction.

**The two a/p splits are not the same construction.** NMM's plane is the centroid of that
*participant's own* warped parcel; DK's is the centroid on fsaverage, one plane for the whole
cohort. `aMTG` therefore does not mean quite the same thing in the two label sets, and any
a/p comparison across them has to carry that. `dk/subdivision_planes.csv` writes DK's planes
out the way `subdivision_planes.csv` does for NMM — but the two tables are **not directly
comparable**: NMM's centroids are in each participant's *native* coordinates and DK's are in
MNI305, so they are not quantities of the same kind. What is comparable is the contacts.

`nmm_vs_dk_anterior_posterior.csv` measures that, restricted to contacts both atlases put in
the *same gyrus* so the split is separated from the parcel disagreement:

| gyrus | n | same side | NMM anterior → DK posterior | reverse |
|---|---|---|---|---|
| MTG | 162 | 148 (91%) | 14 | 0 |
| STG | 58 | 37 (**64%**) | 21 | 0 |
| ITG | 62 | 61 (98%) | 0 | 1 |
| Fus | 57 | 51 (89%) | 0 | 6 |
| **all** | **339** | **297 (88%)** | 35 | 7 |

**STG is the outlier, and it is a vocabulary difference rather than a plane defect.** DK's
`superiortemporal` absorbs NMM's auditory belt — 22 of the 29 contacts NMM calls planum
polare, planum temporale or Heschl's are DK `superiortemporal` — so the two parcels are not
the same cortex. DK's is longer and reaches further anterior (its vertices span y −53.8 to
+19.7 in MNI305), which pushes its centroid plane anterior of NMM's, and the disagreement
is entirely one-directional as that predicts: 21 NMM-anterior contacts become DK-posterior
and none go the other way.

Treat 88% as a **floor on how far an a/p label transfers between the two label sets**, not
as a defect in either.

**`pSTS` is kept separate**, not folded into either neighbour. FreeSurfer calls this parcel
`bankssts` — the banks of the superior temporal sulcus — which is a file-format name rather
than one anybody says out loud, so the analysis vocabulary renames it `pSTS` through the
same one-member merge `parahippocampal` already uses. **`dk_parcel` keeps `bankssts`**: that
column is the published atlas's own word and has to stay checkable against it.

It is DK's one *sulcal* parcel — every other one is gyral — and it is small: 2137 fsaverage
vertices, 1.4% of the cortical surface, centroid about (−54, −44, +7) in MNI152. NMM has no
counterpart, because in a gyral scheme the STS *is* the STG/MTG boundary. It is therefore
scored as compatible with **both**, since calling it a disagreement with either would count
a difference between the atlases as an error in a label — and the data says that is the
right call: of the 19 contacts (7 of 12 participants), NMM calls **11 pMTG and 8 pSTG**, a
near-even split straight down the sulcus.

Worth knowing before using it as an ROI: `bankssts` has a reputation as one of DK's less
reliable parcels — defined by convention along a sulcus whose posterior extent varies
between people. That is recollection, not something verified against the literature here.

### What the comparison says

Over the 847-contact analysis set: **709 of 840 comparable contacts name the same structure
(84.4%)**. The remaining 7 pairs are not comparable — one atlas has no counterpart for the
other's parcel — and are reported as their own state rather than folded into "disagree".

**Where the 131 disagreements come from.** 108 of 131 stay within a lobe, so this is mostly
boundary placement rather than gross mislocalisation:

| NMM says | DK says | n | what it is |
|---|---|---|---|
| temporal pole | aMTG 19, aITG 9, entorhinal 5, aFus 4, aSTG 1 | **38** | DK's `temporalpole` is tiny |
| aMTG / pMTG | aITG 10, pITG 9, aSTG 7, pSTG 2 | 28 | STS and ITS boundary placement |
| entorhinal | insula 6 | 6 | deep contacts, nearest cortex is insula |
| angular | supramarginal 6, pMTG 2 | 8 | the IPL boundary (see above) |
| superior frontal | middlefrontal 7, precentral 1 | 8 | superior frontal sulcus placement |
| everything else | — | 43 | scattered, ≤4 each |

**One label produces 29% of all disagreements.** DK's `temporalpole` is 839 vertices
spanning y = +1.4 to +20.8; NMM's TMP reaches much further back, so 38 NMM-temporal-pole
contacts land in DK's anterior MTG/ITG/entorhinal/fusiform instead. That is a vocabulary
difference between the atlases, not a localisation error — but it means "temporal pole" is
the ROI where the two label sets are least interchangeable, and any claim resting on it
should say which atlas defined it.

The disagreeing contacts are also measurably worse-supported: median DK vote 0.75 against
1.00 for agreeing contacts, 26.7% more than 5 mm from the pial surface against 15.8%, and
50.4% needed the sphere grown to reach cortex against 43.3%. Per participant the rate runs
11.6%–20.0%, with no participant standing out as an outlier — consistent with a boundary
effect rather than a bad registration in one brain.

Disagreement is a boundary effect more than a scatter: median distance to the nearest DK
parcel boundary is **4.72 mm among disagreeing contacts against 6.18 mm among agreeing**.
It is also worse where the surface assumption is weakest — 86.1% agreement for the 693
contacts within 5 mm of the pial surface, 76.2% for the 147 beyond it.

`three_condition_labels.csv` separates space from atlas: native NMM, MNI NMM (94.5%
structure agreement with native over the analysis set — the space effect alone), DK surface
(83.8%). Without the middle rung, "NMM-native vs DK-surface" confounds atlas, representation
and coordinate space at once. Note that 94.5% and the 96.8% in the table above are different
measurements — the former is canonical-structure agreement over the 847 analysis contacts,
the latter exact-parcel agreement over all 1035 comparable surgeon-kept contacts.

**The worst individual failure mode is worth naming.** Six contacts NMM calls entorhinal
are DK `insula`. They sit a median 1.7 mm from the pial surface with a median boundary
margin of 2.2 mm — right at the template's insula/medial-temporal transition rather than
pulled in from far away, but wrong. This is the residual of the problem `DK_MAX_DIST_MM`
exists to bound: the insula is the deepest cortical sheet in the brain, so it is what a
deep medial contact finds first.

### A bug worth recording, because it had no symptom

FreeSurfer writes `-1` for a vertex with no label, and **8.5% of fsaverage vertices carry
it** — the medial wall. That is *not* the annotation table's `unknown` row, which never
occurs in the data at all. Reading the annotation positionally therefore resolved every one
of those 13 887 vertices to `names[-1]`, the last row of the table: **`insula`**.

Nothing looked wrong. Every contact still got a label, every count stayed plausible, and
the insula is genuinely a place electrodes go. It mattered because the insula is the deepest
cortical sheet in the brain, so the invented vertices sat exactly where a deep contact looks
for its nearest cortex. Fixing it moved agreement 83.1% → 83.8%, DK insula 68 → 61 contacts,
and entorhinal-called-insula 9 → 6.

`tests/test_surface.py::test_unlabelled_vertices_are_not_silently_given_a_parcel` reads the
raw file and asserts the mapping directly, because there is no downstream symptom to assert
on.

## Validation

The engine is checked against an implementation nobody here wrote. LeGUI computed
`ElecAtlasProbProj` in MATLAB as a 10 mm sphere query on the atlas warped into each
participant's native space. Re-computing it here reproduces it **exactly**:

```
contacts compared            : 1547
top-label agreement          : 1.0000 (1547/1547)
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
disagrees with the clinical call on 306 of 1050 kept contacts, for two reasons that must not
be pooled:

| | n | LeGUI Gray | White | Unknown |
|---|---|---|---|---|
| sEEG | 932 | 721 | 206 | 5 |
| ECoG | 118 | 23 | 0 | **95** |

For the ECoG grids the tissue call is *undefined*, not wrong — a subdural contact sits
outside the segmented volume. For sEEG the disagreement is real, and LeGUI's own segmentation
contradicts LeGUI's own atlas lookup on those contacts. Kept in
`output/nmm/tissue_discordance.csv` and coloured in `figures/nmm/05_cohort_tissue_discordance`.

A three-way white/reference/outside split is **not** recoverable: the exclusion lists are
flat and untyped, and only AA's is annotated.

## Output

**Laid out by atlas**, tables and figures alike. The rule is one line: *anything whose
content would change if you changed the atlas lives in that atlas's directory*. Anything
about the cohort, the run or the staged data stays at the top, and a **comparison** between
two atlases belongs to neither, so it stays at the top too.

Names inside an atlas directory carry no atlas prefix, since the directory already does —
`nmm/subdivision_planes.csv` and `dk/subdivision_planes.csv` are counterparts, and
`figures/nmm/00_cohort_used.png` and `figures/dk/00_cohort_used.png` are the same figure
twice. `config.output_dir(atlas)` and `config.figures_dir(atlas)` are the only places a path
is built, so adding Destrieux later means a directory, not a rename.

```
output/
├── cohort.txt, run_manifest.json, contacts_*.parquet, _run.log
├── nmm_vs_dk_crosstab.csv, nmm_vs_dk_anterior_posterior.csv,
│   nmm_vs_dk_agreement.txt, three_condition_labels.csv       ← cross-atlas
├── nmm/        the primary labels and everything derived from them
├── dk/         the Desikan–Killiany surface comparison
└── figures/
    ├── 06_nmm_vs_dk_agreement.{png,pdf}                      ← cross-atlas
    ├── nmm/    00–05, patient_native/, source_data/
    └── dk/     00–04, patient_native/, source_data/
```

`cohort.txt` is at the top because it describes the participants, not the parcellation.
`crosscheck_legui.csv` is in `nmm/` because LeGUI computed its numbers on NMM.
`05_cohort_tissue_discordance` is in `figures/nmm/` because both `analysis_set` and
`legui_type` come from the NMM path; it has no DK counterpart.

| File | Contents |
|---|---|
| `cohort.txt` | the N-and-exclusions sentence every report needs |
| `run_manifest.json` | every parameter needed to reproduce the run, both atlases |
| `nmm/contacts_labeled.csv` | one row per contact, keyed `(display_id, contact)` — the deliverable |
| `nmm/coverage.csv` | participants × ROI counts |
| `nmm/roi_summary.csv` | one row per ROI: participants, contacts, median confidence, flags |
| `nmm/subdivision_planes.csv` | **the a/p split plane used for each participant** |
| `nmm/relocation_log.csv` | **only** the contacts whose position was altered |
| `nmm/tissue_discordance.csv` | clinical vs LeGUI tissue call, split by modality |
| `nmm/native_vs_mni_labels.csv` | per-contact native-vs-MNI comparison — validation only |
| `nmm/concordance_*.csv` | atlas vs hand-assigned labels — **backstage only** |
| `nmm/crosscheck_legui.csv` | per-contact agreement with LeGUI's probabilities |
| `nmm/usage_summary.csv` | **how every localised contact is classified**, per participant |
| `nmm/radius_sensitivity.csv` | the primary label at 3, 5 and 10 mm |
| `dk/surface_labels.csv` | per contact: DK label, the three mm quantities, agreement flags |
| `dk/summary.csv` | one row per DK ROI, with median surface distance and boundary margin |
| `dk/subdivision_planes.csv` | DK's a/p planes — **one row per parcel**, not per participant |
| `nmm_vs_dk_crosstab.csv` | NMM ROI × DK ROI counts — how the vocabularies map onto each other |
| `nmm_vs_dk_anterior_posterior.csv` | does the a/p split transfer, per gyrus |
| `nmm_vs_dk_agreement.txt` | the agreement paragraph, regenerated every run |
| `three_condition_labels.csv` | native NMM / MNI NMM / DK, so space and atlas are separable |
| `figures/nmm/00_cohort_used` | the contacts the analysis uses, **coloured by region** |
| `figures/nmm/01_cohort_unused` | the ones it does not, **coloured by why** |
| `figures/nmm/02_cohort_all` | everything — analysis by region, the rest grey |
| `figures/nmm/03_cohort_regions_facet` | one panel per named region — see "Colour" below |
| `figures/nmm/04_cohort_by_participant` | the same coverage coloured by participant |
| `figures/nmm/05_cohort_tissue_discordance` | coloured by tissue-call agreement |
| `figures/06_nmm_vs_dk_agreement` | **where the two atlases agree**, plus the boundary-margin histogram |
| `figures/dk/00`–`04` | the same five label figures, coloured by the DK label |
| `figures/{nmm,dk}/patient_native/{display_id}_native` | per participant, **every** contact, native space — same angle in both |

Two of the five DK cohort figures are **identical to their NMM counterparts by
construction**, and say so on the figure: `01_cohort_unused` colours by `usage`, which is
NMM-defined, and `04_cohort_by_participant` colours by participant. They are emitted anyway
so `figures/dk/` is a complete set, and their source-data CSVs do carry the DK label.
`05_cohort_tissue_discordance` has no label colour at all and so has no DK counterpart.

### What "used" means — one taxonomy, four states

Computed once in `label.py` as a `usage` column and consumed by every table and figure, so
a coverage count and a figure can never disagree about which contacts are in. Precedence:

1. `clinical_white_matter` — not `surgeon_kept`; the surgeons' own call, which stands
   whatever the atlas later says
2. `no_grey_label` — no grey matter within the relocation cap, i.e. the atlas reporting
   white matter
3. `excluded_region` — one of the four territories above
4. `analysis` — everything else

Current run: **847 analysis, 497 clinical white matter, 200 excluded region, 3 no grey
label — 1547 localised.**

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

The named regions live in **`region_palette.json`** (and `region_palette_dk.json` for the
surface labels); everything else is grey `other`. The set is read from that file, never
recomputed from contact counts at render time — colour has to follow the region, not its
rank, or adding a participant would silently repaint every figure already produced.

Because the cohort is still growing, re-pinning is a command rather than a hand-edit:

```bash
python -m electrode_labeling.cli repin                     # show what would change
python -m electrode_labeling.cli repin --write             # actually pin it
python -m electrode_labeling.cli repin --scheme dk --write # and the DK palette
```

**`FAMILY_HUES` is shared between the two schemes**, which is the point: a region drawn blue
in the NMM figure is blue in the DK figure, so the two read side by side. Only which label
strings belong to which family differs, because the atlases spell and carve things
differently (`Left MFG middle frontal gyrus` against `middlefrontal`). Shades are *not*
guaranteed to match — the ladder re-spreads with family size, so DK's three-member
superior-temporal family (aSTG, pSTG, pSTS) lightens differently from NMM's two-member
one. That is the same behaviour a re-pin already has within a scheme.

What keeps that safe to repeat: **families are fixed in code, membership is data.** A region
entering the named set joins its anatomical family and takes that family's hue, so a
surviving region never changes hue; only its shade can shift if the family gains a member,
and `repin` reports exactly that. A region with no entry in `palette.LABEL_FAMILY` cannot be
named — `repin` warns instead of inventing a family.

Twelve hue families, grouped anatomically, with lighter = anterior within a family. Both
schemes use the same twelve.

#### What actually limits the palette — measured, not assumed

A brain scatter is an all-pairs form: every colour is on screen at once, and no 22-category
palette is colourblind-safe. But the colourblind constraint is **not** what bounds the
normal-vision separation, and the intuitive answer is wrong, so the measurement is recorded.
CIEDE2000 over the pinned colours (ΔE ≈ 2.3 is roughly a just-noticeable difference):

| palette | worst ΔE | protan |
|---|---|---|
| four-member `frontal` and `parietal` families | 4.11 | 2.86 |
| same, colourblind constraint dropped, LCh shade ladder | 5.01 | 1.59 |
| same + red added as an eleventh *hue* | 4.57 | 0.52 |
| **families capped at two/three (current)** | **7.84** DK · **9.15** NMM | **3.41** |
| 22 colours chosen purely for separation, no families | 16.95 | 0.69 |
| theoretical ceiling for 22 colours | ~19.2 | — |

Three things follow.

- **Dropping the colourblind constraint buys almost nothing** — about one ΔE — while costing
  protan viewers most of what they had. The hue assignment was always a *mitigation* (put
  confusable pairs far apart on the brain), never a sacrifice of normal-vision separation.
- **Red does not help as an extra hue.** It is perceptually adjacent to the parietal orange
  already in use, so adding it to the four-member families made things *worse* (4.57). It
  pays its way only once it carries a family of its own — which is what it now does.
- **The real bound was members per family.** With four members, all four of the palette's
  worst pairs sat inside `frontal` or `parietal`. Splitting each into a ventral and a dorsal
  family took the worst pair from 4.11 to 7.84 and *improved* protan from 2.86 to 3.41,
  because the gain comes from lightness spread rather than from hue.

Real headroom remains — 7.84 against a ceiling of ~19 — but claiming it means giving up
hue = anatomy, which is what lets a reader parse the figure without the legend. That is a
deliberate trade. A test pins the current separation so a future re-pin cannot give it back
silently, and another caps any family at three members.

**Region uses hue; QC uses lightness.** With twelve chromatic families there is no hue left
for a QC figure to borrow — red used to mean "set aside" in three of them and now means
dorsal frontal in the coverage figures, which a reader sees side by side. So
`01_cohort_unused`, `05_cohort_tissue_discordance` and `06_nmm_vs_dk_agreement` are now
achromatic ramps, which incidentally makes them the only figures here that *are* genuinely
colourblind-safe. A test asserts no region colour comes within ΔE 8 of a QC one.

Where the confusable hues land still matters and is still controlled: green and orange sit
on parietal and medial temporal, aqua and cyan on superior temporal and frontal, so each bad
pair is separated by most of a hemisphere and position resolves what hue cannot. An earlier
assignment had green on fusiform beside orange on medial temporal — adjacent ventral
structures, the worst case.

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
(`03_cohort_regions_facet`, and its DK twin) shows one region per panel against grey, which is how a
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
- **The DK path has no outside cross-check**, unlike the NMM path. Its validation rests on
  the transform-direction check, ground-truth coordinates and internal consistency. The two
  labellings are not equally verified.
- DK's a/p split is one plane on fsaverage for the whole cohort; NMM's is per participant.
  `aMTG` does not mean quite the same thing in the two label sets.
- The FreeSurfer MNI152↔MNI305 affine was fitted for FSL's MNI152; these coordinates are in
  SPM's. The ~1–2 mm residual is uncorrected.
- The DK query uses the **pial** surface. White, pial and midthickness share vertex indices,
  so the parcel field is identical on all three; only `dk_dist_to_surface_mm` would change,
  by roughly half a cortical thickness.
- The palette now draws five green-ish shades (aSTG, pSTG, pSTS, entorhinal,
  parahippocampal) in the DK scheme against four in the NMM one. Same intrinsic limitation
  the section above documents; the facet figure and the coverage tables are the relief.

## Out of scope

Wiring these labels into `main/` (`_elec_to_region`, region knockout, figure regeneration);
choosing the final ROI vocabulary; AZ, SE and PV; Destrieux, which is nearly free now that
the surface path exists (TemplateFlow ships it beside the DK annotation).
