"""Desikan-Killiany labels from the fsaverage cortical surface.

**This is a comparison, not a candidate replacement.**  The primary label stays the
native-space NMM one (:mod:`label`).  DK is added because it is the vocabulary most iEEG
papers report in, and because a second parcellation computed a *different way* -- on a
folded surface rather than in a volume -- is a stronger check on the primary labels than a
second volumetric atlas would be.

Three things separate this path from the primary one, and all three weaken it:

1. **It is template-based.**  `aparc.annot` lives on `fsaverage`, so every contact is
   labelled against one average brain rather than its own.  Making DK participant-specific
   needs a full FreeSurfer reconstruction per participant (~10 h each); LeGUI runs SPM and
   produces no surfaces, so we do not have them.
2. **It needs a coordinate transform.**  fsaverage is in MNI305, our MNI coordinates are in
   SPM's MNI152 (IXI549).  The FreeSurfer affine below covers MNI152<->MNI305 -- a ~2.2 mm
   shift on this cohort -- but *not* the further ~1-2 mm between FSL's MNI152 (which that
   affine was fitted for) and SPM's.  That residual is uncorrected and is a stated
   limitation, not something to resample away.
3. **There is no outside cross-check.**  The NMM path reproduces LeGUI's own MATLAB
   `ElecAtlasProbProj` exactly, 1547/1547.  Nothing equivalent exists here.  What is
   available instead is in :func:`transform_check` and in `tests/test_surface.py`, and it
   is weaker by nature.

## What comes out, and the millimetres that make it auditable

Alongside the label itself, every contact gets three distances, because they are the only
quantitative handle on error this method offers:

``dk_dist_to_surface_mm``   to the nearest pial vertex.  A contact far from any vertex is
                            not on cortex, and its DK label is an extrapolation.
``dk_boundary_margin_mm``   to the nearest vertex that sits on a parcel boundary.  This is
                            the one worth reading per contact: it turns an unanswerable
                            question ("what is my error") into an answerable one ("how much
                            error would this label tolerate").
``dk_transform_mm``         the size of the MNI152->MNI305 shift.  Near zero means the
                            transform was never applied; ~5 mm and z-dependent means a
                            Talairach correction crept in.  ~2.2 mm is right.

The winner's ``dk_prob`` is a **vertex-count** fraction on a mesh whose vertex density
varies with folding.  NMM's ``primary_prob`` is a voxel-count fraction on a uniform grid.
They are not the same quantity and must not be compared as numbers.
"""
from __future__ import annotations

import functools
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, label as label_mod, subdivide

# --------------------------------------------------------------- MNI152 <-> MNI305

#: MNI305 -> MNI152, from the FreeSurfer wiki's `CoordinateSystems` page, under
#: "I have an RAS from a voxel in MNI305 space (fsaverage space) which I want to convert to
#: MNI152 space".  Transcribed to the printed four decimals; a test asserts that this and
#: :data:`MNI152_TO_MNI305` are inverses, which is the check that neither was mistyped.
#:
#: **This is not `icbm_spm2tal` and not Brett's `mni2tal`.**  Both of those map MNI152 to
#: *Talairach*.  fsaverage is MNI305, and MNI305 was built to approximate Talairach -- which
#: is exactly why those transforms exist -- so applying one and then looking up in MNI305
#: adds several millimetres of error rather than removing any.
MNI305_TO_MNI152 = np.array([
    [0.9975, -0.0073, 0.0176, -0.0429],
    [0.0146, 1.0009, -0.0024, 1.5496],
    [-0.0130, -0.0093, 0.9971, 1.1840],
    [0.0000, 0.0000, 0.0000, 1.0000],
])

#: MNI152 -> MNI305, the same page's inverse ("...which I want to convert to MNI305 space
#: (fsaverage space)").  This is the direction the contacts travel.
MNI152_TO_MNI305 = np.array([
    [1.0022, 0.0071, -0.0177, 0.0528],
    [-0.0146, 0.9990, 0.0027, -1.5519],
    [0.0129, 0.0094, 1.0027, -1.2012],
    [0.0000, 0.0000, 0.0000, 1.0000],
])


def _apply(matrix: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    points = np.atleast_2d(np.asarray(xyz, dtype=float))
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    return (matrix @ homogeneous.T).T[:, :3]


def to_mni305(xyz: np.ndarray) -> np.ndarray:
    """SPM MNI152 -> MNI305, the space the fsaverage surface lives in."""
    return _apply(MNI152_TO_MNI305, xyz)


def to_mni152(xyz: np.ndarray) -> np.ndarray:
    """MNI305 -> MNI152.  Used to draw fsaverage geometry beside MNI152 contacts."""
    return _apply(MNI305_TO_MNI152, xyz)


# ------------------------------------------------------------------ fsaverage on disk

#: TemplateFlow's `tpl-fsaverage`, which redistributes FreeSurfer's fsaverage subject in
#: GIFTI.  Chosen over `mne.datasets.fetch_fsaverage` (a new dependency and a ~1 GB
#: download for four files) and over the FreeSurfer tarball (needs an install).
#:
#: `desc-original` is FreeSurfer's `?h.aparc.annot` converted unchanged.  TemplateFlow also
#: ships a `desc-curated` variant with its own relabelling; using it would mean reporting
#: something that is not the published DK atlas.
_TEMPLATEFLOW = "https://templateflow.s3.amazonaws.com/tpl-fsaverage/"

#: remote filename -> sha256.  Pinned so a silently-changed upstream file is an error rather
#: than a quietly different result.  Regenerate with `cli dk --refetch` if TemplateFlow
#: reissues the template, and say so in the manifest when you do.
FSAVERAGE_FILES: dict[str, str] = {
    "tpl-fsaverage_hemi-L_den-164k_pial.surf.gii":
        "1885260c528e462a5bc16817647d46edff3a2a97551af113ea52c72966803317",
    "tpl-fsaverage_hemi-R_den-164k_pial.surf.gii":
        "c17beab77759792ae3b3527338509aa4834b22252896a6c568d0b32364518463",
    "tpl-fsaverage_hemi-L_den-164k_atlas-Desikan2006_seg-aparc_desc-original_dseg.label.gii":
        "c9d232617ef831e171825cd72bd0f3c19fde58dd876237130706b54a126457c3",
    "tpl-fsaverage_hemi-R_den-164k_atlas-Desikan2006_seg-aparc_desc-original_dseg.label.gii":
        "778d5d66819697f4e1d866dd401f89c78f5d15bee934ef5e4920d45397ed1d45",
}

_HEMI_CODE = {"lh": "L", "rh": "R"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(refetch: bool = False, quiet: bool = False) -> dict[str, Path]:
    """Ensure the four fsaverage files are cached, and verify their hashes.

    ~8.7 MB total.  The only step in this project that reaches the network; everything
    else reads the lab share.
    """
    config.FSAVERAGE_CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, expected in FSAVERAGE_FILES.items():
        path = config.FSAVERAGE_CACHE / name
        if refetch or not path.exists():
            if not quiet:
                print(f"  fetching {name} from TemplateFlow ...", flush=True)
            with urllib.request.urlopen(_TEMPLATEFLOW + name, timeout=300) as response:
                path.write_bytes(response.read())
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"{path} has sha256 {actual}, expected {expected}. The cached copy is "
                f"corrupt or TemplateFlow reissued the file; delete it and re-fetch, and "
                f"if the hash is genuinely new update FSAVERAGE_FILES deliberately.")
        out[name] = path
    return out


def _paths(hemi: str) -> tuple[Path, Path]:
    code = _HEMI_CODE[hemi]
    return (config.FSAVERAGE_CACHE / f"tpl-fsaverage_hemi-{code}_den-164k_pial.surf.gii",
            config.FSAVERAGE_CACHE / f"tpl-fsaverage_hemi-{code}_den-164k_"
                                     f"atlas-Desikan2006_seg-aparc_desc-original_dseg.label.gii")


# -------------------------------------------------------------------------- the atlas

#: Name given to vertices the annotation leaves out of its label table -- FreeSurfer writes
#: `-1` for these, and on fsaverage 8.5% of vertices carry it.  Not a real parcel; see
#: :meth:`SurfaceAtlas.__init__` for why it has to be named rather than left to fall
#: through.
UNLABELLED = "unlabelled"

#: Annotation entries that are not cortex.  `unknown` and `corpuscallosum` are the table's
#: own non-cortical rows (`unknown` does not actually occur in the fsaverage DK data --
#: the medial wall is written as `-1` instead, which is what :data:`UNLABELLED` catches).
#: All three are excluded from the vote, the way :data:`config.NON_GRAY` is excluded from
#: the volumetric one.
DK_NON_CORTICAL = ("unknown", "corpuscallosum", UNLABELLED)

#: Beyond this, a contact gets no DK label at all.
#:
#: The cap exists because "nearest cortical vertex" always succeeds.  The insula is the
#: deepest cortical sheet in the brain, so a contact sitting in deep white matter -- or in
#: hippocampus, before the `subcortical` exclusion removed those -- has the insula as its
#: nearest cortex from 15-20 mm away, and would be labelled insula with no warning.  That
#: failure is exactly what an uncapped nearest-neighbour rule manufactures, and it is the
#: same reason :data:`config.SNAP_MAX_MM` caps relocation.
#:
#: 10 mm binds on nobody in the current analysis set (the furthest contact is 9.4 mm from
#: the pial surface); it is here so a future deep contact is reported as unrepresentable
#: rather than silently assigned.  ``dk_dist_to_surface_mm`` is written per contact so the
#: distribution can be read rather than trusted.
DK_MAX_DIST_MM = 10.0

#: Contacts further than this from the pial surface are flagged.  Not an exclusion -- the
#: DK label may still be right -- but a 6 mm extrapolation onto a template surface is a
#: different kind of claim from a contact sitting in the ribbon, and the two should not be
#: reported as one number.
DK_FAR_MM = 5.0


class SurfaceAtlas:
    """One hemisphere of fsaverage: pial vertices in MNI305, plus the DK annotation.

    Deliberately shaped like :class:`~.atlas.Atlas` -- a sphere query returning a winning
    label and its share -- so the two labellings can be described in one sentence.  What
    differs is the support: vertices on a folded sheet instead of voxels on a grid.
    """

    def __init__(self, hemi: str = "lh"):
        import nibabel as nib
        from scipy.spatial import cKDTree

        if hemi not in _HEMI_CODE:
            raise ValueError(f"hemi must be 'lh' or 'rh', got {hemi!r}")
        fetch(quiet=True)
        pial_path, annot_path = _paths(hemi)

        surf = nib.load(str(pial_path))
        self.hemi = hemi
        self.vertices = np.asarray(surf.darrays[0].data, dtype=float)   # MNI305
        self.faces = np.asarray(surf.darrays[1].data, dtype=np.int64)

        annot = nib.load(str(annot_path))
        raw = np.asarray(annot.darrays[0].data, dtype=np.int64)
        if len(raw) != len(self.vertices):
            raise ValueError(f"{hemi}: {len(raw)} annotation values for "
                             f"{len(self.vertices)} vertices")

        # Map through the label table's own **keys** rather than treating the annotation's
        # values as positions in the table.  Two things make a positional lookup wrong here,
        # and the second is silent:
        #
        # 1. The keys happen to run 0..35 in order for DK on fsaverage, but a parcellation
        #    with sparse keys -- Destrieux, Schaefer -- would be mislabelled outright.
        # 2. **8.5% of fsaverage vertices carry `-1`**, FreeSurfer's "no label", which is
        #    the medial wall and is *not* the same as the table's `unknown` entry (that one
        #    never appears in the data at all).  `names[-1]` is the last row of the table --
        #    `insula` -- so a positional lookup quietly labels 13887 medial-wall vertices
        #    insula, and since the insula is the deepest cortical sheet in the brain those
        #    spurious vertices sit exactly where deep contacts look for their nearest cortex.
        #
        # Anything not in the table becomes an explicit `unlabelled` entry, which
        # :data:`DK_NON_CORTICAL` then keeps out of every vote.
        self.names = [str(entry.label) for entry in annot.labeltable.labels] + [UNLABELLED]
        keys = np.array([int(entry.key) for entry in annot.labeltable.labels])
        position = np.full(int(keys.max()) + 2, len(self.names) - 1, dtype=np.int32)
        position[keys] = np.arange(len(keys))
        self.parcel = position[np.where((raw >= 0) & (raw <= keys.max()), raw, keys.max() + 1)]

        self.cortical = np.array([n not in DK_NON_CORTICAL for n in self.names])[self.parcel]
        self.tree = cKDTree(self.vertices)
        self._cortical_index = np.flatnonzero(self.cortical)
        self._cortical_tree = cKDTree(self.vertices[self._cortical_index])
        self._boundary_tree = cKDTree(self.vertices[self._boundary_mask()])
        self._parcel_points: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- geometry

    def _boundary_mask(self) -> np.ndarray:
        """Vertices with a mesh neighbour carrying a different parcel.

        Computed from the triangulation rather than by a distance threshold, so "boundary"
        means the parcellation actually changes there, not that two parcels happen to be
        close across a sulcus.
        """
        edges = np.vstack([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        differs = self.parcel[edges[:, 0]] != self.parcel[edges[:, 1]]
        mask = np.zeros(len(self.vertices), dtype=bool)
        mask[edges[differs].ravel()] = True
        return mask

    def parcel_points(self, name: str) -> np.ndarray:
        """MNI305 coordinates of every vertex carrying this parcel."""
        cached = self._parcel_points.get(name)
        if cached is not None:
            return cached
        if name not in self.names:
            raise KeyError(f"{name!r} is not a DK parcel; have {sorted(self.names)}")
        index = self.names.index(name)
        points = self.vertices[self.parcel == index]
        if len(points) == 0:
            raise ValueError(f"{name!r} has no vertices in the {self.hemi} annotation")
        self._parcel_points[name] = points
        return points

    # ------------------------------------------------------------------ queries

    _EMPTY = dict(label="", prob=np.nan, n_vertices=0, method="", radius_used_mm=np.nan,
                  dist_to_surface_mm=np.nan, boundary_margin_mm=np.nan, nearest_label="")

    def query(self, xyz305: np.ndarray, radius_mm: float = config.RADIUS_MM,
              max_dist_mm: float = DK_MAX_DIST_MM) -> dict:
        """The DK label at one point, by majority vote of nearby cortical vertices.

        Mirrors :meth:`atlas.Atlas.dominant_gray`: collect the support within a sphere,
        keep only cortex, take the most-occupied parcel and record its share.

        A contact inside a gyrus is often further than ``radius_mm`` from the *pial*
        surface -- the pial mesh is the outer boundary of the ribbon, and the contact sits
        in it -- so an empty sphere is common (43% of the analysis set at 3 mm) and is not
        by itself a failure.  Rather than fall back to the single nearest vertex, which is
        one noisy sample, the sphere is **recentred**: it keeps its radius and is grown to
        reach the nearest cortex, ``d + radius_mm``.  Same rule, same width of support,
        applied from where the cortex actually is.  ``method`` records which happened.

        Past ``max_dist_mm`` there is no label at all -- see :data:`DK_MAX_DIST_MM`.
        """
        point = np.asarray(xyz305, dtype=float)
        if not np.all(np.isfinite(point)):
            return dict(self._EMPTY)

        dist_to_surface, nearest = self.tree.query(point)
        nearest_label = self.names[int(self.parcel[nearest])]
        margin, _ = self._boundary_tree.query(point)

        cortical_distance, _ = self._cortical_tree.query(point)
        if cortical_distance > max_dist_mm:
            out = dict(self._EMPTY)
            out.update(dist_to_surface_mm=float(dist_to_surface),
                       boundary_margin_mm=float(margin),
                       nearest_label=nearest_label, method="too_far")
            return out

        radius_used = float(radius_mm)
        inside = [i for i in self.tree.query_ball_point(point, radius_used)
                  if self.cortical[i]]
        method = "sphere"
        if not inside:
            radius_used = float(cortical_distance) + float(radius_mm)
            inside = [i for i in self.tree.query_ball_point(point, radius_used)
                      if self.cortical[i]]
            method = "expanded"

        values, counts = np.unique(self.parcel[inside], return_counts=True)
        return dict(label=self.names[int(values[counts.argmax()])],
                    prob=float(counts.max() / counts.sum()),
                    n_vertices=int(counts.sum()),
                    method=method,
                    radius_used_mm=radius_used,
                    dist_to_surface_mm=float(dist_to_surface),
                    boundary_margin_mm=float(margin),
                    nearest_label=nearest_label)


@functools.lru_cache(maxsize=2)
def fsaverage(hemi: str = "lh") -> SurfaceAtlas:
    """One cached :class:`SurfaceAtlas` per hemisphere.

    Safe to cache globally, unlike the warped volumes: fsaverage is one template shared by
    every participant and the two hemispheres together are ~40 MB in memory.
    """
    return SurfaceAtlas(hemi)


# ------------------------------------------------------- the DK -> analysis vocabulary

#: Several DK parcels collapsing to one ROI, so DK and NMM name the same things.
#:
#: DK is finer than NMM in frontal cortex and cingulate and coarser elsewhere; merging is
#: how the two vocabularies are made comparable without editing either atlas.  Same
#: mechanism as :data:`subdivide.MERGES`, applied through the same functions.
#:
#: `frontalpole` sits in `orbitofrontal` following the plan this was built from.  It is the
#: least comfortable entry here -- DK's frontal pole wraps the anterior tip dorsally as well
#: as ventrally, so part of it is what NMM would call superior or middle frontal gyrus.
#: `dk_summary()` reports its contact count so the choice can be revisited against data.
DK_MERGES: dict[str, tuple[str, ...]] = {
    "orbitofrontal": ("lateralorbitofrontal", "medialorbitofrontal", "frontalpole"),
    "IFG": ("parsopercularis", "parsorbitalis", "parstriangularis"),
    "middlefrontal": ("rostralmiddlefrontal", "caudalmiddlefrontal"),
    "cingulate": ("rostralanteriorcingulate", "caudalanteriorcingulate",
                  "posteriorcingulate", "isthmuscingulate"),
    # A one-member "merge", used purely to rename -- the same device
    # `subdivide.MERGES["parahippocampal"]` already uses.  FreeSurfer's parcel is called
    # `bankssts`, which is a file-format name rather than one anybody says out loud; this is
    # the posterior superior temporal sulcus, and the analysis vocabulary should say so.
    #
    # The rename lands in `dk_label` only.  **`dk_parcel` keeps `bankssts`**, because that
    # column is the published atlas's own word for the parcel and must stay checkable
    # against it.  Same split the rest of the vocabulary already has: `dk_parcel` is what
    # the atlas said, `dk_label` is what this project calls it.
    "pSTS": ("bankssts",),
    # Also a rename, and a more consequential one.  **DK's `inferiorparietal` is not the
    # inferior parietal lobule.**  Classically the IPL is supramarginal + angular; DK carves
    # supramarginal out as its own parcel, and what keeps the name is disjoint from it (0
    # shared vertices) with a centroid 28 mm further posterior -- (-40, -66, 30) against
    # (-51, -38, 34) in MNI152.  It is the angular gyrus, and a figure legend reading
    # "inferior parietal" beside a separate "supramarginal" invites exactly the wrong
    # reading.  `dk_parcel` keeps the atlas's own word; only `dk_label` says `angular`.
    "angular": ("inferiorparietal",),
}

#: The same four gyri NMM splits, split the same way and given the same names -- so a
#: contact NMM calls `aMTG` and DK also calls `aMTG` compares by string equality, and both
#: draw from the same palette entry.
#:
#: The two splits are **not** the same construction.  NMM's plane is the centroid of that
#: *participant's own* warped parcel; DK's is the centroid of the parcel on fsaverage, one
#: plane for the whole cohort, because there is no participant-specific DK surface without
#: a FreeSurfer reconstruction.  Any anterior/posterior comparison between the two has to
#: carry that caveat.
DK_SUBDIVISIONS: dict[str, dict] = {
    "middletemporal":   dict(axis="y", n=2, labels=("pMTG", "aMTG")),
    "superiortemporal": dict(axis="y", n=2, labels=("pSTG", "aSTG")),
    "inferiortemporal": dict(axis="y", n=2, labels=("pITG", "aITG")),
    "fusiform":         dict(axis="y", n=2, labels=("pFus", "aFus")),
}

#: DK's counterpart to :data:`config.EXCLUDED_REGIONS`.  **Reporting only** -- `usage` stays
#: NMM-defined, so the DK figures draw the same contacts the NMM figures do and a
#: disagreement shows up as a visible colour change rather than a different denominator.
#:
#: Two asymmetries are real and are not papered over.  DK has no planum polare or planum
#: temporale -- both are inside `superiortemporal` -- so the auditory-belt exclusion is
#: narrower here than in NMM.  And DK has no subcortical parcels at all, which is the point:
#: it is a surface atlas, and the `subcortical` exclusion is what makes the analysis set
#: something DK can represent.
DK_EXCLUDED_REGIONS: dict[str, tuple[str, ...]] = {
    "sensorimotor": ("precentral", "postcentral", "paracentral"),
    "occipital": ("lateraloccipital", "lingual", "cuneus", "pericalcarine"),
    "auditory_belt": ("transversetemporal",),
}


def dk_exclusion_reason(label: str) -> str:
    for reason, labels in DK_EXCLUDED_REGIONS.items():
        if label in labels:
            return reason
    return ""


#: DK ROI -> the structures it could reasonably be, in :func:`label.canonical`'s vocabulary.
#:
#: A tuple rather than one key where the correspondence is genuinely many-to-one.
#: `pSTS` (DK's `bankssts`) is the clearest case: it is the banks of the superior temporal
#: sulcus, which NMM has no parcel for and divides between STG and MTG, so counting it as a
#: disagreement with either would be counting a difference in the atlases as an error in the
#: labels.  Measured on this cohort the split is 11 pMTG / 8 pSTG, i.e. genuinely both.
DK_CANONICAL: dict[str, tuple[str, ...]] = {
    "aMTG": ("MTG",), "pMTG": ("MTG",), "middletemporal": ("MTG",),
    "aSTG": ("STG",), "pSTG": ("STG",), "superiortemporal": ("STG",),
    "pSTS": ("STG", "MTG"),
    "aITG": ("ITG",), "pITG": ("ITG",), "inferiortemporal": ("ITG",),
    "aFus": ("Fus",), "pFus": ("Fus",), "fusiform": ("Fus",),
    # Entorhinal cortex sits *on* the parahippocampal gyrus, so a `parahippocampal` label on
    # an entorhinal contact is coarse but not wrong.  Declared in both directions -- the
    # containment does not care which atlas said which.
    "entorhinal": ("Ent", "PHG"),
    "parahippocampal": ("PHG", "Ent"),
    "temporalpole": ("TMP",),
    "transversetemporal": ("TTG",),
    "insula": ("Ins",),
    # **DK's `inferiorparietal` is not the inferior parietal lobule.**  Classically the IPL
    # is supramarginal + angular, but DK carves supramarginal out as its own parcel and what
    # is left -- disjoint from it, centroid 28 mm further posterior at y = -66 against -38 --
    # is essentially the angular gyrus.  So `SMG` must NOT appear here: both atlases draw an
    # SMG/angular boundary, they just draw it in different places, and a crossing is a real
    # boundary disagreement of exactly the aMTG/pMTG kind.  Listing SMG made the scoring
    # asymmetric -- NMM-SMG/DK-inferiorparietal counted as agreement while the mirror-image
    # NMM-AnG/DK-supramarginal counted as disagreement.
    #
    # `IPL` stays on both, and only on both: it is AnatMacro's combined inferior parietal
    # lobule, which genuinely contains each of them.
    "supramarginal": ("SMG", "IPL"),
    "angular": ("AnG", "IPL"),
    "superiorparietal": ("SPL",),
    "precuneus": ("PCu",),
    "IFG": ("IFG",),
    "middlefrontal": ("MFG",),
    "superiorfrontal": ("SFG",),
    "orbitofrontal": ("Orb",),
    "cingulate": ("Cing",),
    "precentral": ("PrG",),
    "postcentral": ("PoG",),
    "paracentral": ("PrG", "PoG", "SFG"),
    "lateraloccipital": ("Occ",),
    "lingual": ("Ling", "Occ"),
    "cuneus": ("Occ",),
    "pericalcarine": ("Occ",),
}


#: Pairs of DK ROIs that are *allowed* to share a canonical key, each with the reason.
#:
#: Two different DK parcels resolving to the same structure is almost always a mistake -- it
#: silently converts a boundary disagreement into an agreement, and only in one direction,
#: which is how `inferiorparietal` came to claim `SMG`.  The exceptions are real and few, so
#: they are declared rather than left to inspection, and a test rejects any sharing that is
#: not on this list.
DK_MAY_SHARE: dict[frozenset, str] = {
    frozenset({"parahippocampal", "entorhinal"}):
        "entorhinal cortex sits on the parahippocampal gyrus -- genuine containment",
    frozenset({"supramarginal", "angular"}):
        "both are inside AnatMacro's combined inferior parietal lobule (IPL)",
    frozenset({"pSTS", "aSTG"}): "the STS banks: NMM divides this cortex between STG and MTG",
    frozenset({"pSTS", "pSTG"}): "the STS banks: NMM divides this cortex between STG and MTG",
    frozenset({"pSTS", "superiortemporal"}): "the STS banks",
    frozenset({"pSTS", "aMTG"}): "the STS banks",
    frozenset({"pSTS", "pMTG"}): "the STS banks",
    frozenset({"pSTS", "middletemporal"}): "the STS banks",
    frozenset({"paracentral", "precentral"}): "paracentral lobule spans the central sulcus",
    frozenset({"paracentral", "postcentral"}): "paracentral lobule spans the central sulcus",
    frozenset({"paracentral", "superiorfrontal"}): "paracentral abuts SFG on the medial wall",
    frozenset({"lingual", "lateraloccipital"}): "both occipital",
    frozenset({"lingual", "cuneus"}): "both occipital",
    frozenset({"lingual", "pericalcarine"}): "both occipital",
    frozenset({"lateraloccipital", "cuneus"}): "both occipital",
    frozenset({"lateraloccipital", "pericalcarine"}): "both occipital",
    frozenset({"cuneus", "pericalcarine"}): "both occipital",
}


#: Structures NMM names that DK has no parcel for at all, so no verdict is possible.
#:
#: Declared rather than left to a gap in `label._CANONICAL`, because "we never wrote a
#: mapping" and "the other atlas genuinely has no such parcel" look identical from the
#: outside and mean opposite things.  A contact here is `not comparable`, the same state
#: DK's `pSTS` produces in the other direction.
NMM_WITHOUT_DK_COUNTERPART: dict[str, str] = {
    "FO": "DK has no frontal-operculum parcel; that cortex falls inside parsopercularis "
          "or insula depending on where the contact sits",
}


def _nmm_keys(nmm_label: str) -> set:
    return label_mod.canonical(str(nmm_label)) - set(NMM_WITHOUT_DK_COUNTERPART)


def agrees(nmm_label: str, dk_label: str) -> bool:
    """Whether the two atlases name the same structure.

    Same standard as the NMM-vs-AnatMacro check in :mod:`label`: resolve both to a shared
    vocabulary and ask whether they overlap.  When either side resolves to nothing
    comparable the answer is "not a disagreement" -- an unresolvable pair is missing
    information, and scoring it as a mismatch would inflate the disagreement rate with
    cases nobody can act on.  :func:`agreement_summary` counts those separately.
    """
    left = _nmm_keys(nmm_label)
    right = set(DK_CANONICAL.get(str(dk_label), ()))
    if not left or not right:
        return True
    return bool(left & right)


def comparable(nmm_label: str, dk_label: str) -> bool:
    """Whether :func:`agrees` had anything to work with for this pair."""
    return bool(_nmm_keys(nmm_label) and DK_CANONICAL.get(str(dk_label), ()))


# ------------------------------------------------------------------------ labelling

def build_subdivisions(atlas: SurfaceAtlas, axis: str = "y") -> dict:
    """DK's anterior/posterior planes, from the parcels' own surface vertices.

    Uses :func:`subdivide.build` on a point cloud, the same function and the same rule the
    volumetric path uses -- only the points differ.
    """
    out = {}
    for parcel, spec in DK_SUBDIVISIONS.items():
        spec = dict(spec)
        spec["axis"] = axis
        out[parcel] = subdivide.build(atlas.parcel_points(parcel), parcel, **spec)
    return out


def label_dk(contacts: pd.DataFrame, radius_mm: float = config.RADIUS_MM,
             subdivision_axis: str = "y") -> pd.DataFrame:
    """Add the ``dk_*`` columns to a labelled contacts frame.

    Takes the **MNI** coordinate, not the native one: fsaverage is a template and there is
    no native-space version of it.  Uses the *unrelocated* MNI position, because relocation
    was defined against NMM grey matter and re-using its output here would make DK partly a
    function of NMM rather than an independent second opinion.
    """
    merges = subdivide.merge_map(DK_MERGES)
    out = contacts.copy()

    mni = out[["x", "y", "z"]].to_numpy(dtype=float)
    mni305 = to_mni305(mni)
    out["dk_transform_mm"] = np.linalg.norm(mni305 - mni, axis=1)
    out["x_mni305"], out["y_mni305"], out["z_mni305"] = mni305.T

    # All contacts are left-hemisphere in this cohort (a test asserts it), but the side is
    # taken from the coordinate rather than assumed, so a future right-hemisphere
    # participant is labelled instead of silently mirrored.
    hemis = np.where(mni305[:, 0] < 0, "lh", "rh")

    n = len(out)
    parcel = [""] * n
    roi_label = [""] * n
    point_label = [""] * n
    method = [""] * n
    prob = np.full(n, np.nan)
    n_vertices = np.zeros(n, dtype=int)
    to_surface = np.full(n, np.nan)
    margin = np.full(n, np.nan)
    split = np.full(n, np.nan)
    radius_used = np.full(n, np.nan)

    for side in ("lh", "rh"):
        if not (hemis == side).any():
            continue
        atlas = fsaverage(side)
        subs = build_subdivisions(atlas, axis=subdivision_axis)
        for i in np.flatnonzero(hemis == side):
            result = atlas.query(mni305[i], radius_mm)
            raw = result["label"]
            roi = subdivide.apply_merge(raw, merges) if raw else ""
            if roi == raw and raw in subs:
                split[i] = subs[raw].signed_distance(mni305[i])
                roi = subs[raw].assign(mni305[i])
            parcel[i] = raw
            roi_label[i] = roi
            point_label[i] = result["nearest_label"]
            method[i] = result["method"]
            prob[i] = result["prob"]
            n_vertices[i] = result["n_vertices"]
            to_surface[i] = result["dist_to_surface_mm"]
            margin[i] = result["boundary_margin_mm"]
            radius_used[i] = result["radius_used_mm"]

    out["dk_parcel"] = parcel
    out["dk_label"] = roi_label
    out["dk_point_label"] = point_label
    out["dk_method"] = method
    out["dk_prob"] = prob
    out["dk_n_vertices"] = n_vertices
    out["dk_dist_to_surface_mm"] = to_surface
    out["dk_boundary_margin_mm"] = margin
    out["dk_split_distance_mm"] = split
    out["dk_radius_used_mm"] = radius_used
    out["dk_exclusion_reason"] = [dk_exclusion_reason(v) for v in out["dk_parcel"]]
    out["dk_far_from_surface"] = out["dk_dist_to_surface_mm"] > DK_FAR_MM
    out["dk_unrepresentable"] = out["dk_method"] == "too_far"
    if "primary_label" in out.columns:
        out["dk_agrees"] = [agrees(a, b) for a, b in zip(out["primary_label"], out["dk_label"])]
        out["dk_comparable"] = [comparable(a, b)
                                for a, b in zip(out["primary_label"], out["dk_label"])]
    return out


def planes_table(axis: str = "y") -> pd.DataFrame:
    """DK's split planes, written out the way the NMM ones are.

    One row per parcel, not one per participant per parcel: there is a single fsaverage
    plane for the whole cohort.  That difference is the point of writing it down.
    """
    atlas = fsaverage("lh")
    subs = build_subdivisions(atlas, axis=axis)
    return subdivide.planes_table(subs, patient="fsaverage")


# ------------------------------------------------------------------------ reporting

def transform_check(n_sample: int | None = None) -> dict:
    """Does the transform go the way the wiki says?  Checked against NMM, not asserted.

    Push all 163842 fsaverage pial vertices through each candidate direction and count how
    many land inside NMM's cortical ribbon.  NMM.nii is in MNI152, so the direction that
    brings fsaverage *into* MNI152 should win; the reverse should be clearly worse.  With
    163k points the comparison has power the 1050 contacts do not -- contact-to-pial
    distance is ~2.5 mm median while the two candidates differ by only ~4.4 mm, so the
    obvious test on the contacts themselves cannot separate them.

    This is the closest thing the surface path has to the LeGUI cross-check, and it is
    weaker: it validates the *transform*, not the labelling.
    """
    from .atlas import Atlas

    atlas = fsaverage("lh")
    vertices = atlas.vertices
    if n_sample:
        vertices = vertices[:: max(1, len(vertices) // n_sample)]

    nmm = Atlas.legui("NMM")
    inverse = np.linalg.inv(nmm.affine)
    shape = np.array(nmm.data.shape)

    def grey_fraction(points: np.ndarray) -> float:
        homogeneous = np.hstack([points, np.ones((len(points), 1))])
        ijk = np.rint((inverse @ homogeneous.T).T[:, :3]).astype(int)
        inside = np.all((ijk >= 0) & (ijk < shape), axis=1)
        values = np.zeros(len(points), dtype=nmm.data.dtype)
        values[inside] = nmm.data[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
        names = {int(v): nmm.lut.get(int(v), "") for v in np.unique(values)}
        grey = {v: bool(n) and nmm.is_gray(n) for v, n in names.items()}
        return float(np.mean([grey[int(v)] for v in values]))

    shift = np.linalg.norm(to_mni152(vertices) - vertices, axis=1)
    return {
        "n_vertices": int(len(vertices)),
        "in_nmm_grey_identity": round(grey_fraction(vertices), 4),
        "in_nmm_grey_305_to_152": round(grey_fraction(to_mni152(vertices)), 4),
        "in_nmm_grey_152_to_305": round(grey_fraction(to_mni305(vertices)), 4),
        "shift_mm_median": round(float(np.median(shift)), 3),
        "shift_mm_p90": round(float(np.percentile(shift, 90)), 3),
        "matrices_are_inverses_max_abs_error":
            float(np.abs(MNI305_TO_MNI152 @ MNI152_TO_MNI305 - np.eye(4)).max()),
    }


def agreement_summary(contacts: pd.DataFrame) -> str:
    """One paragraph: how often NMM and DK name the same structure, over the analysis set."""
    from . import report

    analysis = report.analysis_set(contacts)
    if "dk_agrees" not in analysis.columns:
        return "DK labels not computed (run `cli dk`)"
    comparable_rows = analysis[analysis.dk_comparable]
    n = len(comparable_rows)
    agree = int(comparable_rows.dk_agrees.sum())
    margin = analysis.dk_boundary_margin_mm
    distance = analysis.dk_dist_to_surface_mm
    disagree = comparable_rows[~comparable_rows.dk_agrees]
    near = comparable_rows[~comparable_rows.dk_far_from_surface]
    far = comparable_rows[comparable_rows.dk_far_from_surface]
    return (
        f"NMM (native volume) vs DK (fsaverage surface) over the {len(analysis)}-contact "
        f"analysis set: {agree}/{n} comparable contacts name the same structure "
        f"({agree / max(n, 1):.1%}); {len(analysis) - n} pairs are not comparable because "
        f"one side has no counterpart in the other atlas.\n"
        f"  distance to the pial surface, mm: median {distance.median():.2f}, "
        f"p90 {distance.quantile(0.9):.2f}, max {distance.max():.2f}; "
        f"{int(analysis.dk_far_from_surface.sum())} contacts are more than "
        f"{DK_FAR_MM:g} mm out and {int(analysis.dk_unrepresentable.sum())} have no DK "
        f"label at all (further than {DK_MAX_DIST_MM:g} mm from any cortex)\n"
        f"  agreement split by that: {near.dk_agrees.mean():.1%} for the "
        f"{len(near)} contacts within {DK_FAR_MM:g} mm of the surface, "
        f"{far.dk_agrees.mean():.1%} for the {len(far)} beyond it\n"
        f"  query: {int((analysis.dk_method == 'sphere').sum())} labelled from the "
        f"{config.RADIUS_MM:g} mm sphere as-is, "
        f"{int((analysis.dk_method == 'expanded').sum())} from a sphere grown to reach "
        f"the nearest cortex\n"
        f"  distance to the nearest DK parcel boundary, mm: median {margin.median():.2f}, "
        f"p10 {margin.quantile(0.1):.2f}, "
        f"{int((margin < 5).sum())} of {len(analysis)} within 5 mm of a boundary\n"
        f"  boundary margin among disagreeing contacts: median "
        f"{disagree.dk_boundary_margin_mm.median():.2f} mm "
        f"(vs {comparable_rows[comparable_rows.dk_agrees].dk_boundary_margin_mm.median():.2f} "
        f"mm among agreeing) -- if disagreement is a boundary effect this should be lower\n"
        + _ap_paragraph(contacts))


def _ap_paragraph(contacts: pd.DataFrame) -> str:
    table = ap_agreement(contacts)
    total = table.iloc[-1]
    per_gyrus = ", ".join(f"{row.gyrus} {row.agreement:.0%} (n={row.n_same_gyrus})"
                          for row in table.iloc[:-1].itertuples())
    return (f"  anterior/posterior, among contacts both atlases put in the same gyrus: "
            f"{int(total.n_same_side)}/{int(total.n_same_gyrus)} on the same side "
            f"({total.agreement:.0%}) -- {per_gyrus}.\n"
            f"  The two splits are built differently (NMM per participant, DK once on "
            f"fsaverage), so this is a floor on how far a/p labels transfer between them, "
            f"not a defect in either.")


def ap_agreement(contacts: pd.DataFrame) -> pd.DataFrame:
    """Do the two anterior/posterior splits put the same contacts on the same side?

    Restricted to contacts both atlases place in the **same gyrus**, so this measures the
    split and not the parcel disagreement already counted elsewhere.

    This is the one place the plane asymmetry -- per-participant for NMM, one fsaverage
    plane for DK -- becomes a number instead of a caveat.  Note the two plane tables cannot
    be compared directly: `subdivision_planes.csv` is in each participant's *native*
    coordinates and `dk/subdivision_planes.csv` is in MNI305, so their centroids are not
    quantities of the same kind.  Agreement on the contacts themselves is.
    """
    from . import report

    analysis = report.analysis_set(contacts)
    rows = []
    for key in ("MTG", "STG", "ITG", "Fus"):
        anterior, posterior = f"a{key}", f"p{key}"
        pair = [anterior, posterior]
        both = analysis[analysis.primary_label.isin(pair) & analysis.dk_label.isin(pair)]
        rows.append({
            "gyrus": key,
            "n_same_gyrus": len(both),
            "n_same_side": int((both.primary_label == both.dk_label).sum()),
            "n_nmm_anterior_dk_posterior":
                int(((both.primary_label == anterior) & (both.dk_label == posterior)).sum()),
            "n_nmm_posterior_dk_anterior":
                int(((both.primary_label == posterior) & (both.dk_label == anterior)).sum()),
        })
    out = pd.DataFrame(rows)
    out["agreement"] = (out.n_same_side / out.n_same_gyrus.clip(lower=1)).round(4)
    total = out[["n_same_gyrus", "n_same_side", "n_nmm_anterior_dk_posterior",
                 "n_nmm_posterior_dk_anterior"]].sum().to_dict()
    total["gyrus"] = "ALL"
    total["agreement"] = round(total["n_same_side"] / max(total["n_same_gyrus"], 1), 4)
    return pd.concat([out, pd.DataFrame([total])[out.columns]], ignore_index=True)


def crosstab(contacts: pd.DataFrame) -> pd.DataFrame:
    """NMM ROI x DK ROI counts over the analysis set.

    The artifact actually worth reading: it shows *how* the two vocabularies map onto each
    other -- which of NMM's parcels DK's coarser ones absorb -- rather than reducing that
    to a single agreement percentage.
    """
    from . import report

    analysis = report.analysis_set(contacts)
    table = pd.crosstab(analysis["primary_label"], analysis["dk_label"])
    table["_total"] = table.sum(axis=1)
    return table.sort_values("_total", ascending=False).reset_index()


#: Per-contact DK columns worth publishing, in reading order.
DK_COLUMNS = [
    "display_id", "patient", "contact", "shank", "usage",
    "primary_label", "dk_label", "dk_agrees", "dk_comparable",
    "dk_parcel", "dk_point_label", "dk_prob", "dk_n_vertices", "dk_method",
    "dk_radius_used_mm", "dk_dist_to_surface_mm", "dk_boundary_margin_mm",
    "dk_split_distance_mm", "dk_transform_mm", "dk_exclusion_reason",
    "dk_far_from_surface", "dk_unrepresentable",
    "x_mni305", "y_mni305", "z_mni305",
]


def labels_table(contacts: pd.DataFrame) -> pd.DataFrame:
    from . import report

    out = report.with_display_id(contacts)
    columns = [c for c in DK_COLUMNS if c in out.columns]
    return out[columns].sort_values(["display_id", "shank", "contact"]).reset_index(drop=True)


def dk_summary(contacts: pd.DataFrame) -> pd.DataFrame:
    """One row per DK ROI over the analysis set, with the mm quantities that qualify it."""
    from . import report

    analysis = report.with_display_id(report.analysis_set(contacts))
    grouped = analysis.groupby("dk_label").agg(
        n_participants=("display_id", "nunique"),
        n_contacts=("contact", "size"),
        median_prob=("dk_prob", "median"),
        median_dist_to_surface_mm=("dk_dist_to_surface_mm", "median"),
        median_boundary_margin_mm=("dk_boundary_margin_mm", "median"),
        n_agree_with_nmm=("dk_agrees", "sum"),
    )
    return grouped.sort_values("n_contacts", ascending=False).reset_index()


def three_condition_table(contacts: pd.DataFrame) -> pd.DataFrame:
    """Native NMM, MNI NMM, DK surface -- so space and atlas stop being confounded.

    DK-on-a-surface-in-MNI305 differs from NMM-in-a-volume-in-native space in atlas, in
    representation *and* in coordinate space at once.  The middle rung separates them: the
    MNI-space NMM parcel at the same contact isolates the space effect, so whatever is left
    between it and DK is atlas plus representation.
    """
    from . import report

    analysis = report.with_display_id(report.analysis_set(contacts)).copy()
    mni_parcel = analysis.get("label_after")
    if mni_parcel is None:
        return pd.DataFrame()
    mni_parcel = analysis["label_before"].where(analysis["label_before"] != "",
                                                analysis["label_after"])
    native_parcel = analysis["native_label_before"].where(
        analysis["native_label_before"] != "", analysis["native_label_after"])
    out = pd.DataFrame({
        "display_id": analysis["display_id"],
        "contact": analysis["contact"],
        "nmm_native_parcel": native_parcel.to_numpy(),
        "nmm_mni_parcel": mni_parcel.to_numpy(),
        "nmm_native_roi": analysis["primary_label"].to_numpy(),
        "dk_roi": analysis["dk_label"].to_numpy(),
    })
    out["native_vs_mni_same"] = [
        bool(a) and bool(b) and bool(label_mod.canonical(a) & label_mod.canonical(b))
        for a, b in zip(out.nmm_native_parcel, out.nmm_mni_parcel)]
    out["nmm_vs_dk_same"] = analysis["dk_agrees"].to_numpy()
    out["nmm_vs_dk_comparable"] = analysis["dk_comparable"].to_numpy()
    return out
