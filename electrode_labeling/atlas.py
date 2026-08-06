"""Atlas volumes, label lookup tables, and coordinate queries.

Everything here is space-agnostic: an :class:`Atlas` is a labelled volume plus its
voxel-to-world affine, and a query is a world coordinate in whatever space that affine
describes.  The same class therefore serves both the MNI atlases shipped with LeGUI and
the per-patient ``lw*.nii`` atlases LeGUI warps into native space -- which is what makes
the cross-check against LeGUI's own numbers possible.

Sphere stencils are built in **world millimetres**, not voxel counts.  NMM is 1.5 mm and
Anat/AnatMacro are 1 mm, so a radius expressed in voxels would silently mean a different
physical radius per atlas.
"""
from __future__ import annotations

import functools
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from . import config


class Atlas:
    """A labelled volume with an index -> name lookup table."""

    def __init__(self, name: str, data: np.ndarray, affine: np.ndarray,
                 lut: dict[int, str], extras: dict[int, str] | None = None):
        self.name = name
        self.data = data
        self.affine = np.asarray(affine, dtype=float)
        self.inv_affine = np.linalg.inv(self.affine)
        self.lut = lut
        #: Optional second column of the LUT (AnatMacro carries the lobe).
        self.extras = extras or {}
        #: Instance-local caches, so everything dies with the atlas (see `_stencil`).
        self._stencils: dict[float, np.ndarray] = {}
        self._parcel_voxels: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_nifti(cls, nii_path: str | Path, lut_path: str | Path,
                   name: str | None = None) -> "Atlas":
        img = nib.load(str(nii_path))
        # `np.asarray(img.dataobj)` leaves the array memory-mapped to the file.  These
        # volumes live on a network share, so every full-volume scan would re-read ~230 MB
        # across it -- building one participant's subdivisions took 24 s that way.  Copy
        # once into RAM instead.
        data = np.array(img.dataobj)
        lut, extras = parse_lut(lut_path)
        return cls(name or Path(nii_path).stem, data, img.affine, lut, extras)

    @classmethod
    def legui(cls, name: str = "NMM") -> "Atlas":
        """One of the atlases shipped with the LeGUI distribution (MNI152/SPM space)."""
        nii, lut = config.LEGUI_ATLASES[name]
        return cls.from_nifti(nii, lut, name=name)

    @classmethod
    def patient_native(cls, patient: str, name: str = "NMM") -> "Atlas":
        """The same atlas, as LeGUI warped it into one patient's native space.

        LeGUI writes these as ``lw<Atlas>.nii`` beside the ChannelMap, and computes its
        own ``ElecAtlasProbProj`` against them -- so a query here is directly comparable
        to LeGUI's output, while a query against the MNI volume is not (the warp is
        nonlinear, so a sphere in one space is not a sphere in the other).

        These are the volumes the labels come from, and there is one per participant per
        atlas at ~230 MB on a network share.  Reading them all takes far longer than the
        computation does, so each is cached locally on first use; a label parcellation is
        mostly zeros and compresses to a fraction of the original.
        """
        _, lut = config.LEGUI_ATLASES[name]
        cache = config.ATLAS_CACHE / "native" / f"{patient}_{name}.npz"
        if cache.exists():
            blob = np.load(cache)
            parsed, extras = parse_lut(lut)
            return cls(f"{name}@{patient}", blob["data"], blob["affine"], parsed, extras)

        atlas = cls.from_nifti(config.imaging_dir(patient) / f"lw{name}.nii", lut,
                               name=f"{name}@{patient}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, data=atlas.data, affine=atlas.affine)
        return atlas

    # ---------------------------------------------------------------------- geometry

    @property
    def voxel_sizes(self) -> np.ndarray:
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    def world_to_voxel(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=float)
        homogeneous = np.append(xyz, 1.0)
        return (self.inv_affine @ homogeneous)[:3]

    def voxel_to_world(self, ijk: np.ndarray) -> np.ndarray:
        ijk = np.asarray(ijk, dtype=float)
        return (self.affine @ np.append(ijk, 1.0))[:3]

    def _index(self, ijk: np.ndarray) -> int | None:
        i, j, k = (int(round(v)) for v in ijk)
        if not (0 <= i < self.data.shape[0] and 0 <= j < self.data.shape[1]
                and 0 <= k < self.data.shape[2]):
            return None
        return int(self.data[i, j, k])

    # ----------------------------------------------------------------------- lookups

    def label_of(self, index: int) -> str:
        return self.lut.get(index, "Unknown")

    def lookup_point(self, xyz: np.ndarray) -> str:
        """Nearest-voxel label at a world coordinate."""
        idx = self._index(self.world_to_voxel(xyz))
        return "Unknown" if idx is None else self.label_of(idx)

    def _stencil(self, radius_mm: float) -> np.ndarray:
        """Integer voxel offsets whose *world* displacement is within ``radius_mm``.

        Cached **on the instance**, not in an `lru_cache`.  A module-level cache keyed by
        ``self`` keeps every Atlas it has seen alive; with a per-participant atlas at
        ~230 MB and two atlases per participant that is several GB pinned in memory, and
        the run slows to a crawl once it starts swapping.
        """
        cached = self._stencils.get(radius_mm)
        if cached is not None:
            return cached
        self._stencils[radius_mm] = stencil = self._build_stencil(radius_mm)
        return stencil

    def _build_stencil(self, radius_mm: float) -> np.ndarray:
        if radius_mm <= 0:
            return np.zeros((1, 3), dtype=int)
        half = np.ceil(radius_mm / self.voxel_sizes).astype(int)
        ranges = [np.arange(-h, h + 1) for h in half]
        offsets = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
        world = offsets @ self.affine[:3, :3].T          # voxel offset -> mm offset
        return offsets[np.linalg.norm(world, axis=1) <= radius_mm]

    def lookup_sphere(self, xyz: np.ndarray, radius_mm: float = 3.0,
                      normalise: str = "sphere") -> dict[str, float]:
        """Label -> occupancy fraction within a sphere around a world coordinate.

        ``normalise="sphere"`` divides by every in-bounds voxel in the sphere, so the
        returned fractions sum to **less** than 1 whenever part of the sphere falls on
        unlabelled background -- which is LeGUI's own convention and is what makes its
        probabilities comparable across contacts.  ``normalise="labelled"`` divides by
        the labelled voxels only, so the fractions sum to 1.

        Index 0 is background and is never returned as a label.
        """
        centre = np.round(self.world_to_voxel(xyz)).astype(int)
        voxels = centre + self._stencil(float(radius_mm))
        shape = self.data.shape
        inside = np.all((voxels >= 0) & (voxels < np.asarray(shape)), axis=1)
        voxels = voxels[inside]
        if len(voxels) == 0:
            return {}
        values = self.data[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
        indices, counts = np.unique(values, return_counts=True)

        denominator = len(voxels) if normalise == "sphere" else int(counts[indices != 0].sum())
        if denominator == 0:
            return {}
        out: dict[str, float] = {}
        for index, count in zip(indices, counts):
            if int(index) == 0:
                continue
            out[self.label_of(int(index))] = out.get(self.label_of(int(index)), 0.0) + count / denominator
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    # ---------------------------------------------------------------- grey-matter mask

    def is_gray(self, label: str) -> bool:
        """Whether a label names grey matter, as opposed to white matter, CSF or background.

        Grey matter, not strictly *cortex*: hippocampus and amygdala are legitimate
        recording targets in this cohort (84 contacts between them) and must count as
        assignable, so the test is exclusion-based rather than a cortical whitelist.

        Substring matching, case-insensitive, because the three LUTs word things
        differently ("Left Cerebral White Matter" vs "L White Matter").
        """
        if not label:
            return False
        low = label.lower()
        return not any(token in low for token in config.NON_GRAY)

    @functools.cached_property
    def gray_indices(self) -> set[int]:
        return {i for i, name in self.lut.items() if self.is_gray(name)}

    @functools.cached_property
    def gray_mask(self) -> np.ndarray:
        """Boolean volume, True where the voxel carries a grey-matter label."""
        return np.isin(self.data, np.fromiter(self.gray_indices, dtype=self.data.dtype)
                       if self.gray_indices else np.array([], dtype=self.data.dtype))

    def dominant_gray(self, xyz: np.ndarray, radius_mm: float = 3.0) -> tuple[str, float]:
        """Highest-occupancy *grey-matter* label in the sphere, and its share.

        The share is taken **among the grey-matter voxels**, not over the whole sphere:
        it answers "of the grey matter within reach, how much of it is this parcel",
        which is the confidence that matters for the assignment.  Normalising over the
        sphere instead would score a contact sitting cleanly in one gyrus at ~0.4 merely
        because the rest of its sphere is white matter, making any threshold on it
        meaningless.  Use :meth:`gray_fraction` for how much of the sphere is grey at all
        -- the two answer different questions and both are reported.

        Returns ``("", 0.0)`` when the sphere holds no grey matter at all -- the signal
        that the contact needs relocating, not an error.
        """
        probs = self.lookup_sphere(xyz, radius_mm)
        gray = {k: v for k, v in probs.items() if self.is_gray(k)}
        if not gray:
            return "", 0.0
        total = sum(gray.values())
        label = max(gray, key=gray.get)
        return label, gray[label] / total

    def gray_fraction(self, xyz: np.ndarray, radius_mm: float = 3.0) -> float:
        probs = self.lookup_sphere(xyz, radius_mm)
        return sum(v for k, v in probs.items() if self.is_gray(k))


# ------------------------------------------------------------------------- LUT parsing

_QUOTED = re.compile(r"'([^']*)'")


def parse_lut(path: str | Path) -> tuple[dict[int, str], dict[int, str]]:
    """Parse a LeGUI atlas lookup table.

    Three shapes occur across the shipped atlases::

        4    3rd Ventricle                        # NMM
        102  Area s32                             # Anat
        1    'L Precentral Gyrus'  'L Frontal'    # AnatMacro -- second column is the lobe

    Returns ``(index -> name, index -> extra)``; ``extra`` is empty for the first two.
    """
    lut: dict[int, str] = {}
    extras: dict[int, str] = {}
    for raw in Path(path).read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        head, _, rest = line.partition("\t")
        if not rest:
            head, _, rest = line.partition(" ")
        try:
            index = int(head.strip())
        except ValueError:
            continue
        quoted = _QUOTED.findall(rest)
        if quoted:
            lut[index] = quoted[0].strip()
            if len(quoted) > 1:
                extras[index] = quoted[1].strip()
        else:
            fields = [f.strip() for f in rest.split("\t") if f.strip()]
            if not fields:
                continue
            lut[index] = fields[0]
            if len(fields) > 1:
                extras[index] = fields[1]
    return lut, extras
