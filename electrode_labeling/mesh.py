"""Triangulated brain surfaces for the coverage figures.

Two sources, one representation:

* **MNI** -- an isosurface of the NMM atlas volume with cerebellum, brainstem, ventricles
  and background removed.  Built from the atlas the labels themselves come from, so the mesh
  is in exactly the coordinate space of `ElecXYZMNIProj` and nothing is resampled.
  Excluding the cerebellum is not cosmetic: in the inferior view it would sit directly over
  the ventral-temporal contacts, which is where this cohort's fusiform coverage is.
* **Per participant** -- `BrainSurfRaw` from LeGUI's `Surfaces.mat`, which is already a
  real mesh (~119k vertices / 238k faces) in the participant's native space.

Both are decimated to a few tens of thousands of faces and cached.  matplotlib draws
polygons one at a time, so a 238k-face mesh is both slow to render and enormous once
embedded in a PDF.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config, legui
from .atlas import Atlas

CACHE = config.PROJECT / "atlases" / "meshes"


# ------------------------------------------------------------------ mesh construction

def surface_from_volume(volume: np.ndarray, affine: np.ndarray, level: float = 0.5,
                        smooth_sigma: float = 1.2, step: int = 1):
    """Isosurface of a binary volume, in world coordinates.

    The volume is smoothed before extraction: a label mask has hard voxel edges, and
    marching cubes on it produces a visibly faceted surface.
    """
    from skimage import measure                       # imported late: heavy, optional

    field = ndimage.gaussian_filter(volume.astype(float), smooth_sigma)
    verts, faces, _, _ = measure.marching_cubes(field, level=level, step_size=step)
    homogeneous = np.hstack([verts, np.ones((len(verts), 1))])
    return (affine @ homogeneous.T).T[:, :3], faces.astype(int)


def decimate(vertices: np.ndarray, faces: np.ndarray, grid_mm: float = 2.5):
    """Vertex-clustering decimation: snap vertices to a grid, keep one per cell.

    Chosen over a proper edge-collapse decimator because it needs no dependency and, for a
    shell drawn at 20% opacity, the quality difference is invisible.  Degenerate faces --
    those whose corners collapsed into the same cell -- are dropped.
    """
    keys = np.floor(vertices / grid_mm).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)

    # Cluster representative is the centroid of its members, which smooths as it decimates.
    n_clusters = len(counts)
    summed = np.zeros((n_clusters, 3))
    np.add.at(summed, inverse, vertices)
    new_vertices = summed / counts[:, None]

    new_faces = inverse[faces]
    keep = ((new_faces[:, 0] != new_faces[:, 1]) &
            (new_faces[:, 1] != new_faces[:, 2]) &
            (new_faces[:, 0] != new_faces[:, 2]))
    return _drop_unused(new_vertices, new_faces[keep])


def _drop_unused(vertices: np.ndarray, faces: np.ndarray):
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces]


def laplacian_smooth(vertices: np.ndarray, faces: np.ndarray, iterations: int = 6,
                     factor: float = 0.5):
    """Move each vertex towards the mean of its neighbours."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    order = np.argsort(edges[:, 0])
    edges = edges[order]
    degree = np.bincount(edges[:, 0], minlength=len(vertices)).astype(float)
    degree[degree == 0] = 1.0

    out = vertices.copy()
    for _ in range(iterations):
        neighbour_sum = np.zeros_like(out)
        np.add.at(neighbour_sum, edges[:, 0], out[edges[:, 1]])
        out += factor * (neighbour_sum / degree[:, None] - out)
    return out


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, outward-facing.

    Area weighting comes free from *not* normalising the face cross-products before
    accumulating them: the cross-product magnitude is twice the triangle area.
    """
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    normals = np.zeros_like(vertices)
    for column in range(3):
        np.add.at(normals, faces[:, column], face_normals)

    outward = vertices - vertices.mean(axis=0)

    # Vertex-clustering decimation can leave a vertex on just two faces whose normals
    # cancel exactly, giving a zero-length normal that would shade as a black speck.
    # Fall back to the outward radial direction, which is right for a closed shell.
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    degenerate = lengths[:, 0] < 1e-12
    if degenerate.any():
        normals[degenerate] = outward[degenerate]
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    normals /= lengths

    # Marching cubes and LeGUI do not agree on winding, so orient against the centroid.
    # A real cortical surface is concave in places, so this fixes the *global* sense --
    # a minority of vertices legitimately point inward.
    if float(np.sum(normals * outward)) < 0:
        normals = -normals
    return normals


# ------------------------------------------------------------------------- the meshes

def _cached(name: str, build):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.npz"
    if path.exists():
        data = np.load(path)
        return data["vertices"], data["faces"], data["normals"]
    vertices, faces = build()
    normals = vertex_normals(vertices, faces)
    np.savez_compressed(path, vertices=vertices, faces=faces, normals=normals)
    return vertices, faces, normals


def mni_surface(grid_mm: float = 1.5):
    """Cerebrum-only MNI surface, from the NMM atlas volume.

    **Rebuilt for gyral detail, which the previous version destroyed.**  It smoothed four
    times in a row -- `binary_closing(iterations=2)`, a 1.2 sigma Gaussian, 2.2 mm vertex
    clustering whose representative is a cluster centroid, then six Laplacian passes -- and
    the result was a shell with no sulci but the Sylvian fissure.  Two contacts on opposite
    banks of a sulcus sat on one smooth bulge.

    What actually fixed it, in order of effect:

    * **No `binary_closing`.**  It added 6,586 voxels, and what it filled was sulcal space --
      it welded opposite banks together.  It existed to seal pinholes, and `binary_fill_holes`
      already does that without closing sulci.
    * **One Laplacian pass, not six**, and 1.5 mm clustering rather than 2.2 mm.
    * The Gaussian stays, at 1.0: marching cubes on an unsmoothed label volume gives a
      visibly faceted, voxel-staircased surface.  The goal is to remove staircasing, not
      anatomy.

    **The source stays NMM (1.5 mm), and that was measured, not assumed.**  The 1 mm atlases
    LeGUI also ships were tried first, on the reasoning that 3.4x the sampling would buy
    detail for free.  It does the opposite.  `Anat.nii` cannot even be masked -- 40 of the 140
    label values present in it, including the six largest, are absent from `Anat.txt`.
    `AnatMacro.nii` names all 116 of its labels, but both 1 mm volumes are drawn slice by
    slice and their outer boundary steps in z: rendered with *no decimation at all* the result
    is covered in horizontal terraces, so the artifact is in the atlas, not in this pipeline.
    NMM at 1.5 mm has no terracing and gives cleaner sulci at a fifth of the faces.
    """
    def build():
        atlas = Atlas.legui("NMM")
        # Ventricles join the list for a specific reason.  The 4th ventricle sits between
        # brainstem and cerebellum, so once those are removed it is no longer enclosed by
        # anything and survives as a bare stalk hanging 7 mm below the temporal lobe -- a
        # visible spur in every previous figure.  Dropping ventricles outright is safe
        # because `binary_fill_holes` restores the ones that *are* interior: of 431,894
        # voxels only 292 change, which are exactly the exterior 4th-ventricle ones.
        excluded = {i for i, name in atlas.lut.items()
                    if any(token in name.lower()
                           for token in ("cerebell", "brain stem", "brainstem", "vessel",
                                         "ventricle"))}
        mask = (atlas.data > 0) & ~np.isin(atlas.data,
                                           np.fromiter(excluded, dtype=atlas.data.dtype))
        # Removing the cerebellum is not cosmetic: in the inferior view it sits directly over
        # the ventral-temporal contacts, which is where this cohort's fusiform coverage is.
        mask = ndimage.binary_fill_holes(mask)
        mask = _largest_component(mask)
        vertices, faces = surface_from_volume(mask.astype(float), atlas.affine,
                                              smooth_sigma=1.0)
        vertices, faces = decimate(vertices, faces, grid_mm)
        return laplacian_smooth(vertices, faces, iterations=1), faces

    return _cached(f"mni_cerebrum_d{grid_mm:g}", build)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected blob, as LeGUI's own `LeG_genSurfaces` does.

    Belt and braces rather than the fix: excluding the ventricles already leaves a single
    component.  This is here so that a future change to the exclusion list cannot silently
    reintroduce a floating fragment.
    """
    labelled, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    return labelled == sizes.argmax()


def patient_surface(patient: str, grid_mm: float = 1.2):
    """One participant's own brain surface, in native space.

    Starts from LeGUI's `BrainSurfRaw`, which is already a real surface with real gyri, so
    this only needs the decimation and relaxation kept light enough not to iron them out.
    """
    def build():
        vertices, faces = legui.read_surfaces(config.surfaces(patient))
        vertices, faces = decimate(vertices, faces, grid_mm)
        return laplacian_smooth(vertices, faces, iterations=1), faces

    return _cached(f"native_{patient}_d{grid_mm:g}", build)
