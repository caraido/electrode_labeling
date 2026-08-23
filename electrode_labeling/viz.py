"""Coverage figures: contacts on a translucent, lit 3-D brain mesh.

The brain is a real triangulated surface (see :mod:`mesh`), shaded and drawn translucent,
not an outline.  The lighting reproduces what FieldTrip's
``ft_plot_mesh(m,'FaceAlpha',0.2); material dull; lighting gouraud; camlight`` gives:

* **camlight**  -- the light direction *is* the view direction, a headlight.
* **material dull** -- diffuse only, no specular highlight.
* **gouraud** -- per-vertex normals, averaged onto each face.  matplotlib cannot
  interpolate colour across a polygon, but on a decimated mesh the faces are small enough
  that the difference is invisible.
* **FaceAlpha 0.2** -- the front shell at 0.2; the back shell dimmer and fainter.

Draw order is what makes contacts look like they are *inside* the head rather than painted
on it::

    back-facing shell  ->  contacts  ->  front-facing shell

Meshes are drawn as rasterised collections so a PDF holds an image of the surface rather
than ~90k vector polygons, while the contacts stay vector.

Both figure families use the volume the labels come from -- the NMM atlas for MNI, the
participant's own ``BrainSurfRaw`` for native -- so the surface is in exactly the
coordinate space of the contacts and nothing is resampled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from . import config, label as label_mod, mesh as mesh_mod, palette, report

#: The cohort views, given as explicit image axes rather than azimuth/elevation.
#:
#: An anatomical figure has to state its orientation, and deriving image axes from a camera
#: angle makes that orientation an implicit consequence of a sign convention buried in the
#: basis construction.  Naming the axes directly means the figure cannot silently mirror;
#: ``cues`` is drawn on the panel so a reader can check.
#:
#: Every contact in this cohort is left-hemisphere.  Anterior is drawn to the left, the
#: usual convention for a left-hemisphere lateral view.
COHORT_VIEWS = [
    dict(title="left lateral", right=(0.0, -1.0, 0.0), up=(0.0, 0.0, 1.0),
         cues=("A", "P", "S", "I")),
    dict(title="inferior", right=(-1.0, 0.0, 0.0), up=(0.0, 1.0, 0.0),
         cues=("R", "L", "A", "P")),
    dict(title="posterior", right=(-1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
         cues=("R", "L", "S", "I")),
]

#: Cohort figures need one space for everybody, so they plot the recorded MNI coordinate.
#: Not the MNI-snapped one: relocation now happens in native space, and drawing a
#: correction that is no longer part of the method would misrepresent it.  Labels come
#: from each participant's own brain; these coordinates only place the dot.
MNI_COLUMNS = ["x", "y", "z"]

BRAIN_TINT = np.array([0.80, 0.78, 0.82])

#: Opacity of the shell where you look straight through it (face-on).  Near the silhouette
#: the ray crosses far more tissue, so the effective opacity rises -- see `_path_alpha`.
ALPHA_FRONT = 0.13
ALPHA_BACK = 0.07
ALPHA_CAP = 0.62

#: Ambient floor.  Low, so the diffuse term dominates and the gradient across the surface
#: actually describes curvature instead of reading as a flat wash.
AMBIENT = 0.18

#: A pure headlight illuminates whatever faces the camera equally, which looks flat.  A
#: second, weaker light offset up and to the left gives the surface a light side and a
#: shaded side, which is what reads as volume.
FILL_WEIGHT = 0.45
FILL_OFFSET = np.array([-0.55, 0.15, 0.62])


# ------------------------------------------------------------------------- projection

def _basis(view):
    """Orthonormal (right, up, towards-camera) for a view spec.

    Accepts an explicit ``{"right":…, "up":…}`` mapping, or an ``(azimuth, elevation)``
    pair for the per-participant figure, which searches over angles.
    """
    if isinstance(view, dict):
        right = np.asarray(view["right"], dtype=float)
        up = np.asarray(view["up"], dtype=float)
        right /= np.linalg.norm(right)
        up /= np.linalg.norm(up)
        return right, up, np.cross(right, up)

    azim, elev = np.radians(view[0]), np.radians(view[1])
    direction = np.array([np.cos(elev) * np.cos(azim),
                          np.cos(elev) * np.sin(azim),
                          np.sin(elev)])
    direction /= np.linalg.norm(direction)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(direction, world_up)) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, direction)
    right /= np.linalg.norm(right)
    return right, np.cross(direction, right), direction


def project(points: np.ndarray, view):
    """World coordinates -> (u, v) in the image plane, and depth towards the camera."""
    right, up, towards = _basis(view)
    points = np.asarray(points, dtype=float)
    return points @ right, points @ up, points @ towards


#: World axis -> anatomical letter at each end, for RAS coordinates.
_AXIS_LETTERS = {0: ("L", "R"), 1: ("P", "A"), 2: ("I", "S")}


def _cues_for_basis(right: np.ndarray, up: np.ndarray) -> tuple[str, str, str, str]:
    """Anatomical labels for an arbitrary view, as ``(left, right, top, bottom)``.

    The per-participant view is chosen by search, so its orientation is not known in
    advance.  Each image axis is matched to the world axis it most nearly follows; an
    oblique view is marked ``~``, which is more honest than an unqualified letter.
    """
    def label(vector):
        axis = int(np.argmax(np.abs(vector)))
        negative, positive = _AXIS_LETTERS[axis]
        prefix = "" if abs(vector[axis]) / np.linalg.norm(vector) > 0.9 else "~"
        return (prefix + negative, prefix + positive) if vector[axis] < 0 else \
               (prefix + positive, prefix + negative)

    right_pos, right_neg = label(right)
    up_pos, up_neg = label(up)
    return right_neg, right_pos, up_pos, up_neg


# ---------------------------------------------------------------------- mesh rendering

def shaded_faces(surface, view):
    """Projected triangles, their depth, how much they face the camera, and their shade.

    Lighting is *camlight* + *dull material* -- diffuse only, no specular -- but with a
    second, weaker light offset from the camera.  A pure headlight illuminates everything
    facing the viewer equally, which reads as a flat disc; the offset fill gives the
    surface a lit side and a shaded side, and that gradient is what makes it read as a
    volume.
    """
    vertices, faces, normals = surface
    right, up, towards = _basis(view)

    polygons = np.stack([(vertices @ right)[faces], (vertices @ up)[faces]], axis=-1)
    face_depth = (vertices @ towards)[faces].mean(axis=1)

    face_normals = normals[faces].mean(axis=1)                  # gouraud-ish
    lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    face_normals /= lengths

    facing = face_normals @ towards

    # Fill light: the camera direction nudged up and to the left, expressed in the view's
    # own frame so it stays put relative to the viewer whichever way the brain is turned.
    fill = (FILL_OFFSET[0] * right + FILL_OFFSET[1] * up + FILL_OFFSET[2] * towards)
    fill /= np.linalg.norm(fill)

    key = np.clip(facing, 0.0, 1.0)
    fill_term = np.clip(face_normals @ fill, 0.0, 1.0)
    diffuse = (key + FILL_WEIGHT * fill_term) / (1.0 + FILL_WEIGHT)
    intensity = AMBIENT + (1.0 - AMBIENT) * diffuse
    return polygons, face_depth, facing, intensity[:, None] * BRAIN_TINT[None, :]


def _path_alpha(facing: np.ndarray, base: float, cap: float = ALPHA_CAP) -> np.ndarray:
    """Opacity from the path length a viewing ray takes through the shell.

    A ray hitting the surface head-on crosses one shell thickness; one grazing the
    silhouette crosses many.  Beer-Lambert gives the transmittance for that, so opacity
    rises towards the rim:

        alpha = 1 - (1 - base) ** (1 / |n.v|)

    The visible effect is exactly what a translucent brain should do -- thin where you are
    looking through it, so contacts stay legible, and dense at the edge, which is what
    makes the shell read as solid rather than as a wash of grey.  A constant alpha gives
    neither: raise it and the interior disappears, lower it and the brain stops having a
    shape.
    """
    grazing = np.clip(np.abs(facing), 0.15, 1.0)      # floor keeps the rim finite
    return np.minimum(1.0 - (1.0 - base) ** (1.0 / grazing), cap)


def shell_image(surface, view, xlim, ylim, front: bool, alpha: float, dpi: int = 220):
    """One shell rendered **opaque into an offscreen buffer**, returned as RGBA.

    Drawing tens of thousands of translucent triangles directly does not work: every
    interior edge is covered by two antialiased polygons, so alpha composites twice there
    and the surface reads as a wireframe lattice rather than a solid shell.  Turning
    antialiasing off trades the lattice for sub-pixel gaps, and stroking each triangle in
    its fill colour makes it worse, because then the edges double-blend too.

    Compositing the shell once, as an image, removes the problem entirely: the triangles
    are opaque during rasterisation (painter's algorithm, far faces first, which is
    correct for a closed surface) and the single resulting image carries the transparency.
    It also keeps the PDF small, since the surface embeds as one image rather than ~36k
    vector polygons.
    """
    polygons, face_depth, facing, shade = shaded_faces(surface, view)
    select = facing > 0 if front else facing <= 0
    if not select.any():
        return None
    order = np.argsort(face_depth[select])                      # far first
    polygons = polygons[select][order]

    colour = _rasterise(polygons, shade[select][order], xlim, ylim, dpi)

    # Second pass carrying the per-face opacity as a greyscale image.  It has to be a
    # separate render rather than an alpha channel on the first: alpha applied per polygon
    # would composite twice along every shared edge, which is the wireframe artefact this
    # whole approach exists to avoid.  Rasterising both opaque and combining them
    # afterwards keeps each pixel the value of exactly one face.
    face_alpha = _path_alpha(facing[select][order], alpha)
    opacity = _rasterise(polygons, np.repeat(face_alpha[:, None], 3, axis=1),
                         xlim, ylim, dpi)

    rgba = colour.copy()
    rgba[..., 3] = colour[..., 3] * opacity[..., 0]
    return rgba


def _rasterise(polygons, facecolors, xlim, ylim, dpi):
    """Draw opaque polygons offscreen and return the RGBA buffer."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    width = max(xlim[1] - xlim[0], 1e-6)
    height = max(ylim[1] - ylim[0], 1e-6)
    figure = Figure(figsize=(6.0, 6.0 * height / width), dpi=dpi)
    FigureCanvasAgg(figure)
    figure.patch.set_alpha(0.0)                                 # background stays empty
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    ax.add_collection(PolyCollection(polygons, facecolors=facecolors,
                                     edgecolors=facecolors, linewidths=0.4))
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).astype(float) / 255.0


def _frame(ax, surface, view, half_width_mm=None, cues=None):
    """Fix the axes to the mesh extent and draw the orientation cues."""
    vertices = surface[0]
    u, v, _ = project(vertices, view)
    centre_u, centre_v = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
    if half_width_mm is None:
        half_u = half_v = max(u.max() - u.min(), v.max() - v.min()) / 2 + 6
    else:
        half_u, half_v = half_width_mm
    ax.set_xlim(centre_u - half_u, centre_u + half_u)
    ax.set_ylim(centre_v - half_v, centre_v + half_v)
    ax.set_aspect("equal")
    ax.axis("off")
    if cues:
        left, right_, top, bottom = cues
        style = dict(fontsize=7, color="0.35", ha="center", va="center",
                     transform=ax.transAxes)
        ax.text(0.015, 0.5, left, **style)
        ax.text(0.985, 0.5, right_, **style)
        ax.text(0.5, 0.985, top, **style)
        ax.text(0.5, 0.015, bottom, **style)


def _common_half_width(vertices: np.ndarray, views, pad: float = 6.0):
    """A single mm-per-inch scale for every panel, as ``(half_u, half_v)``.

    Separate horizontal and vertical half-extents rather than one square box: the panels
    still share a scale -- identical limits and identical box aspect -- but a lateral view
    is far wider than it is tall, and forcing it square wastes most of the panel.
    """
    half_u = half_v = 0.0
    for view in views:
        u, v, _ = project(vertices, view)
        half_u = max(half_u, (u.max() - u.min()) / 2)
        half_v = max(half_v, (v.max() - v.min()) / 2)
    return half_u + pad, half_v + pad


def _draw_panel(ax, surface, view, xyz, colors, size=17, half=None, cues=None,
                edge="white", alpha_front=ALPHA_FRONT, alpha_back=ALPHA_BACK):
    """One brain panel, drawn back-to-front so contacts sit *inside* the shell."""
    _frame(ax, surface, view, half_width_mm=half, cues=cues)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    extent = (xlim[0], xlim[1], ylim[0], ylim[1])

    back = shell_image(surface, view, xlim, ylim, front=False, alpha=alpha_back)
    if back is not None:
        ax.imshow(back, extent=extent, origin="upper", zorder=-1, interpolation="bilinear")
    if len(xyz):
        u, v, depth = project(xyz, view)
        order = np.argsort(depth)
        ax.scatter(u[order], v[order], c=np.asarray(colors, dtype=object)[order],
                   s=size, linewidths=0.3, edgecolors=edge, zorder=0)
    front = shell_image(surface, view, xlim, ylim, front=True, alpha=alpha_front)
    if front is not None:
        ax.imshow(front, extent=extent, origin="upper", zorder=1, interpolation="bilinear")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


# ------------------------------------------------------------------- cohort by region

#: Colours for the four usage states, used by the `unused` cohort figure.  Colouring by
#: *why* a contact is unused is the whole point of that panel: "the surgeons excluded this
#: shank" and "this contact is in occipital cortex we chose to drop" are different facts,
#: and one flat grey hides which is which.
#: **Region uses hue; QC uses lightness.**  With 22 chromatic categories in the region
#: palette there is no hue left that a QC figure could borrow without meaning two things
#: across a pair of figures a reader sees side by side -- red used to mean "set aside" here
#: and now means dorsal frontal in `00_cohort_used`.  Splitting the two kinds of information
#: onto different channels is the fix, and it has a side benefit: an achromatic ramp is the
#: one encoding that is exactly as legible to a colourblind reader as to anyone else.
USAGE_COLORS = {
    label_mod.CLINICAL_WHITE_MATTER: "#c4c4c4",
    label_mod.NO_GREY_LABEL: "#7a7a7a",
    label_mod.EXCLUDED_REGION: "#1a1a1a",
}
USAGE_LABELS = {
    label_mod.CLINICAL_WHITE_MATTER: "clinically excluded (white matter)",
    label_mod.NO_GREY_LABEL: "no grey matter within reach",
    label_mod.EXCLUDED_REGION: "region excluded from the analysis",
}

#: Grey for a contact that is drawn but not part of the analysis.
UNUSED_COLOR = "#c4c4c4"

#: Which label column each palette atlas draws.
#:
#: Each atlas draws its **own** analysis set: `usage_nmm` for the nmm figures, `usage_dk`
#: for the dk ones.  The two sets differ (643 and 693 contacts, 627 shared), so the panels
#: are no longer the same dots in two colourings -- which is the honest picture, and the
#: divergence itself is tabulated in `nmm_vs_dk_scope.csv`.  What follows was the old note:
#: `usage` was NMM-defined in both schemes -- there was one definition of which contacts
#: the analysis uses, and the DK figures recolour exactly those contacts.  That is what
#: makes the two sets comparable: a contact NMM calls MFG and DK calls precentral becomes a
#: visible colour change between two figures over the same dots, rather than a difference in
#: which dots are drawn at all.
_LABEL_COLUMN = {"nmm": "nmm_roi", "dk": "dk_roi"}

#: The provenance sentence each atlas's figures carry.  Different in kind, so it is stated
#: on the figure rather than left to the caption of a paper that may not repeat it.
_SCHEME_NOTE = {
    "nmm": "Labels are from each participant's own brain; positions are MNI, for display.",
    "dk": "Labels are Desikan-Killiany on the fsaverage surface (one template for "
          "everyone), from each contact's MNI position; secondary, for comparison.",
}


def _label_column(df: pd.DataFrame, atlas: str) -> str:
    column = _LABEL_COLUMN[atlas]
    if column not in df.columns:
        raise KeyError(f"{column!r} is not in the frame; run `cli dk` before the "
                       f"{atlas!r} figures")
    return column


def _region_colors(df: pd.DataFrame, atlas: str = "nmm") -> list[str]:
    """Region colour for analysis contacts, grey for everything else.

    Used by the per-participant panels, which now draw *every* localised contact: an
    electrode in white matter or in a region we set aside still gets plotted, just without
    an identity.
    """
    column = _label_column(df, atlas)
    if label_mod.USAGE_COLUMN[atlas] not in df.columns:
        return palette.assign(df[column])
    return [palette.color_of(label) if usage == label_mod.ANALYSIS else UNUSED_COLOR
            for label, usage in zip(df[column], df[label_mod.USAGE_COLUMN[atlas]])]


def _drawn_regions(df: pd.DataFrame, atlas: str = "nmm") -> set[str]:
    """The named regions this figure actually gives a colour to.

    Mirrors :func:`_region_colors` exactly -- a contact is drawn in its region's colour
    only when the atlas' `usage` column says the analysis uses it -- so the legend cannot
    disagree with the dots.  Passed to `palette.legend_entries(regions=...)`, which is
    where "a figure never names a region it did not draw" is now enforced.  The palette
    pins the widest supported scope (23), so without this a `tp`/`tpm` figure would list
    frontal regions it never plotted.
    """
    column = _label_column(df, atlas)
    usage = label_mod.USAGE_COLUMN[atlas]
    rows = df if usage not in df.columns else df[df[usage] == label_mod.ANALYSIS]
    return set(rows[column]) & set(palette.named())


def cohort_unused(contacts: pd.DataFrame, outdir=None, atlas: str = "nmm"):
    """The contacts the analysis does *not* use, coloured by why.

    A coverage figure that shows only what was kept invites the reader to assume the rest
    was never recorded.  Splitting the reason apart matters too: a clinically excluded
    shank and a contact in a region we chose to drop are different facts about the data.

    The two atlases' panels are **no longer identical**, and that is the change: each draws
    the contacts *its own* scope leaves out, so a contact NMM excludes as `parahippocampal`
    and DK includes as `aFus` appears here in one set and not the other.  Under the previous
    design `usage` was NMM-defined and both figure sets drew NMM's unused contacts.
    """
    outdir = outdir or config.figures_dir(atlas)
    outdir.mkdir(parents=True, exist_ok=True)

    usage_column = label_mod.USAGE_COLUMN[atlas]
    df = report.with_display_id(contacts[contacts[usage_column] != label_mod.ANALYSIS])
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)

    fig = plt.figure(figsize=(12.0, 4.6))
    grid = fig.add_gridspec(1, 3, wspace=0.02, left=0.01, right=0.99, top=0.92, bottom=0.20)
    # Draw the commonest state first so the rarer, more interesting ones sit on top.
    order = [label_mod.CLINICAL_WHITE_MATTER, label_mod.EXCLUDED_REGION,
             label_mod.NO_GREY_LABEL]
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        ordered = pd.concat([df[df[usage_column] == s] for s in order if (df[usage_column] == s).any()])
        _draw_panel(ax, surface, view, ordered[MNI_COLUMNS].to_numpy(float),
                    [USAGE_COLORS[s] for s in ordered[usage_column]], half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    counts = df[usage_column].value_counts()
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5,
                          markerfacecolor=USAGE_COLORS[s], markeredgecolor="white",
                          markeredgewidth=0.4,
                          label=f"{USAGE_LABELS[s]}  ({int(counts.get(s, 0))})")
               for s in order if counts.get(s, 0)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.02))
    fig.text(0.012, 0.965, f"{len(df)} contacts not used, of {len(contacts)} localised",
             ha="left", fontsize=9)
    if atlas == "dk" and "dk_dist_to_surface_mm" in df.columns:
        fig.text(0.5, 0.008,
                 f"Panels are identical to the NMM copy of this figure by construction — "
                 f"`usage` is NMM-defined, so which contacts are unused does not depend on "
                 f"DK. What the surface path adds: "
                 f"{int((df.dk_dist_to_surface_mm > 5).sum())} of these {len(df)} contacts "
                 f"sit more than 5 mm outside the fsaverage cortical surface.",
                 ha="center", fontsize=6.8, color="0.35")
    _source_data(df, outdir, "01_cohort_unused", extra=[usage_column, "exclusion_reason"],
                 atlas=atlas)
    return _save(fig, outdir / "01_cohort_unused")


def cohort_all(contacts: pd.DataFrame, outdir=None, atlas: str = "nmm"):
    """Every localised contact: analysis contacts by region, the rest grey."""
    outdir = outdir or config.figures_dir(atlas)
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.with_display_id(contacts)
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)
    # Unused first, so the analysis contacts are never hidden underneath them.
    usage_column = label_mod.USAGE_COLUMN[atlas]
    df = pd.concat([df[df[usage_column] != label_mod.ANALYSIS],
                    df[df[usage_column] == label_mod.ANALYSIS]])
    xyz = df[MNI_COLUMNS].to_numpy(float)
    colors = _region_colors(df, atlas)

    fig = plt.figure(figsize=(12.0, 4.6))
    grid = fig.add_gridspec(1, 3, wspace=0.02, left=0.01, right=0.99, top=0.92, bottom=0.26)
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        _draw_panel(ax, surface, view, xyz, colors, half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    n_used = int((df[usage_column] == label_mod.ANALYSIS).sum())
    _region_legend(fig, n_other_regions=None, unused_swatch=True, atlas=atlas,
                   regions=_drawn_regions(df, atlas))
    fig.text(0.012, 0.965,
             f"all {len(df)} localised contacts — {n_used} used, {len(df) - n_used} not",
             ha="left", fontsize=9)
    _source_data(df, outdir, "02_cohort_all", extra=[usage_column, "exclusion_reason"],
                 atlas=atlas)
    return _save(fig, outdir / "02_cohort_all")


def cohort_mni(contacts: pd.DataFrame, outdir=None, atlas: str = "nmm"):
    """The contacts the analysis uses, on one translucent MNI brain, coloured by region."""
    outdir = outdir or config.figures_dir(atlas)
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.with_display_id(report.analysis_set(contacts, atlas))
    column = _label_column(df, atlas)
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)
    xyz = df[MNI_COLUMNS].to_numpy(float)
    colors = _region_colors(df, atlas)

    fig = plt.figure(figsize=(12.0, 4.6))
    grid = fig.add_gridspec(1, 3, wspace=0.02, left=0.01, right=0.99, top=0.92, bottom=0.26)
    for column_index, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column_index])
        _draw_panel(ax, surface, view, xyz, colors, half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    named = palette.named()
    n_unnamed = int((~df[column].isin(named)).sum())
    n_other_regions = df.loc[~df[column].isin(named), column].nunique()
    _region_legend(fig, n_other_regions=n_other_regions, n_other_contacts=n_unnamed,
                   atlas=atlas, regions=_drawn_regions(df, atlas))
    fig.text(0.012, 0.965, f"{len(df)} contacts, {df.display_id.nunique()} participants",
             ha="left", fontsize=9)
    _source_data(df, outdir, "00_cohort_used", atlas=atlas)
    return _save(fig, outdir / "00_cohort_used")


def _region_legend(fig, ncol: int = 6, n_other_regions: int | None = None,
                   n_other_contacts: int | None = None, unused_swatch: bool = False,
                   atlas: str = "nmm", regions=None):
    """Legend grouped by hue family, with the shading rule stated.

    The `other` counts are computed from what was actually plotted rather than written
    into the caption: the named set is re-pinnable and the cohort is growing, so a
    hard-coded number goes stale silently.

    `regions` is what the figure drew -- see :func:`_drawn_regions`.  It is not optional in
    practice: the pinned palette covers 23 regions and no single figure draws them all.
    """
    handles, labels = [], []
    for _, name, color in palette.legend_entries(regions=regions):
        handles.append(plt.Line2D([], [], marker="o", ls="", markersize=5.5,
                                  markerfacecolor=color, markeredgecolor="white",
                                  markeredgewidth=0.4))
        labels.append(name)
    if unused_swatch:
        handles.append(plt.Line2D([], [], marker="o", ls="", markersize=5.5,
                                  markerfacecolor=UNUSED_COLOR, markeredgecolor="white",
                                  markeredgewidth=0.4))
        labels.append("not used")
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
               fontsize=8, handletextpad=0.3, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.025))
    note = "hue = gyrus family; lighter = anterior."
    if n_other_regions:
        plural = "region" if n_other_regions == 1 else "regions"
        note += (f" Grey = {n_other_contacts} contacts in {n_other_regions} {plural} "
                 f"not named individually.")
    note += " " + _SCHEME_NOTE[atlas]
    fig.text(0.5, 0.008, note, ha="center", fontsize=6.8, color="0.35")


# ------------------------------------------------------------------------ facet figure

def cohort_regions_facet(contacts: pd.DataFrame, outdir=None, view=None,
                         atlas: str = "nmm"):
    """One panel per named region -- the region coloured, every other contact grey.

    A brain scatter puts every colour on screen at once, and no 16-hue palette survives
    that (see :mod:`palette`).  This figure is where a reader actually resolves "where is
    pFus", without having to separate sixteen hues by eye.
    """
    outdir = outdir or config.figures_dir(atlas)
    outdir.mkdir(parents=True, exist_ok=True)
    view = view or COHORT_VIEWS[0]

    df = report.analysis_set(contacts, atlas)
    column = _label_column(df, atlas)
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], [view])
    xyz = df[MNI_COLUMNS].to_numpy(float)
    colors = palette.region_colors()

    named = list(palette.named())
    ncol, nrow = 4, int(np.ceil(len(named) / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.2 * nrow))
    for ax, label in zip(axes.ravel(), named):
        hit = (df[column] == label).to_numpy()
        panel_colors = [colors[label] if h else "#dcdcdc" for h in hit]
        # Highlighted contacts last so they are never hidden under the grey ones.
        _draw_panel(ax, surface, view, xyz[np.argsort(hit)],
                    list(np.asarray(panel_colors, dtype=object)[np.argsort(hit)]),
                    size=9, half=half, edge="none", alpha_front=0.16)
        ax.set_title(f"{palette.display(label)}  (n={int(hit.sum())})",
                     fontsize=8, pad=3)
    for ax in axes.ravel()[len(named):]:
        ax.axis("off")
    atlas_name = "Desikan-Killiany (fsaverage surface)" if atlas == "dk" else "NMM (native)"
    fig.suptitle(f"Contacts by region, {atlas_name} — one region highlighted per panel, "
                 f"{view['title']} view", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _source_data(report.with_display_id(df), outdir, "03_cohort_regions_facet",
                 atlas=atlas)
    return _save(fig, outdir / "03_cohort_regions_facet")


# ------------------------------------------------------- cohort by participant, and QC

def cohort_by_participant(contacts: pd.DataFrame, outdir=None, atlas: str = "nmm"):
    """The same coverage coloured by participant, using the paper's fixed colours.

    Colour comes from the participant, not the atlas, so the DK copy of this figure is
    identical to the NMM one by construction -- ``atlas`` reaches only the source-data
    CSV, which then carries the DK label for each dot.  Emitted anyway so the DK folder is
    a complete set rather than one a reader has to cross-reference.
    """
    outdir = outdir or config.figures_dir(atlas)
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.with_display_id(report.analysis_set(contacts, atlas))
    people = report.participants().set_index("display_id")
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)
    xyz = df[MNI_COLUMNS].to_numpy(float)
    colors = [people.loc[d, "color"] for d in df["display_id"]]

    fig = plt.figure(figsize=(11.5, 5.0))
    grid = fig.add_gridspec(1, 3, wspace=0.03, top=0.92, bottom=0.18)
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        _draw_panel(ax, surface, view, xyz, colors, half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5,
                          markerfacecolor=people.loc[d, "color"],
                          markeredgecolor="white", markeredgewidth=0.4, label=d)
               for d in sorted(df["display_id"].unique())]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=7.5, handletextpad=0.25, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.03))
    fig.text(0.012, 0.965, f"{len(df)} contacts, {df.display_id.nunique()} participants",
             ha="left", fontsize=9)
    _source_data(df, outdir, "04_cohort_by_participant", extra=["color_participant"],
                 assign={"color_participant": colors}, atlas=atlas)
    return _save(fig, outdir / "04_cohort_by_participant")


def cohort_tissue_discordance(contacts: pd.DataFrame, outdir=None):
    """Coverage coloured by whether the clinical and LeGUI tissue calls agree.

    The spatial pattern is the point: discordance clustered along one shank means a
    localisation problem on that electrode, whereas discordance scattered across the brain
    is a segmentation threshold behaving as expected near grey/white boundaries.

    Lives with the primary atlas: `analysis_set` is NMM-defined and `legui_type` comes from
    the same SPM segmentation the NMM path uses, so this figure has no DK counterpart.
    """
    outdir = outdir or config.figures_dir("nmm")
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.analysis_set(contacts, "nmm").copy()
    df["discordant"] = df["legui_type"] != "Gray"
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)

    fig = plt.figure(figsize=(11.5, 5.0))
    grid = fig.add_gridspec(1, 3, wspace=0.03, top=0.92, bottom=0.16)
    ordered = df.sort_values("discordant")                  # discordant drawn last
    xyz = ordered[MNI_COLUMNS].to_numpy(float)
    # Achromatic, like the other QC figures -- see USAGE_COLORS.
    colors = ["#1a1a1a" if d else "#c9c9c9" for d in ordered["discordant"]]
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        _draw_panel(ax, surface, view, xyz, colors, half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=c,
                          markeredgecolor="white", markeredgewidth=0.4, label=l)
               for c, l in [("#c9c9c9", "agree"),
                            ("#1a1a1a", "clinical grey, LeGUI not")]]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.02))
    n = int(df.discordant.sum())
    fig.text(0.012, 0.965,
             f"tissue-call discordance: {n} of {len(df)} surgeon-kept contacts",
             ha="left", fontsize=9)
    _source_data(report.with_display_id(ordered), outdir,
                 "05_cohort_tissue_discordance",
                 extra=["legui_type", "discordant"])
    return _save(fig, outdir / "05_cohort_tissue_discordance")


# ------------------------------------------------------------- NMM against DK, together

#: Green/red for agree/disagree, plus a third state for pairs the two vocabularies cannot
#: be compared on at all.  Three states, not two: folding "no counterpart in the other
#: atlas" into "disagree" would score a difference between the atlases as an error in the
#: labels.
#: Achromatic for the same reason as :data:`USAGE_COLORS` -- green and red are both region
#: hues now.  Salience runs the right way regardless: the disagreements are the darkest
#: thing on the panel and the agreements recede.
AGREEMENT_COLORS = {
    "agree": "#c9c9c9",
    "disagree": "#1a1a1a",
    "not comparable": "#8a8a8a",
}


def cohort_agreement(contacts: pd.DataFrame, outdir=None):
    """Where NMM and DK name the same structure, and where they do not.

    The only figure that puts the two labellings on the same brain.  It answers the
    question a single agreement percentage cannot: does disagreement *cluster* -- along one
    shank, or in one region, which would point at a localisation or a warp problem -- or
    does it scatter along parcel boundaries, which is what two atlases drawing lines in
    slightly different places looks like.

    The second panel row is the quantitative version of the same question: the distribution
    of distance-to-nearest-DK-boundary, split by whether the two agreed.

    Belongs to neither atlas, so it sits at the top of `figures/` rather than in `nmm/` or
    `dk/` -- the same rule the tables follow.
    """
    outdir = outdir or config.figures_dir(None)
    outdir.mkdir(parents=True, exist_ok=True)

    from . import surface as surface_mod

    # The union of the two analysis sets -- see `surface.comparison_set`. Drawing
    # NMM's set would show DK only where NMM already agreed it belonged.
    df = report.with_display_id(surface_mod.comparison_set(contacts)).copy()
    if "dk_agrees" not in df.columns:
        raise KeyError("dk_agrees is not in the frame; run `cli dk` first")
    df["state"] = np.where(~df.dk_comparable, "not comparable",
                           np.where(df.dk_agrees, "agree", "disagree"))
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)

    fig = plt.figure(figsize=(12.0, 7.2))
    grid = fig.add_gridspec(2, 3, height_ratios=[2.5, 1.0], wspace=0.02, hspace=0.28,
                            left=0.06, right=0.98, top=0.86, bottom=0.10)
    # Agreeing contacts first, so the disagreements are never hidden underneath them.
    order = ["agree", "not comparable", "disagree"]
    ordered = pd.concat([df[df.state == s] for s in order if (df.state == s).any()])
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        _draw_panel(ax, surface, view, ordered[MNI_COLUMNS].to_numpy(float),
                    [AGREEMENT_COLORS[s] for s in ordered.state], half=half,
                    cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    ax = fig.add_subplot(grid[1, :])
    bins = np.arange(0, 21, 1.0)
    for state in ("agree", "disagree"):
        values = df.loc[df.state == state, "dk_boundary_margin_mm"].dropna()
        ax.hist(values, bins=bins, color=AGREEMENT_COLORS[state], alpha=0.62,
                label=f"{state} (n={len(values)}, median {values.median():.1f} mm)")
    ax.set_xlabel("distance from the contact to the nearest DK parcel boundary, mm",
                  fontsize=8)
    ax.set_ylabel("contacts", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=7.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    counts = df.state.value_counts()
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5,
                          markerfacecolor=AGREEMENT_COLORS[s], markeredgecolor="white",
                          markeredgewidth=0.4, label=f"{s}  ({int(counts.get(s, 0))})")
               for s in order if counts.get(s, 0)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.955))
    n_comparable = int(df.dk_comparable.sum())
    n_agree = int(df.loc[df.dk_comparable, "dk_agrees"].sum())
    fig.text(0.012, 0.972,
             f"NMM (native volume) vs DK (fsaverage surface): {n_agree}/{n_comparable} "
             f"comparable contacts agree ({n_agree / max(n_comparable, 1):.1%}) "
             f"of {len(df)} in the analysis set",
             ha="left", fontsize=9)
    fig.text(0.5, 0.015,
             "'Not comparable' means one atlas has no counterpart for the other's parcel "
             "(e.g. DK's pSTS, which NMM splits between STG and MTG) — a difference "
             "between the atlases, not an error in a label.",
             ha="center", fontsize=6.8, color="0.35")
    _source_data(df, outdir, "06_nmm_vs_dk_agreement",
                 extra=["dk_label", "dk_agrees", "dk_comparable", "state",
                        "dk_boundary_margin_mm", "dk_dist_to_surface_mm"])
    return _save(fig, outdir / "06_nmm_vs_dk_agreement")


# --------------------------------------------------------------- per-participant figure

#: How firmly anterior must point to image-left before a view is acceptable.
#:
#: 0.6, not a token 0.2: the requirement is that the image's horizontal axis is
#: *predominantly* anterior-posterior, so the panel reads as a lateral-ish view with A on
#: the left and P on the right.  A weak threshold admits near-coronal views whose horizontal
#: axis is really left-right -- the orientation cues then come out as `R`/`L`, which is a
#: true label for a view nobody asked for.
ANTERIOR_LEFT_MIN = 0.6


def anterior_is_left(view) -> bool:
    """Whether this view puts anterior on the left of the image.

    Two conditions, and the second is the one that matters.  Image-right is `right`, so
    anterior (+y) is on the left when `right · +y` is negative -- but that alone admits
    near-coronal views where the horizontal axis is really left-right and anterior only
    leaks into it.  Requiring the anterior-posterior component to *dominate* is what makes
    the panel read as a lateral view with A left and P right, and it is exactly the
    condition under which the drawn orientation cues come out as `A`/`P`.

    The fix cannot be to mirror the rendered image: negating `right` flips the handedness
    of the basis, which is the same as viewing the brain from the other side and would show
    the wrong hemisphere.  The orientation has to be chosen, not corrected.
    """
    right, _, _ = _basis(view)
    return (right[1] < -ANTERIOR_LEFT_MIN) and (abs(right[1]) > abs(right[0]))


def best_view(points: np.ndarray, azimuths=np.arange(0, 360, 5.0),
              elevations=(-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0),
              anterior_left: bool = True) -> tuple[float, float]:
    """The viewing angle that separates contacts best, with anterior on the left.

    Scored by the 1st percentile of pairwise projected distances rather than the strict
    minimum: the strict minimum is set by whichever single pair happens to be closest and
    swings wildly between neighbouring angles, which makes the chosen view unstable and so
    not reproducible in any useful sense.

    The search is restricted to views that put anterior on the left *and* place the camera
    on the left of the head (every contact in this cohort is left-hemisphere, so a view
    from the right would look through the whole brain). If nothing satisfies that, the
    constraint is dropped and the caller is told, rather than a panel being emitted whose
    orientation quietly disagrees with all the others.
    """
    best, best_score, constrained = (45.0, 15.0), -np.inf, False
    for azim in azimuths:
        for elev in elevations:
            view = (float(azim), float(elev))
            if anterior_left and not (anterior_is_left(view) and _basis(view)[2][0] < 0):
                continue
            u, v, _ = project(points, view)
            xy = np.column_stack([u, v])
            distances = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
            distances = distances[~np.eye(len(xy), dtype=bool)]
            score = float(np.percentile(distances, 1))
            constrained = True
            if score > best_score:
                best, best_score = view, score

    if anterior_left and not constrained:
        print("  ! no view satisfies the anterior-left constraint; searching unconstrained")
        return best_view(points, azimuths, elevations, anterior_left=False)
    return best


def patient_native(contacts: pd.DataFrame, patient: str, outdir=None, view=None,
                   atlas: str = "nmm"):
    """One participant's contacts on their own surface, in native space, by region.

    Positions are the **native-space** snapped coordinates, so what is drawn is where the
    label says the contact is.  The label itself comes from the MNI run; the two are
    computed in spaces related by a nonlinear warp, so they can in principle disagree near
    a parcel boundary -- `report.native_label_disagreement` counts how often.

    Under ``atlas="dk"`` the geometry is unchanged and only the colour changes -- so the
    dots sit at native-space positions while their colour comes from a label derived on
    fsaverage.  That is a legitimate figure, but the mismatch is real and the panel says so
    in its subtitle rather than leaving a reader to assume the DK atlas was warped here.
    """
    outdir = outdir or config.figures_dir(atlas) / "patient_native"
    outdir.mkdir(parents=True, exist_ok=True)

    # Every localised contact, not just the analysis set: an electrode in white matter or
    # in a set-aside region is still part of what was implanted, and a per-participant
    # panel that hides it misrepresents the coverage.
    df = report.with_display_id(contacts[contacts.patient == patient])
    display_id = df["display_id"].iloc[0]
    surface = mesh_mod.patient_surface(patient)
    xyz = df[["x_native_snap", "y_native_snap", "z_native_snap"]].to_numpy(float)

    azim, elev = view if view is not None else best_view(xyz)
    right, up, _ = _basis((azim, elev))

    column = _label_column(df, atlas)
    fig, ax = plt.subplots(figsize=(5.6, 6.3))
    _draw_panel(ax, surface, (azim, elev), xyz, _region_colors(df, atlas), size=26,
                cues=_cues_for_basis(right, up))
    provenance = ("colour = Desikan-Killiany on fsaverage, position = native space"
                  if atlas == "dk" else "native space")
    ax.set_title(f"{display_id} — {len(df)} contacts\n"
                 f"azim {azim:.0f}°, elev {elev:.0f}° ({provenance})", fontsize=9)

    # Only the regions this participant actually has: a full 17-entry legend on a
    # single-participant panel is mostly entries with nothing to point at.
    colors = palette.region_colors()
    used = df[df[label_mod.USAGE_COLUMN[atlas]] == label_mod.ANALYSIS]
    present = [label for label in palette.named()
               if (used[column] == label).any()]
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5,
                          markerfacecolor=colors.get(label, palette.OTHER_COLOR),
                          markeredgecolor="white", markeredgewidth=0.4,
                          label=palette.display(label))
               for label in present]
    if (df[label_mod.USAGE_COLUMN[atlas]] != label_mod.ANALYSIS).any():
        handles.append(plt.Line2D([], [], marker="o", ls="", markersize=5,
                                  markerfacecolor=UNUSED_COLOR, markeredgecolor="white",
                                  markeredgewidth=0.4,
                                  label=f"not used ({int((df[label_mod.USAGE_COLUMN[atlas]] != label_mod.ANALYSIS).sum())})"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(bottom=0.16, top=0.93)

    _source_data(df, outdir, f"{display_id}_native", atlas=atlas)
    paths = _save(fig, outdir / f"{display_id}_native")
    return paths, (azim, elev)


def all_patients_native(contacts: pd.DataFrame, outdir=None,
                        atlas: str = "nmm", views: dict | None = None) -> pd.DataFrame:
    """Every participant's panel.

    ``views`` reuses the angles chosen for another atlas.  The DK panels must be drawn at
    the *same* angle as the NMM ones or the two cannot be compared by eye, and the angle
    search maximises separation of the dots, which does not depend on their colour anyway.
    """
    rows = []
    for patient in config.patients():
        paths, (azim, elev) = patient_native(contacts, patient, outdir, atlas=atlas,
                                             view=(views or {}).get(patient))
        rows.append({"patient": patient, "azim_deg": azim, "elev_deg": elev,
                     "png": paths[0], "pdf": paths[1]})
    return report.with_display_id(pd.DataFrame(rows))


# ------------------------------------------------------------------------------ output

def _source_data(df: pd.DataFrame, outdir, stem: str, extra=None, assign=None,
                 atlas: str = "nmm"):
    """The arrays actually plotted, so each figure is reproducible from its own data."""
    directory = outdir / "source_data"
    directory.mkdir(parents=True, exist_ok=True)
    column = _LABEL_COLUMN[atlas]
    columns = (["display_id", "contact", "nmm_label", column] + MNI_COLUMNS
               + ["x_native_snap", "y_native_snap", "z_native_snap"] + list(extra or []))
    seen, ordered = set(), []
    for name in columns:
        if name in df.columns and name not in seen:
            seen.add(name)
            ordered.append(name)
    out = df[ordered].copy()
    out["color_region"] = palette.assign(df[column])
    for name, values in (assign or {}).items():
        out[name] = list(values)
    out.to_csv(directory / f"{stem}.csv", index=False)


def _save(fig, stem):
    png, pdf = f"{stem}.png", f"{stem}.pdf"
    fig.savefig(png, dpi=400, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return png, pdf
