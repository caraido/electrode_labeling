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

from . import config, mesh as mesh_mod, palette, report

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

BRAIN_TINT = np.array([0.78, 0.76, 0.80])
ALPHA_FRONT = 0.20
ALPHA_BACK = 0.10
AMBIENT = 0.35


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
    """Projected triangles, their depth, and their shade under a headlight.

    ``facing > 0`` is a face turned towards the camera.  Lighting is *camlight* +
    *dull material*: diffuse only, no specular term.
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
    intensity = AMBIENT + (1.0 - AMBIENT) * np.clip(facing, 0.0, 1.0)
    return polygons, face_depth, facing, intensity[:, None] * BRAIN_TINT[None, :]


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
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    polygons, face_depth, facing, shade = shaded_faces(surface, view)
    select = facing > 0 if front else facing <= 0
    if not select.any():
        return None
    order = np.argsort(face_depth[select])                      # far first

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
    collection = PolyCollection(polygons[select][order], facecolors=shade[select][order],
                               edgecolors=shade[select][order], linewidths=0.4)
    ax.add_collection(collection)
    figure.canvas.draw()

    rgba = np.asarray(figure.canvas.buffer_rgba()).astype(float) / 255.0
    rgba[..., 3] *= alpha                                       # the shell's transparency
    return rgba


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

def _region_colors(df: pd.DataFrame) -> list[str]:
    return palette.assign(df["primary_label"])


def cohort_mni(contacts: pd.DataFrame, outdir=None):
    """All participants' contacts on one translucent MNI brain, coloured by region."""
    outdir = outdir or config.OUTPUT / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.with_display_id(contacts[contacts.surgeon_kept])
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)
    xyz = df[["x_snap", "y_snap", "z_snap"]].to_numpy(float)
    colors = _region_colors(df)

    fig = plt.figure(figsize=(12.0, 4.6))
    grid = fig.add_gridspec(1, 3, wspace=0.02, left=0.01, right=0.99, top=0.92, bottom=0.26)
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        _draw_panel(ax, surface, view, xyz, colors, half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    _region_legend(fig)
    fig.text(0.012, 0.965, f"{len(df)} contacts, {df.display_id.nunique()} participants",
             ha="left", fontsize=9)
    _source_data(df, outdir, "00_cohort_mni_3view")
    return _save(fig, outdir / "00_cohort_mni_3view")


def _region_legend(fig, ncol: int = 6):
    """Legend grouped by hue family, with the shading rule stated."""
    handles, labels = [], []
    for _, name, color in palette.legend_entries():
        handles.append(plt.Line2D([], [], marker="o", ls="", markersize=5.5,
                                  markerfacecolor=color, markeredgecolor="white",
                                  markeredgewidth=0.4))
        labels.append(name)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
               fontsize=8, handletextpad=0.3, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.008,
             "hue = gyrus family; lighter = anterior. Grey = the 34 regions not named "
             "individually.",
             ha="center", fontsize=6.8, color="0.35")


# ------------------------------------------------------------------------ facet figure

def cohort_regions_facet(contacts: pd.DataFrame, outdir=None, view=None):
    """One panel per named region -- the region coloured, every other contact grey.

    A brain scatter puts every colour on screen at once, and no 16-hue palette survives
    that (see :mod:`palette`).  This figure is where a reader actually resolves "where is
    pFus", without having to separate sixteen hues by eye.
    """
    outdir = outdir or config.OUTPUT / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    view = view or COHORT_VIEWS[0]

    df = contacts[contacts.surgeon_kept]
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], [view])
    xyz = df[["x_snap", "y_snap", "z_snap"]].to_numpy(float)
    colors = palette.region_colors()

    named = list(palette.NAMED)
    ncol, nrow = 4, int(np.ceil(len(named) / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.5 * ncol, 2.2 * nrow))
    for ax, label in zip(axes.ravel(), named):
        hit = (df["primary_label"] == label).to_numpy()
        panel_colors = [colors[label] if h else "#dcdcdc" for h in hit]
        # Highlighted contacts last so they are never hidden under the grey ones.
        _draw_panel(ax, surface, view, xyz[np.argsort(hit)],
                    list(np.asarray(panel_colors, dtype=object)[np.argsort(hit)]),
                    size=9, half=half, edge="none", alpha_front=0.16)
        ax.set_title(f"{palette.display(label)}  (n={int(hit.sum())})", fontsize=8, pad=3)
    for ax in axes.ravel()[len(named):]:
        ax.axis("off")
    fig.suptitle("Contacts by region — one region highlighted per panel, "
                 f"{view['title']} view", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _source_data(report.with_display_id(df), outdir, "01_cohort_mni_regions_facet")
    return _save(fig, outdir / "01_cohort_mni_regions_facet")


# ------------------------------------------------------- cohort by participant, and QC

def cohort_by_participant(contacts: pd.DataFrame, outdir=None):
    """The same coverage coloured by participant, using the paper's fixed colours."""
    outdir = outdir or config.OUTPUT / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.with_display_id(contacts[contacts.surgeon_kept])
    people = report.participants().set_index("display_id")
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)
    xyz = df[["x_snap", "y_snap", "z_snap"]].to_numpy(float)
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
    _source_data(df, outdir, "02_cohort_mni_by_participant", extra=["color_participant"],
                 assign={"color_participant": colors})
    return _save(fig, outdir / "02_cohort_mni_by_participant")


def cohort_tissue_discordance(contacts: pd.DataFrame, outdir=None):
    """Coverage coloured by whether the clinical and LeGUI tissue calls agree.

    The spatial pattern is the point: discordance clustered along one shank means a
    localisation problem on that electrode, whereas discordance scattered across the brain
    is a segmentation threshold behaving as expected near grey/white boundaries.
    """
    outdir = outdir or config.OUTPUT / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    df = contacts[contacts.surgeon_kept].copy()
    df["discordant"] = df["legui_type"] != "Gray"
    surface = mesh_mod.mni_surface()
    half = _common_half_width(surface[0], COHORT_VIEWS)

    fig = plt.figure(figsize=(11.5, 5.0))
    grid = fig.add_gridspec(1, 3, wspace=0.03, top=0.92, bottom=0.16)
    ordered = df.sort_values("discordant")                  # discordant drawn last
    xyz = ordered[["x_snap", "y_snap", "z_snap"]].to_numpy(float)
    colors = ["#d62728" if d else "#b8b8b8" for d in ordered["discordant"]]
    for column, view in enumerate(COHORT_VIEWS):
        ax = fig.add_subplot(grid[0, column])
        _draw_panel(ax, surface, view, xyz, colors, half=half, cues=view["cues"])
        ax.set_title(view["title"], fontsize=9, pad=4)

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=c,
                          markeredgecolor="white", markeredgewidth=0.4, label=l)
               for c, l in [("#b8b8b8", "agree"),
                            ("#d62728", "clinical grey, LeGUI not")]]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.02))
    n = int(df.discordant.sum())
    fig.text(0.012, 0.965,
             f"tissue-call discordance: {n} of {len(df)} surgeon-kept contacts",
             ha="left", fontsize=9)
    _source_data(report.with_display_id(ordered), outdir,
                 "03_cohort_mni_tissue_discordance",
                 extra=["legui_type", "discordant"])
    return _save(fig, outdir / "03_cohort_mni_tissue_discordance")


# --------------------------------------------------------------- per-participant figure

def best_view(points: np.ndarray, azimuths=np.arange(0, 360, 10.0),
              elevations=(-30.0, -15.0, 0.0, 15.0, 30.0)) -> tuple[float, float]:
    """The viewing angle that separates contacts best.

    Scored by the 1st percentile of pairwise projected distances rather than the strict
    minimum: the strict minimum is set by whichever single pair happens to be closest and
    swings wildly between neighbouring angles, which makes the chosen view unstable and so
    not reproducible in any useful sense.
    """
    best, best_score = (45.0, 15.0), -np.inf
    for azim in azimuths:
        for elev in elevations:
            u, v, _ = project(points, (azim, elev))
            xy = np.column_stack([u, v])
            distances = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
            distances = distances[~np.eye(len(xy), dtype=bool)]
            score = float(np.percentile(distances, 1))
            if score > best_score:
                best, best_score = (float(azim), float(elev)), score
    return best


def patient_native(contacts: pd.DataFrame, patient: str, outdir=None, view=None):
    """One participant's contacts on their own surface, in native space, by region.

    Positions are the **native-space** snapped coordinates, so what is drawn is where the
    label says the contact is.  The label itself comes from the MNI run; the two are
    computed in spaces related by a nonlinear warp, so they can in principle disagree near
    a parcel boundary -- `report.native_label_disagreement` counts how often.
    """
    outdir = outdir or config.OUTPUT / "figures" / "patient_native"
    outdir.mkdir(parents=True, exist_ok=True)

    df = report.with_display_id(contacts[(contacts.patient == patient)
                                         & contacts.surgeon_kept])
    display_id = df["display_id"].iloc[0]
    surface = mesh_mod.patient_surface(patient)
    xyz = df[["x_native_snap", "y_native_snap", "z_native_snap"]].to_numpy(float)

    azim, elev = view if view is not None else best_view(xyz)
    right, up, _ = _basis((azim, elev))

    fig, ax = plt.subplots(figsize=(5.6, 6.3))
    _draw_panel(ax, surface, (azim, elev), xyz, _region_colors(df), size=26,
                cues=_cues_for_basis(right, up))
    ax.set_title(f"{display_id} — {len(df)} contacts\n"
                 f"azim {azim:.0f}°, elev {elev:.0f}° (native space)", fontsize=9)

    # Only the regions this participant actually has: a full 17-entry legend on a
    # single-participant panel is mostly entries with nothing to point at.
    colors = palette.region_colors()
    present = [label for label in list(palette.NAMED) + [palette.OTHER]
               if (df["primary_label"] == label).any()
               or (label == palette.OTHER and (~df["primary_label"].isin(palette.NAMED)).any())]
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=5,
                          markerfacecolor=colors.get(label, palette.OTHER_COLOR),
                          markeredgecolor="white", markeredgewidth=0.4,
                          label=palette.display(label))
               for label in present]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(bottom=0.16, top=0.93)

    _source_data(df, outdir, f"{display_id}_native")
    paths = _save(fig, outdir / f"{display_id}_native")
    return paths, (azim, elev)


def all_patients_native(contacts: pd.DataFrame, outdir=None) -> pd.DataFrame:
    rows = []
    for patient in config.patients():
        paths, (azim, elev) = patient_native(contacts, patient, outdir)
        rows.append({"patient": patient, "azim_deg": azim, "elev_deg": elev,
                     "png": paths[0], "pdf": paths[1]})
    return report.with_display_id(pd.DataFrame(rows))


# ------------------------------------------------------------------------------ output

def _source_data(df: pd.DataFrame, outdir, stem: str, extra=None, assign=None):
    """The arrays actually plotted, so each figure is reproducible from its own data."""
    directory = outdir / "source_data"
    directory.mkdir(parents=True, exist_ok=True)
    columns = ["display_id", "contact", "primary_label",
               "x_snap", "y_snap", "z_snap",
               "x_native_snap", "y_native_snap", "z_native_snap"] + list(extra or [])
    out = df[[c for c in columns if c in df.columns]].copy()
    out["color_region"] = palette.assign(df["primary_label"])
    for name, values in (assign or {}).items():
        out[name] = list(values)
    out.to_csv(directory / f"{stem}.csv", index=False)


def _save(fig, stem):
    png, pdf = f"{stem}.png", f"{stem}.pdf"
    fig.savefig(png, dpi=400, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return png, pdf
