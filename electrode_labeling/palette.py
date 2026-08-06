"""Region colours for the coverage figures.

**The named regions and their hues are pinned literals, never derived from contact
counts.** Colour has to follow the region, not its rank: if the named set were computed
as "the top 16 by count", adding AZ or EH later would silently repaint regions and
invalidate every figure already produced. `tests/test_palette_mesh.py` asserts the pinned
set.

Sixteen regions are named and everything else is grey `other`. The sixteen were chosen as
the most-covered regions at the time of pinning (72% of surgeon-kept contacts); the
remaining 34 labels are individually too sparse to read on a brain.

## Colour is not sufficient identity here, and the figure should not pretend otherwise

A brain scatter is an *all-pairs* form -- every colour is on screen simultaneously -- and
`dataviz`'s validator is unambiguous that such a form cannot clear the colourblind floors
past about three hues. Even a six-hue set fails (`green`/`orange` protan dE 3.2;
`red`/`orange` normal-vision dE 7.1). Sixteen categories certainly cannot. Two otherwise
appealing hues were dropped outright for failing the chroma floor -- brown `#8c564b` and
mauve `#b07aa1` read as grey, and grey is reserved for `other`.

Three things carry identity instead of relying on hue alone:

1. **Anatomical hue families** below reduce 16 categories to 9 base hues, and grouping by
   anatomy makes the family itself informative rather than decorative.
2. **A facet figure** (`viz.cohort_regions_facet`) shows one region per panel against grey.
3. **A table view** already exists and is tracked -- `coverage.csv`, `roi_summary.csv`.

Base hues are the `dataviz` reference palette's validated steps where possible; within a
family, lighter = anterior. The darkest member of every family is exactly the validated
base hue, so the *between-family* separations the validator did check are preserved
unchanged, and the within-family split is a secondary, same-hue distinction.
"""
from __future__ import annotations

import colorsys

#: grey for every region not named below.  Reserved -- no family may resolve to grey.
OTHER = "other"
OTHER_COLOR = "#9a9a9a"

#: family -> (base hex, members ordered anterior/superficial first).
#: The order within a family is the shading order: first is lightest.
#:
#: **Which hue goes to which family is chosen to keep the confusable pairs apart on the
#: brain.** The validator's worst pairs for these nine hues are orange/green (protan
#: dE 3.2) and aqua/cyan (normal-vision dE 12.7), and no re-stepping fixes that -- the
#: red-green confusion is intrinsic.  What *is* controllable is where those hues land:
#: orange and green sit on medial temporal and parietal, and aqua and cyan on superior
#: temporal and frontal, so each confusable pair is separated by most of a hemisphere and
#: position resolves what hue cannot.  An earlier assignment had green on fusiform and
#: orange on medial temporal -- adjacent ventral structures, the worst possible placement.
FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "middle temporal":  ("#2a78d6", ("aMTG", "pMTG")),
    "superior temporal": ("#1baf7a", ("aSTG", "pSTG")),
    "inferior temporal": ("#4a3aa7", ("aITG", "pITG")),
    "fusiform":         ("#b5176b", ("aFus", "pFus")),
    "medial temporal":  ("#eb6834", ("Left Amygdala", "Left Hippocampus")),
    "frontal":          ("#00b8d4", ("Left POrG posterior orbital gyrus",
                                     "Left TrIFG triangular part of the inferior frontal gyrus",
                                     "Left MFG middle frontal gyrus")),
    "temporal pole":    ("#eda100", ("Left TMP temporal pole",)),
    "insula":           ("#e87ba4", ("Left AIns anterior insula",)),
    "parietal":         ("#008300", ("Left SMG supramarginal gyrus",)),
}

#: Short names for the legend.  Pinned rather than parsed out of the atlas string: NMM
#: labels embed an abbreviation ("Left MFG middle frontal gyrus") and one of them is far
#: too long to sit in a legend.
DISPLAY_NAME: dict[str, str] = {
    "aMTG": "aMTG", "pMTG": "pMTG",
    "aSTG": "aSTG", "pSTG": "pSTG",
    "aITG": "aITG", "pITG": "pITG",
    "aFus": "aFus", "pFus": "pFus",
    "Left Amygdala": "amygdala",
    "Left Hippocampus": "hippocampus",
    "Left POrG posterior orbital gyrus": "posterior orbital",
    "Left TrIFG triangular part of the inferior frontal gyrus": "triangular IFG",
    "Left MFG middle frontal gyrus": "middle frontal",
    "Left TMP temporal pole": "temporal pole",
    "Left AIns anterior insula": "anterior insula",
    "Left SMG supramarginal gyrus": "supramarginal",
    OTHER: "other",
}

#: How far each member of a family is blended towards white, by family size.  The last
#: member is always 0.0, i.e. exactly the validated base hue.
_BLEND = {1: (0.0,), 2: (0.42, 0.0), 3: (0.52, 0.26, 0.0)}

#: Per-family override.  Lightening a hue moves it towards its neighbours as well as
#: towards white, and for crimson the standard 0.42 step produced a pale pink almost
#: identical to the insula's magenta -- two shades from *different* families reading as one
#: colour, which is worse than a weak within-family contrast.  Fusiform is lightened less
#: so `aFus` stays recognisably crimson.
_BLEND_OVERRIDE = {"fusiform": (0.26, 0.0)}


def _blend_for(family: str, n: int) -> tuple[float, ...]:
    return _BLEND_OVERRIDE.get(family, _BLEND[n])


def _lighten(hex_color: str, amount: float) -> str:
    """Blend towards white by `amount`, preserving hue."""
    if amount <= 0:
        return hex_color
    rgb = tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    blended = tuple(c + (1.0 - c) * amount for c in rgb)
    return "#%02x%02x%02x" % tuple(round(c * 255) for c in blended)


def region_colors() -> dict[str, str]:
    """label -> hex, for the named regions plus `other`."""
    out: dict[str, str] = {}
    for family, (base, members) in FAMILIES.items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            out[member] = _lighten(base, amount)
    out[OTHER] = OTHER_COLOR
    return out


#: The pinned named set, in legend order (family order, then within-family order).
NAMED: tuple[str, ...] = tuple(m for _, members in FAMILIES.values() for m in members)

BASE_HUES: tuple[str, ...] = tuple(base for base, _ in FAMILIES.values())


def color_of(label: str) -> str:
    return region_colors().get(label, OTHER_COLOR)


def display(label: str) -> str:
    return DISPLAY_NAME.get(label, label)


def assign(labels) -> list[str]:
    """Map a sequence of atlas labels to colours, unnamed regions to the `other` grey."""
    lookup = region_colors()
    return [lookup.get(str(label), OTHER_COLOR) for label in labels]


def legend_entries() -> list[tuple[str, str, str]]:
    """`(family, display name, hex)` in legend order, ending with `other`."""
    entries = []
    for family, (base, members) in FAMILIES.items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            entries.append((family, display(member), _lighten(base, amount)))
    entries.append(("", display(OTHER), OTHER_COLOR))
    return entries


def luminance(hex_color: str) -> float:
    """HLS lightness -- used by the test that anterior shades are lighter."""
    rgb = tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hls(*rgb)[1]
