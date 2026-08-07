"""Region colours for the coverage figures.

## The named set is pinned in a file, and re-pinned by an explicit command

Which regions get their own colour lives in the tracked ``region_palette.json``, not in
the data.  Colour must follow the region and never its rank: if the named set were
recomputed as "the top N by count" at render time, adding a participant would silently
repaint regions and invalidate every figure already produced.

Because the cohort is still growing, re-pinning is a command rather than a hand-edit --
``python -m electrode_labeling.cli repin [--write]``.  It shows what would enter and leave
before changing anything, and only writes with ``--write``.

What makes that safe to repeat: **families are fixed in code, membership is data.**  A
region entering the named set joins its anatomical family and takes that family's hue, so a
surviving region never changes hue.  Its *shade* can shift if the family gains a member (a
two-rung ladder re-spreads to three), and ``repin`` reports exactly that.

## What actually limits this palette -- measured, not assumed

A brain scatter is an *all-pairs* form: every colour is on screen simultaneously, and no
22-category palette clears the colourblind floors.  But the colourblind constraint is **not**
what bounds the normal-vision separation, and it is worth recording how that was established,
because the intuitive answer is wrong.

Measured with CIEDE2000 over the pinned colours (ΔE ≈ 2.3 is roughly a just-noticeable
difference):

======================================================  ==========  ========
 palette                                                 worst ΔE    protan
======================================================  ==========  ========
 four-member `frontal` and `parietal` families                4.11      2.86
 same, colourblind constraint dropped, LCh shade ladder       5.01      1.59
 same + red added as an eleventh *hue*                        4.57      0.52
 **families capped at two/three (current)**                 **7.84**  **3.41**
 22 colours chosen purely for separation, no families        16.95      0.69
 theoretical ceiling for 22 colours                          ~19.2         -
======================================================  ==========  ========

Three things follow.  **Dropping the colourblind constraint buys almost nothing** -- about
one ΔE -- while costing protan viewers most of what they had; the hue assignment was always
a mitigation (put confusable pairs far apart *on the brain*), never a sacrifice of
normal-vision separation.  **Red does not help as an extra hue**, because it is perceptually
adjacent to the parietal orange; it only pays its way carrying a family of its own.  And the
real bound was **members per family** -- with four, every one of the four worst pairs in the
palette sat inside `frontal` or `parietal`.

Real headroom does exist -- 7.84 against a ceiling of ~19 -- but claiming it means giving up
hue = anatomy, which is what lets a reader parse the figure without the legend.  That is a
deliberate trade, not an oversight.

Three things carry identity instead of relying on hue alone:

1. **Anatomical hue families** reduce 22 categories to twelve base hues, and grouping by
   anatomy makes the family itself informative rather than decorative.
2. **A facet figure** (`viz.cohort_regions_facet`) shows one region per panel against grey.
3. **A table view** already exists and is tracked -- `coverage.csv`, `roi_summary.csv`.

**Region uses hue; QC uses lightness.**  With twelve chromatic families there is no hue left
for a QC figure to borrow, so `viz.USAGE_COLORS` and `viz.AGREEMENT_COLORS` are achromatic
ramps -- which also makes them the only figures here that are genuinely colourblind-safe.
A test asserts no region colour comes within ΔE 8 of a QC one.

## Two schemes, one hue language

`scheme="nmm"` (the default) covers the primary native-space labels; `scheme="dk"` covers
the fsaverage surface labels from :mod:`surface`.  What is shared is :data:`FAMILY_HUES`
itself -- so a region drawn blue in the NMM figure is drawn blue in the DK one, and the two
can be read side by side.  What differs is only which label strings belong to which family,
because the two atlases spell things differently (`Left MFG middle frontal gyrus` against
`middlefrontal`) and carve some regions differently.

Shades are not guaranteed to match across schemes: the ladder re-spreads with family size,
so DK's three-member superior-temporal family (aSTG, pSTG, pSTS) lightens differently
from NMM's two-member one.  That is the same behaviour a re-pin already has within a scheme,
and it is why the hue -- not the shade -- is the thing that carries meaning.
"""
from __future__ import annotations

import colorsys
import json
from pathlib import Path

#: grey for every region not named.  Reserved -- no family may resolve to grey.
OTHER = "other"
OTHER_COLOR = "#9a9a9a"

_ROOT = Path(__file__).resolve().parents[1]
PINNED_PATH = _ROOT / "region_palette.json"
PINNED_PATH_DK = _ROOT / "region_palette_dk.json"

#: family -> base hue.  **Fixed in code.**  Membership changes with the cohort; these do
#: not, which is what keeps a surviving region's colour stable across a re-pin.
#:
#: Which hue goes to which family is chosen to keep the confusable pairs apart *on the
#: brain*.  The validator's worst pairs for these hues are orange/green (protan
#: dE 3.2) and aqua/cyan (normal-vision dE 12.7); no re-stepping fixes that, the red-green
#: confusion is intrinsic.  What is controllable is where those hues land: orange and green
#: sit on medial temporal and parietal, aqua and cyan on superior temporal and frontal, so
#: each confusable pair is separated by most of a hemisphere and position resolves what hue
#: cannot.  An earlier assignment had green on fusiform beside orange on medial temporal --
#: adjacent ventral structures, the worst possible placement.
#:
#: Green and orange were later swapped between parietal and medial temporal, for a second
#: adjacency that only appeared once parietal was named in full: four green shades sit next
#: to the superior-temporal aqua in hue, while supramarginal sits next to STG on the brain,
#: giving six green-ish swatches two of which are neighbours.  Parietal on orange is far in
#: hue from both of its neighbours (aqua STG, blue MTG), and medial temporal on green is
#: still most of a hemisphere away from the parietal orange, so the protan-confusable pair
#: stays split.
#: **A family holds at most two members wherever the anatomy allows it.**  That constraint,
#: not the choice of hues, is what sets the palette's worst pair.  Measured with CIEDE2000
#: over the 22 pinned DK colours: with `frontal` and `parietal` holding four members each,
#: the four worst pairs in the whole palette were all *within* those two families
#: (middlefrontal/superiorfrontal 4.11, IFG/middlefrontal 4.60, orbitofrontal/IFG 5.17,
#: superiorparietal/precuneus 7.38).  Splitting each into two took the worst pair to **7.84**
#: -- and improved the protan worst pair too, 2.86 -> 3.41, because the gain comes from
#: lightness spread rather than from hue.
#:
#: Two experiments that did *not* work, recorded so they are not repeated: re-deriving the
#: shades along an LCh arc with the colourblind constraint dropped entirely reached only
#: 5.01 while collapsing protan to 1.59, and adding red as an eleventh *hue* to the
#: four-member families made it **worse** (4.57), because red is perceptually adjacent to
#: the parietal orange already in use.  Red only pays its way once it is carrying a
#: two-member family of its own.
FAMILY_HUES: dict[str, str] = {
    "middle temporal":   "#2a78d6",
    "superior temporal": "#1baf7a",
    "inferior temporal": "#4a3aa7",
    "fusiform":          "#b5176b",
    "medial temporal":   "#008300",
    "frontal":           "#00b8d4",
    "dorsal frontal":    "#d62728",
    "temporal pole":     "#eda100",
    "insula":            "#e87ba4",
    "parietal":          "#eb6834",
    "dorsal parietal":   "#7f5539",
    "cingulate":         "#9b30b5",
}
#: `dorsal frontal` takes the red the palette never had room for, and `dorsal parietal` a
#: brown.  Brown was rejected once before for failing a chroma floor -- it reads as grey, and
#: grey is reserved for `other` -- so this one is dark enough (`#7f5539`, L 41) to stay clear
#: of the `other` grey; a test asserts the margin.
#: The cingulate hue was chosen by testing candidates against the validator rather than by
#: eye.  A purple `#7b3fd4` became the new worst normal-vision pair (dE 11.2 against the
#: ITG violet); `#9b30b5` introduces no new worst pair at all, leaving the pre-existing
#: aqua/cyan 12.7 and green/orange protan 3.2 as the binding constraints.  A sienna
#: `#a0522d` looked plausible and would have been a deutan dE of 1.4 against green.

#: Which family an atlas label belongs to, for the **NMM** vocabulary.  A label absent from
#: this map can never be named -- it falls to `other` -- and ``repin`` *warns* rather than
#: inventing a family, so a new region entering the top N is a deliberate decision, not a
#: silent one.
LABEL_FAMILY: dict[str, str] = {
    # lateral temporal
    "aMTG": "middle temporal", "pMTG": "middle temporal",
    "Left MTG middle temporal gyrus": "middle temporal",
    "aSTG": "superior temporal", "pSTG": "superior temporal",
    "Left STG superior temporal gyrus": "superior temporal",
    # planum polare/temporale and Heschl's are deliberately absent: they are in
    # config.EXCLUDED_REGIONS, and a family entry would let a re-pin name an excluded
    # region.  A test asserts the two sets stay disjoint.
    "aITG": "inferior temporal", "pITG": "inferior temporal",
    "Left ITG inferior temporal gyrus": "inferior temporal",
    # ventral temporal
    "aFus": "fusiform", "pFus": "fusiform",
    "Left FuG fusiform gyrus": "fusiform",
    # medial temporal.  Amygdala and hippocampus are deliberately absent: they are in
    # config.EXCLUDED_REGIONS["subcortical"], and a family entry would let a re-pin name an
    # excluded region.  A test asserts the two sets stay disjoint.  Entorhinal and
    # parahippocampal are cortex and stay.
    "Left Ent entorhinal area": "medial temporal",
    # frontal -- the orbital parcels and the three IFG parts arrive already merged
    # (subdivide.MERGES), so only the merged names appear here.
    "orbitofrontal": "frontal",
    "IFG": "frontal",
    "Left MFG middle frontal gyrus": "dorsal frontal",
    "Left SFG superior frontal gyrus": "dorsal frontal",
    # cingulate and parahippocampal likewise arrive merged
    "cingulate": "cingulate",
    "parahippocampal": "medial temporal",
    # poles / insula / parietal
    "Left TMP temporal pole": "temporal pole",
    "insula": "insula",
    "Left SMG supramarginal gyrus": "parietal",
    "Left AnG angular gyrus": "parietal",
    "Left SPL superior parietal lobule": "dorsal parietal",
    "Left PCu precuneus": "dorsal parietal",
}

#: Position within a family, anterior/ventral first -- and therefore lightest first.
#:
#: **Fixed in code, never derived from contact counts.**  Ordering by count would put
#: whichever region happens to be largest at the light end, so `hippocampus` would take the
#: pale shade and `amygdala` the base hue: anatomically backwards, and it churns the colours
#: of surviving regions every time the cohort shifts.  With a fixed rank, a region entering
#: a family slots into place and the members either side keep their shades wherever the
#: ladder length allows.
LABEL_ORDER: dict[str, int] = {
    "aMTG": 0, "pMTG": 1, "Left MTG middle temporal gyrus": 2,
    "aSTG": 0, "pSTG": 1, "Left STG superior temporal gyrus": 2,
    "aITG": 0, "pITG": 1, "Left ITG inferior temporal gyrus": 2,
    "aFus": 0, "pFus": 1, "Left FuG fusiform gyrus": 2,
    # medial temporal, front to back
    "Left Ent entorhinal area": 0, "parahippocampal": 1,
    # frontal, ventral/anterior to dorsal/posterior
    "orbitofrontal": 0, "IFG": 1,
    "Left MFG middle frontal gyrus": 0, "Left SFG superior frontal gyrus": 1,
    "Left TMP temporal pole": 0,
    "insula": 0,
    "cingulate": 0,
    "Left SMG supramarginal gyrus": 0, "Left AnG angular gyrus": 1,
    "Left SPL superior parietal lobule": 0, "Left PCu precuneus": 1,
}

#: Short names for the legend.  Pinned rather than parsed from the atlas string: NMM labels
#: embed an abbreviation, and one of them is far too long for a legend.
DISPLAY_NAME: dict[str, str] = {
    "aMTG": "aMTG", "pMTG": "pMTG", "aSTG": "aSTG", "pSTG": "pSTG",
    "aITG": "aITG", "pITG": "pITG", "aFus": "aFus", "pFus": "pFus",
    "Left Ent entorhinal area": "entorhinal",
    "orbitofrontal": "orbitofrontal",
    "IFG": "IFG",
    "cingulate": "cingulate",
    "parahippocampal": "parahippocampal",
    "insula": "insula",
    "Left MFG middle frontal gyrus": "middle frontal",
    "Left SFG superior frontal gyrus": "superior frontal",
    "Left TMP temporal pole": "temporal pole",
    "Left SMG supramarginal gyrus": "supramarginal",
    "Left AnG angular gyrus": "angular",
    "Left SPL superior parietal lobule": "superior parietal",
    "Left PCu precuneus": "precuneus",
    "Left PP planum polare": "planum polare",
    "Left PT planum temporale": "planum temporale",
    "Left TTG transverse temporal gyrus": "Heschl's",
    OTHER: "other",
}


# ---------------------------------------------------- the DK (fsaverage surface) scheme

#: DK's ROI vocabulary after :data:`surface.DK_MERGES` and :data:`surface.DK_SUBDIVISIONS`.
#: The families are the same ten and take the same hues; only the label strings differ,
#: because the two atlases spell and carve some regions differently.
#:
#: The regions DK carries that NMM does not are the interesting entries.  **`pSTS`** (DK's
#: `bankssts`) is the banks of the posterior superior temporal sulcus -- NMM has no such
#: parcel and divides that cortex between STG and MTG -- so it is named rather than folded
#: into either, and joins the superior-temporal family.  Its appearance in a figure is a
#: finding about the two atlases, not an artifact to hide.
#:
#: **`pSTS` and `pSTG` are one letter apart and two shades of the same green**, and they are
#: neighbours on the brain.  That is the worst legibility pair in either scheme and the
#: facet figure is the only reliable way to tell them apart; moving `pSTS` to another family
#: would fix the shade at the cost of putting a superior-temporal region in a non-temporal
#: hue, which is a worse lie.
#:
#: `precentral`, `postcentral`, `paracentral`, the occipital parcels and
#: `transversetemporal` are deliberately absent, mirroring :data:`config.EXCLUDED_REGIONS`:
#: a family entry would let a re-pin give a colour to a region the analysis sets aside.
LABEL_FAMILY_DK: dict[str, str] = {
    "aMTG": "middle temporal", "pMTG": "middle temporal",
    "middletemporal": "middle temporal",
    "aSTG": "superior temporal", "pSTG": "superior temporal",
    "superiortemporal": "superior temporal",
    "pSTS": "superior temporal",
    "aITG": "inferior temporal", "pITG": "inferior temporal",
    "inferiortemporal": "inferior temporal",
    "aFus": "fusiform", "pFus": "fusiform", "fusiform": "fusiform",
    "entorhinal": "medial temporal",
    "parahippocampal": "medial temporal",
    "orbitofrontal": "frontal",
    "IFG": "frontal",
    "middlefrontal": "dorsal frontal",
    "superiorfrontal": "dorsal frontal",
    "cingulate": "cingulate",
    "temporalpole": "temporal pole",
    "insula": "insula",
    "supramarginal": "parietal",
    "angular": "parietal",
    "superiorparietal": "dorsal parietal",
    "precuneus": "dorsal parietal",
}

#: Same rule as :data:`LABEL_ORDER`, and deliberately the same ranks where the two
#: vocabularies correspond, so a region keeps its position in the ladder across schemes.
LABEL_ORDER_DK: dict[str, int] = {
    "aMTG": 0, "pMTG": 1, "middletemporal": 2,
    "aSTG": 0, "pSTG": 1, "pSTS": 2, "superiortemporal": 3,
    "aITG": 0, "pITG": 1, "inferiortemporal": 2,
    "aFus": 0, "pFus": 1, "fusiform": 2,
    "entorhinal": 0, "parahippocampal": 1,
    "orbitofrontal": 0, "IFG": 1, "middlefrontal": 0, "superiorfrontal": 1,
    "temporalpole": 0,
    "insula": 0,
    "cingulate": 0,
    "supramarginal": 0, "angular": 1, "superiorparietal": 0, "precuneus": 1,
}

DISPLAY_NAME_DK: dict[str, str] = {
    "aMTG": "aMTG", "pMTG": "pMTG", "aSTG": "aSTG", "pSTG": "pSTG",
    "aITG": "aITG", "pITG": "pITG", "aFus": "aFus", "pFus": "pFus",
    "pSTS": "pSTS",
    "entorhinal": "entorhinal",
    "parahippocampal": "parahippocampal",
    "orbitofrontal": "orbitofrontal",
    "IFG": "IFG",
    "middlefrontal": "middle frontal",
    "superiorfrontal": "superior frontal",
    "cingulate": "cingulate",
    "temporalpole": "temporal pole",
    "insula": "insula",
    "supramarginal": "supramarginal",
    "angular": "angular",
    "superiorparietal": "superior parietal",
    "precuneus": "precuneus",
    "transversetemporal": "Heschl's",
    OTHER: "other",
}

#: The two schemes.  :data:`FAMILY_HUES` is **not** here on purpose -- it is shared, which
#: is what makes the two figure sets readable together.
SCHEMES = ("nmm", "dk")

_SCHEME_MAPS = {
    "nmm": dict(pinned=PINNED_PATH, family=LABEL_FAMILY,
                order=LABEL_ORDER, display=DISPLAY_NAME),
    "dk": dict(pinned=PINNED_PATH_DK, family=LABEL_FAMILY_DK,
               order=LABEL_ORDER_DK, display=DISPLAY_NAME_DK),
}


def _maps(scheme: str) -> dict:
    try:
        return _SCHEME_MAPS[scheme]
    except KeyError:
        raise ValueError(f"unknown palette scheme {scheme!r}; have {SCHEMES}") from None


def label_family(scheme: str = "nmm") -> dict[str, str]:
    return _maps(scheme)["family"]

#: How far each member of a family is blended towards white, by family size.  The last
#: member is always 0.0, i.e. exactly the base hue, so the *between-family* separations the
#: validator checked are preserved unchanged.
_BLEND = {1: (0.0,), 2: (0.42, 0.0), 3: (0.52, 0.26, 0.0), 4: (0.58, 0.40, 0.20, 0.0)}

#: Per-family override.  Lightening a hue moves it towards its neighbours as well as
#: towards white, and for crimson the standard step produced a pale pink almost identical
#: to the insula's magenta -- two shades from *different* families reading as one colour,
#: which is worse than a weak within-family contrast.
_BLEND_OVERRIDE = {"fusiform": {2: (0.26, 0.0), 3: (0.38, 0.19, 0.0)}}


def _blend_for(family: str, n: int) -> tuple[float, ...]:
    override = _BLEND_OVERRIDE.get(family, {})
    return override.get(n, _BLEND[n])


def _lighten(hex_color: str, amount: float) -> str:
    """Blend towards white by `amount`, preserving hue."""
    if amount <= 0:
        return hex_color
    rgb = tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    blended = tuple(c + (1.0 - c) * amount for c in rgb)
    return "#%02x%02x%02x" % tuple(round(c * 255) for c in blended)


# ------------------------------------------------------------------------ the pinned set

def load_pinned(path: Path | None = None, scheme: str = "nmm") -> dict[str, list[str]]:
    """family -> ordered members, from the tracked JSON."""
    path = path or _maps(scheme)["pinned"]
    data = json.loads(path.read_text(encoding="utf-8"))
    return {f: list(members) for f, members in data["families"].items() if members}


def families(path: Path | None = None,
             scheme: str = "nmm") -> dict[str, tuple[str, tuple[str, ...]]]:
    """family -> (base hue, ordered members).  Hues are shared across schemes."""
    return {f: (FAMILY_HUES[f], tuple(m))
            for f, m in load_pinned(path, scheme).items()}


def region_colors(path: Path | None = None, scheme: str = "nmm") -> dict[str, str]:
    out: dict[str, str] = {}
    for family, (base, members) in families(path, scheme).items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            out[member] = _lighten(base, amount)
    out[OTHER] = OTHER_COLOR
    return out


def named(path: Path | None = None, scheme: str = "nmm") -> tuple[str, ...]:
    """The pinned named set, in legend order."""
    return tuple(m for _, members in families(path, scheme).values() for m in members)


def base_hues(path: Path | None = None, scheme: str = "nmm") -> tuple[str, ...]:
    return tuple(base for base, _ in families(path, scheme).values())


def color_of(label: str, scheme: str = "nmm") -> str:
    return region_colors(scheme=scheme).get(label, OTHER_COLOR)


def display(label: str, scheme: str = "nmm") -> str:
    return _maps(scheme)["display"].get(label, label)


def assign(labels, scheme: str = "nmm") -> list[str]:
    """Map atlas labels to colours; anything unnamed goes to the `other` grey."""
    lookup = region_colors(scheme=scheme)
    return [lookup.get(str(label), OTHER_COLOR) for label in labels]


def legend_entries(path: Path | None = None,
                   scheme: str = "nmm") -> list[tuple[str, str, str]]:
    """`(family, display name, hex)` in legend order, ending with `other`."""
    entries = []
    for family, (base, members) in families(path, scheme).items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            entries.append((family, display(member, scheme), _lighten(base, amount)))
    entries.append(("", display(OTHER, scheme), OTHER_COLOR))
    return entries


def luminance(hex_color: str) -> float:
    """HLS lightness -- used by the test that anterior shades are lighter."""
    rgb = tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hls(*rgb)[1]


# --------------------------------------------------------------------------- re-pinning

def _order_within_family(members: list[str], scheme: str = "nmm") -> list[str]:
    """Anterior/ventral first, by the fixed rank in :data:`LABEL_ORDER`."""
    order = _maps(scheme)["order"]
    return sorted(members, key=lambda m: (order.get(m, 99), m))


#: Families named in full whenever their members appear, regardless of contact count.
#:
#: **All of them**, which makes :data:`LABEL_FAMILY` the definition of what gets a colour.
#: A count-ranked "top N" was the wrong rule here twice over: the ranking is dominated by
#: the sEEG participants' temporal coverage, so a family concentrated in one or two
#: participants never earned a slot (parietal sits almost entirely in LH and the two
#: subdural grids, and half of those participants' contacts were rendering as anonymous
#: grey); and once merging collapsed the vocabulary to ~24 labels there was nothing left
#: for a cutoff to usefully cut.
#:
#: The count ranking still decides *within* a family that has more members than the shade
#: ladder can carry -- see :func:`propose`.
ALWAYS_NAMED_FAMILIES: tuple[str, ...] = tuple(FAMILY_HUES)


def propose(counts: dict[str, int], n_named: int = 16,
            scheme: str = "nmm") -> tuple[dict[str, list[str]], list[str]]:
    """Recompute the named set from contact counts.

    Returns ``(families, warnings)``.  A region with no entry in the scheme's
    :data:`LABEL_FAMILY` cannot be named -- it is reported as a warning rather than being
    given an invented family, so growing the palette stays a decision someone makes on
    purpose.

    Members of :data:`ALWAYS_NAMED_FAMILIES` are taken first and do not consume the
    ``n_named`` budget, so a deliberately-named family cannot be crowded out by a
    high-count region from elsewhere.
    """
    from . import config

    family_of = _maps(scheme)["family"]
    # A region the analysis sets aside can never take a legend slot, and that is enforced
    # here rather than assumed of the caller.  It used to rest on two softer things: that
    # `cli repin` passes counts from the analysis set, and that an excluded region has no
    # `LABEL_FAMILY` entry.  The first is a property of the caller, not of this function;
    # the second stopped being true when the scope narrowed on 2026-08-07 and nine regions
    # left the analysis while keeping their family entries, deliberately, so that widening
    # the scope again is a one-line change in `config`.
    #
    # NMM vocabulary only: `exclusion_reason` does not speak DK's names, and the DK figures
    # colour the NMM-defined analysis set, so a DK label outside the DK legend is greyed by
    # `region_colors` rather than filtered here.
    if scheme == "nmm":
        counts = {label: n for label, n in counts.items()
                  if not config.exclusion_reason(label)}
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    chosen, warnings = [], []

    # Take every label whose family is named in full.  Where a family holds more members
    # than the shade ladder can carry, keep the most-covered and say which were dropped --
    # silently truncating would leave contacts grey with no explanation.
    forced: set[str] = set()
    by_family: dict[str, list[str]] = {}
    for label, n in counts.items():
        family = family_of.get(label)
        if n > 0 and family in ALWAYS_NAMED_FAMILIES:
            by_family.setdefault(family, []).append(label)
    for family, members in by_family.items():
        members.sort(key=lambda x: -counts[x])
        if len(members) > max(_BLEND):
            dropped = members[max(_BLEND):]
            warnings.append(
                f"family {family!r} has {len(members)} members but the shade ladder holds "
                f"{max(_BLEND)}; keeping the largest and leaving grey: "
                + ", ".join(f"{display(d, scheme)} ({counts[d]})" for d in dropped))
            members = members[:max(_BLEND)]
        forced.update(members)
    for label in sorted(forced, key=lambda x: -counts[x]):
        chosen.append((family_of[label], label))

    for label, n in ranked:
        if len(chosen) - len(forced) >= n_named:
            break
        if label in ("unassigned", "") or label in forced:
            continue
        family = family_of.get(label)
        if family is None:
            warnings.append(f"{label!r} ({n} contacts) has no family in LABEL_FAMILY -- "
                            f"it will stay grey; add it there to make it nameable")
            continue
        chosen.append((family, label))

    grouped: dict[str, list[str]] = {f: [] for f in FAMILY_HUES}
    for family, label in chosen:
        grouped[family].append(label)
    for family, members in grouped.items():
        grouped[family] = _order_within_family(members, scheme)
        if len(members) > max(_BLEND):
            warnings.append(f"family {family!r} would hold {len(members)} members; the "
                            f"shade ladder only defines up to {max(_BLEND)}")
    return {f: m for f, m in grouped.items() if m}, warnings


def diff(new: dict[str, list[str]], path: Path | None = None,
         scheme: str = "nmm") -> list[str]:
    """Human-readable description of what re-pinning would change."""
    old = load_pinned(path, scheme)
    old_named, new_named = set(sum(old.values(), [])), set(sum(new.values(), []))
    lines = []
    for label in sorted(new_named - old_named):
        lines.append(f"  + {display(label, scheme)}  (enters the named set)")
    for label in sorted(old_named - new_named):
        lines.append(f"  - {display(label, scheme)}  (leaves, folds into grey)")

    old_colors = region_colors(path, scheme)
    new_colors = {}
    for family, members in new.items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            new_colors[member] = _lighten(FAMILY_HUES[family], amount)
    for label in sorted(old_named & new_named):
        if old_colors.get(label) != new_colors.get(label):
            lines.append(f"  ~ {display(label, scheme)}  shade {old_colors.get(label)} -> "
                         f"{new_colors.get(label)} (family membership changed)")
    return lines or ["  (no change)"]


def write_pinned(new: dict[str, list[str]], path: Path | None = None,
                 scheme: str = "nmm") -> Path:
    path = path or _maps(scheme)["pinned"]
    payload = {
        "_comment": f"Pinned named regions for the {scheme} coverage figures. Regenerate "
                    f"with `python -m electrode_labeling.cli repin --scheme {scheme} "
                    f"--write`; hues live in electrode_labeling/palette.py, are shared "
                    f"between schemes, and do not change with the cohort.",
        "scheme": scheme,
        "families": {f: list(m) for f, m in new.items()},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
