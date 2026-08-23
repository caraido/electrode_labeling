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

## One palette, both atlases

Both atlases map their parcels into the shared ROI vocabulary (:mod:`roi`) before anything
is drawn, so there is one palette keyed on ROI names rather than one scheme per atlas.  A
region is the same colour in both figure sets because it is the same entry, not because a
test checks that two tables agree.

`FAMILY_HUES` is fixed in code; membership is data (`region_palette.json`) and is re-pinned
with `cli repin`.  A region entering the named set joins its anatomical family and takes
that family's hue, so a surviving region never changes hue -- only its shade can shift if
the family gains a member.
"""
from __future__ import annotations

import colorsys
import json
from pathlib import Path

from . import roi as roi_mod

#: grey for every region not named.  Reserved -- no family may resolve to grey.
OTHER = "other"
OTHER_COLOR = "#9a9a9a"

_ROOT = Path(__file__).resolve().parents[1]
PINNED_PATH = _ROOT / "region_palette.json"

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
    # Added 2026-08-23 for `frontal operculum`, the one `tpfm` region with no family.  Chosen
    # by search rather than by eye: 21.07 dE from every other colour in the palette and from
    # the reserved QC greys, so adding it leaves the worst pair exactly where it was (7.84,
    # pSTG/pSTS).  Folding the region into `frontal` instead would have cost 7.84 -> 5.36.
    "operculum":         "#928024",
    # Added 2026-08-23 for `precuneus`, which would otherwise have joined `dorsal parietal`
    # and pushed `superior parietal` off #7f5539.  Chosen by the same search: 23.02 dE from
    # every other colour in the palette and from the reserved QC greys, L 44 so it reads as
    # a dot on the light translucent brain, and the worst pair stays exactly where it was
    # (7.84, pSTG/pSTS).  Its nearest neighbours are pSTS (23.0) and parahippocampal (23.7),
    # neither adjacent to precuneus on the brain.
    "medial parietal":   "#00746a",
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

#: **One palette, keyed on the shared ROI vocabulary.**
#:
#: There used to be two schemes -- `LABEL_FAMILY` / `LABEL_ORDER` / `DISPLAY_NAME` for NMM
#: and a parallel `*_DK` set -- because the two atlases spell the same regions differently
#: (`Left SMG supramarginal gyrus` against `supramarginal`), and a test had to assert that a
#: region drawn blue in one figure set was blue in the other.  Both atlases now map into
#: :mod:`roi` before anything is drawn, so colour follows the ROI and the two figure sets
#: agree by construction rather than by assertion.  The display name *is* the ROI name;
#: there is nothing left to translate, and `region_palette_dk.json` is gone with the scheme.
#:
#: Family and rank live on the ROI table, so adding a region colours it in both figure sets
#: at once, and cannot colour it in only one.


def label_family() -> dict[str, str]:
    """ROI -> palette family.

    A region with no family can never be named: it falls to `other`, and :func:`propose`
    warns rather than inventing a family, so growing the palette stays deliberate.
    """
    return {r.name: r.family for r in roi_mod.ROIS_WITH_FAMILY}


def label_order() -> dict[str, int]:
    """Position within a family, anterior/ventral first and therefore lightest first.

    **Fixed in code, never derived from contact counts.**  Ordering by count would put
    whichever region happens to be largest at the light end -- anatomically backwards -- and
    would churn the colours of surviving regions every time the cohort shifts.
    """
    return {r.name: r.order for r in roi_mod.ROIS_WITH_FAMILY}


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

def load_pinned(path: Path | None = None) -> dict[str, list[str]]:
    """family -> ordered members, from the tracked JSON."""
    path = path or PINNED_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    return {f: list(members) for f, members in data["families"].items() if members}


def families(path: Path | None = None,
             ) -> dict[str, tuple[str, tuple[str, ...]]]:
    """family -> (base hue, ordered members)."""
    return {f: (FAMILY_HUES[f], tuple(m))
            for f, m in load_pinned(path).items()}


def region_colors(path: Path | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    for family, (base, members) in families(path).items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            out[member] = _lighten(base, amount)
    out[OTHER] = OTHER_COLOR
    return out


def named(path: Path | None = None) -> tuple[str, ...]:
    """The pinned named set, in legend order."""
    return tuple(m for _, members in families(path).values() for m in members)


def base_hues(path: Path | None = None) -> tuple[str, ...]:
    return tuple(base for base, _ in families(path).values())


def color_of(label: str) -> str:
    return region_colors().get(label, OTHER_COLOR)


def display(label: str) -> str:
    """The legend name for an ROI.

    Near-identity, and deliberately so: **ROI names are the display names.**  There used to
    be a `DISPLAY_NAME` map per atlas translating `Left SMG supramarginal gyrus` and
    `supramarginal` onto one legend entry; both atlases now arrive already speaking the
    shared vocabulary, so there is nothing left to translate.  It stays a function because
    the `other` sentinel still needs spelling out, and because the legend should keep one
    place to change if a name ever needs shortening for a figure.
    """
    return "other" if str(label) == OTHER else str(label)


def assign(labels) -> list[str]:
    """Map atlas labels to colours; anything unnamed goes to the `other` grey."""
    lookup = region_colors()
    return [lookup.get(str(label), OTHER_COLOR) for label in labels]


def legend_entries(path: Path | None = None, regions=None, include_other: bool = True,
                   ) -> list[tuple[str, str, str]]:
    """`(family, display name, hex)` in legend order, ending with `other`.

    `regions` is what the figure actually drew.  Pass it and the legend is restricted to
    those; pass ``None`` and every pinned region is listed.

    **This is where "a figure never names a region it did not draw" is enforced.**  It used
    to be enforced at pin time, by refusing to pin anything outside the analysis -- which
    worked only as long as every figure used the same scope, and broke the moment a `tpfm`
    figure needed frontal colours.  A figure knows what it plotted; the pinned file cannot.

    Shades are computed from each family's **full** pinned membership, so restricting the
    legend never recolours a region: a region keeps the same colour whether or not its
    family siblings were drawn.
    """
    wanted = None if regions is None else {str(r) for r in regions}
    entries = []
    for family, (base, members) in families(path).items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            if wanted is None or member in wanted:
                entries.append((family, display(member), _lighten(base, amount)))
    if include_other:
        entries.append(("", display(OTHER), OTHER_COLOR))
    return entries


def luminance(hex_color: str) -> float:
    """HLS lightness -- used by the test that anterior shades are lighter."""
    rgb = tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hls(*rgb)[1]


# --------------------------------------------------------------------------- re-pinning

def _order_within_family(members: list[str]) -> list[str]:
    """Anterior/ventral first, by the fixed rank in :data:`LABEL_ORDER`."""
    order = label_order()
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
            ) -> tuple[dict[str, list[str]], list[str]]:
    """Recompute the named set from contact counts.

    Returns ``(families, warnings)``.  A region with no family in :mod:`roi` cannot be named -- it is reported as a warning rather than being
    given an invented family, so growing the palette stays a decision someone makes on
    purpose.

    Members of :data:`ALWAYS_NAMED_FAMILIES` are taken first and do not consume the
    ``n_named`` budget, so a deliberately-named family cannot be crowded out by a
    high-count region from elsewhere.
    """
    from . import config

    family_of = label_family()
    # A region no supported scope can select can never take a legend slot, enforced here
    # rather than assumed of the caller.  It applies to **both** atlases: the counts arrive
    # already in the shared ROI vocabulary, so one test covers what used to need a
    # scheme-specific carve-out ("`exclusion_reason` does not speak DK's names").
    #
    # The gate is `PALETTE_SCOPE` (23) and **not** `in_analysis` (18).  Narrowing it to the
    # analysis left `tpfm` figures drawing their frontal regions in the reserved `other`
    # grey -- the scope included them and the palette had nothing to offer.  What keeps a
    # figure from *naming* a region it never drew is `legend_entries(regions=...)`, checked
    # at draw time against what was actually plotted.
    scope = frozenset(roi_mod.PALETTE_SCOPE)
    counts = {name: n for name, n in counts.items() if name in scope}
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
                + ", ".join(f"{display(d)} ({counts[d]})" for d in dropped))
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
        grouped[family] = _order_within_family(members)
        if len(members) > max(_BLEND):
            warnings.append(f"family {family!r} would hold {len(members)} members; the "
                            f"shade ladder only defines up to {max(_BLEND)}")
    return {f: m for f, m in grouped.items() if m}, warnings


def diff(new: dict[str, list[str]], path: Path | None = None,
         ) -> list[str]:
    """Human-readable description of what re-pinning would change."""
    old = load_pinned(path)
    old_named, new_named = set(sum(old.values(), [])), set(sum(new.values(), []))
    lines = []
    for label in sorted(new_named - old_named):
        lines.append(f"  + {display(label)}  (enters the named set)")
    for label in sorted(old_named - new_named):
        lines.append(f"  - {display(label)}  (leaves, folds into grey)")

    old_colors = region_colors(path)
    new_colors = {}
    for family, members in new.items():
        for member, amount in zip(members, _blend_for(family, len(members))):
            new_colors[member] = _lighten(FAMILY_HUES[family], amount)
    for label in sorted(old_named & new_named):
        if old_colors.get(label) != new_colors.get(label):
            lines.append(f"  ~ {display(label)}  shade {old_colors.get(label)} -> "
                         f"{new_colors.get(label)} (family membership changed)")
    return lines or ["  (no change)"]


def write_pinned(new: dict[str, list[str]], path: Path | None = None) -> Path:
    path = path or PINNED_PATH
    payload = {
        "_comment": "Pinned named regions for the coverage figures, in the shared ROI "
                    "vocabulary -- ONE palette, used by both atlases, so a region is the "
                    "same colour in the nmm and dk figure sets by construction. Regenerate "
                    "with `python -m electrode_labeling.cli repin --write`; hues live in "
                    "electrode_labeling/palette.py and do not change with the cohort.",
        "families": {f: list(m) for f, m in new.items()},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
