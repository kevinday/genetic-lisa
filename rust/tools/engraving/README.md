# Contour engraving

Make a plot from a photograph, or give it a Lisa composite of the same crop to keep the evolved masses. The tool writes a physical-scale SVG, can proof that exact file on the selected paper, and prints per-pen stroke count and pen-down distance.

## Broken circles: a smaller first print

For an open drawing with a hard path and pen-down budget, use the separate
arc study with the dependencies below. Feed it an evolved composite directly
to avoid mixing detail from the original photo back into the drawing.

```sh
python arc_study.py best.png arcs.svg --preview arcs.png \
  --width-mm 180 --pen-mm 0.8 --marks 64 --meters 7 --paper black
```

The page follows the input aspect ratio. Use one opaque light pen on dark
stock at actual size, with centerline plotting and no fills. For a dark
pen on light stock use `--paper white`; it recomputes the drawing. The
screen background is not a drawable rectangle. Use the PNG for a proof
if the SVG viewer ignores that background. The default larger study uses
610 mm width, 96 paths and a 24 m cap. Rerun at the intended dimensions
rather than enlarging the card: the physical pen stays the same width.

The search spends about 22% of the path budget on fragments of smooth
contours that follow locally strong boundaries at several scales. The rest
are interrupted circles with a common center (`--center 0.27 0.56`, measured
from the top left of the image inside the margin). The search tries several
endpoints per ring, discounts highlights where ink is already allocated,
and revisits selections in seeded order to try one-for-one replacements.
It forbids retracing the same arc. Contours may still cross arcs. The
optimizer is a discrete local search, not a population GA. It can leave
marks unused. The receipt counts actual SVG paths and pen-down travel,
excluding lifts and repositioning.

In the studies, extended free arcs cut across faces and repeated waves
used few lifts but too much ink. Breaking the circles let paper describe
a dark lens with very few strokes. Some subjects still lost facial detail
or acquired a distracting bullseye. Move the center before adding strokes.
The previews test geometry, not pen delivery or physical print quality.

## First print

From this directory, with Python 3.11+ and librsvg installed:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python engrave.py photo.jpg print.svg --preview print.png
```

For an evolved piece:

```sh
.venv/bin/python engrave.py photo.jpg portrait.svg --composition best.png \
  --style relief --paper black --width-mm 610 --pen-mm 0.8 --preview portrait.png
```

Use `--pens 1` for a single ink. SVG generation uses the Python requirements alone. The optional PNG proof uses `rsvg-convert` from librsvg.

## Independent arc families

Add `--families` to the arc study to evolve groups of strokes directly:

```sh
python arc_study.py best.png families.svg --preview families.png \
  --families --width-mm 180 --pen-mm 0.8 --marks 64 --meters 7 --seed 19
```

For a sparser alternative try 32 marks with the same seed. A photo can
replace the saved composite. The search sees only the supplied raster.
Omit `--families` for the original fixed center. An explicit `--center`
is incompatible with evolving multiple centers.

About 22% of the stroke budget is reserved for fixed contours. The rest
are groups of concentric arcs, each with its own anchor, direction,
radius, sweep, spacing, shear and taper. Within each proposed arc the
longest continuous light interval survives. This lets adjacent lines end
at different places without multiplying pen lifts. Every stroke counts.

The seeded local search tries both new families and small mutations,
retrying with fewer strokes if a large group cannot fit. It revisits
accepted groups over four passes. The objective compares approximate
ink area on a coarse grid to locally enhanced tone and edges, with a
mild portrait framing preference. It counts ink from contours and other
groups, including crossings. Accumulated length times nib width estimates
ink density, not exact opaque coverage or measured dry-ink luminance.

The SVG is the authoritative geometry. The JSON printed to stdout includes
the seed, final family parameters (millimeters and radians, before clipping),
contour count, pen-down meters, and loss before and after each refinement
pass. The preview is rendered directly from the SVG. Each group uses at
least two pen widths of radial spacing internally; separate groups and
contours can intersect. Check a physical proof before committing a large sheet.

In a four-source, three-seed comparison at 64 strokes, independent families
improved blurred thumbnail correlation in eight of twelve pairs, but lost
all three on the Mona Lisa. The fixed-center option remains the default.
This is a tonal diagnostic, not a preference or identification test.

## Styles

**Orbit** draws waves from four broad highlights. Distance accumulates faster in regions that need more ink, so successive wavefronts sit closer together there. Deep shadows interrupt the curves. Each surviving segment stays on one pen for its full length. A few long tonal boundaries carry details such as an eyeglass rim. This produces open, graphic drawings and can expose seams where two waves meet.

**Relief** traces evenly spaced curves inside four overlapping brightness regions. In a portrait these curves can follow a curl or wrap a cheek. At the brightest values several families cross, making a denser engraving. Compare the two at the same width and pen size, especially in hair, fabric and backgrounds.

**Composition** supplies 66% of the base tone. The photograph supplies 34% and a local contrast term. A 60-shape input therefore means 60 evolved shapes plus photographic guidance; SVG path count is reported separately. Without a composite, the photo supplies both signals. Both styles are deterministic.

## At the plotter

- Set the width and pen tip to the actual stock and nib. Defaults are 610 mm wide and 0.8 mm. Height follows the source aspect ratio. Print at 100%.
- Auto paper uses the median brightness of the composite or source. On black stock, load silver/gray for `midtone`, then warm white for `key`. On white stock, use gray followed by black. One-pen output has one `ink` group.
- All drawable elements are unfilled centerline paths with the specified width. The stock is an SVG background style. A plotter can ignore that style. The proof composites it behind the paths.
- The preview colors approximate the materials. Tip coverage, silver reflectance and overprint depend on the stock. Reported meters count pen-down drawing only. Lifts, travel and drying add time.

Run `python -m unittest discover -v -s .` in the same environment to check path geometry, scale, polarity, reproducibility and the optional SVG-to-PNG path.
