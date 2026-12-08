# Contour engraving

Make a plot from a photograph, or give it a Lisa composite of the same crop to keep the evolved masses. The tool writes a physical-scale SVG, can proof that exact file on the selected paper, and prints per-pen stroke count and pen-down distance.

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
