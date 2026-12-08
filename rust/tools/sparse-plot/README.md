# Evolving sparse marker plots

In this experiment each gene is one physical circular pen motion. Mutation changes its center, radius, nib or ink. A seeded (1+1) search tries new marks and revisits accepted marks in draw order. There is a hard cap on pen-down motions. The loss combines coarse tonal layout, nearby contrast and an unblurred anchor with a mild center preference. This is a portrait-framing assumption. The loss measures luminance structure; a human judges recognition.

A broad **round** nib following a small circle makes a compact patch with one pass. Two separate patches can overlap. Larger open loops are available with `--open-rings`. The path count in the SVG is the number of accepted gestures; a filled disk, hatching and retracing are unnecessary. All search rendering and SVG output use the same geometry in millimeters.

## Run

Install NumPy, SciPy and Pillow in a Python 3.11+ environment, or use the engraving environment. From the repository root:

```sh
python rust/tools/sparse-plot/circle_study.py couch-db/_attachments/image/lisa.jpg study.svg \
  --marks 20 --width-mm 72 --tip-mm 12 --paper tone --deposit 0.62 --seed 7 --proof study.png
```

The SVG has physical dimensions and lists strokes in deposition order. The terminal receipt gives the accepted count, pen-down millimeters and improvement over blank stock. The two nib sizes are the requested diameter and 32% of it. Dark paper uses one light ink, light paper uses one dark ink, and toned paper uses both. The nib is circular and constant-width per stroke. Select the corresponding physical pen for each stroke and send centerlines at 100% size; a driver that outlines wide strokes will produce a different piece.

Use the PNG for the simulated print preview. It sweeps the nib over the exported centerlines in order. Some SVG viewers show a hole when the path radius is smaller than half the stroke width.

Deposit is a material assumption shared by **every** stroke. A plotter cannot set opacity. Try one pass and two overlapping passes on the intended stock before selecting this value. The simulation treats each loop as one swept footprint. A real broad nib can double-wet its own center, leave a start spot, pool or drag. An opaque pen can be modeled with `--deposit 1`. The background style supplies a screen swatch; it adds no drawable paper geometry.

## What the studies showed

The 5, 12 and 20 mark trials gave an intelligible head/body arrangement earlier on a simple silhouette than on a photograph. Large open rings tended to put holes in the light masses. Compact loops and actual overlaps got closer to the appearance of the old circle paintings. In the full Mona Lisa the sky and neckline could still dominate the face. A 72-loop run against the historic evolved composition retained its broad layout while losing portrait identity. These are exploratory digital proofs, with physical ink behavior and blind preference still to be tested.

Run the regression tests with `python -m unittest discover -v -s rust/tools/sparse-plot`.
