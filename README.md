# Particle Life

A zero-dependency, single-file artificial chemistry simulation (`index.html`), paired with a MAP-Elites Behavioral Phase Atlas (`atlas.html`, `atlas.py`), a continuous Phase Transition & Morph Lab (`morph.html`, `phase_scan.py`), and a single-objective search script (`discover.py`).

Six particle species interact across a toroidal space via an asymmetric pairwise attraction/repulsion matrix with universal short-range core repulsion, backed by a zero-allocation spatial hash grid.

## Usage

Open `index.html` in any modern browser, browse the 5×5 map in `atlas.html`, or sweep between laws in `morph.html`.

- **Regimes**: Switch between curated and empirically discovered matrices (*Snakes*, *Currents*, *Colonies*, *Symbiosis*, *Membranes*, *Crystals*, *Predators*).
- **Force Matrix**: Click, drag vertically, or scroll over any cell to tune how a row species reacts to a column species in real time.
- **Evolve & Share**: Press `M` to mutate the current laws slightly, or use **Copy Link** to share any matrix via its `#m=...` URL hash.
- **Canvas**: Drag to attract particles; `Shift`+drag or right-drag to repel.
- **Keys**: `Space` pause/resume · `M` mutate · `R` randomize · `S` scatter · `H` toggle HUD.

## Phase Transition & Morph Lab

Open `morph.html` to continuously morph between any two interaction laws `M(t) = (1 - t)A + tB`, or switch to **Non-Reciprocity** mode to sweep a single law from purely symmetric equilibrium (`t = 0`, Newton's 3rd law) to its full non-reciprocal active-matter form (`t = 1`). A live hysteresis diagram plots forward (`0 → 1`) vs. return (`1 → 0`) curves for kinetic activity and spatial clustering, and any frozen snapshot opens directly in `index.html#m=...`.

To run a warm-started bidirectional phase scan and quantify hysteresis from the command line:

```bash
python3 phase_scan.py --from Crystals --to Predators
python3 phase_scan.py --mode nonreciprocal --from Snakes
```

## Behavioral Phase Atlas (MAP-Elites)

Open `atlas.html` to explore 25 evolved regimes arranged across **Spatial Clustering** (dispersed → condensed) and **Kinetic Activity** (static crystals → turbulent vortices). Hover any tile to animate it live, click to inspect its 6×6 force matrix and non-reciprocal asymmetry (`α = ‖M − Mᵀ‖ / ‖M‖`), or jump straight into `index.html#m=...`.

To evolve a fresh 5×5 atlas and embed it directly into `atlas.html`:

```bash
python3 atlas.py --update-html atlas.html
```

## Discovering Single Regimes

```bash
python3 discover.py -n 80 -k 5
```

Evaluates candidate 6×6 matrices for sustained kinetic activity, spatial clustering, and local velocity alignment (penalizing uniform global drift), printing each winner's `#m=...` hash ready to append to `index.html`.
