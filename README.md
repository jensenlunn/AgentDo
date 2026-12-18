# Particle Life

A zero-dependency, single-file artificial chemistry simulation (`index.html`), paired with a MAP-Elites Behavioral Phase Atlas (`atlas.html`, `atlas.py`), a continuous Phase Transition & Morph Lab (`morph.html`, `phase_scan.py`), a Catalytic Chemistry Lab (`chemistry.html`, `reactions.py`), a procedural Acoustic Synthesizer (`sonify.html`), a Qdrant-backed Vector Hippocampus (`hippocampus.html`, `hippocampus.py`), a Butterfly Effect & Lyapunov chaos lab (`butterfly.html`, `chaos.py`), a Multi-Law Spatial Biomes lab (`biomes.html`, `biomes_scan.py`), an Inverse Physics law-discovery scanner (`infer.py`), and a single-objective search script (`discover.py`).

Six particle species interact across a toroidal space via an asymmetric pairwise attraction/repulsion matrix with universal short-range core repulsion, backed by a zero-allocation spatial hash grid.

## Usage

Open `index.html` in any modern browser, browse the 5×5 map in `atlas.html`, sweep between laws in `morph.html`, explore transmutation kinetics in `chemistry.html`, listen to any world in `sonify.html`, search long-term universe memory in `hippocampus.html`, watch microscopic perturbations cascade in `butterfly.html`, or partition space into competing physical laws in `biomes.html`.

- **Regimes**: Switch between curated and empirically discovered matrices (*Snakes*, *Currents*, *Colonies*, *Symbiosis*, *Membranes*, *Crystals*, *Predators*).
- **Force Matrix**: Click, drag vertically, or scroll over any cell to tune how a row species reacts to a column species in real time.
- **Evolve & Share**: Press `M` to mutate the current laws slightly, or use **Copy Link** to share any matrix via its `#m=...` URL hash.
- **Canvas**: Drag to attract particles; `Shift`+drag or right-drag to repel.
- **Keys**: `Space` pause/resume · `M` mutate · `R` randomize · `S` scatter · `H` toggle HUD.

## Inverse Physics & Law Discovery

`infer.py` reverse-engineers a hidden 6×6 interaction matrix solely from observed particle positions `(x(t), y(t))`—with optional Gaussian sensor noise—via exact semi-implicit Euler finite differences and ridge-regularized least squares on the pairwise radial basis.

Benchmarking across all 7 presets reveals a **forward/inverse predictability duality**: chaotic mixing regimes (*Predators*, *Colonies*, *Currents*) destroy forward predictability (`λ_max > 5`), yet yield well-conditioned design matrices (`σ_min/σ_max` up to `0.241`) that recover the exact `#m=...` hash even under `0.20 px` sensor noise (`MAE = 0.006–0.014`, `r = 0.9999`). Conversely, frozen/segregated *Crystals* are trivially predictable forward in time, yet species segregation drops conditioning 40× (`0.0060`) and inflates noisy recovery error 30× (`MAE = 0.206`, `r = 0.854`).

```bash
python3 infer.py                                 # Benchmark all 7 presets (noiseless vs σ=0.2px)
python3 infer.py --preset Predators --noise 0.2  # Recover matrix + #m=... hash from noisy frames
python3 infer.py --preset Crystals --noise-sweep # Sweep sensor noise σ from 0 to 0.5 px
```

## Multi-Law Biomes & Active Osmosis

Open `biomes.html` to partition the canvas into two spatial regions governed by different 6×6 interaction matrices (`M(x, y) = (1 - w)M_A + wM_B`). Switch between **Split Wall**, **Petri Dish**, and a freehand **Paint Field** (left-drag for Biome A, `Shift`+drag or right-drag for Biome B), tune the interface softness, and drag particles across the phase boundary to watch matter crystallize, melt, or swarm in real time alongside per-biome particle-count and speed telemetry.

`biomes_scan.py` measures **active osmosis** (spontaneous density imbalance across a permeable, wall-free law boundary) and **species chromatography** (selective sorting of individual species across the interface via Jensen-Shannon divergence). Across the 21 preset pairs, motility-induced trapping drives up to ~90/10 mass partitioning (e.g., *Snakes* | *Membranes* at 10.1% vs. 89.9%; *Crystals* | *Snakes* at 89.0% vs. 11.0%), while pairs like *Snakes* | *Colonies* selectively sort species across the boundary (67.3% spread, JSD 0.239 bits).

```bash
python3 biomes_scan.py                             # Scan all 21 preset pairs
python3 biomes_scan.py --a Snakes --b Colonies     # Per-species chromatography breakdown
python3 biomes_scan.py --a Crystals --b "#m=..."   # Compare a preset against a #m=... hash
```

## Butterfly Effect & Chaos Scanner

Open `butterfly.html` (or append any `#m=...` hash) to run two identical `Float64` twin universes in lockstep and nudge a single particle by `ε = 10⁻⁴`–`0.1 px` (or click any particle on the canvas). Switch between **Divergence Tethers** and **Chaos Shockwave** views while a live log-divergence plot (`log₁₀ ‖Δx‖`) tracks exponential separation and empirical slope `λ`.

`chaos.py` estimates the maximal finite-time Lyapunov exponent (`λ_max`) and predictability horizon (`τ = 1 / λ_max`) via Benettin's twin-trajectory renormalization method. Across the 25 MAP-Elites regimes in `atlas.html`, non-reciprocal asymmetry (`α`) correlates strongly with chaos (`r = +0.734`), separating contracting crystals (`λ < 0`) and edge-of-chaos limit cycles (`λ ≈ 0`) from turbulent attractors (`λ > 5`).

```bash
python3 chaos.py                       # Measure λ_max for all 7 built-in presets
python3 chaos.py --atlas atlas.html    # Correlate λ_max vs asymmetry α across the 5x5 atlas
python3 chaos.py --matrix "#m=..."     # Measure a specific matrix hash
```

## Vector Hippocampus (Qdrant)

`hippocampus.py` connects Particle Life to a Qdrant vector database (`agentdo_universes`) with two named vectors per universe:

- **`genome`** (36-D Euclid): flattened 6×6 interaction matrix for finding genetic relatives near phase transitions.
- **`behavior`** (6-D Euclid): normalized `[clustering, activity, swirl, fano, asymmetry, quality]` descriptor for discovering convergent evolution and gating duplicates via a Novelty Gate.

```bash
export QDRANT_API_KEY="your-qdrant-api-key"
python3 hippocampus.py seed                     # Initialize collection + ingest presets & atlas elites
python3 hippocampus.py explore -n 40            # Mutate stored worlds and upsert novel discoveries
python3 hippocampus.py search --like Snakes --space behavior -k 5
python3 hippocampus.py stats
```

Open `hippocampus.html` and paste a **read-only** Qdrant API key (stored only in your browser's `localStorage`) to browse live previews, query behavioral twins or genetic neighbors, and launch any world directly into `index.html` or `sonify.html`.

## Acoustic Synthesizer

Open `sonify.html` (or append any `#m=...` hash) and press `A` to turn Particle Life into a procedural Web Audio instrument. Each species drives a stereo-panned harmonic drone voice whose filter brightness tracks global kinetic activity, while energetic core collisions trigger velocity-sensitive FM bells routed through a cross-fed stereo echo bus with a live FFT spectrum along the canvas floor.

## Catalytic Chemistry Lab

Open `chemistry.html` to extend Particle Life with proximity-triggered catalytic reactions (`A + C → B + C`). Explore four empirically benchmarked ecosystems (*Metabolic Cells*, *Hypercycle*, *Spiral Waves*, *Predator-Prey Trio*), edit or randomize reaction rules live, watch real-time 6-species population oscillations and Shannon diversity, or inoculate the canvas with a species pipette to trigger traveling chemical wavefronts.

To benchmark reaction networks or search for self-sustaining chemical oscillators from the command line:

```bash
python3 reactions.py
python3 reactions.py --search 25
```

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
