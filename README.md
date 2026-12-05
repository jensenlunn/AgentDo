# Particle Life

A zero-dependency, single-file artificial chemistry simulation (`index.html`).

Six particle species interact across a toroidal space via an asymmetric pairwise attraction/repulsion matrix with universal short-range core repulsion, backed by a zero-allocation spatial hash grid.

## Usage

Open `index.html` in any modern browser.

- **Regimes**: Switch between curated interaction matrices (*Snakes*, *Symbiosis*, *Membranes*, *Crystals*, *Predators*) or randomize (`R`).
- **Force Matrix**: Click, drag vertically, or scroll over any cell to tune how a row species reacts to a column species in real time.
- **Canvas**: Drag to attract particles; `Shift`+drag or right-drag to repel.
- **Keys**: `Space` pause/resume · `R` randomize rules · `S` scatter · `H` toggle HUD.
