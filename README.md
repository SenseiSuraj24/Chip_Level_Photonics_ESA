# Integrated Grover–Michelson Interferometer: realizability and loss-aware sensing analysis

Simulation code for the paper *Beyond Matrix Fidelity: Realizability and Loss-Aware Metrological Analysis of an
Integrated Grover–Michelson Interferometer* by Suraj H P, Department of Electronics and Communication
Engineering, PES University, Bengaluru.

**The question:** if an on-chip optical component reproduces its target matrix almost perfectly, does the sensor
built on it keep its advantage?

**The answer found here:** not necessarily. The simulated coupler reaches 99.96 % fidelity, yet the
interferometer built on it keeps only 7.7 % of the ideal sensing information, mainly because of 0.32 dB of loss.

## Background

A **Michelson interferometer** uses a 50/50 beam splitter, which never sends light back into the port it came
from. Its fringe is therefore a fixed sinusoid.

A **Grover–Michelson interferometer (GMI)** replaces the beam splitter with a four-port *Grover coin*,
G = ½(J − 2I), where J is the all-ones matrix. This coin also reflects light back into its input port, so the two
arms form coupled resonators. The fringe can then be made much steeper than a Michelson's, which is useful for
phase sensing.

```
                  +-------------+
  input   --  1 --|             |-- 3 -- arm phase phi1 -- mirror
                  | Grover coin |
  output  --  2 --|             |-- 4 -- arm phase phi2 -- mirror
                  +-------------+
```

This project studies how to build that coin on a chip with a **4×4 multimode interference (MMI) coupler**, and
what the imperfections of a real coupler do to sensing performance.

Sensing performance is measured by the **Fisher information** for the arm phase φ₁: the larger it is, the more
precisely the phase can be estimated. A small detector floor ε = 10⁻³ is included (called `F_safe`) so that the
value stays finite at dark outputs.

## What the project shows

1. **Theory.** The ideal GMI behaves as a Gires–Tournois all-pass etalon whose mirror reflectivity is set by the
   second arm phase φ₂. This gives the Fisher information in closed form.
2. **Realizability.** A standard symmetric 4×4 MMI cannot be turned into the Grover coin by external phase
   shifters (best fidelity found: 0.8536). Folding it back through a mirror bank, with three phase settings,
   realizes the coin exactly.
3. **Simulation.** A two-dimensional scalar eigenmode-expansion (EME) model of the folded coupler gives its
   matrix, loss and fabrication tolerances.
4. **Loss budget.** Attenuation in the coin is mathematically equivalent to extra loss in the arms. To keep half
   of the sensing information, the coin may lose only about half as much (in dB) as the arms do.

### Main results

Arm amplitude ρ = 0.99 per round trip.

| Coin | Fidelity | Coin loss (dB) | F_safe | Share of ideal |
|---|---|---|---|---|
| Ideal G, bridge phase 0 | 1 | 0 | 671.6 | 100 % |
| Folded 4×4 MMI (EME) | 0.9996 | 0.32 | 51.7 | 7.7 % |
| Two 2×2 MMIs, bridge phase π/4 (EME) | 0.9998 | 0.39 | 36.7 | 3.0 % of its ideal (1208.2) |
| Uniformly attenuated ideal coin | 1 | 0.32 | 44.6 | 6.6 % |

| Folded coin | Range |
|---|---|
| Fidelity ≥ 0.99, wavelength | 1520–1600 nm |
| Fidelity ≥ 0.99, width error | −200 to +100 nm |
| Half of the nominal sensing information, wavelength | about 1.542–1.571 µm |
| Coin loss allowed for half of the ideal information | 0.041 dB |

The fidelity ranges are much wider than the range over which the sensing information survives. A coin should
therefore be judged by fidelity, insertion loss and retained information together.

## How to run

### Requirements

- Python 3.10
- NumPy, SciPy and Matplotlib, at the versions in `requirements.txt`
- No GPU or commercial simulator

### Setup

```bash
git clone https://github.com/SenseiSuraj24/Chip_Level_Photonics_ESA.git
cd Chip_Level_Photonics_ESA

python3 -m venv .venv          # on Ubuntu this may need: sudo apt install python3-venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run everything

```bash
./run_all.sh                   # or: python3 main.py
```

This takes about 20 minutes on a 16-core desktop. It overwrites the files in `results/` and writes the figures to
`pub/`.

### Run one stage

The `results/` folder is included in the repository, so any stage can be run on its own straight after cloning.

| Command | What it does | Approx. time | Needs |
|---|---|---|---|
| `python3 main.py design` | obstruction test, MMI design studies, physical coins, bridge phase | 4 min | nothing |
| `python3 main.py analysis` | uniform-loss control, break-even, loss budget | 9 min | nothing |
| `python3 main.py verification` | convergence, detector floor, tolerances, bandwidth, paper comparison | 6 min | design, analysis |
| `python3 main.py figures` | all six figures | seconds | design, analysis, verification |

Several stages can be listed together, for example `python3 main.py verification figures`.

### Quick checks

```bash
# Why a single-pass MMI cannot work, and why the folded layout can (a few seconds)
python3 -c "import design; design.obstruction_check()"

# Computed values next to the numbers printed in the paper (a few seconds)
python3 -c "import verification; verification.paper_comparison()"
```

## Code layout

| File | Contents | Paper |
|---|---|---|
| `gmi.py` | scattering model, Fisher information, arm-phase optimisation, closed forms | Sec. 2 |
| `mmi.py` | EME model of the MMI, design parameters, integrated coins | Secs. 3–4, Table I |
| `design.py` | cross-ratio obstruction, design studies, physical coins, bridge phase | Secs. 3, 5.2–5.5, Table II |
| `analysis.py` | uniform-loss control, break-even, loss budget | Secs. 5.4–5.5, Table III |
| `verification.py` | convergence, detector floor, tolerance, bandwidth, paper comparison | Secs. 4.3, 5.3, 5.6 |
| `figures.py` | all figures | Figs. 1–6 |
| `main.py` | runs the stages in order | |

`gmi.py` and `mmi.py` are libraries; the other modules use them.

## Outputs

`results/` holds the numerical data as JSON. The most useful files:

| File | Contents |
|---|---|
| `paper_comparison.txt` | computed values next to the printed ones |
| `metrology_v2.json` | fidelity, loss and F_safe of the physical coins |
| `matrices.json` | complex coin matrices and optimised phases |
| `table_III.json` | coin-loss budget for three arm amplitudes |
| `checks_tol_loss.json` | tolerance to wavelength, width and length errors |
| `half_information_window.json` | edges of the half-information wavelength window |
| `phase_settings.json` | three nominal phases compared with optimised phases |

Figure files are written to `pub/`. Four file numbers differ from the figure numbers in the paper:

| File | fig1 | fig2 | fig3 | fig4 | fig5 | fig6 |
|---|---|---|---|---|---|---|
| Paper figure | 1 | 2 | 5 | 6 | 3 | 4 |

## How to read the numbers

- **Phase settings.** The ideal folded layout needs three nonzero phases. For the non-ideal EME matrices, the four
  mirror phases and the four external port phases are optimised numerically for fidelity (two-MMI coin: two
  mirror phases, the bridge phase and the port phases). With only the three nominal phases, the folded coin has
  fidelity 0.9983 and keeps 8.6 % of the ideal information.
- **Optimised F_safe** is the largest value found by a seeded search (a 96 × 96 grid ranked by the cavity
  determinant, then Nelder–Mead around 8 poles). It is not a proven global maximum.
- **Wavelength sweep.** `checks_bw_fine.json` is nonuniform, with finer sampling near 1.55 µm. The
  half-information edges are solved directly and not interpolated.
- **Break-even loss** (`breakeven.json`) compares only bridge phase π/4 with 0. Other bridge phases can still do
  better than both at that loss.
- **Reproducibility.** The included results were produced with Python 3.10.12 and `requirements.txt`. With NumPy
  1.26.4 the reported values are unchanged, though some stored quantities differ around the sixth significant
  figure.

## Limitations

- The electromagnetic model is two-dimensional and scalar. There is no full-vector simulation or measurement.
- Facet reflections are neglected.
- The loss budget assumes the same loss on every path through the coin.
- The single-pass fidelity of 0.8536 is the best value found by search, not a proven bound, and other MMI
  geometries are not covered.

## Acknowledgement of AI assistance

AI assistance (Claude, Anthropic) was used to run and organise the simulation code and to produce the plotting
code. The author is responsible for the content.

## Reference

The GMI was introduced and demonstrated with bulk optics in C. R. Schwarze, D. S. Simon, A. D. Manni, A. Ndao and
A. V. Sergienko, "Experimental demonstration of a Grover–Michelson interferometer," *Opt. Express* **32**,
34116–34127 (2024).

## License

[MIT](LICENSE)
