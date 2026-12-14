# Supplementary code: integrated Grover-Michelson interferometer

Code behind the numbers and figures of *Beyond Matrix Fidelity: Realizability and Loss-Aware
Metrological Analysis of an Integrated Grover-Michelson Interferometer*.

## Run

    ./run_all.sh                 # everything, about 20 minutes
    python3 main.py figures      # a single stage: design, analysis, verification or figures

Requires Python 3.10 and the packages in `requirements.txt`
(`pip install -r requirements.txt`, preferably in a virtual environment). Later stages read the results of earlier ones.

## Files

| File | Contents | Paper |
|---|---|---|
| `gmi.py` | scattering model, Fisher information, arm optimisation, closed forms | Sec. 2 |
| `mmi.py` | eigenmode-expansion MMI model, design parameters, integrated coins | Secs. 3-4, Table I |
| `design.py` | cross-ratio obstruction, design studies, physical coins, bridge phase | Secs. 3, 5.2-5.5, Table II |
| `analysis.py` | uniform-loss control, break-even, loss budget | Secs. 5.4-5.5, Table III |
| `verification.py` | convergence, detector floor, tolerance, bandwidth, paper comparison | Secs. 4.3, 5.3, 5.6 |
| `figures.py` | all figures | Figs. 1-6 |
| `main.py` | runs the stages in order | |

The included `results/` were produced with Python 3.10.12 and `requirements.txt`. With numpy 1.26.4
instead, the reported values are unchanged; some stored quantities differ around the sixth significant figure.

## How to read the numbers

- **Phase settings.** The ideal folded layout needs three nonzero phases. For the nonideal EME matrices the four
  mirror phases (two-MMI coin: two mirror phases and the bridge phase) and the four external port phases are
  optimised numerically for fidelity. `results/phase_settings.json` compares this with the three nominal phases.
- **Optimised F_safe** is the largest value found by a seeded search (96 x 96 grid ranked by the cavity
  determinant, then Nelder-Mead around 8 poles). It is not a proven global maximum.
- **Wavelength sweep.** `checks_bw_fine.json` is nonuniform, finer near 1.55 um. The half-information edges in
  `half_information_window.json` are solved directly rather than interpolated.
- **Break-even loss** (`breakeven.json`) compares only theta = pi/4 with theta = 0. Other bridge phases can
  still do better than both at that loss.

## Outputs

`results/` holds the JSON data; `results/paper_comparison.txt` lists computed values next to the printed ones.

`pub/` holds the figures. File numbers differ from the paper for four of them:

| File | fig1 | fig2 | fig3 | fig4 | fig5 | fig6 |
|---|---|---|---|---|---|---|
| Paper figure | 1 | 2 | 5 | 6 | 3 | 4 |
