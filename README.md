# Determinants of Laplacians on Weil-Petersson random surfaces

Yitzchak Shmalo

https://doi.org/10.5281/zenodo.25642077

The paper ([main.pdf](main.pdf); its source is main.tex with the files it inputs) and the code for its figures and table.

    python figs.py

writes `fig_*.pdf` and `tab_phi.tex` next to the script. It needs Python 3.9 or later, NumPy and Matplotlib
(tried with NumPy 2.0.2 and Matplotlib 3.9.4), about three minutes on one core and half a gigabyte of memory.
The seed is fixed in the script. The computations illustrate the statements of the paper and are not used in any proof.

## Reproducing the figures

| In the paper | Files written by figs.py | Plotted points |
| --- | --- | --- |
| Figure 4 | fig_flow.pdf, fig_drop.pdf | data/fig_flow.csv, data/fig_drop.csv |
| Figure 5 | fig_count.pdf | data/fig_count.csv |
| Figure 6 | fig_paths.pdf, fig_density.pdf | data/fig_paths.csv, data/fig_density.csv |
| Figure 7 | fig_lefttail.pdf, fig_righttail.pdf | data/fig_lefttail.csv, data/fig_righttail.csv |
| Figure 8 | fig_phi.pdf, fig_PhiM.pdf | data/fig_phi.csv, data/fig_PhiM.csv |
| Figure 9 | fig_partial.pdf, fig_mean.pdf | data/fig_partial.csv, data/fig_mean.csv |
| Table 1 | tab_phi.tex | tab_phi.tex |

Figures 1 to 3 are drawn in the source of the paper.

## Checks

    python verify.py

prints PASS or FAIL for the constants E, E Lambda and Phi(beta) of the paper, each computed independently of
figs.py, for Lemma 2.1 and Theorem 1.5 on random pairs of pants, and for the integral in Theorem 1.4(c) (NumPy only,
a few seconds).
