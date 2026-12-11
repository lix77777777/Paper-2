# Logarithmic Minimax Rates for Lipschitz Operator Learning: Design, Output Rank, and the Input Marginal

Author: Xiang Li (Hanyang University ERICA)

This repository holds the preprint, the LaTeX source and a numerical check script for the paper. The paper determines the logarithmic minimax rates for learning bounded Lipschitz operators from point evaluations, comparing i.i.d. and deterministic designs and tracking the dependence on the output dimension and on the input coordinate law.

## Contents

| Path | What it is |
| --- | --- |
| `paper/Paper-2_Logarithmic_Minimax_Rates_for_Lipschitz_Operator_Learning.pdf` | The paper (58 pages: main text, references, appendices with all proofs, and the NeurIPS paper checklist). |
| `latex/` | LaTeX source. Entry point `main.tex`; also `appendix.tex`, `checklist.tex`, `references.bib`, the NeurIPS 2026 style file and `package/` (routine numerical estimates included as Appendix C). |
| `proofs/` | LaTeX files for the appendix proofs, loaded by `latex/appendix.tex` from `../proofs/`. Keep `latex/` and `proofs/` side by side. |
| `code/check_constants.py` | Numerical sanity checks of the constants in Appendix C (quantizer size and numerically integrated error, weight sums, counting bound for the index set, Gaussian moment identities, the product bound `5^(-n/2)`, polynomial counting bounds) and of the constants quoted in the main text (about 14.0, 0.044, 320, 3.6e3). |
| `LICENSE` | MIT license for the code. |
| `LICENSE-CC-BY-4.0.txt` | CC BY 4.0 license for the paper. |

The paper is a theory paper without empirical experiments. The script checks arithmetic, not proofs.

## How to run

```sh
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 code/check_constants.py
```

The script prints `PASSED <k> checks` and exits with an error if a check fails. Do not run it with `python3 -O`; it refuses to start in that mode.

Rebuild the PDF with [Tectonic](https://tectonic-typesetting.github.io/):

```sh
cd latex
tectonic -X compile main.tex
```

Tectonic runs BibTeX itself. With a standard TeX Live, run `pdflatex main.tex`, `bibtex main`, `pdflatex main.tex`, `pdflatex main.tex` in `latex/`.

## License

Code (`code/`): MIT, see `LICENSE`. Paper (PDF and text of the sources): CC BY 4.0, see `LICENSE-CC-BY-4.0.txt`. The style file `latex/neurips_2026.sty` keeps its original license.

## Citation

The preprint is archived on Zenodo: DOI [10.5281/zenodo.24769565](https://doi.org/10.5281/zenodo.24769565) (concept DOI; it always resolves to the latest version).

```bibtex
@misc{li2026lipschitz,
  author = {Li, Xiang},
  title  = {Logarithmic Minimax Rates for {Lipschitz} Operator Learning: Design, Output Rank, and the Input Marginal},
  year   = {2026},
  doi    = {10.5281/zenodo.24769565},
  note   = {Preprint, Zenodo}
}
```
