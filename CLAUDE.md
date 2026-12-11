# Molecular crowding: DNA hybridization equilibria in PEG solutions

Analysis code and figures for a paper on how crowder size and concentration (EG and
PEG 200–35k) change the equilibrium constant of 13-nt ssDNA hybridization, including
the PEG–Na⁺ coupling measured by DOSY-NMR. The manuscript and SI text live in a
separate repository cloned into `manuscript/`.

## Layout

- `main_data_processor.py` — `Data` class; combines the processors below into one table.
- `source_data_processors/` — calculations per experiment: equilibrium constants
  (`reacting_probes_equillibrium_constants.py`), PEG–Na⁺ complexation from DOSY
  (`sodium_crowder_complexation_constant.py`), salt dependence of K (`sodium_dependency.py`),
  association rate constants from FRET kinetics (`hybridization_kinetics.py`).
- `ssDNA_parameters.py`, `utils.py`, `experimental_fits_plotter.py` — helpers.
- `source_data/` — raw experimental data, one folder per experiment. Read only, except the
  small `conditions.csv`-style metadata files that describe how a measurement was made.
- `figures_publication.ipynb` → `publication_plots/figure*.{png,pdf}` (main-text figures).
- `figures_SI.ipynb` → `publication_plots/supplementary/figureS*`, `tableS*.tex`.
- `plots.ipynb` — exploratory single plots into `plots/` (ignored by git).
- `helping_files/`, `literature/` — scratch work and collected papers, ignored by git.
  Not part of the manuscript pipeline, except the hand-drawn source
  `helping_files/new_Adam/molecular_crowding.svg` from which `figure1.svg` and
  `figure3a.svg` were cut out.

## One source of truth

- There must be one version of every calculation, and it must be the newest one. If
  the same quantity is computed two ways (e.g. an older routine in a processor module
  and a newer one in a notebook cell), move the newer method into the shared source,
  delete the old one, and regenerate every figure and table that depends on it,
  including main-text figures. Report the divergence and what changes physically; do
  not propose keeping both versions in different places.
- `publication_plots/` is the only source for figures and tables. Files in
  `manuscript/Manuscript/graphs/` and `manuscript/SI/graphics|tables/` are copies.
  After changing the analysis: rerun the notebook, then copy the outputs into
  `manuscript/`. Never edit numbers directly in the `.tex` tables.
- Numbers quoted in the text (βn, R², fit parameters, ΔG) must come from the
  notebooks. When filling or changing one, say which cell/output it came from.

## Manuscript (`manuscript/`)

- A separate git repository (`AdamKowalskii/molecular_crowding_paper`) synced with
  Overleaf; ignored by this repo. Pushing there changes the co-authors' Overleaf
  project — commit and push only when Antoni asks.
- `Manuscript/main.tex` and `SI/main.tex`, each with its own `literature.bib`.
  Cross-references to the SI use `\externaldocument[SI-]{../SI/main}`, so SI labels
  are referenced as `SI-sec:...`. Overleaf builds with `latexmkrc`; locally there is no
  latexmk, so build by hand into `manuscript/build/` (excluded via `.git/info/exclude`):
  SI first (`pdflatex -output-directory=../build/SI main.tex` in `SI/`, then `bibtex main`
  run inside `build/SI` with `BIBINPUTS=../../SI:`, then pdflatex twice), copy
  `build/SI/main.aux` to `SI/main.aux` for the cross-references, then the same for
  `Manuscript/` with `TEXINPUTS=..:` so that `Manuscript/graphs/...` paths resolve.
  The PDFs end up in `manuscript/build/{SI,Manuscript}/main.pdf`.
- SI figures are copied as PDF (`figureS*.pdf`) and SI tables as `tableS*.tex` under the
  same names as in `publication_plots/supplementary/`.
- `\hl{...}` marks a value or wording still to be filled in.
- When editing prose, keep the scientific meaning and do not delete commented-out
  alternative paragraphs without asking; they are drafts the authors may still use.

## Environment

- Python 3.12 (`.python-version`), virtualenv in `.venv/`, dependencies in `requirements.txt`.
- Run notebooks with `.venv/bin/jupyter nbconvert --to notebook --execute --inplace <nb>`.
