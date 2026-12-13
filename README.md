# Portfolio site (Quarto), first draft

Local only: nothing has been published. Every page carries a `noindex` tag; remove it from `_quarto.yml` when the site goes online.

Guides, one folder up: `VSCode_Guide.txt` (how to work), `Next_Steps.txt` (what comes next), `Portfolio_Plan.txt` (contents of the entries).

In VS Code, open this folder and use Terminal > Run Task. From PowerShell:

| Command | What it does |
|---|---|
| `powershell -ExecutionPolicy Bypass -File render.ps1 -Preview` | live preview |
| `powershell -ExecutionPolicy Bypass -File render.ps1` | build into `_site/` |
| `powershell -ExecutionPolicy Bypass -File render.ps1 -Fresh` | recompute everything and build |

- Four pages at the top level: `index.qmd` (the landing, written by hand in HTML), `blog.qmd` (all series and entries), `publications.qmd`, `cv.qmd`. Their looks come from the block marked `LANDING PAGES` in `styles/theme.scss`, which is kept apart from the styles of the reading pages.
- The site is organised in series, one folder each (`signal-analysis/`, `wave-modelling/`). In each folder, `index.qmd` is the page of the series and the files that start with a digit are its entries.
- The cards come from the first lines of the files: `blog.qmd` shows the series and the latest entries (by `date:`), a series page its entries (by `order:`).
- `cv.qmd` and the downloadable `CV_Roberto_Tellez_Dominguez.pdf` have to be kept in step by hand. Do not edit the PDF: it is printed from `_cv/html/` by `_cv/export_pdf.ps1`, which writes it straight into this folder. `_cv/` starts with an underscore, so Quarto keeps it out of the built site; that is checked, and the only PDFs in `_site/` are the ones meant to be downloaded.
- The check tables of the outline pages are plain text: update them by hand if the numbers change.
- Save `.qmd` files as UTF-8 **without BOM**.
- `make_thumbs.py` writes `images/thumb-*.png`; do not give those names to your own pictures.

Software: Python 3.12 (environment `C:\Users\rtell\venvs\waves`, chosen in `_environment.local`), Quarto 1.11.9.
