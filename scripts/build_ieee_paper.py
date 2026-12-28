"""
DEPRECATED. This script used to regenerate paper/main.tex with hard-coded text from the old
(session-split) results and would overwrite the corrected paper. It is kept only as a stub.

Use instead:
    python scripts/build_paper_tables.py   # tables from results/*.json -> paper/tables/
    python scripts/generate_figures.py     # figures
and compile paper/main.tex (pdflatex + bibtex) and paper/rapor_tr.tex (xelatex + bibtex).
"""

if __name__ == "__main__":
    raise SystemExit("build_ieee_paper.py is deprecated; see the docstring for the new steps.")
