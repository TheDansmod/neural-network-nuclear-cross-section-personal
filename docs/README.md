# docs/

| Path | What | In git |
|---|---|---|
| `llm-plan.md` | the project plan: phases, gates, decisions, discrepancy register (§R.2) | yes |
| `references.md` | verification register: every tool option, decision and result with the source read, where, and what it says | yes |
| `logging.md` | logging conventions for the code | yes |
| `llm-data-leakage.md` | review of the thesis's data leakage (discusses the unpublished thesis) | no (local) |
| `report/` | the LaTeX report (`latexmk -pdf main.tex`); how to extend it: its appendix D | no (local for now) |
| `sources/` | third-party PDFs that the register cites as read: thesis, TALYS-2.2 and EMPIRE-3.2 manuals, RIPL-3 (Capote 2009), Berman & Fultz 1975, D'Agostini 1994, IAEA 2025 LD talk, Sun et al. 2025 | no (copyright) |

New sources go in `sources/` with a short name (`firstauthorYEAR.pdf`) and a row in
`references.md` that names the file.
