---
name: paper-piece
description: Use when writing or revising anything for lepinet's papers (paper A on hierarchical heads, paper B on domain shift) - a Merge Desk piece in paper/merge, text for paper/DRAFT.md, tables or figures. Covers naming, the metric convention, what may enter the public repo, and who writes what.
---

# Writing a paper piece

The papers and who leads them: `AGENTS.md` section 5 and `PLAN.md` section 1. Claims must be in
`RESULTS.md` first; `paper/DRAFT.md` holds only claims that generalise beyond this dataset.

1. **Who writes it.** Paper pieces are the supervisor's (`lepinet`). A side session sends the claim,
   numbers, method, limits and files (skill `report-to-supervisor`) and does not edit `paper/merge/`
   or `dev/094_merge_desk.py`.
2. **Names.** In paper text the heads are flat, hierarchical, independent and conditional (and
   autoregressive). F, BU, I, TD, AR, "bottom-up" and "top-down" are internal only. Our models are
   embedding models trained closed-set: never "cannot do zero-shot" (`AGENTS.md` section 4).
3. **Numbers.** Use the headline convention of mini_metrics: predicted-only species counted,
   `known_only=False`, zero and calibrated. Compare models on the classes every one of them can
   name. Give every derived measure its definition. Quote noise floors (`PLAN.md` section 5).
4. **A piece** is `paper/merge/NN-slug.tex` with a `%%` header (title, target, anchor, action, why,
   source, check, status; see `dev/094_merge_desk.py`'s docstring). The title tag `[A]`, `[B]` or
   `[A+B]` picks the desk. A piece that waits on a run says so in its check line: the owner wants
   every step drafted ahead. Rebuild with `python dev/094_merge_desk.py build`.
5. **Public repo.** Paper A's draft stays outside git (`archive/paper/asger`, gitignored, and
   `~/Documents/paperA_rewrite`). Results on the unlabelled trap nights (Z4-Z14) enter paper A only
   by the owner's decision.
