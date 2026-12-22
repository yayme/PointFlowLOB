# Write-up style

Target: the Hazy Research post format
([Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), Nov 2026).
Measured off the live page on 2026-12-23 so the final write-up does not have to be
reverse-engineered at the end.

The point of writing this down now is that **figures should be produced in the target
idiom as each phase lands**, not converted at the end. `lobpf.eval.style` already
implements the parts below that are mechanical.

## What makes that page work

Three things, none of them decoration:

1. **Figures are inline SVG, not raster.** Six figures on the page, and the only two
   raster images are the logo and the hero illustration. SVG keeps text selectable,
   scales on any screen, and picks up the page's webfont.
2. **The panel title is the finding**, not a description of the axes — "Rotated keys
   achieve 40.3% transfer accuracy", with a small subtitle giving the encoding ("one dot
   per model pair"). The reader gets the claim before parsing the chart.
3. **Values are labelled on the data. There are no legends.** Greyscale carries the
   structure; a single accent marks the one thing worth looking at.

## Measured spec

| | |
|---|---|
| measure | 680 px |
| body | DM Sans 14 px, line-height 1.65, colour `#888888` |
| display title | DM Serif Display 36 px / 700 |
| section heads | DM Sans 30 px / 700, prefixed with a run-in number |
| captions | 14 px, `#666666`, "Figure N. \<sentence\>." |
| panels | flex row, 18 px gap → two panels of ~331 × 280 |
| ink | `#212121` |
| greys | `#444444` secondary · `#666666` captions · `#888888` body |
| rules | `#ececec` |
| accent | `#b63629` — links, inline figure refs, the emphasised mark |
| background | `#ffffff` |

Set `svg.fonttype = "none"` in matplotlib so text is emitted as real `<text>` nodes
referencing the font by name. The page's webfont then applies to the charts, and the
labels stay selectable and searchable. This is already the default in `style.py`.

## Structural template

1. Date · read time → serif title → author line
2. Hero illustration, full measure
3. Link row: `PAPER↗  CODE↗` (ours: `CODE↗`, and a paper link only if one exists)
4. **Lede**: two or three sentences of setup, ending in the question in bold. Then the
   answer immediately — their post opens its second paragraph with "Yes, and the map is
   surprisingly simple."
5. A concrete worked example in plain language before any formalism
6. **Figure 1: a mechanism diagram, not a plot.** Theirs is a stepped animation with
   `1 Extract / 2 Map / 3 Swap` pills and a caption that changes per step
7. "Our main findings:" — numbered list, each item a **bold claim** followed by the
   number and a figure reference
8. Numbered sections, one per finding
9. Closing section, then acknowledgements

## Mapping to this project

| Section | Content | Depends on |
|---|---|---|
| Lede | Market data is neither continuous nor discrete. Can a generative model respect that instead of working around it? | — |
| Fig 1 | **Done** — `fig1_atoms.svg`: the atom at `τ=0` against the diffuse size distribution | Phase 0 |
| Fig 2 | Mechanism diagram: one event in, four heads out, each matched to its field's measurement structure. Should be a hand-authored stepped SVG, in the manner of their Figure 1 | Phase 2 |
| Finding 1 | Factorising by measurement structure beats one continuous head | Phase 3, ablation 4 |
| Finding 2 | Whether the DDPM divergence reproduces | Phase 3, ablation 5 |
| Finding 3 | Where the model beats Hawkes, and where it does not | Phase 1 + 2 |
| Fig 3 | Stylised-fact panel: model vs Hawkes vs Poisson vs real | Phase 1 harness |
| Closing | What the remaining gap looks like | Phase 4 |

## Not done yet, deliberately

The project has to finish first. Outstanding, in rough order of when it is needed:

- **The mechanism diagram (Fig 2).** Hand-authored SVG, stepped. The most valuable
  figure in the eventual post and the one a plotting library cannot produce.
- **A results-table component.** Their Figure 2b — a horizontal "better / not
  significant / worse" tally — is a good model for comparing against baselines.
- **The page itself.** Static HTML with the spec above; no framework needed.
- **A hero illustration.** Theirs is clearly AI-generated and whimsical. Optional.

## House rules that override the above

The written voice follows `~/resume/CLAUDE.md`, not the source blog's. In particular:
state what was built and measured, report negative results plainly, and drop any line
that asserts relevance rather than showing it. Their "surprisingly simple" register is
theirs; the numbers should carry it here.
