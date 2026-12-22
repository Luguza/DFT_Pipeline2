# Figure style for papers

As of 2026-12-20. The style of the benchmark plots, set in
[plots/paper_style.py](../plots/paper_style.py), and where each rule comes from.

## What the conferences require

Read from the official 2026 LaTeX templates ([NeurIPS][neurips], [ICML][icml]).

| Topic | NeurIPS 2026 | ICML 2026 |
| --- | --- | --- |
| Width | text 5.5 in, one column | text 6.75 in; column 3.25 in |
| Body text | 10 pt, Times | 10 pt, Times; captions 9 pt |
| Lines | dark enough for reproduction | dark, at least 0.5 pt |
| Title in the figure | not mentioned | not allowed, the caption does this |
| Caption | after the figure, with the key message | after the figure |
| Axes and legend | not mentioned | name every axis, include a legend |
| Background | not mentioned | no text on grey |
| Colour | allowed; text should stay legible in black and white | not mentioned |
| Fonts in the PDF | Type 1 or embedded TrueType | Type 1 only, no Type 3 |

The NeurIPS checklist also asks for error bars, or a reason why there are none, and for
what they measure.

## What we use

| Choice | Value | Why |
| --- | --- | --- |
| Size | 5.5 in wide | Drawn at printed size, so LaTeX does not rescale the fonts. 5.5 in also fits the thesis (5.9 in). |
| Font | STIX, 8 pt; ticks, legend and names 7 pt | Looks like Times and ships with matplotlib. The sizes are our choice; [tueplots][tueplots] uses 9/7 pt for NeurIPS and 8/6 pt for ICML. |
| Format | PDF, plus a PNG to look at | Vector graphics stay sharp. |
| PDF fonts | `pdf.fonttype` 42 (TrueType) | matplotlib's default is Type 3, which ICML rules out. |
| Colours | blue `#0072B2`, orange `#E69F00` (Okabe-Ito) | Distinct for colour-blind readers. One is dark and one light, so they also differ in grey. |
| Second cue | separate panels, filled or open markers, printed counts | The figure works without colour. |
| Names | only materials off by more than a factor 1.5 | Naming all 31 points made them overlap. Names stay off the band, as ICML wants no text on grey. The table has the rest. |
| Log axes | numbers at powers of ten, small ticks at 2 to 9 between them | The usual log scale, readable without explanation. |
| Title | none, only the panel letters (a), (b) | The caption explains the figure. |

In LaTeX, include a figure without a `width`, so it keeps its size:
`\includegraphics{parity.pdf}`.

## Captions

Results and explanations belong in the caption, not in the figure. The figure holds the
axes, the legend, the names of materials and the panel letters (a), (b).

Each script writes its caption from the data, so the numbers match the plot:

- `<name>.pdf`: the figure alone, for LaTeX;
- `<name>_caption.tex`: the caption, to copy into the thesis and edit there;
- `<name>.png`: figure and caption together, for a quick look.

## Open

- No error bars yet. Candidates are the spread of the Monte Carlo Tc over seeds and a
  bootstrap interval of the geometric standard deviation.
- ICML's text asks for Type 1 fonts only. Ours are TrueType, which NeurIPS accepts. A
  submission to ICML may need matplotlib's `text.usetex`.
- The thesis is set in Latin Modern, not Times. Change `font.family` for figures there if
  the mismatch bothers.

[neurips]: https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip
[icml]: https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip
[tueplots]: https://github.com/pnkraemer/tueplots
