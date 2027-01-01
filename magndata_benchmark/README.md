# MAGNDATA benchmark

This benchmark checks the exchange workflow against experiment. For each material in
[mcif/](mcif/), it computes a Tc and compares it with the measured one. The workflow
is atomate2's `ExchangeMaker`, built in [exchange.py](../exchange.py). It runs the
statics, fits the Heisenberg J's with the shell loop, and gets the Tc from a VAMPIRE
Monte Carlo scan.

## Materials

Each `.mcif` file in [mcif/](mcif/) is one MAGNDATA entry. Its stem is the MAGNDATA
label, e.g. `0.15`. The file gives the measured magnetic structure and the
experimental transition temperature. To add a material, drop its `.mcif` file into
the folder. The submit script reads the folder. The analysis reads the flows that were
submitted, so a material left out of a run is not in its analysis.

[select_benchmark.py](select_benchmark.py) selects the benchmark's 54 materials from
MAGNDATA's bulk download and copies their files to the folder:

```bash
python -m magndata_benchmark.select_benchmark <folder of .mcif files>
```

It takes every material that passes these rules, with no random draw:

- an exact Tc of at least 30 K, measured at ambient pressure; of several entries with the
  same formula, the one with the highest Tc;
- a structure pymatgen can read, without partial occupancy, and at most 20 atoms per
  primitive cell;
- commensurate, collinear moments on 3d ions only, and no open 4f shell;
- a computed band gap above zero in the most stable matching Materials Project entry.

## Run it

Run both scripts from the repo root on justus2, where the jobflow-remote database is.

1. Submit one flow per material, named
   `magndata <label> linear-response U experimental structure`.
   Leave out the labels to submit every material:

   ```bash
   python -m magndata_benchmark.submit_benchmark [<label> ...]
   ```

   Each flow computes on the experimental structure, so no error of a relaxed geometry
   enters the Tc. U has one value per magnetic 3d element, whatever the anion
   (`HUBBARD_U` in [exchange.py](../exchange.py)).

   Add `--relax` to test how sensitive the Tc is to the geometry: the flow then relaxes the
   material first, with the same U. These flows are named `magndata <label> linear-response U`,
   so both runs exist side by side. Analyse them into their own folder with
   `--runs "linear-response U"`.

2. When the flows have finished, analyse them:

   ```bash
   python -m magndata_benchmark.analyze_benchmark <output dir>
   ```

   It reads the `linear-response U experimental structure` run. To read the older runs with the Materials Project
   U, add `--runs "shell loop" "hubbard u"`: a later run replaces an earlier one's material
   once its flow has finished.
   The analysis only reads from the database. You can change a rule or a threshold
   and rerun it without new DFT.

## What the analysis does

For each material, it reads the flow's `ExchangeDocument`: the final Heisenberg model,
the loop's rounds and the VAMPIRE scan. It also reads the job states and the run times.
Then it does three things.

**Filter.** A material gives no label if it fails any of these rules:

- the parent the loop used has a different space group from the MAGNDATA structure;
- the lowest of all computed orderings has no band gap: the Heisenberg model needs fixed local
  moments, so labels are limited to magnetic insulators;
- the mean moment is below 1 muB, so the magnetism is itinerant;
- it has fewer than 2 stable statics per fitted parameter;
- its leave-one-out R² is below 0.9;
- it has no scan, the model's Monte Carlo ground state is not the DFT's lowest
  ordering, or the scan shows no transition.

**Calibrate.** The Monte Carlo Tc of classical spins, times (S+1)/S, is fitted to
experiment with one scale factor k, on a log scale. Each label is calibrated with the k
fitted on all the *other* materials (leave-one-out), so no label sees its own
experimental Tc.

**Score.** Errors are computed on r = ln(Tc / Tc_exp): relative, and a factor too
high weighs the same as a factor too low. The script reports three numbers, each as a
factor, before and after the calibration:

- the geometric mean ratio exp(mean r): above 1, the Tc's are too high on average.
  Before the calibration it is 1/k; after it, 1;
- the mean error factor exp(mean |r|): 1.7 means a Tc is off by a factor 1.7 on average;
- the geometric standard deviation exp(std r), with n − 1: the scatter.

## Output

`analyze_benchmark` writes two files to the output folder:

- `benchmark_table.csv`: one row per material, with its diagnostics, the rules it
  fails, its label and its error;
- `calibration.csv`: the three numbers of the Score, before and after the calibration.

`plots.plot_benchmark` draws every figure from this table and needs no database: where
materials are lost, core-hours, labels against experiment, the Tc's before and after the
calibration, the moments, and the Tc error against the fit. Each figure is a PDF and its
caption for LaTeX, and a PNG with both, next to the table, in the style of [notes/figure_style.md](../notes/figure_style.md):

```bash
python -m plots.plot_benchmark <output dir>
```
