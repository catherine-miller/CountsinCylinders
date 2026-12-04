# Counts in Cylinders

Guide to the important CiC scripts.

- [Pipeline](#pipeline-catalog-runs--comparisons): catalog runs and comparisons
- [Modules and notebooks](#modules-and-notebooks)

---

## Pipeline (catalog runs → comparisons)

`cicpipeline.py` has two commands:

```bash
python cicpipeline.py run CONFIG --run NAME     # one catalog: counts, moments, report
python cicpipeline.py compare CONFIG            # combine any finished catalog runs
```

Each **catalog run** covers ONE catalog (SV3 data, or the Abacus forFA mocks) and writes
into its own folder `runs/NAME/`. A **comparison** reads several finished runs (any
combination) and writes into `comparisons/NAME/`. Every figure and table can be traced back
to the settings and code that made it.

The paper setup:

```bash
python cicpipeline.py run configs/catalogs/sv3.yaml    --run sv3
python cicpipeline.py run configs/catalogs/abacus.yaml --run abacus
python cicpipeline.py compare configs/comparisons/sv3_vs_abacus.yaml
```

### Configs

- **`configs/analysis.yaml`**: settings shared by every catalog: cylinder R and L, zlim,
  z binning, binmax, maxorder, seed, hole radius. Catalog configs start with
  `base: ../analysis.yaml` and can override any of these.
- **`configs/catalogs/sv3.yaml`, `configs/catalogs/abacus.yaml`**: one catalog each: its
  kind (`sv3_data` or `abacus_forfa`), label, file paths, masks, hole files, solid angles,
  and the incompleteness matrices (SV3 only). Copy one to make a variant, e.g. a different
  cylinder radius:
  ```yaml
  base: sv3.yaml
  cylinder: {R: 2, L: 40}
  ```
- **`configs/comparisons/sv3_vs_abacus.yaml`**: which runs to compare, their labels in the
  figures, and the reference run (ratios are *other run / reference*). Any number of runs
  can be listed.
  - An optional `tracer_label` per run sets the legend prefix in the n(z) plot
    (e.g. `tracer_label: Mock Catalog` gives "Mock Catalog LRGs").
  - An optional `footprint:` section makes the sky map (see [Comparison folder](#comparison-folder)).

### Options

`run`:

| Option | Meaning |
|---|---|
| `--stages counts,moments,report` | run only some stages (always in this order) |
| `--reuse-counts runs/OLD` | use the counts of an earlier run of the same catalog |
| `--resume` | run more stages in an existing run folder |
| `--mocks 0-5,9` | counts stage, mock catalogs only: only these mocks |
| `--uncorrected` | no incompleteness correction (same as `catalog.matrices: null`) |

`compare`:

| Option | Meaning |
|---|---|
| `--overwrite` | remake an existing comparison folder (it is emptied first) |

### Stages of a catalog run

| Stage | What it does |
|---|---|
| `counts` | CiC around the catalog's galaxies (SV3: split by rosette; Abacus: one jackknife unit per mock) and around randoms. This is the slow stage and needs the NERSC catalogs. |
| `moments` | n(z), and moment tables (simple, factorial, Ntilde, n(z) integral, Vcyl power, xi-bar) for data and randoms, matrix-corrected if the run has matrices. |
| `report` | the run's own n(z) and average-counts plots, simple-moment plots, LaTeX tables. |

To add stages to a run that already exists, always give `--run NAME --resume`, e.g.
remaking only the report:

```bash
python cicpipeline.py run configs/catalogs/sv3.yaml --run sv3 --resume --stages report
```

### No incompleteness correction

The correction belongs to the catalog run. Counts don't depend on the matrices, so an
uncorrected run can reuse the counts of a corrected one:

```bash
python cicpipeline.py run configs/catalogs/sv3.yaml --run sv3_uncorrected --uncorrected \
    --stages moments,report --reuse-counts runs/sv3
```

Then list `runs/sv3_uncorrected` in a comparison config (alongside or instead of `runs/sv3`).

### Run folder

`runs/NAME/`. Each run is self-contained: everything it uses is inside its folder, so any
file can be read directly by its path.

| Path | Contents |
|---|---|
| `config.yaml` | the config used (with `base:` resolved), plus git commit, dirty flag, time, command, reuse source |
| `log.txt` | everything printed by every invocation in this run |
| `counts/` | SV3: `galaxies_{elg,lrg}.csv`, `randoms/{elg,lrg}.csv`<br>Abacus: `mock{n}_{elg,lrg}.csv`, `randoms/mock{n}_{elg,lrg}.csv`<br>With `--reuse-counts` this is a symlink to the earlier run's `counts/` (too large to copy), so don't delete a run whose counts others use. |
| `matrices/` | the run's own copies of the incompleteness matrices, made the first time a stage needs them; `SOURCE.yaml` records where they came from. Rebuilding the matrices in `datafiles/` later does not change this run. |
| `moments/` | `{elg,lrg}_{momsimple,momfactorial,ntilde,nz,vcyl,npcf}.ecsv`, `randoms_{elg,lrg}_{momsimple,ntilde}.ecsv`, `nz.ecsv`, `settings.yaml` |
| `report/` | `NumberDensity.pdf`, `AverageCounts.pdf`, `average_counts.ecsv`, `BivariateDistribution.pdf`, `simple{ELG,LRG}.pdf`, `tex/*.tex` (one file per table + `all_moment_tables.tex`) |

### Comparison folder

`comparisons/NAME/` (NAME defaults to the config file's name).

| Path | Contents |
|---|---|
| `config.yaml`, `log.txt` | the comparison config, and for each run its path, creation time, git commit and config checksum |
| `NumberDensity.pdf`, `AverageCounts.pdf`, `average_counts.ecsv` | all runs together |
| `Footprint.pdf` | DESI main-survey + SV3 sky map, if the config's `footprint:` section gives the `main` and `sv3` files (`CiCFootprint.py`; also runs on its own: `python CiCFootprint.py --help`) |
| `tex/` | ratio tables, `all_ratio_tables.tex`, `average_counts.tex` |

For each run other than the reference (file tag `{key}_over_{ref}`):

| Files | Contents |
|---|---|
| `CiC1D_*.pdf` | 1D CiC distributions with ratio panels below |
| `CiC1Ddist_*.pdf`, `CiC1Dratio_*.pdf` | the two rows of `CiC1D` as separate figures |
| `Bivariate_*.pdf` | bivariate CiC ratio maps |
| `momentratio_*.pdf` | ELG and LRG moment ratios side by side |
| `{elg,lrg}momentratio_*.pdf` | moment ratios, x labels (m,n) |
| `{elg,lrg}momentratio_npcf_*.pdf` | xi-bar ratios |
| `ratio_*_{elg,lrg}_{moment}.ecsv` | the ratio tables |

### Rules that keep runs consistent

- An existing run folder is never overwritten; `--resume` is needed to add stages, and it
  refuses if the config differs from the one the run was started with.
- `--reuse-counts` refuses if the count-related settings (catalog, cylinder, zlim, masks,
  seed, ...) differ from the earlier run. Changing the label, solid angles, matrices or
  binning is fine.
- `compare` refuses runs whose cylinder, zlim, z binning, binmax or maxorder differ, and
  warns when their moments cover different count ranges (e.g. a corrected run,
  0..binmax-1, against an uncorrected one, 0..binmax_moments_uncorrected-1).
- ELG downsampling in the Abacus mocks is seeded per mock, so a mock gives the same result
  whether it is run alone or in a batch.

### Splitting the Abacus counting across NERSC jobs

Start the run with one job, then add to it:

```bash
python cicpipeline.py run configs/catalogs/abacus.yaml --run abacus --stages counts --mocks 0-8
python cicpipeline.py run configs/catalogs/abacus.yaml --run abacus --resume --stages counts --mocks 9-17
python cicpipeline.py run configs/catalogs/abacus.yaml --run abacus --resume --stages moments,report
```

### Runs made by the old pipeline

Runs made before the run/compare split (one config with both `sv3:` and `abacus:`) are
converted, without recounting, with:

```bash
python cicpipeline.py migrate runs/OLD [--sv3 runs/NEW_SV3] [--abacus runs/NEW_ABACUS]
```

This makes `runs/OLD_sv3` and `runs/OLD_abacus`. Counts are linked file by file into the
old run (so keep `runs/OLD`), matrices and moment tables are copied under the new names,
and `config.yaml` records `migrated_from`. `runs/OLD` itself is not changed. The new runs
then work like any other: list them in a comparison config, open them with `RunData`,
remake their report with `--resume --stages report`, or reuse their counts with
`--reuse-counts`.

### Incompleteness matrices

Not built by the pipeline. Build them with `python IncompletenessMatrix.py` and point
`catalog.matrices` in `configs/catalogs/sv3.yaml` at the `.npz` files (each run then keeps
its own copy, see `matrices/` above). Their rosette order must match `catalog.rosettes`
(checked at load).

### Making plots from runs in a notebook

`ExploreRun.ipynb` is a starting point.

```python
from cicpipeline import RunData, momentRatio
sv3, ab = RunData("runs/sv3"), RunData("runs/abacus")
sv3                                   # prints a summary: label, git commit, correction, ...
sv3.catalog                           # jackknifeCiCError (matrix-corrected if the run is)
sv3.uncorrectedCatalog()              # without the correction
sv3.counts, sv3.randoms, sv3.matrices # per-rosette / per-mock tables, matrices
sv3.nz, sv3.moment("elg", "momsimple")
momentRatio(ab, sv3, "elg", "npcf")   # ratio table, for CiCMoments.plotMomentRatio
sv3.outpath("myplot.pdf")             # save into runs/sv3/notebook/
```

Everything loads on first use, with the run's own settings (rosettes, binmax, matrices).

### Catalog code

`CiCCatalogs.py` holds the catalog loading and selection used by the pipeline: reading and
stacking FITS files, target bits, seeded downsampling, hole tiles, splitting by rosette. It
is usable from notebooks too.

To add a new catalog kind, subclass `CatalogKind` in `cicpipeline.py` (`computeCounts`,
`loadCounts`, `loadRandoms`, `numberDensity`) and add it to `KINDS`.

---

## Modules and notebooks

| File | Purpose |
|---|---|
| `CountsinCylinders.py` | functions to compute counts in cylinders |
| `ComputeCiC.ipynb` | notebook where I compute CiC on SV3 catalogs, mock catalogs, etc. Saves tables of CiC to disk. |
| `PlotCiC2.ipynb` | notebook where I plot univariate and bivariate CiC distributions and make CiC comparisons. Reads the CiC catalogs generated by ComputeCiC. Generates most of the main figures for the CiC paper. |
| `CiCPlot.py` | functions for CiC histograms with jackknife errors (`jackknifeCiCError`) and the CiC figures |
| `CiCMoments.py` | methods for computing moments of the counts-in-cylinders distribution |
| `ComputeCiCMoments.py` | notebook where I calculate moments of the CiC distributions for SV3, mock catalogs, etc. Reads the CiC catalogs generated by ComputeCiC. Prints LaTeX tables of moments. |
| `IncompletenessMatrix.py` | builds the fiber-incompleteness correction matrices (`python IncompletenessMatrix.py`) |
| `CiCFootprint.py` | DESI main-survey + SV3 footprint map (used by `compare`, or run on its own) |
