Guide to important CiC scripts

=============================================================================
PIPELINE (counts -> figures -> moments -> report)
=============================================================================

cicpipeline.py runs the whole analysis from one config file, and writes every run
into its own folder so each figure and table can be traced back to the settings
and code that made it.

    python cicpipeline.py configs/paper.yaml --run NAME

Options:
    --stages counts,figures,moments,report   run only some stages (always in this order)
    --reuse-counts runs/OLD                  use the counts of an earlier run instead of recomputing
    --resume                                 run more stages in an existing run folder
    --parts sv3,abacus                       counts stage: only SV3 or only the Abacus mocks
    --mocks 0-5,9                            counts stage: only these Abacus mocks
    --uncorrected                            no incompleteness correction (same as setting
                                             sv3.matrices: null in the config)

No incompleteness correction: counts don't depend on the matrices, so an uncorrected
run can reuse the counts of a corrected one:
    python cicpipeline.py configs/paper.yaml --run paper_uncorrected --uncorrected \
        --stages figures,moments,report --reuse-counts runs/paper

Stages:
    counts   CiC for SV3 data (split by rosette), the Abacus forFA mocks (one jackknife
             unit per mock), and counts around randoms for both. This is the slow stage
             and needs the NERSC catalogs.
    figures  1D and bivariate CiC comparison figures (SV3 incompleteness-corrected with
             the matrices) and the average-counts bar plot + table.
    moments  n(z), and moment tables (simple, factorial, Ntilde, n(z) integral, Vcyl power)
             for data and randoms.
    report   Abacus/SV3 moment ratios, xi-bar, moment-ratio figures, moment-table figures,
             and LaTeX tables.

Run folder (runs/NAME/). Each run is self-contained: everything it uses is inside its
folder, so any file can be read directly by a path like runs/NAME/counts/sv3_elg.csv.
    config.yaml   the config used, plus git commit, dirty flag, time, command, reuse source
    log.txt       everything printed by every invocation in this run
    counts/       sv3_{elg,lrg}.csv, abacus_{n}_{elg,lrg}.csv, randoms/*.csv
                  With --reuse-counts this is a symlink to the earlier run's counts/
                  (too large to copy), so don't delete a run whose counts others use.
    matrices/     the run's own copies of the incompleteness matrices, made the first
                  time a stage needs them; SOURCE.yaml records where they came from.
                  Rebuilding the matrices in datafiles/ later does not change this run.
    figures/      CiC1D.png, Bivariate.png, AverageCounts.png, NumberDensity.png
    moments/      {sv3,ab,sv3ran,abran}_{elg,lrg}_{momsimple,...}.ecsv, nz.ecsv
    report/       {elg,lrg}momentratio*.png, simple*.png, ratio and xi-bar tables,
                  tex/*.tex (one file per LaTeX table, plus all_moment_tables.tex)

Rules that keep runs consistent:
    - An existing run folder is never overwritten; --resume is needed to add stages,
      and it refuses if the config differs from the one the run was started with.
    - --reuse-counts refuses if the count-related settings (cylinder, zlim, masks,
      catalogs, seed, ...) differ from the earlier run. Changing labels, solid angles,
      matrices or binning is fine.
    - ELG downsampling in the Abacus mocks is seeded per mock, so a mock gives the same
      result whether it is run alone or in a batch.

Splitting the counting across NERSC jobs: start the run with one job, then add to it:
    python cicpipeline.py configs/paper.yaml --run paper --stages counts --parts sv3
    python cicpipeline.py configs/paper.yaml --run paper --resume --stages counts --parts abacus --mocks 0-8
    python cicpipeline.py configs/paper.yaml --run paper --resume --stages counts --parts abacus --mocks 9-17
    python cicpipeline.py configs/paper.yaml --run paper --resume --stages figures,moments,report

Not built by the pipeline: the incompleteness matrices. Build them with
python IncompletenessMatrix.py and point sv3.matrices in the config at the .npz files
(each run then keeps its own copy, see matrices/ above).
Their rosette order must match `rosettes` in the config (checked at load).

Making plots from a run in a notebook (ExploreRun.ipynb is a starting point):
    from cicpipeline import RunData
    run = RunData("runs/paper")
    run.catalogs["sv3"], run.catalogs["abacus"]   # jackknifeCiCError objects (SV3 matrix-corrected)
    run.catalog("sv3", corrected=False)            # uncorrected SV3
    run.counts, run.randoms, run.matrices          # per-rosette / per-mock tables, matrices
    run.moment("sv3", "elg", "momsimple")          # a moment table
    run.ratio("elg", "momsimple")                  # Abacus/SV3 ratio ("npcf" for xi-bar)
    run.outpath("myplot.png")                      # save into runs/paper/notebook/
  Everything loads on first use, with the run's own settings (rosettes, binmax, matrices).

configs/paper.yaml
    All parameters for the SV3 vs Abacus comparison: cylinder size, redshift range,
    count range, catalog paths, masks, hole files, solid angles, matrix files.
    Copy it to make a variant (e.g. a different cylinder radius).
CiCCatalogs.py
    Catalog loading and selection used by the pipeline (reading/stacking FITS files,
    target bits, seeded downsampling, hole tiles, splitting by rosette). Usable from
    notebooks too.

=============================================================================
Modules and notebooks
=============================================================================

CountsinCylinders.py
    Python script with functions to compute counts in cylinders
ComputeCiC.ipynb
    Python notebook where I compute CiC on SV3 catalogs, mock catalogs, etc. Saves tables of CiC to disk.
PlotCiC2.ipynb
    Notebook where I plot univariate, bivariate CiC distributions, make CiC comparisons. Reads in CiC catalogs generated by
    ComputeCiC. Generates most of the main figures for the CiC paper.
CiCPlot.py
    Functions for CiC histograms with jackknife errors (jackknifeCiCError) and the CiC figures.
CiCMoments.py
    Python script with methods for computing moments of counts in cylinders distribution
ComputeCiCMoments.py
    Notebook where I calculate moments of the CiC distributions for SV3, mock catalogs, etc. Read in CiC catalogs generated by
    ComputeCiC. Prints out LaTeX tables of moments.
IncompletenessMatrix.py
    Builds the fiber-incompleteness correction matrices (python IncompletenessMatrix.py).
