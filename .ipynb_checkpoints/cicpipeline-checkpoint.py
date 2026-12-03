"""Counts-in-cylinders pipeline: counts -> figures -> moments -> report.

    python cicpipeline.py configs/paper.yaml --run NAME
        [--stages counts,figures,moments,report] [--reuse-counts runs/OLD]
        [--resume] [--parts sv3,abacus] [--mocks 0-5,9] [--uncorrected]

Each run is self-contained: everything it reads or writes is inside runs/<run_name>/,
so its files can be used directly by relative path:

    config.yaml   the config used, plus provenance (git commit, dirty flag, time,
                  command line, where the counts came from)
    log.txt       everything the stages printed
    counts/       CiC tables: sv3_{elg,lrg}.csv, abacus_{n}_{elg,lrg}.csv,
                  randoms/sv3_randoms_{elg,lrg}.csv, randoms/abacus_{n}_randoms_{elg,lrg}.csv
                  (a link to an earlier run's counts/ when --reuse-counts is used)
    matrices/     the run's own copies of the incompleteness matrices + SOURCE.yaml
    figures/      CiC1D.png, Bivariate.png, AverageCounts.png, NumberDensity.png
    moments/      moment tables (*.ecsv) and nz.ecsv
    report/       moment-ratio figures, moment-table figures, ratio tables, tex/*.tex

Stages:
    counts   compute CiC for SV3 data, the Abacus mocks, and counts around randoms.
             Slow, needs the NERSC catalogs. --parts and --mocks select a subset,
             so the mocks can be split across jobs (later jobs use --resume).
    figures  1D and bivariate CiC comparison figures and the average-counts bar plot.
    moments  n(z) and the moment tables (simple, factorial, Ntilde, n(z), Vcyl) for
             data and randoms.
    report   moment ratios, xi-bar, moment-ratio figures and LaTeX tables.

A new run can reuse the counts of an earlier run (--reuse-counts runs/OLD) instead of
recomputing them; the count-related settings of the two configs must match. Its
counts/ is then a symlink to the earlier run's counts (they are too large to copy),
so deleting the earlier run breaks it.
An existing run folder is never overwritten unless --resume is given, and --resume
requires the same config the run was started with.
"""
import argparse
import copy
import datetime
import os
import subprocess
import sys

import functools
import hashlib
import shutil

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy.table import Table, vstack

import CiCCatalogs

STAGES = ["counts", "figures", "moments", "report"]
PARTS = ["sv3", "abacus"]
TRACERS = ["elg", "lrg"]


#-----------------------------------------------------------------------------
# Config, run folder, provenance
#-----------------------------------------------------------------------------

def loadConfig(path):
    with open(path) as f:
        return yaml.safe_load(f)


def countSettings(cfg):
    """The parts of a config that determine the counts.

    Two runs can share counts only if these agree. Solid angles, matrices, binning
    and labels only affect later stages, so they are left out.
    """
    keep = {key: cfg[key] for key in ["cylinder", "zlim", "R_hole_deg", "seed", "rosettes"]}
    for part in PARTS:
        sub = copy.deepcopy(cfg[part])
        for key in ["solid_angle", "matrices", "label"]:
            sub.pop(key, None)
        keep[part] = sub
    return keep


def comparableConfig(cfg):
    cfg = copy.deepcopy(cfg)
    cfg.pop("run_name", None)
    return cfg


def gitInfo():
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        except OSError:
            return ""
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": git("rev-parse", "HEAD") or "unknown",
            "git_dirty": bool(status),
            "git_modified": status.splitlines() if status else []}


def describeDiff(a, b, prefix=""):
    """List the keys whose values differ between two nested dicts."""
    diffs = []
    for key in sorted(set(a) | set(b), key=str):
        name = prefix + str(key)
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            diffs += describeDiff(a[key], b[key], name + ".")
        elif a.get(key) != b.get(key):
            diffs.append("%s: %r vs %r" % (name, a.get(key), b.get(key)))
    return diffs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Tee:
    """Write to the terminal and to the run's log file at the same time."""
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()

    def flush(self):
        self.stream.flush()
        self.logfile.flush()


class Run:
    """One pipeline run: its config, its folder, and where its counts live."""

    def __init__(self, cfg, name, resume=False, reuse_counts=None, command=""):
        self.cfg = cfg
        self.name = name
        self.dir = os.path.join(cfg["runs_dir"], name)
        configpath = os.path.join(self.dir, "config.yaml")

        if os.path.exists(self.dir):
            if not resume:
                raise SystemExit("Run folder %s already exists. Use --resume to run stages in it, "
                                 "or choose a new --run name." % self.dir)
            with open(configpath) as f:
                saved = yaml.safe_load(f)
            diffs = describeDiff(comparableConfig(saved["config"]), comparableConfig(cfg))
            if diffs and saved["config"]["sv3"].get("matrices") is None and cfg["sv3"].get("matrices"):
                raise SystemExit("Run %s has no incompleteness correction: pass --uncorrected again "
                                 "when resuming it." % name)
            if diffs:
                raise SystemExit("The config differs from the one run %s was started with:\n  %s\n"
                                 "Start a new run instead (it can reuse these counts with "
                                 "--reuse-counts %s)." % (name, "\n  ".join(diffs), self.dir))
            saved_reuse = saved["provenance"].get("reuse_counts")
            if reuse_counts and reuse_counts != saved_reuse:
                raise SystemExit("Run %s was started with reuse_counts=%r; it cannot be changed "
                                 "to %r on resume." % (name, saved_reuse, reuse_counts))
            self.reuse_counts = saved_reuse
            self.provenance = saved["provenance"]
        else:
            if resume:
                raise SystemExit("--resume given but %s does not exist." % self.dir)
            self.reuse_counts = None
            if reuse_counts:
                checkReusable(cfg, reuse_counts)
                self.reuse_counts = os.path.normpath(reuse_counts)
            for sub in ["figures", "moments", "report/tex"]:
                os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
            if self.reuse_counts:
                #link, don't copy (the counts are large). realpath follows the earlier
                #run's own link if it reused counts too, so links never chain. The link
                #is relative, so it survives moving the runs folder as a whole.
                target = os.path.realpath(os.path.join(self.reuse_counts, "counts"))
                os.symlink(os.path.relpath(target, os.path.realpath(self.dir)), self.path("counts"))
            else:
                os.makedirs(self.path("counts", "randoms"))
            self.provenance = dict(gitInfo(), created=datetime.datetime.now().isoformat(timespec="seconds"),
                                   command=command, reuse_counts=self.reuse_counts)
            with open(configpath, "w") as f:
                yaml.safe_dump({"config": comparableConfig(cfg) | {"run_name": name},
                                "provenance": self.provenance}, f, sort_keys=False)

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def countspath(self, *parts):
        return os.path.join(self.dir, "counts", *parts)


def checkReusable(cfg, olddir):
    configpath = os.path.join(olddir, "config.yaml")
    if not os.path.exists(configpath):
        raise SystemExit("%s is not a pipeline run (no config.yaml)." % olddir)
    with open(configpath) as f:
        old = yaml.safe_load(f)["config"]
    diffs = describeDiff(countSettings(old), countSettings(cfg))
    if diffs:
        raise SystemExit("Cannot reuse the counts of %s: count settings differ:\n  %s"
                         % (olddir, "\n  ".join(diffs)))


#-----------------------------------------------------------------------------
# Derived parameters
#-----------------------------------------------------------------------------

def vCyl(cfg):
    return np.pi * cfg["cylinder"]["R"]**2 * cfg["cylinder"]["L"]


def zRange(cfg):
    if cfg["z_range"] == "auto":
        return CiCCatalogs.effectiveZRange(cfg["zlim"], cfg["cylinder"]["L"])
    return list(cfg["z_range"])


def zEdges(cfg):
    return np.linspace(*zRange(cfg), num=cfg["n_z_edges"])


def parseMocks(text, n):
    if text is None:
        return list(range(n))
    mocks = []
    for piece in text.split(","):
        if "-" in piece:
            lo, hi = piece.split("-")
            mocks += list(range(int(lo), int(hi) + 1))
        else:
            mocks.append(int(piece))
    bad = [m for m in mocks if not 0 <= m < n]
    if bad:
        raise SystemExit("mocks %s are outside 0..%d" % (bad, n - 1))
    return mocks


#-----------------------------------------------------------------------------
# Stage 1: counts
#-----------------------------------------------------------------------------

def stageCounts(run, parts, mocks):
    import CountsinCylinders as CC   #needs the NERSC environment (desitarget etc.)
    cfg = run.cfg
    if run.reuse_counts:
        raise SystemExit("This run reuses the counts of %s; it does not compute its own." % run.reuse_counts)
    R, L, zlim = cfg["cylinder"]["R"], cfg["cylinder"]["L"], cfg["zlim"]
    Rhole = cfg["R_hole_deg"] * np.pi / 180
    outdir = run.countspath()
    randomdir = run.countspath("randoms")

    if "sv3" in parts:
        sv3 = cfg["sv3"]
        columns = ["RA", "DEC", sv3["zname"]]
        print("== SV3: loading catalogs and holes")
        elg, lrg = CiCCatalogs.loadSV3Galaxies(sv3, zlim)
        holeselg = CiCCatalogs.loadHoles(sv3["holes"]["elg"], sv3["holes"]["ntiles"])
        holeslrg = CiCCatalogs.loadHoles(sv3["holes"]["lrg"], sv3["holes"]["ntiles"])
        primaryargs = [*zlim, *sv3["psilim"], R, L, "RA", "DEC"]
        print("== SV3: counts around galaxies")
        CC.countsInCylindersHoleClean(elg, lrg, holeselg, holeslrg, columns, R, L, Rhole, zlim,
                                      CC.makePrimariesRosettes, primaryargs, "sv3", outdir=outdir)
        print("== SV3: counts around randoms")
        ranelg, ranlrg = CiCCatalogs.loadSV3Randoms(sv3, zlim)
        for tracer, randoms in [("elg", ranelg), ("lrg", ranlrg)]:
            CC.countsAroundRandomsHoleClean(randoms, elg, lrg, holeselg, holeslrg, columns, R, L, Rhole, zlim,
                                            CC.makePrimariesRosettes, primaryargs,
                                            "sv3_randoms_" + tracer, directory=randomdir)

    if "abacus" in parts:
        ab = cfg["abacus"]
        columns = ["RA", "DEC", ab["zname"]]
        holeselg = CiCCatalogs.loadHoles(ab["holes"]["elg"], ab["holes"]["ntiles"])
        holeslrg = CiCCatalogs.loadHoles(ab["holes"]["lrg"], ab["holes"]["ntiles"])
        primaryargs = [*zlim, *ab["box"]["ra"], *ab["box"]["dec"], R, L]
        for mock in mocks:
            print("== Abacus mock %d: counts around galaxies" % mock)
            rng = CiCCatalogs.mockRNG(cfg["seed"], mock)
            elg, lrg = CiCCatalogs.loadAbacusGalaxies(ab, mock, zlim, rng)
            CC.countsInCylindersHoleClean(elg, lrg, holeselg, holeslrg, columns, R, L, Rhole, zlim,
                                          CC.makePrimariesZandAngular, primaryargs,
                                          "abacus_%d" % mock, outdir=outdir)
            if mock < ab["n_random_mocks"]:
                print("== Abacus mock %d: counts around randoms" % mock)
                ranelg, ranlrg = CiCCatalogs.loadAbacusRandoms(ab, mock, zlim, ab["box"])
                for tracer, randoms in [("elg", ranelg), ("lrg", ranlrg)]:
                    CC.countsAroundRandomsHoleClean(randoms, elg, lrg, holeselg, holeslrg, columns, R, L, Rhole,
                                                    zlim, CC.makePrimariesZandAngular, primaryargs,
                                                    "abacus_%d_randoms_%s" % (mock, tracer), directory=randomdir)


#-----------------------------------------------------------------------------
# Loading counts for the later stages
#-----------------------------------------------------------------------------

def readTables(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit("Missing count files (run the counts stage, or check --reuse-counts):\n  "
                         + "\n  ".join(missing))
    return [Table.read(p, format="csv") for p in paths]


def loadGalaxyCounts(run):
    """Returns {'sv3': (elg per rosette, lrg per rosette), 'abacus': (elg per mock, lrg per mock)}."""
    cfg = run.cfg
    sv3elg, sv3lrg = readTables([run.countspath("sv3_elg.csv"), run.countspath("sv3_lrg.csv")])
    n = cfg["abacus"]["n_mocks"]
    abelg = readTables([run.countspath("abacus_%d_elg.csv" % m) for m in range(n)])
    ablrg = readTables([run.countspath("abacus_%d_lrg.csv" % m) for m in range(n)])
    return {"sv3": (CiCCatalogs.splitByRosette(sv3elg, cfg["rosettes"]),
                    CiCCatalogs.splitByRosette(sv3lrg, cfg["rosettes"])),
            "abacus": (abelg, ablrg)}


def loadRandomCounts(run):
    cfg = run.cfg
    sv3elg, sv3lrg = readTables([run.countspath("randoms", "sv3_randoms_%s.csv" % t) for t in TRACERS])
    n = cfg["abacus"]["n_random_mocks"]
    abelg = readTables([run.countspath("randoms", "abacus_%d_randoms_elg.csv" % m) for m in range(n)])
    ablrg = readTables([run.countspath("randoms", "abacus_%d_randoms_lrg.csv" % m) for m in range(n)])
    return {"sv3": (CiCCatalogs.splitByRosette(sv3elg, cfg["rosettes"]),
                    CiCCatalogs.splitByRosette(sv3lrg, cfg["rosettes"])),
            "abacus": (abelg, ablrg)}


def runMatrixFiles(run, copy=True):
    """Paths of the run's own copies of the incompleteness matrices, in <run>/matrices/.

    The first stage that needs the matrices copies them there from the config paths
    (with copy=True), recording the source and checksum in matrices/SOURCE.yaml. From
    then on the run always uses its copies, so rebuilding the matrices in datafiles/
    later does not silently change an existing run; a note is printed if they differ.
    """
    files = {}
    sourcelog = run.path("matrices", "SOURCE.yaml")
    for tracer, source in run.cfg["sv3"]["matrices"].items():
        dest = run.path("matrices", os.path.basename(source))
        if not os.path.exists(dest):
            if not copy:
                raise FileNotFoundError("%s has no copy of its matrices yet; run its figures or moments stage "
                                        "first" % run.dir)
            os.makedirs(run.path("matrices"), exist_ok=True)
            shutil.copy2(source, dest)
            log = {}
            if os.path.exists(sourcelog):
                with open(sourcelog) as f:
                    log = yaml.safe_load(f) or {}
            log[tracer] = {"source": os.path.abspath(source), "sha256": sha256(dest),
                           "copied": datetime.datetime.now().isoformat(timespec="seconds")}
            with open(sourcelog, "w") as f:
                yaml.safe_dump(log, f, sort_keys=False)
            print("Copied %s -> %s" % (source, dest))
        elif os.path.exists(source) and sha256(source) != sha256(dest):
            print("Note: %s has changed since this run copied it; the run keeps using its copy %s"
                  % (source, dest))
        files[tracer] = dest
    return files


def loadMatrices(run, copy=True):
    """The SV3 incompleteness matrices, or None if the run has no correction
    (sv3.matrices: null in the config, or --uncorrected)."""
    import IncompletenessMatrix
    if not run.cfg["sv3"].get("matrices"):
        print("No incompleteness correction: sv3.matrices is not set, so SV3 is used uncorrected")
        return None
    files = runMatrixFiles(run, copy=copy)
    for f in files.values():
        rosettes = np.load(f)["rosettes"]
        if not np.array_equal(rosettes, run.cfg["rosettes"]):
            raise SystemExit("%s was built for rosettes %s, but the config lists %s; the leave-one-out "
                             "matrices must be in the same order as the per-rosette tables"
                             % (f, list(rosettes), run.cfg["rosettes"]))
    return IncompletenessMatrix.loadMatrices(files["elg"], files["lrg"])


#-----------------------------------------------------------------------------
# Stage 2: CiC figures
#-----------------------------------------------------------------------------

def stageFigures(run):
    import CiCPlot
    cfg = run.cfg
    counts = loadGalaxyCounts(run)
    matrices = loadMatrices(run)
    sv3label, ablabel = cfg["sv3"]["label"], cfg["abacus"]["label"]

    print("== CiC comparison figures")
    abcat, sv3cat = CiCPlot.compare2CatalogsCiC(
        counts["abacus"], counts["sv3"], "Mock Catalogs", sv3label, cfg["binmax"],
        matrices=[None, matrices], plot_uncorrected=matrices is not None, staroffset=0.15,
        savepath1D=run.path("figures", "CiC1D.png"), savepathBivariate=run.path("figures", "Bivariate.png"))
    plt.close("all")

    print("== Average counts")
    ax, means, errors = CiCPlot.plotAverageCountsBar(
        [sv3cat, abcat], [sv3label, ablabel],
        title="Average Counts in Cylinders in %s and Mock Catalogs" % sv3label,
        savepath=run.path("figures", "AverageCounts.png"))
    plt.close("all")
    combos = ["ELG around ELGs", "LRG around LRGs", "ELG around LRGs", "LRG around ELGs"]
    table = Table([combos, means[0], errors[0], means[1], errors[1]],
                  names=["Counts", sv3label, sv3label + " error", ablabel, ablabel + " error"])
    table.write(run.path("report", "average_counts.ecsv"), format="ascii.ecsv", overwrite=True)
    lines = [r"\begin{tabular}{l c c}", r"& %s & %s \\ \hline" % (sv3label, ablabel)]
    for i, combo in enumerate(combos):
        lines.append(r"%s & $%.4f \pm %.4f$ & $%.4f \pm %.4f$ \\"
                     % (combo, means[0][i], errors[0][i], means[1][i], errors[1][i]))
    lines.append(r"\end{tabular}")
    with open(run.path("report", "tex", "average_counts.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


#-----------------------------------------------------------------------------
# Stage 3: moments
#-----------------------------------------------------------------------------

def numberDensities(run, counts):
    """n(z) for each catalog and tracer, with errors from the scatter over jackknife units.

    SV3: from the pooled primaries over the full solid angle; the error is the scatter
    of per-rosette n(z) (each rosette taken to cover 1/Nrosettes of the solid angle).
    Abacus: the mean of the per-mock n(z) over all mocks, each mock covering the full
    solid angle; the error is the scatter over mocks divided by sqrt(Nmocks).
    """
    from CiCMoments import getnZ
    cfg = run.cfg
    zr, nedges = zRange(cfg), cfg["n_z_edges"]
    def nz(table, solidangle, zname):
        return np.array([float(x) for x in getnZ(table, solidangle, zr, nedges, zname=zname)[0]])
    out = {}
    for part in PARTS:
        zname = cfg[part]["zname"]
        for t, tables in zip(TRACERS, counts[part]):
            omega = cfg[part]["solid_angle"][t]
            if part == "sv3":
                central = nz(vstack(tables), omega, zname)
                units = np.array([nz(tab, omega / len(tables), zname) for tab in tables])
            else:
                units = np.array([nz(tab, omega, zname) for tab in tables])
                central = units.mean(axis=0)
            out[(part, t)] = (central, units.std(axis=0) / np.sqrt(len(units)))
    return out


def plotNumberDensity(run, nzs, savepath):
    edges = zEdges(run.cfg)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots()
    colors = {"elg": "blue", "lrg": "red"}
    for part, style in [("abacus", "dotted"), ("sv3", "solid")]:
        for t in TRACERS:
            central, err = nzs[(part, t)]
            ax.errorbar(centers, central, yerr=err, color=colors[t], linestyle=style, capsize=3,
                        label="%s %ss" % (run.cfg[part]["label"], t.upper()))
    ax.set_title("Tracer Number Density in Abacus Mock Catalogs and %s" % run.cfg["sv3"]["label"])
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"Number Density (Mpc$^{-3}$)")
    formatter = matplotlib.ticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(formatter)
    ax.legend()
    fig.savefig(savepath, bbox_inches="tight")
    plt.close(fig)


def stageMoments(run):
    import CiCMoments as CM
    cfg = run.cfg
    counts = loadGalaxyCounts(run)
    randoms = loadRandomCounts(run)
    matrices = loadMatrices(run)
    edges = zEdges(cfg)
    V = vCyl(cfg)
    maxorder = cfg["maxorder"]
    nbin = cfg["binmax_moments_uncorrected"]

    print("== Number densities")
    nzs = numberDensities(run, counts)
    nztable = Table({"z_lo": edges[:-1], "z_hi": edges[1:]})
    for (part, t), (central, err) in nzs.items():
        nztable["%s_%s" % (part, t)] = central
        nztable["%s_%s_err" % (part, t)] = err
    nztable.write(run.path("moments", "nz.ecsv"), format="ascii.ecsv", overwrite=True)
    plotNumberDensity(run, nzs, run.path("figures", "NumberDensity.png"))

    prefixes = {"sv3": "sv3", "abacus": "ab"}
    for part in PARTS:
        zname = cfg[part]["zname"]
        nzelg, nzlrg = nzs[(part, "elg")][0], nzs[(part, "lrg")][0]
        datamoments = [("momsimple", CM.momentSimple, []),
                       ("momfactorial", CM.factorialMoment, []),
                       ("ntilde", CM.Ntilde, [V, nzelg, nzlrg]),
                       ("nz", CM.nZintegral, [nzelg, nzlrg]),
                       ("vcyl", CM.vCylPower, [V])]
        randommoments = [("momsimple", CM.momentSimple, []),
                         ("ntilde", CM.Ntilde, [V, nzelg, nzlrg])]
        for t, tables, rantables in zip(TRACERS, counts[part], randoms[part]):
            print("== Moments: %s %s-centered" % (part, t.upper()))
            names = {"elgname": "N_CiC"} if t == "elg" else {"lrgname": "N_CiC"}
            if part == "sv3" and matrices is not None:
                hist = CM.CiCHistnZ(tables, zname=zname, redshiftbins=edges,
                                    matrices=matrices[4 if t == "elg" else 5], **names)
            else:
                hist = CM.CiCHistnZ(tables, zname=zname, redshiftbins=edges,
                                    binmaxelg=nbin, binmaxlrg=nbin, **names)
            for name, func, extra in datamoments:
                hist.makeMomentTable(maxorder, func, extraargs=extra,
                                     filename=run.path("moments", "%s_%s_%s.ecsv" % (prefixes[part], t, name)))
            print("== Moments: %s randoms, %s" % (part, t.upper()))
            ranhist = CM.CiCHistnZ(rantables, zname=zname, redshiftbins=edges, binmaxelg=nbin, binmaxlrg=nbin)
            for name, func, extra in randommoments:
                ranhist.makeMomentTable(maxorder, func, extraargs=extra,
                                        filename=run.path("moments", "%sran_%s_%s.ecsv" % (prefixes[part], t, name)))


#-----------------------------------------------------------------------------
# Stage 4: report
#-----------------------------------------------------------------------------

def stageReport(run):
    import CiCMoments as CM
    cfg = run.cfg
    if cfg["maxorder"] != 3:
        raise SystemExit("The report stage (moment-table figures and LaTeX) assumes maxorder = 3.")
    sv3label = cfg["sv3"]["label"]

    def read(prefix, t, name):
        return Table.read(run.path("moments", "%s_%s_%s.ecsv" % (prefix, t, name)), format="ascii.ecsv")

    tex = []
    def latex(filename, table, caption, lrg, scientific=False):
        text = CM.printMomentTableLaTeX(table, caption, lrg=lrg, scientific=scientific)
        with open(run.path("report", "tex", filename + ".tex"), "w") as f:
            f.write(text + "\n")
        tex.append(text)

    for t in TRACERS:
        lrg = t == "lrg"
        T = t.upper()
        tab = {(p, name): read(p, t, name)
               for p in ["sv3", "ab"] for name in ["momsimple", "momfactorial", "ntilde", "nz", "vcyl"]}
        for p in ["sv3", "ab"]:
            tab[(p + "ran", "ntilde")] = read(p + "ran", t, "ntilde")
            #xi-bar; each tracer uses its own vcyl table
            tab[(p, "npcf")] = CM.avgnpcf(tab[(p, "ntilde")], tab[(p + "ran", "ntilde")],
                                          tab[(p, "nz")], tab[(p, "vcyl")])
            tab[(p, "npcf")].write(run.path("report", "%s_%s_npcf.ecsv" % (p, t)),
                                   format="ascii.ecsv", overwrite=True)
        ratios = {name: CM.momentRatio(tab[("ab", name)], tab[("sv3", name)])
                  for name in ["momsimple", "momfactorial", "ntilde", "npcf"]}
        for name, ratio in ratios.items():
            ratio.write(run.path("report", "ratio_%s_%s.ecsv" % (t, name)), format="ascii.ecsv", overwrite=True)

        print("== Report figures: %s-centered" % T)
        CM.plotMomentRatio(ratios["momsimple"], "%s Primaries" % T,
                           savepath=run.path("report", "%smomentratio.png" % t))
        CM.plotMomentRatio(ratios["npcf"], "%s Primaries" % T,
                           savepath=run.path("report", "%smomentratio_npcf.png" % t),
                           label=r"Ratio of $\bar{\xi}$ (Mock / %s)" % sv3label)
        for p, label in [("sv3", sv3label), ("ab", cfg["abacus"]["label"])]:
            CM.showMomentTable(tab[(p, "momsimple")], lrg=lrg,
                               title="Moments of %s Counts in Cylinders,\n %s-Centered" % (label, T),
                               filename=run.path("report", "simple%s_%s" % (T, p)))
        plt.close("all")

        latex("sv3_%s_momsimple" % t, tab[("sv3", "momsimple")],
              "Moments of %s-Centered Counts in Cylinders Distribution in %s" % (T, sv3label), lrg)
        latex("ratio_%s_momsimple" % t, ratios["momsimple"],
              "Moments of %s-Centered Counts in Cylinders Distribution: Ratio of Abacus to %s" % (T, sv3label), lrg)
        latex("sv3_%s_npcf" % t, tab[("sv3", "npcf")],
              r"%s-Centered $\bar{\xi}_{\text{cyl}}$ in %s" % (T, sv3label), lrg, scientific=True)
        latex("ab_%s_npcf" % t, tab[("ab", "npcf")],
              r"%s-Centered $\bar{\xi}_{\text{cyl}}$ in Abacus" % T, lrg, scientific=True)
        latex("ratio_%s_npcf" % t, ratios["npcf"],
              r"$\bar{\xi}$: Ratio of Mock Catalogs to %s, %s-Centered" % (sv3label, T), lrg)

    with open(run.path("report", "tex", "all_moment_tables.tex"), "w") as f:
        f.write("\n\n".join(tex) + "\n")
    print("Wrote LaTeX tables to " + run.path("report", "tex"))


#-----------------------------------------------------------------------------
# Notebook access to a finished run
#-----------------------------------------------------------------------------

class RunData:
    """Read-only access to an existing run, for making plots in a notebook.

        from cicpipeline import RunData
        run = RunData("runs/paper")
        sv3, abacus = run.catalogs["sv3"], run.catalogs["abacus"]   # jackknifeCiCError objects
        CiCPlot.plotAverageCountsBar([sv3, abacus], ["SV3", "Abacus"])

    Everything is loaded on first use and then cached, so only what a notebook
    touches is read. It uses the same loaders and settings (rosettes, binmax,
    matrices, z bins) as the pipeline, so plots match the run's own figures.

    Attributes (lazy):
        counts    {'sv3': (elg per rosette, lrg per rosette), 'abacus': (elg per mock, lrg per mock)}
        randoms   same layout, counts around randoms
        matrices  the six-entry incompleteness-matrix list (SV3), or None for an uncorrected run
        catalogs  {'sv3': jackknifeCiCError (matrix-corrected unless the run is uncorrected),
                   'abacus': jackknifeCiCError}
    Methods:
        catalog(part, corrected=True, binmax=None)   build a jackknifeCiCError with other settings
        moment(prefix, tracer, name)                 a moment table, e.g. moment("sv3", "elg", "momsimple")
        ratio(tracer, name)                          Abacus/SV3 moment ratio table
        outpath(filename)                            path in <run>/notebook/ for saving notebook figures
    """

    def __init__(self, rundir):
        configpath = os.path.join(rundir, "config.yaml")
        if not os.path.exists(configpath):
            raise FileNotFoundError("%s is not a pipeline run (no config.yaml)" % rundir)
        with open(configpath) as f:
            saved = yaml.safe_load(f)
        self.dir = rundir
        self.cfg = saved["config"]
        self.provenance = saved["provenance"]
        self.name = self.cfg.get("run_name", os.path.basename(os.path.normpath(rundir)))

    #same interface as Run, so the pipeline's loaders work on it
    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def countspath(self, *parts):
        return os.path.join(self.dir, "counts", *parts)

    def outpath(self, filename):
        os.makedirs(self.path("notebook"), exist_ok=True)
        return self.path("notebook", filename)

    def __repr__(self):
        p = self.provenance
        counts = "reused from %s" % p["reuse_counts"] if p.get("reuse_counts") else "computed in this run"
        return ("RunData(%r)\n  created %s, git %s%s\n  counts %s\n  zlim %s, R=%s L=%s, binmax %s"
                % (self.dir, p.get("created"), str(p.get("git_commit"))[:8], " (dirty)" if p.get("git_dirty") else "",
                   counts, self.cfg["zlim"], self.cfg["cylinder"]["R"], self.cfg["cylinder"]["L"],
                   self.cfg["binmax"]))

    @functools.cached_property
    def counts(self):
        return loadGalaxyCounts(self)

    @functools.cached_property
    def randoms(self):
        return loadRandomCounts(self)

    @functools.cached_property
    def matrices(self):
        #read-only: uses the run's own copies, never copies new ones in
        return loadMatrices(self, copy=False)

    @functools.cached_property
    def catalogs(self):
        return {"sv3": self.catalog("sv3"), "abacus": self.catalog("abacus")}

    def catalog(self, part, corrected=True, binmax=None):
        """jackknifeCiCError for 'sv3' or 'abacus'. Only SV3 has a matrix correction;
        a binmax other than the config's only works uncorrected (the matrices fix the range)."""
        import CiCPlot
        binmax = self.cfg["binmax"] if binmax is None else binmax
        matrices = self.matrices if (part == "sv3" and corrected) else None
        return CiCPlot.jackknifeCiCError(*self.counts[part], binmax, matrices=matrices)

    def moment(self, prefix, tracer, name):
        """prefix: sv3, ab, sv3ran, abran; tracer: elg, lrg;
        name: momsimple, momfactorial, ntilde, nz, vcyl (randoms: momsimple, ntilde)."""
        return Table.read(self.path("moments", "%s_%s_%s.ecsv" % (prefix, tracer, name)), format="ascii.ecsv")

    def ratio(self, tracer, name):
        """Abacus/SV3 ratio of a moment table; name 'npcf' gives the xi-bar ratio."""
        import CiCMoments as CM
        if name == "npcf":
            def xibar(p):
                return CM.avgnpcf(self.moment(p, tracer, "ntilde"), self.moment(p + "ran", tracer, "ntilde"),
                                  self.moment(p, tracer, "nz"), self.moment(p, tracer, "vcyl"))
            return CM.momentRatio(xibar("ab"), xibar("sv3"))
        return CM.momentRatio(self.moment("ab", tracer, name), self.moment("sv3", tracer, name))


#-----------------------------------------------------------------------------
# CLI
#-----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="YAML config file, e.g. configs/paper.yaml")
    parser.add_argument("--run", help="run name (folder under runs_dir); default: config run_name or a timestamp")
    parser.add_argument("--stages", default=",".join(STAGES),
                        help="comma-separated subset of %s (always run in that order)" % ",".join(STAGES))
    parser.add_argument("--reuse-counts", metavar="RUNDIR", help="use the counts of an earlier run folder")
    parser.add_argument("--resume", action="store_true", help="run stages in an existing run folder")
    parser.add_argument("--parts", default=",".join(PARTS), help="counts stage only: subset of sv3,abacus")
    parser.add_argument("--mocks", help="counts stage only: Abacus mocks to compute, e.g. 0-5,9 (default: all)")
    parser.add_argument("--uncorrected", action="store_true",
                        help="no incompleteness correction (same as sv3.matrices: null; recorded in the "
                             "run's config.yaml, so --resume needs it again)")
    args = parser.parse_args(argv)
    #no display in batch jobs; done here, not at import, so notebooks that import
    #this module (e.g. for RunData) keep their inline backend
    matplotlib.use("Agg")

    cfg = loadConfig(args.config)
    if args.uncorrected:
        cfg["sv3"]["matrices"] = None
    stages = args.stages.split(",")
    unknown = [s for s in stages if s not in STAGES]
    parts = args.parts.split(",")
    unknown += [p for p in parts if p not in PARTS]
    if unknown:
        raise SystemExit("unknown stage(s)/part(s): %s" % unknown)
    name = args.run or cfg.get("run_name") or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    reuse = args.reuse_counts or (cfg.get("reuse") or {}).get("counts")
    mocks = parseMocks(args.mocks, cfg["abacus"]["n_mocks"])

    run = Run(cfg, name, resume=args.resume, reuse_counts=reuse, command=" ".join(sys.argv))
    logfile = open(run.path("log.txt"), "a")
    sys.stdout, sys.stderr = Tee(sys.__stdout__, logfile), Tee(sys.__stderr__, logfile)
    print("\n===== %s  run %s  stages %s  (git %s%s)" % (
        datetime.datetime.now().isoformat(timespec="seconds"), name, ",".join(stages),
        gitInfo()["git_commit"][:8], ", dirty" if gitInfo()["git_dirty"] else ""))
    if run.reuse_counts:
        print("counts/ is a link to the counts of " + run.reuse_counts)

    for stage in STAGES:
        if stage not in stages:
            continue
        print("\n##### stage: " + stage)
        if stage == "counts":
            stageCounts(run, parts, mocks)
        elif stage == "figures":
            stageFigures(run)
        elif stage == "moments":
            stageMoments(run)
        elif stage == "report":
            stageReport(run)
    print("\nDone. Outputs are in " + run.dir)


if __name__ == "__main__":
    main()
