"""Counts-in-cylinders pipeline: catalog runs, and comparisons between them.

A CATALOG RUN processes one catalog (e.g. SV3 data, or the Abacus mocks):

    python cicpipeline.py run configs/catalogs/sv3.yaml --run sv3
        [--stages counts,moments,report] [--reuse-counts runs/OLD] [--resume]
        [--mocks 0-5,9] [--uncorrected]

    counts   CiC around galaxies and around randoms. Slow; needs the NERSC catalogs.
             For mock catalogs, --mocks computes a subset, so the mocks can be split
             across jobs (later jobs use --resume).
    moments  n(z), moment tables (simple, factorial, Ntilde, n(z), Vcyl) for data and
             randoms, and xi-bar. Incompleteness-corrected if the catalog config gives
             matrices (and --uncorrected is not used).
    report   this catalog's own figures and LaTeX: n(z), moment tables, average counts.

A COMPARISON combines any set of catalog runs:

    python cicpipeline.py compare configs/comparisons/sv3_vs_abacus.yaml [--overwrite]

It reads the runs (never changes them) and makes the CiC comparison figures, the
average-counts bar plot, an n(z) overlay, and moment / xi-bar ratios against a
reference run, with LaTeX tables. It refuses to compare runs whose cylinder, redshift
binning, count binning or moment orders differ.

Folders:

    runs/<name>/          one catalog run
        config.yaml       resolved config + provenance (git commit, dirty flag, time,
                          command line, where the counts came from)
        log.txt           everything printed by every invocation in this run
        counts/           CiC tables (a link to an earlier run's counts with --reuse-counts)
        matrices/         the run's own copies of its incompleteness matrices + SOURCE.yaml
        moments/          {elg,lrg}_{momsimple,momfactorial,ntilde,nz,vcyl,npcf}.ecsv,
                          randoms_{elg,lrg}_{momsimple,ntilde}.ecsv, nz.ecsv, settings.yaml
        report/           NumberDensity.pdf, simple{ELG,LRG}.pdf, average_counts.*, tex/
    comparisons/<name>/   one comparison
        config.yaml       the comparison config + provenance, and which runs it used
        log.txt, figures and tables, tex/

Every run folder is self-contained, so its files can be read directly by path; in a
notebook, RunData("runs/sv3") gives the same objects the pipeline uses.
An existing run folder is never overwritten unless --resume is given, and --resume
requires the same config the run was started with.
"""
import argparse
import copy
import datetime
import functools
import hashlib
import os
import shutil
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy.table import Table, vstack

import CiCCatalogs
from CiCPlot import FIGFORMAT, setTickSize

STAGES = ["counts", "moments", "report"]
TRACERS = ["elg", "lrg"]
DATA_MOMENTS = ["momsimple", "momfactorial", "ntilde", "nz", "vcyl"]
RANDOM_MOMENTS = ["momsimple", "ntilde"]
RATIO_MOMENTS = ["momsimple", "momfactorial", "ntilde", "npcf"]
#settings two runs must share to be compared
ANALYSIS_KEYS = ["cylinder", "zlim", "z_range", "n_z_edges", "binmax", "maxorder"]


#-----------------------------------------------------------------------------
# Config, provenance
#-----------------------------------------------------------------------------

def deepMerge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deepMerge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def loadConfig(path):
    """Load a YAML config. A `base:` entry names a config (relative to this file) whose
    settings this one extends and overrides; catalog configs use it to share
    configs/analysis.yaml, so the analysis settings exist in one place only."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = deepMerge(loadConfig(os.path.join(os.path.dirname(path), base)), cfg)
    return cfg


def countSettings(cfg):
    """The parts of a config that determine the counts.

    Two runs can share counts only if these agree. Solid angles, matrices, binning
    and labels only affect later stages, so they are left out.
    """
    keep = {key: cfg[key] for key in ["cylinder", "zlim", "R_hole_deg", "seed"]}
    catalog = copy.deepcopy(cfg["catalog"])
    for key in ["solid_angle", "matrices", "label", "tracer_label"]:
        catalog.pop(key, None)
    keep["catalog"] = catalog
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
    """Write to the terminal and to a log file at the same time."""
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()

    def flush(self):
        self.stream.flush()
        self.logfile.flush()


def startLog(path, header):
    logfile = open(path, "a")
    sys.stdout, sys.stderr = Tee(sys.__stdout__, logfile), Tee(sys.__stderr__, logfile)
    git = gitInfo()
    print("\n===== %s  %s  (git %s%s)" % (datetime.datetime.now().isoformat(timespec="seconds"), header,
                                         git["git_commit"][:8], ", dirty" if git["git_dirty"] else ""))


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


def readTables(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit("Missing count files (run the counts stage, or check --reuse-counts):\n  "
                         + "\n  ".join(missing))
    return [Table.read(p, format="csv") for p in paths]


#-----------------------------------------------------------------------------
# Catalog kinds: how one kind of catalog is counted, stored and split into
# jackknife units. Add a class here to support a new kind of catalog.
#-----------------------------------------------------------------------------

class CatalogKind:
    unitname = "unit"
    hasmocks = False     #whether --mocks can select a subset to count

    def __init__(self, cfg):
        self.cfg = cfg
        self.cat = cfg["catalog"]

    @property
    def units(self):
        raise NotImplementedError

    def computeCounts(self, run, mocks):
        raise NotImplementedError

    def loadCounts(self, run):
        """(ELG-centered tables, LRG-centered tables), one table per jackknife unit."""
        raise NotImplementedError

    def loadRandoms(self, run):
        """(ELG-random tables, LRG-random tables), one table per jackknife unit."""
        raise NotImplementedError

    def numberDensity(self, tables, tracer):
        """(n(z), error) over the run's z bins, from the per-unit primary tables."""
        raise NotImplementedError

    def _nz(self, table, solidangle):
        from CiCMoments import getnZ
        return np.array([float(x) for x in getnZ(table, solidangle, zRange(self.cfg), self.cfg["n_z_edges"],
                                                  zname=self.cat["zname"])[0]])


class SV3Data(CatalogKind):
    """SV3 EDR clustering catalogs; jackknife over rosettes."""
    unitname = "rosette"

    @property
    def units(self):
        return self.cat["rosettes"]

    def computeCounts(self, run, mocks):
        import CountsinCylinders as CC   #needs the NERSC environment (desitarget etc.)
        cfg, cat = self.cfg, self.cat
        R, L, zlim = cfg["cylinder"]["R"], cfg["cylinder"]["L"], cfg["zlim"]
        Rhole = cfg["R_hole_deg"] * np.pi / 180
        columns = ["RA", "DEC", cat["zname"]]
        print("== %s: loading catalogs and holes" % cat["label"])
        elg, lrg = CiCCatalogs.loadSV3Galaxies(cat, zlim)
        holeselg = CiCCatalogs.loadHoles(cat["holes"]["elg"], cat["holes"]["ntiles"])
        holeslrg = CiCCatalogs.loadHoles(cat["holes"]["lrg"], cat["holes"]["ntiles"])
        primaryargs = [*zlim, *cat["psilim"], R, L, "RA", "DEC"]
        print("== counts around galaxies")
        CC.countsInCylindersHoleClean(elg, lrg, holeselg, holeslrg, columns, R, L, Rhole, zlim,
                                      CC.makePrimariesRosettes, primaryargs, "galaxies", outdir=run.countspath())
        print("== counts around randoms")
        ranelg, ranlrg = CiCCatalogs.loadSV3Randoms(cat, zlim)
        for tracer, randoms in [("elg", ranelg), ("lrg", ranlrg)]:
            CC.countsAroundRandomsHoleClean(randoms, elg, lrg, holeselg, holeslrg, columns, R, L, Rhole, zlim,
                                            CC.makePrimariesRosettes, primaryargs, tracer,
                                            directory=run.countspath("randoms"))

    def loadCounts(self, run):
        tables = readTables([run.countspath("galaxies_%s.csv" % t) for t in TRACERS])
        return tuple(CiCCatalogs.splitByRosette(t, self.units) for t in tables)

    def loadRandoms(self, run):
        tables = readTables([run.countspath("randoms", "%s.csv" % t) for t in TRACERS])
        return tuple(CiCCatalogs.splitByRosette(t, self.units) for t in tables)

    def numberDensity(self, tables, tracer):
        #pooled over the full solid angle; error from the scatter of per-rosette n(z),
        #each rosette taken to cover 1/Nrosettes of the solid angle
        omega = self.cat["solid_angle"][tracer]
        central = self._nz(vstack(tables), omega)
        units = np.array([self._nz(t, omega / len(tables)) for t in tables])
        return central, units.std(axis=0) / np.sqrt(len(units))


class AbacusForFA(CatalogKind):
    """Abacus forFA mocks; jackknife over mocks."""
    unitname = "mock"
    hasmocks = True

    @property
    def units(self):
        return list(range(self.cat["n_mocks"]))

    def computeCounts(self, run, mocks):
        import CountsinCylinders as CC
        cfg, cat = self.cfg, self.cat
        mocks = parseMocks(mocks, cat["n_mocks"])
        R, L, zlim = cfg["cylinder"]["R"], cfg["cylinder"]["L"], cfg["zlim"]
        Rhole = cfg["R_hole_deg"] * np.pi / 180
        columns = ["RA", "DEC", cat["zname"]]
        holeselg = CiCCatalogs.loadHoles(cat["holes"]["elg"], cat["holes"]["ntiles"])
        holeslrg = CiCCatalogs.loadHoles(cat["holes"]["lrg"], cat["holes"]["ntiles"])
        primaryargs = [*zlim, *cat["box"]["ra"], *cat["box"]["dec"], R, L]
        for mock in mocks:
            print("== mock %d: counts around galaxies" % mock)
            rng = CiCCatalogs.mockRNG(cfg["seed"], mock)
            elg, lrg = CiCCatalogs.loadAbacusGalaxies(cat, mock, zlim, rng)
            CC.countsInCylindersHoleClean(elg, lrg, holeselg, holeslrg, columns, R, L, Rhole, zlim,
                                          CC.makePrimariesZandAngular, primaryargs,
                                          "mock%d" % mock, outdir=run.countspath())
            if mock < cat["n_random_mocks"]:
                print("== mock %d: counts around randoms" % mock)
                ranelg, ranlrg = CiCCatalogs.loadAbacusRandoms(cat, mock, zlim, cat["box"])
                for tracer, randoms in [("elg", ranelg), ("lrg", ranlrg)]:
                    CC.countsAroundRandomsHoleClean(randoms, elg, lrg, holeselg, holeslrg, columns, R, L, Rhole,
                                                    zlim, CC.makePrimariesZandAngular, primaryargs,
                                                    "mock%d_%s" % (mock, tracer), directory=run.countspath("randoms"))

    def loadCounts(self, run):
        return tuple(readTables([run.countspath("mock%d_%s.csv" % (m, t)) for m in self.units]) for t in TRACERS)

    def loadRandoms(self, run):
        n = self.cat["n_random_mocks"]
        return tuple(readTables([run.countspath("randoms", "mock%d_%s.csv" % (m, t)) for m in range(n)])
                     for t in TRACERS)

    def numberDensity(self, tables, tracer):
        #mean of the per-mock n(z), each mock covering the full solid angle
        units = np.array([self._nz(t, self.cat["solid_angle"][tracer]) for t in tables])
        return units.mean(axis=0), units.std(axis=0) / np.sqrt(len(units))


KINDS = {"sv3_data": SV3Data, "abacus_forfa": AbacusForFA}


def catalogKind(cfg):
    kind = cfg["catalog"].get("kind")
    if kind not in KINDS:
        raise SystemExit("catalog.kind must be one of %s, not %r" % (list(KINDS), kind))
    return KINDS[kind](cfg)


#-----------------------------------------------------------------------------
# Catalog run folder
#-----------------------------------------------------------------------------

class Run:
    """One catalog run: its config and its folder."""

    def __init__(self, cfg, name, resume=False, reuse_counts=None, command=""):
        self.cfg = cfg
        self.name = name
        self.dir = os.path.join(cfg["runs_dir"], name)
        self.kind = catalogKind(cfg)
        configpath = os.path.join(self.dir, "config.yaml")

        if os.path.exists(self.dir):
            if not resume:
                raise SystemExit("Run folder %s already exists. Use --resume to run stages in it, "
                                 "or choose a new --run name." % self.dir)
            with open(configpath) as f:
                saved = yaml.safe_load(f)
            diffs = describeDiff(comparableConfig(saved["config"]), comparableConfig(cfg))
            if diffs and saved["config"]["catalog"].get("matrices") is None and cfg["catalog"].get("matrices"):
                raise SystemExit("Run %s has no incompleteness correction: pass --uncorrected again "
                                 "when resuming it." % name)
            if diffs:
                raise SystemExit("The config differs from the one run %s was started with:\n  %s\n"
                                 "Start a new run instead (it can reuse these counts with "
                                 "--reuse-counts %s)." % (name, "\n  ".join(diffs), self.dir))
            saved_reuse = saved["provenance"].get("reuse_counts")
            if reuse_counts and os.path.normpath(reuse_counts) != saved_reuse:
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
            for sub in ["moments", "report/tex"]:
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
# Matrices
#-----------------------------------------------------------------------------

def runMatrixFiles(run, copy=True):
    """Paths of the run's own copies of its incompleteness matrices, in <run>/matrices/.

    The first stage that needs the matrices copies them there from the config paths
    (with copy=True), recording the source and checksum in matrices/SOURCE.yaml. From
    then on the run always uses its copies, so rebuilding the matrices in datafiles/
    later does not silently change an existing run; a note is printed if they differ.
    """
    files = {}
    sourcelog = run.path("matrices", "SOURCE.yaml")
    for tracer, source in run.cfg["catalog"]["matrices"].items():
        dest = run.path("matrices", os.path.basename(source))
        if not os.path.exists(dest):
            if not copy:
                raise FileNotFoundError("%s has no copy of its matrices yet; run its moments stage first" % run.dir)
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
    """The run's incompleteness matrices, or None if it has no correction
    (catalog.matrices: null in the config, or --uncorrected)."""
    import IncompletenessMatrix
    if not run.cfg["catalog"].get("matrices"):
        return None
    files = runMatrixFiles(run, copy=copy)
    units = run.kind.units
    for f in files.values():
        built = np.load(f)["rosettes"]
        if not np.array_equal(built, units):
            raise SystemExit("%s was built for %ss %s, but this catalog's jackknife units are %s; the "
                             "leave-one-out matrices must match the units one to one, in order"
                             % (f, run.kind.unitname, [int(u) for u in built], list(units)))
    return IncompletenessMatrix.loadMatrices(files["elg"], files["lrg"])


#-----------------------------------------------------------------------------
# Run stages
#-----------------------------------------------------------------------------

def stageCounts(run, mocks):
    if run.reuse_counts:
        raise SystemExit("This run reuses the counts of %s; it does not compute its own." % run.reuse_counts)
    run.kind.computeCounts(run, mocks)


def stageMoments(run):
    import CiCMoments as CM
    cfg = run.cfg
    zname = cfg["catalog"]["zname"]
    counts = run.kind.loadCounts(run)
    randoms = run.kind.loadRandoms(run)
    matrices = loadMatrices(run)
    print("Incompleteness correction: %s" % ("yes" if matrices is not None else "none"))
    edges = zEdges(cfg)
    V = vCyl(cfg)
    maxorder = cfg["maxorder"]
    nbin = cfg["binmax_moments_uncorrected"]

    print("== Number densities")
    nztable = Table({"z_lo": edges[:-1], "z_hi": edges[1:]})
    nzs = {}
    for t, tables in zip(TRACERS, counts):
        nzs[t], nztable[t + "_err"] = run.kind.numberDensity(tables, t)
        nztable[t] = nzs[t]
    nztable = nztable[["z_lo", "z_hi", "elg", "elg_err", "lrg", "lrg_err"]]
    nztable.write(run.path("moments", "nz.ecsv"), format="ascii.ecsv", overwrite=True)

    datamoments = {"momsimple": (CM.momentSimple, []), "momfactorial": (CM.factorialMoment, []),
                   "ntilde": (CM.Ntilde, [V, nzs["elg"], nzs["lrg"]]),
                   "nz": (CM.nZintegral, [nzs["elg"], nzs["lrg"]]), "vcyl": (CM.vCylPower, [V])}
    countrange = {}
    for t, tables, rantables in zip(TRACERS, counts, randoms):
        print("== Moments: %s-centered" % t.upper())
        names = {"elgname": "N_CiC"} if t == "elg" else {"lrgname": "N_CiC"}
        if matrices is not None:
            hist = CM.CiCHistnZ(tables, zname=zname, redshiftbins=edges,
                                matrices=matrices[4 if t == "elg" else 5], **names)
        else:
            hist = CM.CiCHistnZ(tables, zname=zname, redshiftbins=edges, binmaxelg=nbin, binmaxlrg=nbin, **names)
        countrange[t] = int(hist.nbins_elg)
        tabs = {}
        for name in DATA_MOMENTS:
            func, extra = datamoments[name]
            tabs[name] = hist.makeMomentTable(maxorder, func, extraargs=extra,
                                              filename=run.path("moments", "%s_%s.ecsv" % (t, name)))
        print("== Moments: randoms, %s" % t.upper())
        ranhist = CM.CiCHistnZ(rantables, zname=zname, redshiftbins=edges, binmaxelg=nbin, binmaxlrg=nbin)
        for name in RANDOM_MOMENTS:
            func, extra = datamoments[name]
            tabs["randoms_" + name] = ranhist.makeMomentTable(
                maxorder, func, extraargs=extra, filename=run.path("moments", "randoms_%s_%s.ecsv" % (t, name)))
        #xi-bar; each tracer with its own vcyl table
        CM.avgnpcf(tabs["ntilde"], tabs["randoms_ntilde"], tabs["nz"], tabs["vcyl"]).write(
            run.path("moments", "%s_npcf.ecsv" % t), format="ascii.ecsv", overwrite=True)

    #what a comparison needs to check two runs' moments are comparable
    with open(run.path("moments", "settings.yaml"), "w") as f:
        yaml.safe_dump({"z_edges": [float(z) for z in edges], "maxorder": maxorder, "Vcyl": float(V),
                        "corrected": matrices is not None,
                        "count_range": {t: "0..%d" % (n - 1) for t, n in countrange.items()}}, f, sort_keys=False)


def writeLatex(directory, filename, text, collector=None):
    with open(os.path.join(directory, filename + ".tex"), "w") as f:
        f.write(text + "\n")
    if collector is not None:
        collector.append(text)


def averageCountsOutputs(catalogs, labels, outdir, title):
    """Bar plot + ecsv + LaTeX table of the average counts of one or more catalogs."""
    import CiCPlot
    ax, means, errors = CiCPlot.plotAverageCountsBar(catalogs, labels, title=title,
                                                     savepath=os.path.join(outdir, "AverageCounts." + FIGFORMAT))
    plt.close("all")
    combos = ["ELG around ELGs", "LRG around LRGs", "ELG around LRGs", "LRG around ELGs"]
    columns, names = [combos], ["Counts"]
    for label, m, e in zip(labels, means, errors):
        columns += [m, e]
        names += [label, label + " error"]
    Table(columns, names=names).write(os.path.join(outdir, "average_counts.ecsv"), format="ascii.ecsv",
                                      overwrite=True)
    lines = [r"\begin{tabular}{l %s}" % " ".join("c" * len(labels)),
             "& " + " & ".join(labels) + r" \\ \hline"]
    for i, combo in enumerate(combos):
        lines.append(combo + "".join(r" & $%.4f \pm %.4f$" % (m[i], e[i]) for m, e in zip(means, errors)) + r" \\")
    lines.append(r"\end{tabular}")
    writeLatex(os.path.join(outdir, "tex"), "average_counts", "\n".join(lines))


def joinLabels(labels):
    """["SV3", "Mock Catalogs"] -> "SV3 and Mock Catalogs"; three or more: "A, B and C"."""
    labels = list(labels)
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def plotMomentRatioPanels(ratios, ylabel, savepath,
                          title="Moments of the Counts-in-Cylinders Distribution $\\mu_{m,n}$:\nRatio of Mock to SV3"):
    """The ELG- and LRG-centered moment ratios side by side, one panel per tracer.
    ratios: {tracer: ratio table from momentRatio}."""
    import CiCMoments as CM
    from CiCPlot import LABELSIZE, TITLESIZE
    fig, axes = plt.subplots(1, len(ratios), figsize=(16, 7), layout="constrained")
    for i, (ax, (t, ratio)) in enumerate(zip(np.atleast_1d(axes), ratios.items())):
        CM.plotMomentRatio(ratio, "%s Primaries" % t.upper(), label=ylabel if i == 0 else "", ax=ax)
        ax.set_title("%s Primaries" % t.upper(), fontsize=LABELSIZE)   #panel title, not figure title
        ax.set_xlabel("")
    fig.supxlabel(r"(ELG order $m$, LRG order $n$)", fontsize=LABELSIZE)
    fig.suptitle(title, fontsize=TITLESIZE)
    setTickSize(fig)
    fig.savefig(savepath, bbox_inches="tight")
    plt.close(fig)


def plotBivariateDistribution(catalog, label, savepath):
    """ELG- and LRG-centered bivariate CiC distributions of one run (matrix-corrected
    if the run is), as count probabilities on a log colour scale."""
    from matplotlib.colors import LogNorm
    from CiCPlot import LABELSIZE, TITLESIZE
    #equal panels; the colour bar is attached to both, so it doesn't shrink only the right one
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5), layout="constrained")
    norm = LogNorm(vmin=1e-5, vmax=1)
    for ax, hist, title in zip(axes, [catalog.elgbivariate, catalog.lrgbivariate],
                               ["ELG-Centered Counts", "LRG-Centered Counts"]):
        hist = np.where(np.asarray(hist) > 0, hist, np.nan)   #empty cells stay white
        #rows are LRG secondaries (y), columns ELG secondaries (x)
        xedges = np.arange(hist.shape[1] + 1) - 0.5
        yedges = np.arange(hist.shape[0] + 1) - 0.5
        pc = ax.pcolormesh(xedges, yedges, hist, cmap="Purples", norm=norm)
        ax.set_title(title, fontsize=LABELSIZE)
        ax.set_xticks(np.arange(hist.shape[1]))
        ax.set_yticks(np.arange(hist.shape[0]))
    #both panels share these axes, so each label is drawn once
    axes[0].set_ylabel("Counts in Cylinders,\nLRG Secondaries", fontsize=LABELSIZE)
    fig.supxlabel("Counts in Cylinders, ELG Secondaries", fontsize=LABELSIZE)
    cbar = fig.colorbar(pc, ax=list(axes))
    cbar.set_label("Count Probability", fontsize=LABELSIZE)
    fig.suptitle("Bivariate Counts-in-Cylinders Distribution in %s" % label, fontsize=TITLESIZE)
    setTickSize(fig)
    fig.savefig(savepath, bbox_inches="tight")
    plt.close(fig)


def plotNumberDensities(entries, savepath, title):
    """entries: list of (legend prefix, nz table from moments/nz.ecsv); the legend
    reads "<prefix> ELGs" / "<prefix> LRGs"."""
    from CiCPlot import LABELSIZE, TITLESIZE, wrapTitle
    fig, ax = plt.subplots(figsize=(8,6.5))
    colors = {"elg": "blue", "lrg": "red"}
    styles = ["solid", "dotted", "dashed", "dashdot"]
    for (label, nz), style in zip(entries, styles * len(entries)):
        centers = (np.asarray(nz["z_lo"]) + np.asarray(nz["z_hi"])) / 2
        for t in TRACERS:
            ax.errorbar(centers, nz[t], yerr=nz[t + "_err"], color=colors[t], linestyle=style, capsize=3,
                        label="%s %ss" % (label, t.upper()))
    ax.set_title(wrapTitle(title), fontsize=TITLESIZE)
    ax.set_xlabel("Redshift", fontsize=LABELSIZE)
    ax.set_ylabel(r"Number Density (Mpc$^{-3}$)", fontsize=LABELSIZE)
    formatter = matplotlib.ticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(formatter)
    ax.legend()
    setTickSize(fig)
    fig.savefig(savepath, bbox_inches="tight")
    plt.close(fig)


def stageReport(run):
    """This catalog's own figures and tables."""
    import CiCMoments as CM
    data = RunData(run.dir)
    label = data.label
    print("== n(z), average counts")
    plotNumberDensities([(data.cfg["catalog"].get("tracer_label", label), data.nz)],
                        run.path("report", "NumberDensity." + FIGFORMAT),
                        "Tracer Number Density in %s" % label)
    averageCountsOutputs([data.catalog], [label], run.path("report"),
                         "Average Counts in Cylinders in %s" % label)
    print("== bivariate distribution")
    plotBivariateDistribution(data.catalog, label, run.path("report", "BivariateDistribution." + FIGFORMAT))
    if run.cfg["maxorder"] != 3:
        print("Skipping moment-table figures and LaTeX: they assume maxorder = 3")
        return
    print("== moment tables")
    tex = []
    for t in TRACERS:
        T = t.upper()
        CM.showMomentTable(data.moment(t, "momsimple"), lrg=(t == "lrg"),
                           title="Moments of %s Counts in Cylinders,\n %s-Centered" % (label, T),
                           filename=run.path("report", "simple%s" % T))
        plt.close("all")
        writeLatex(run.path("report", "tex"), "%s_momsimple" % t, CM.printMomentTableLaTeX(
            data.moment(t, "momsimple"), "Moments of %s-Centered Counts in Cylinders Distribution in %s" % (T, label),
            lrg=(t == "lrg")), tex)
        writeLatex(run.path("report", "tex"), "%s_npcf" % t, CM.printMomentTableLaTeX(
            data.moment(t, "npcf"), r"%s-Centered $\bar{\xi}_{\text{cyl}}$ in %s" % (T, label),
            lrg=(t == "lrg"), scientific=True), tex)
    writeLatex(run.path("report", "tex"), "all_moment_tables", "\n\n".join(tex))


#-----------------------------------------------------------------------------
# Reading a finished run (used by comparisons and notebooks)
#-----------------------------------------------------------------------------

class RunData:
    """Read-only access to a finished catalog run, for comparisons and notebooks.

        from cicpipeline import RunData, momentRatio
        sv3, ab = RunData("runs/sv3"), RunData("runs/abacus")
        CiCPlot.plotAverageCountsBar([sv3.catalog, ab.catalog], [sv3.label, ab.label])
        CiCMoments.plotMomentRatio(momentRatio(ab, sv3, "elg", "momsimple"), "ELG Primaries")

    Everything is read from the run's folder on first use and then cached, with the
    run's own settings (jackknife units, binmax, matrices, z bins), so plots match
    what the pipeline made.

    Attributes (lazy):
        label     the catalog's label
        counts    (ELG-centered tables, LRG-centered tables), one per jackknife unit
        randoms   same layout, counts around randoms
        matrices  the six-entry incompleteness-matrix list, or None if uncorrected
        catalog   jackknifeCiCError (matrix-corrected if the run is)
        nz        n(z) table
        settings  moment settings (z edges, count range, corrected)
    Methods:
        uncorrectedCatalog(binmax=None)   jackknifeCiCError without the correction
        moment(tracer, name)              a moment table, e.g. moment("elg", "momsimple");
                                          name "npcf" is xi-bar, "randoms_ntilde" etc. for randoms
        outpath(filename)                 path in <run>/notebook/ for saving notebook figures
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
        self.kind = catalogKind(self.cfg)
        self.label = self.cfg["catalog"]["label"]

    #same interface as Run, so the loaders work on it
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
        return ("RunData(%r): %s (%s)\n  created %s, git %s%s\n  counts %s\n  correction: %s\n"
                "  zlim %s, R=%s L=%s, binmax %s"
                % (self.dir, self.label, self.cfg["catalog"]["kind"], p.get("created"),
                   str(p.get("git_commit"))[:8], " (dirty)" if p.get("git_dirty") else "", counts,
                   "yes" if self.cfg["catalog"].get("matrices") else "none",
                   self.cfg["zlim"], self.cfg["cylinder"]["R"], self.cfg["cylinder"]["L"], self.cfg["binmax"]))

    @functools.cached_property
    def counts(self):
        return self.kind.loadCounts(self)

    @functools.cached_property
    def randoms(self):
        return self.kind.loadRandoms(self)

    @functools.cached_property
    def matrices(self):
        #read-only: uses the run's own copies, never copies new ones in
        return loadMatrices(self, copy=False)

    @functools.cached_property
    def catalog(self):
        import CiCPlot
        return CiCPlot.jackknifeCiCError(*self.counts, self.cfg["binmax"], matrices=self.matrices)

    def uncorrectedCatalog(self, binmax=None):
        import CiCPlot
        return CiCPlot.jackknifeCiCError(*self.counts, binmax or self.cfg["binmax"])

    @functools.cached_property
    def nz(self):
        return Table.read(self.path("moments", "nz.ecsv"), format="ascii.ecsv")

    @functools.cached_property
    def settings(self):
        with open(self.path("moments", "settings.yaml")) as f:
            return yaml.safe_load(f)

    def moment(self, tracer, name):
        return Table.read(self.path("moments", "%s_%s.ecsv" % (tracer, name)), format="ascii.ecsv")


def momentRatio(numerator, denominator, tracer, name):
    """Ratio of a moment table between two runs (RunData), e.g. momentRatio(ab, sv3, "elg", "npcf")."""
    import CiCMoments as CM
    return CM.momentRatio(numerator.moment(tracer, name), denominator.moment(tracer, name))


#-----------------------------------------------------------------------------
# Comparisons
#-----------------------------------------------------------------------------

def checkComparable(runs):
    """Refuse runs whose analysis settings differ; warn when moment count ranges differ."""
    keys = list(runs)
    ref = runs[keys[0]]
    for key in keys[1:]:
        diffs = describeDiff({k: ref.cfg.get(k) for k in ANALYSIS_KEYS},
                             {k: runs[key].cfg.get(k) for k in ANALYSIS_KEYS})
        if diffs:
            raise SystemExit("Runs %s and %s cannot be compared; their analysis settings differ:\n  %s"
                             % (ref.dir, runs[key].dir, "\n  ".join(diffs)))
    for key, run in runs.items():
        if not os.path.exists(run.path("moments", "settings.yaml")):
            raise SystemExit("Run %s has no moments yet; run its moments stage first." % run.dir)
    ranges = {key: run.settings["count_range"] for key, run in runs.items()}
    if len({str(r) for r in ranges.values()}) > 1:
        print("WARNING: the runs' moments cover different count ranges, so their ratios compare\n"
              "  differently truncated distributions: %s" % ranges)


def compare(configpath, overwrite=False, command=""):
    import CiCMoments as CM
    import CiCPlot
    cmp = loadConfig(configpath)
    name = cmp.get("name") or os.path.splitext(os.path.basename(configpath))[0]
    outdir = os.path.join(cmp.get("comparisons_dir", "comparisons"), name)
    if os.path.exists(outdir) and not overwrite:
        raise SystemExit("Comparison folder %s already exists; use --overwrite to remake it." % outdir)
    if len(cmp["runs"]) < 2:
        raise SystemExit("A comparison needs at least two runs.")
    refkey = cmp["reference"]
    if refkey not in cmp["runs"]:
        raise SystemExit("reference %r is not one of the runs %s" % (refkey, list(cmp["runs"])))

    for key, entry in cmp["runs"].items():
        path = entry["path"]
        if os.path.exists(os.path.join(path, "config.yaml")):
            continue
        parent = os.path.dirname(os.path.normpath(path)) or "."
        found = sorted(d for d in os.listdir(parent) if os.path.exists(os.path.join(parent, d, "config.yaml"))) \
            if os.path.isdir(parent) else []
        raise SystemExit(
            "Run %r in %s: %s is not a pipeline run (no %s/config.yaml; paths are relative to the\n"
            "current folder, %s).\nRun folders in %s: %s\nSet runs.%s.path in the comparison config to one of "
            "them. A run made by the old pipeline\n(one folder with both SV3 and Abacus) must first be split with: "
            "python cicpipeline.py migrate runs/OLD"
            % (key, configpath, path, path, os.getcwd(), parent, ", ".join(found) or "none", key))
    runs = {key: RunData(entry["path"]) for key, entry in cmp["runs"].items()}
    labels = {key: cmp["runs"][key].get("label") or runs[key].label for key in runs}
    #legend prefix before "ELGs"/"LRGs", e.g. "Mock Catalog" for "Mock Catalog LRGs"
    tracerlabels = {key: cmp["runs"][key].get("tracer_label") or labels[key] for key in runs}
    checkComparable(runs)
    footprint = cmp.get("footprint")
    if footprint and footprint.get("main") and footprint.get("sv3"):
        import CiCFootprint
        CiCFootprint.checkConfig(footprint)    #now, not after the slow figures
    if os.path.exists(outdir):
        #--overwrite: start from an empty folder, so no figure from an earlier version is left behind
        shutil.rmtree(outdir)
    os.makedirs(os.path.join(outdir, "tex"), exist_ok=True)
    startLog(os.path.join(outdir, "log.txt"), "comparison %s" % name)
    with open(os.path.join(outdir, "config.yaml"), "w") as f:
        yaml.safe_dump({"comparison": cmp,
                        "provenance": dict(gitInfo(), created=datetime.datetime.now().isoformat(timespec="seconds"),
                                           command=command),
                        "runs": {key: {"path": os.path.abspath(run.dir), "created": run.provenance.get("created"),
                                       "git_commit": run.provenance.get("git_commit"),
                                       "config_sha256": sha256(run.path("config.yaml"))}
                                 for key, run in runs.items()}}, f, sort_keys=False)

    ref = runs[refkey]
    others = [key for key in runs if key != refkey]
    out = functools.partial(os.path.join, outdir)

    print("== n(z), average counts")
    #the reference run first, whatever the order in the YAML ("SV3 and Mock Catalogs")
    order = [refkey] + others
    plotNumberDensities([(tracerlabels[k], runs[k].nz) for k in order], out("NumberDensity." + FIGFORMAT),
                        "Tracer Number Density in " + joinLabels(labels[k] for k in order))
    averageCountsOutputs([runs[k].catalog for k in order], [labels[k] for k in order], outdir,
                         "Average Counts in Cylinders in " + joinLabels(labels[k] for k in order))

    if footprint and footprint.get("main") and footprint.get("sv3"):
        print("== footprint")
        import CiCFootprint
        CiCFootprint.footprintFromConfig(footprint, out("Footprint." + FIGFORMAT))
    elif footprint is not None:
        print("== footprint: skipped (set footprint.main and footprint.sv3 in the comparison config)")

    tex = []
    for key in others:
        tag = "%s_over_%s" % (key, refkey)
        print("== %s vs %s: CiC distributions" % (labels[key], labels[refkey]))
        anymatrices = runs[key].matrices is not None or ref.matrices is not None
        CiCPlot.compare2CatalogsCiC(runs[key].counts, ref.counts, labels[key], labels[refkey], ref.cfg["binmax"],
                                    matrices=[runs[key].matrices, ref.matrices], plot_uncorrected=anymatrices,
                                    staroffset=0, savepath1D=out("CiC1D_%s.%s" % (tag, FIGFORMAT)),
                                    savepathBivariate=out("Bivariate_%s.%s" % (tag, FIGFORMAT)),
                                    savepathDistributions=out("CiC1Ddist_%s.%s" % (tag, FIGFORMAT)),
                                    savepathRatios=out("CiC1Dratio_%s.%s" % (tag, FIGFORMAT)))
        plt.close("all")
        print("== %s vs %s: moment ratios" % (labels[key], labels[refkey]))
        simple = {}    #tracer -> momsimple ratio table, for the two-panel figure
        for t in TRACERS:
            T = t.upper()
            ratios = {m: momentRatio(runs[key], ref, t, m) for m in RATIO_MOMENTS}
            simple[t] = ratios["momsimple"]
            for m, ratio in ratios.items():
                ratio.write(out("ratio_%s_%s_%s.ecsv" % (tag, t, m)), format="ascii.ecsv", overwrite=True)
            if ref.cfg["maxorder"] != 3:
                continue
            CM.plotMomentRatio(ratios["momsimple"], "%s Primaries" % T,
                               label="Ratio of Moments\n(%s / %s)" % (labels[key], labels[refkey]),
                               savepath=out("%smomentratio_%s.%s" % (t, tag, FIGFORMAT)))
            CM.plotMomentRatio(ratios["npcf"], "%s Primaries" % T,
                               label="Ratio of $\\bar{\\xi}$\n(%s / %s)" % (labels[key], labels[refkey]),
                               savepath=out("%smomentratio_npcf_%s.%s" % (t, tag, FIGFORMAT)))
            plt.close("all")
            writeLatex(out("tex"), "ratio_%s_%s_momsimple" % (tag, t), CM.printMomentTableLaTeX(
                ratios["momsimple"], "Moments of %s-Centered Counts in Cylinders Distribution: Ratio of %s to %s"
                % (T, labels[key], labels[refkey]), lrg=(t == "lrg")), tex)
            writeLatex(out("tex"), "ratio_%s_%s_npcf" % (tag, t), CM.printMomentTableLaTeX(
                ratios["npcf"], r"$\bar{\xi}$: Ratio of %s to %s, %s-Centered" % (labels[key], labels[refkey], T),
                lrg=(t == "lrg")), tex)
        if ref.cfg["maxorder"] == 3:
            plotMomentRatioPanels(simple, "Ratio of Moments\n(%s / %s)" % (labels[key], labels[refkey]),
                                  out("momentratio_%s.%s" % (tag, FIGFORMAT)))
    if tex:
        writeLatex(out("tex"), "all_ratio_tables", "\n\n".join(tex))
    print("\nDone. Outputs are in " + outdir)


#-----------------------------------------------------------------------------
# CLI
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Migrating runs made by the old (single-config, SV3 + Abacus) pipeline
#-----------------------------------------------------------------------------

#old pipeline name -> new run part: (kind, moment-file prefix, counts files)
OLD_PARTS = {
    "sv3": ("sv3_data", "sv3",
            lambda cat: [("sv3_%s.csv" % t, "galaxies_%s.csv" % t) for t in TRACERS] +
                        [("randoms/sv3_randoms_%s.csv" % t, "randoms/%s.csv" % t) for t in TRACERS]),
    "abacus": ("abacus_forfa", "ab",
               lambda cat: [("abacus_%d_%s.csv" % (m, t), "mock%d_%s.csv" % (m, t))
                            for m in range(cat["n_mocks"]) for t in TRACERS] +
                           [("randoms/abacus_%d_randoms_%s.csv" % (m, t), "randoms/mock%d_%s.csv" % (m, t))
                            for m in range(cat["n_random_mocks"]) for t in TRACERS]),
}


def migrateRun(olddir, part, newdir, command=""):
    """Make a new-style catalog run from one part (sv3 or abacus) of an old run.

    Counts are linked file by file (relative links, never copied), matrices and
    moment tables are copied under the new names, and xi-bar, nz.ecsv and
    settings.yaml are rebuilt from the old tables. Nothing is recounted, and the
    old run is not changed.
    """
    import CiCMoments as CM
    with open(os.path.join(olddir, "config.yaml")) as f:
        old = yaml.safe_load(f)
    oldcfg = old["config"]
    kind, prefix, countfiles = OLD_PARTS[part]
    if os.path.exists(newdir):
        raise SystemExit("%s already exists; remove it or choose another name." % newdir)

    cfg = {k: v for k, v in oldcfg.items() if k not in OLD_PARTS}
    cat = dict(oldcfg[part], kind=kind)
    if part == "sv3":
        cat["rosettes"] = cfg.pop("rosettes")
    else:
        cfg.pop("rosettes", None)
        cat["matrices"] = None
    cfg["catalog"] = cat
    cfg["runs_dir"] = os.path.dirname(os.path.normpath(newdir)) or "."
    name = os.path.basename(os.path.normpath(newdir))
    print("== %s: %s -> %s" % (part, olddir, newdir))

    #counts: link each file, following the old run's own links so links never chain
    missing = []
    for oldname, newname in countfiles(cat):
        src = os.path.realpath(os.path.join(olddir, "counts", oldname))
        if not os.path.exists(src):
            missing.append(oldname)
            continue
        dest = os.path.join(newdir, "counts", newname)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.symlink(os.path.relpath(src, os.path.realpath(os.path.dirname(dest))), dest)
    if missing:
        print("WARNING: %d count files are missing from %s (e.g. %s); the new run has the rest"
              % (len(missing), olddir, missing[0]))
    os.makedirs(os.path.join(newdir, "report", "tex"), exist_ok=True)
    os.makedirs(os.path.join(newdir, "moments"), exist_ok=True)

    #matrices: the old run's own copies (only sv3 ever had them)
    if cat.get("matrices"):
        oldmat = os.path.join(olddir, "matrices")
        if os.path.isdir(oldmat):
            shutil.copytree(oldmat, os.path.join(newdir, "matrices"))
        else:
            print("Note: %s has no matrices/ copy yet; the first stage that needs them copies them "
                  "from the config paths" % olddir)

    provenance = dict(old["provenance"], migrated_from=os.path.abspath(olddir), migrated_part=part,
                      migrated=datetime.datetime.now().isoformat(timespec="seconds"),
                      migrate_command=command, migrate_git=gitInfo(), reuse_counts=None)
    with open(os.path.join(newdir, "config.yaml"), "w") as f:
        yaml.safe_dump({"config": comparableConfig(cfg) | {"run_name": name}, "provenance": provenance},
                       f, sort_keys=False)

    #moments
    def oldmoment(p, t, m):
        return os.path.join(olddir, "moments", "%s_%s_%s.ecsv" % (p, t, m))
    if not all(os.path.exists(oldmoment(prefix, t, m)) for t in TRACERS for m in DATA_MOMENTS):
        print("%s has no moments for %s; run the moments stage of the new run with\n"
              "  python cicpipeline.py run <catalog config> --run %s --resume --stages moments,report"
              % (olddir, part, name))
        return
    for t in TRACERS:
        tabs = {}
        for m in DATA_MOMENTS:
            shutil.copy2(oldmoment(prefix, t, m), os.path.join(newdir, "moments", "%s_%s.ecsv" % (t, m)))
            tabs[m] = Table.read(oldmoment(prefix, t, m), format="ascii.ecsv")
        for m in RANDOM_MOMENTS:
            shutil.copy2(oldmoment(prefix + "ran", t, m),
                         os.path.join(newdir, "moments", "randoms_%s_%s.ecsv" % (t, m)))
        oldnpcf = os.path.join(olddir, "report", "%s_%s_npcf.ecsv" % (prefix, t))
        if os.path.exists(oldnpcf):
            shutil.copy2(oldnpcf, os.path.join(newdir, "moments", "%s_npcf.ecsv" % t))
        else:   #the old report stage was not run; same calculation it would have made
            ranntilde = Table.read(oldmoment(prefix + "ran", t, "ntilde"), format="ascii.ecsv")
            CM.avgnpcf(tabs["ntilde"], ranntilde, tabs["nz"], tabs["vcyl"]).write(
                os.path.join(newdir, "moments", "%s_npcf.ecsv" % t), format="ascii.ecsv")

    oldnz = Table.read(os.path.join(olddir, "moments", "nz.ecsv"), format="ascii.ecsv")
    nz = Table({"z_lo": oldnz["z_lo"], "z_hi": oldnz["z_hi"]})
    for t in TRACERS:
        nz[t], nz[t + "_err"] = oldnz["%s_%s" % (part, t)], oldnz["%s_%s_err" % (part, t)]
    nz.write(os.path.join(newdir, "moments", "nz.ecsv"), format="ascii.ecsv")

    run = RunData(newdir)
    corrected = bool(cat.get("matrices"))
    if corrected:   #the matrix range, as CiCHistnZ derives it
        n = int(round(np.sqrt(np.asarray(run.matrices[4][3]).shape[0]))) - 1
    else:
        n = cfg["binmax_moments_uncorrected"]
    with open(os.path.join(newdir, "moments", "settings.yaml"), "w") as f:
        yaml.safe_dump({"z_edges": [float(z) for z in zEdges(cfg)], "maxorder": cfg["maxorder"],
                        "Vcyl": float(vCyl(cfg)), "corrected": corrected,
                        "count_range": {t: "0..%d" % (n - 1) for t in TRACERS}}, f, sort_keys=False)
    print("Migrated %s (%s); its report stage can be remade with\n"
          "  python cicpipeline.py run <catalog config> --run %s --resume --stages report"
          % (part, "corrected" if corrected else "uncorrected", name))


def migrate(olddir, names, command=""):
    configpath = os.path.join(olddir, "config.yaml")
    if not os.path.exists(configpath):
        raise SystemExit("%s is not a pipeline run (no config.yaml)." % olddir)
    with open(configpath) as f:
        oldcfg = yaml.safe_load(f)["config"]
    if "catalog" in oldcfg:
        raise SystemExit("%s is already a new-style catalog run." % olddir)
    base = os.path.normpath(olddir)
    newdirs = {part: names.get(part) or "%s_%s" % (base, part) for part in OLD_PARTS}
    existing = [d for d in newdirs.values() if os.path.exists(d)]
    if existing:
        raise SystemExit("Already exist: %s; remove them or choose other names with --sv3/--abacus."
                         % ", ".join(existing))
    for part, newdir in newdirs.items():
        migrateRun(olddir, part, newdir, command=command)
    print("\nDone. Point a comparison config at the new runs, e.g. configs/comparisons/sv3_vs_abacus.yaml.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prun = sub.add_parser("run", help="process one catalog: counts, moments, report")
    prun.add_argument("config", help="catalog config, e.g. configs/catalogs/sv3.yaml")
    prun.add_argument("--run", help="run name (folder under runs_dir); default: config run_name or a timestamp")
    prun.add_argument("--stages", default=",".join(STAGES),
                      help="comma-separated subset of %s (always run in that order)" % ",".join(STAGES))
    prun.add_argument("--reuse-counts", metavar="RUNDIR", help="use the counts of an earlier run folder")
    prun.add_argument("--resume", action="store_true", help="run stages in an existing run folder")
    prun.add_argument("--mocks", help="counts stage, mock catalogs only: mocks to compute, e.g. 0-5,9 (default: all)")
    prun.add_argument("--uncorrected", action="store_true",
                      help="no incompleteness correction (same as catalog.matrices: null; recorded in the "
                           "run's config.yaml, so --resume needs it again)")

    pcmp = sub.add_parser("compare", help="compare catalog runs")
    pcmp.add_argument("config", help="comparison config, e.g. configs/comparisons/sv3_vs_abacus.yaml")
    pcmp.add_argument("--overwrite", action="store_true", help="remake an existing comparison folder")

    pmig = sub.add_parser("migrate", help="split a run of the old SV3+Abacus pipeline into two catalog runs")
    pmig.add_argument("olddir", help="old run folder, e.g. runs/paper")
    pmig.add_argument("--sv3", metavar="DIR", help="new SV3 run folder (default: <olddir>_sv3)")
    pmig.add_argument("--abacus", metavar="DIR", help="new Abacus run folder (default: <olddir>_abacus)")

    args = parser.parse_args(argv)
    #no display in batch jobs; done here, not at import, so notebooks that import
    #this module (e.g. for RunData) keep their inline backend
    matplotlib.use("Agg")
    command = " ".join(sys.argv)

    if args.command == "compare":
        compare(args.config, overwrite=args.overwrite, command=command)
        return
    if args.command == "migrate":
        migrate(args.olddir, {"sv3": args.sv3, "abacus": args.abacus}, command=command)
        return

    cfg = loadConfig(args.config)
    if args.uncorrected:
        cfg["catalog"]["matrices"] = None
    stages = args.stages.split(",")
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit("unknown stage(s): %s" % unknown)
    if args.mocks is not None and not catalogKind(cfg).hasmocks:
        raise SystemExit("--mocks only applies to mock catalogs")
    if not args.resume and not args.reuse_counts and "counts" not in stages:
        raise SystemExit("--stages %s without the counts stage needs an existing run: add --run NAME --resume\n"
                         "to add stages to a run (e.g. --run sv3 --resume --stages report), or --reuse-counts "
                         "RUNDIR\nto start a new run from an earlier run's counts." % ",".join(stages))
    name = args.run or cfg.get("run_name") or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    run = Run(cfg, name, resume=args.resume, reuse_counts=args.reuse_counts, command=command)
    startLog(run.path("log.txt"), "run %s (%s)  stages %s" % (name, cfg["catalog"]["label"], ",".join(stages)))
    if run.reuse_counts:
        print("counts/ is a link to the counts of " + run.reuse_counts)
    for stage in STAGES:
        if stage not in stages:
            continue
        print("\n##### stage: " + stage)
        if stage == "counts":
            stageCounts(run, args.mocks)
        elif stage == "moments":
            stageMoments(run)
        elif stage == "report":
            stageReport(run)
    print("\nDone. Outputs are in " + run.dir)


if __name__ == "__main__":
    main()
