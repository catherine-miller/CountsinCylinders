"""Catalog loading and selection for the counts-in-cylinders pipeline.

Pulls together the catalog handling that used to be repeated across the notebooks
(ComputeCiC, ComputeCiCMoments, PlotCiC2): reading and stacking FITS catalogs,
target-bit and redshift selection, seeded downsampling, loading hole tiles, and
splitting CiC tables by rosette.

Everything here takes plain arguments (paths, limits, a numpy Generator), so it can
be used from notebooks as well as from cicpipeline.py.
"""
import numpy as np
from astropy.table import Table, vstack
from astropy.cosmology import Planck18 as cosmo, z_at_value
import astropy.units as u

LRG_BIT = 0x1
ELG_BIT = 0x20


def readFits(paths, columns):
    """Read the given columns from one or more FITS files and stack them into one Table."""
    import fitsio
    if isinstance(paths, str):
        paths = [paths]
    return vstack([Table(fitsio.read(path, columns=list(columns))) for path in paths])


def zCut(table, zname, zlim):
    """Rows with zlim[0] < z < zlim[1] (strict, as in the original notebooks)."""
    return table[(table[zname] > zlim[0]) & (table[zname] < zlim[1])]


def targetSelect(table, column, bit):
    """Rows whose target-bit column has the given bit set."""
    return table[(np.asarray(table[column]) & bit) == bit]


def downsample(table, fraction, rng):
    """Keep each row independently with probability `fraction`, using numpy Generator rng.

    fraction >= 1 returns the table unchanged (and draws no random numbers).
    """
    if fraction >= 1:
        return table
    return table[rng.random(len(table)) < fraction]


def mockRNG(seed, index):
    """Independent, reproducible random stream for one mock.

    Seeding from (seed, index) rather than drawing sequentially means a mock gets
    the same downsampling whether it is run alone or as part of a batch.
    """
    return np.random.default_rng([seed, index])


def loadHoles(template, ntiles):
    """Stack hole-centre tiles (CSV with x, y, z on the unit sphere).

    template is a format string with an {i} field, e.g.
    "datafiles/Holes_ELG_SV3_tile{i}_holes.csv".
    """
    return vstack([Table.read(template.format(i=i), format="csv") for i in range(ntiles)])


def splitByRosette(table, rosettes, column="rosette"):
    """Split a CiC table into a list of per-rosette tables, in the order of `rosettes`.

    Raises if any rosette is empty: an empty jackknife unit would silently shrink the
    sample, and the leave-one-out matrices assume one entry per rosette.
    """
    values = np.asarray(table[column])
    pieces = [table[values == r] for r in rosettes]
    empty = [r for r, piece in zip(rosettes, pieces) if len(piece) == 0]
    if empty:
        raise ValueError("no rows in rosette(s) %s of a table with %d rows" % (empty, len(table)))
    leftover = len(table) - sum(len(p) for p in pieces)
    if leftover:
        print("Note: %d rows belong to rosettes not in the configured list and are not used" % leftover)
    return pieces


def effectiveZRange(zlim, L_cic):
    """Redshift range of primaries once the L/2 line-of-sight boundary cut is applied.

    checkZBoundary keeps primaries with d(zlim[0]) + L/2 < d < d(zlim[1]) - L/2, so this
    is the range the n(z) and moment redshift bins should span. For zlim = [0.8, 1]
    and L = 40 Mpc this is about [0.8072, 0.9920].
    """
    dmin = cosmo.comoving_distance(zlim[0]) + L_cic / 2 * u.Mpc
    dmax = cosmo.comoving_distance(zlim[1]) - L_cic / 2 * u.Mpc
    return [float(z_at_value(cosmo.comoving_distance, dmin)),
            float(z_at_value(cosmo.comoving_distance, dmax))]


#-----------------------------------------------------------------------------
# Catalog builders. Each returns tables ready to pass to the counting functions.
#-----------------------------------------------------------------------------

def loadSV3Galaxies(cfg, zlim):
    """SV3 EDR clustering catalogs, N and S stacked, redshift-cut. Returns (elg, lrg)."""
    zname = cfg["zname"]
    cols = ["RA", "DEC", zname]
    elg = zCut(readFits(cfg["elg_files"], cols), zname, zlim)
    lrg = zCut(readFits(cfg["lrg_files"], cols), zname, zlim)
    return elg, lrg


def loadSV3Randoms(cfg, zlim):
    """SV3 random catalogs, all files stacked, redshift-cut. Returns (elgrandoms, lrgrandoms)."""
    zname = cfg["zname"]
    cols = ["RA", "DEC", zname]
    elg = zCut(readFits([cfg["elg_random_template"].format(i=i, cap=cap)
                         for i in range(cfg["n_random_files"]) for cap in ("N", "S")], cols), zname, zlim)
    lrg = zCut(readFits([cfg["lrg_random_template"].format(i=i, cap=cap)
                         for i in range(cfg["n_random_files"]) for cap in ("N", "S")], cols), zname, zlim)
    return elg, lrg


def loadAbacusGalaxies(cfg, mock, zlim, rng):
    """One Abacus forFA mock: target-bit selection, redshift cut, seeded downsampling.

    Returns (elg, lrg). The same tables must be used for the galaxy-centered counts and
    for the counts around randoms of this mock, so that the two are measured on the
    same galaxy sample.
    """
    zname = cfg["zname"]
    cols = ["RA", "DEC", zname, cfg["target_column"]]
    if cfg.get("zwarn_zero", False):
        cols.append("ZWARN")
    sp = readFits(cfg["galaxy_template"].format(mock=mock), cols)
    if cfg.get("zwarn_zero", False):
        sp = sp[sp["ZWARN"] == 0]
    sp = zCut(sp, zname, zlim)
    elg = targetSelect(sp, cfg["target_column"], ELG_BIT)
    lrg = targetSelect(sp, cfg["target_column"], LRG_BIT)
    elg = downsample(elg, cfg["elg_downsample"], rng)
    lrg = downsample(lrg, cfg["lrg_downsample"], rng)
    return elg[["RA", "DEC", zname]], lrg[["RA", "DEC", zname]]


def loadAbacusRandoms(cfg, mock, zlim, box):
    """Random catalogs for one Abacus mock, cut to the RA/Dec box and redshift range.

    The random files store redshift as Z; it is copied to the galaxy redshift column
    name so the counting function sees one column name for both.
    Returns (elgrandoms, lrgrandoms).
    """
    zname = cfg["zname"]
    out = []
    for template in (cfg["elg_random_template"], cfg["lrg_random_template"]):
        ran = readFits(template.format(mock=mock), ["RA", "DEC", "Z"])
        ran = zCut(ran, "Z", zlim)
        ran = ran[(ran["RA"] > box["ra"][0]) & (ran["RA"] < box["ra"][1]) &
                  (ran["DEC"] > box["dec"][0]) & (ran["DEC"] < box["dec"][1])]
        if zname != "Z":
            ran[zname] = ran["Z"]
        out.append(ran)
    return tuple(out)
