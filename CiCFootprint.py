#!/usr/bin/env python3
"""
Plot the DESI main-survey footprint and the SV3 footprint on a Mollweide sky
map, with an RA/Dec graticule and (optionally) the Galactic plane and ecliptic.

Inputs are FITS tables (or anything astropy.table can read) with RA and DEC
columns in degrees, for example:
  --main : a main-survey catalog or random catalog, e.g. LSS clustering file
           or a randoms file (randoms trace the footprint more uniformly).
  --sv3  : an SV3 catalog / randoms / fiberassign tile file.
Each can be given several files (e.g. the N and S caps); they are combined.

The comparison stage of cicpipeline.py makes this figure (Footprint.pdf) when the
comparison config has a `footprint:` section; see configs/comparisons/sv3_vs_abacus.yaml.

Usage:
  python CiCFootprint.py --main main_randoms.fits --sv3 sv3_N.fits sv3_S.fits \
         -o desi_footprint.pdf
  python CiCFootprint.py --demo -o demo.pdf     # synthetic data, no input

Dependencies: numpy, matplotlib, astropy (fitsio, if installed, reads FITS faster)
"""
import argparse

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

from CiCPlot import LABELSIZE, TICKSIZE, FIGFORMAT


# ----------------------------------------------------------------- helpers
def _load_one(path, ra_col, dec_col, hdu):
    if path.endswith((".fits", ".fits.gz", ".fz")):
        try:
            import fitsio
            #read only the two columns: randoms files are large
            names = {c.upper(): c for c in fitsio.FITS(path)[hdu].get_colnames()}
            data = fitsio.read(path, ext=hdu, columns=[names[ra_col.upper()], names[dec_col.upper()]])
            return data[names[ra_col.upper()]], data[names[dec_col.upper()]]
        except ImportError:
            t = Table.read(path, hdu=hdu)
    else:
        t = Table.read(path)
    cols = {c.upper(): c for c in t.colnames}
    return t[cols[ra_col.upper()]], t[cols[dec_col.upper()]]


def load_radec(paths, ra_col="RA", dec_col="DEC", hdu=1):
    """Read RA/DEC (deg) from one table or a list of tables (combined).
    Column-name lookup is case-insensitive."""
    if isinstance(paths, str):
        paths = [paths]
    ras, decs = [], []
    for path in paths:
        ra, dec = _load_one(path, ra_col, dec_col, hdu)
        ras.append(np.asarray(ra, dtype=float))
        decs.append(np.asarray(dec, dtype=float))
    ra, dec = np.concatenate(ras), np.concatenate(decs)
    ok = np.isfinite(ra) & np.isfinite(dec)
    return ra[ok] % 360.0, dec[ok]


def ra_to_x(ra_deg, center=180.0):
    """RA [deg] -> Mollweide x [rad], RA increasing to the right, `center` in the middle."""
    return np.deg2rad(((np.asarray(ra_deg) - center + 180.0) % 360.0) - 180.0)


def coverage_mask(ra, dec, nra=720, ndec=360, min_count=1, center=180.0):
    """
    Bin points on a regular RA/Dec grid and return (x_edges, y_edges, mask),
    where mask is True in cells that contain >= min_count points.
    Works well for randoms or large catalogs. Raise min_count to suppress
    stray points; use a coarser grid (smaller nra/ndec) for sparse catalogs.
    """
    x = ((ra - center + 180.0) % 360.0) - 180.0
    H, xe, ye = np.histogram2d(x, dec, bins=[nra, ndec], range=[[-180, 180], [-90, 90]])
    return np.deg2rad(xe), np.deg2rad(ye), (H >= min_count)


def draw_mask(ax, xe, ye, mask, color, alpha=1.0, zorder=1):
    """Fill covered cells using a single-colour pcolormesh (NaN = transparent)."""
    data = np.where(mask.T, 1.0, np.nan)
    cmap = mpl.colors.ListedColormap([color])
    ax.pcolormesh(xe, ye, data, cmap=cmap, vmin=0, vmax=1, alpha=alpha,
                  shading="flat", rasterized=True, zorder=zorder, linewidth=0)


def draw_curve(ax, lon, lat, frame, **kw):
    """Draw a great circle given in `frame` ('galactic' or 'geocentrictrueecliptic') in RA/Dec."""
    c = SkyCoord(lon * u.deg, lat * u.deg, frame=frame).icrs
    ra, dec = c.ra.deg, c.dec.deg
    x = ra_to_x(ra)
    order = np.argsort(x)
    x, y = x[order], np.deg2rad(dec[order])
    # break the line where it wraps around the map edge
    brk = np.where(np.abs(np.diff(x)) > 0.5)[0] + 1
    for xs, ys in zip(np.split(x, brk), np.split(y, brk)):
        ax.plot(xs, ys, **kw)


# -------------------------------------------------------------------- demo
def demo_data(rng):
    """Synthetic stand-ins: a blobby 'main' footprint and 20 small SV3-like rosettes."""
    n = 3_000_000
    ra = rng.uniform(0, 360, n)
    dec = np.rad2deg(np.arcsin(rng.uniform(-1, 1, n)))
    c = SkyCoord(ra * u.deg, dec * u.deg).galactic
    keep = (np.abs(c.b.deg) > 20) & (dec > -20) & (dec < 78)
    main = (ra[keep], dec[keep])
    centers = [(rng.uniform(150, 250), rng.uniform(-5, 60)) for _ in range(20)]
    sra, sdec = [], []
    for r0, d0 in centers:
        m = 4000
        rr = np.sqrt(rng.uniform(0, 1, m)) * 1.5
        th = rng.uniform(0, 2 * np.pi, m)
        sra.append(r0 + rr * np.cos(th) / np.cos(np.deg2rad(d0)))
        sdec.append(d0 + rr * np.sin(th))
    return main, (np.concatenate(sra) % 360, np.concatenate(sdec))


# -------------------------------------------------------------------- main
def make_plot(main_radec, sv3_radec, out, main_color="#d9d9d9", sv3_color="#8c5fa8",
              main_label="DESI main survey", sv3_label="SV3",
              show_galactic=True, show_ecliptic=False, tight=False,
              main_bins=(720, 360), sv3_bins=(1440, 720), main_min=1, sv3_min=1,
              figsize=(10, 5.6), dpi=300):
    """Draw the footprint map and save it to `out` (format from the extension).
    The filled footprints are rasterized at `dpi`; the grid, curves and text stay vector."""
    #settings for this figure only, so other figures keep the repo's fonts and sizes
    #(same font as the other CiC figures, also when this module is run on its own)
    with plt.rc_context({"font.size": 12, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="mollweide")

        # Footprints
        xe, ye, m = coverage_mask(*main_radec, nra=main_bins[0], ndec=main_bins[1], min_count=main_min)
        draw_mask(ax, xe, ye, m, main_color, zorder=1)
        xe, ye, m = coverage_mask(*sv3_radec, nra=sv3_bins[0], ndec=sv3_bins[1], min_count=sv3_min)
        draw_mask(ax, xe, ye, m, sv3_color, zorder=3)

        # Graticule (RA = longitude, Dec = latitude)
        ax.grid(True, color="0.75", lw=0.7, zorder=2)
        ax.set_axisbelow(False)
        ax.set_xticks(np.deg2rad(np.arange(-120, 121, 60)))
        ax.set_xticklabels([f"{a}\N{DEGREE SIGN}" for a in range(60, 301, 60)], color="0.35")
        ax.set_yticks(np.deg2rad(np.arange(-60, 61, 30)))
        ax.set_yticklabels([f"{d}\N{DEGREE SIGN}" for d in range(-60, 61, 30)], color="0.35")
        ax.tick_params(labelsize=TICKSIZE)

        # Reference great circles
        if show_galactic:
            draw_curve(ax, np.linspace(0, 360, 2000), np.zeros(2000), "galactic",
                       color="0.3", lw=1.2, zorder=4)
        if show_ecliptic:
            draw_curve(ax, np.linspace(0, 360, 2000), np.zeros(2000), "geocentrictrueecliptic",
                       color="0.3", lw=1.2, ls="--", zorder=4)

        ax.set_xlabel("RA [deg]", fontsize=LABELSIZE, labelpad=34)
        ax.set_ylabel("DEC [deg]", fontsize=LABELSIZE, labelpad=8)

        # Legend
        handles = [mpl.patches.Patch(fc=main_color, ec="0.5", label=main_label),
                   mpl.patches.Patch(fc=sv3_color, ec=sv3_color, label=sv3_label)]
        if show_galactic:
            handles.append(mpl.lines.Line2D([], [], color="0.3", lw=1.2, label="Galactic plane"))
        if show_ecliptic:
            handles.append(mpl.lines.Line2D([], [], color="0.3", lw=1.2, ls="--", label="Ecliptic"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.19),
                  ncol=len(handles), frameon=False, fontsize=11)

        if tight:
            fig.tight_layout()
        fig.savefig(out, dpi=dpi, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)
    print("wrote", out)


#keys a comparison config's `footprint:` section may set besides main/sv3 (passed to make_plot)
PLOT_OPTIONS = ["main_color", "sv3_color", "main_label", "sv3_label", "show_galactic", "show_ecliptic",
                "main_bins", "sv3_bins", "main_min", "sv3_min", "figsize", "dpi"]


def checkConfig(fp):
    """Refuse unknown settings and missing files in a `footprint:` section."""
    import os
    unknown = set(fp) - set(PLOT_OPTIONS) - {"main", "sv3", "ra_col", "dec_col", "hdu"}
    if unknown:
        raise SystemExit("footprint: unknown setting(s) %s; allowed: main, sv3, ra_col, dec_col, hdu, %s"
                         % (sorted(unknown), ", ".join(PLOT_OPTIONS)))
    files = [f for k in ["main", "sv3"] for f in ([fp[k]] if isinstance(fp[k], str) else fp[k])]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit("footprint: file(s) not found: %s" % ", ".join(missing))


def footprintFromConfig(fp, out):
    """Make the footprint figure from a comparison config's `footprint:` section:
    main / sv3 (a path or list of paths), optional ra_col, dec_col, hdu, and PLOT_OPTIONS."""
    checkConfig(fp)
    read = dict(ra_col=fp.get("ra_col", "RA"), dec_col=fp.get("dec_col", "DEC"), hdu=fp.get("hdu", 1))
    options = {k: (tuple(v) if k.endswith("bins") or k == "figsize" else v)
               for k, v in fp.items() if k in PLOT_OPTIONS}
    make_plot(load_radec(fp["main"], **read), load_radec(fp["sv3"], **read), out, **options)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", nargs="+", help="main-survey catalog/randoms (FITS) with RA, DEC")
    p.add_argument("--sv3", nargs="+", help="SV3 catalog/randoms/tiles (FITS) with RA, DEC")
    p.add_argument("--ra-col", default="RA")
    p.add_argument("--dec-col", default="DEC")
    p.add_argument("--hdu", type=int, default=1)
    p.add_argument("-o", "--out", default="desi_footprint." + FIGFORMAT)
    p.add_argument("--demo", action="store_true", help="use synthetic data")
    p.add_argument("--ecliptic", action="store_true", help="also draw the ecliptic")
    p.add_argument("--no-galactic", action="store_true")
    p.add_argument("--main-color", default="#d9d9d9")
    p.add_argument("--sv3-color", default="#8c5fa8")
    p.add_argument("--main-bins", type=int, nargs=2, default=[720, 360], metavar=("NRA", "NDEC"),
                   help="grid for the main footprint (coarser = more filled-in)")
    p.add_argument("--sv3-bins", type=int, nargs=2, default=[1440, 720], metavar=("NRA", "NDEC"))
    p.add_argument("--main-min", type=int, default=1, help="min points per cell")
    p.add_argument("--sv3-min", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.demo:
        main_radec, sv3_radec = demo_data(np.random.default_rng(1))
    else:
        if not (a.main and a.sv3):
            raise SystemExit("Provide --main and --sv3 (or use --demo).")
        main_radec = load_radec(a.main, a.ra_col, a.dec_col, a.hdu)
        sv3_radec = load_radec(a.sv3, a.ra_col, a.dec_col, a.hdu)
    make_plot(main_radec, sv3_radec, a.out, a.main_color, a.sv3_color,
              show_galactic=not a.no_galactic, show_ecliptic=a.ecliptic,
              main_bins=tuple(a.main_bins), sv3_bins=tuple(a.sv3_bins),
              main_min=a.main_min, sv3_min=a.sv3_min)
