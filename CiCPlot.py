import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from math import floor, log10
import warnings

#one set of text sizes for every figure made by CiCPlot, CiCMoments and cicpipeline
LABELSIZE = 26     #axis labels, and the titles of panels inside a multi-panel figure
TITLESIZE = 32     #figure titles (suptitle, or the title of a single-panel figure)
TICKSIZE = 20      #tick labels (the numbers on the axes and colour bars)


def setTickSize(fig):
    """Make the tick labels of every axes in fig (colour bars included) TICKSIZE,
    and the axis offset text (e.g. "x10^-4") too. Call just before saving."""
    for ax in fig.axes:
        ax.tick_params(labelsize=TICKSIZE)
        ax.xaxis.get_offset_text().set_fontsize(TICKSIZE)
        ax.yaxis.get_offset_text().set_fontsize(TICKSIZE)


def wrapTitle(text, width=28):
    """Break a long title into lines of at most ~width characters, so it fits a
    single-panel figure at TITLESIZE."""
    import textwrap
    return "\n".join(textwrap.wrap(text, width)) if "\n" not in text else text
#figures are saved in a vector format (paths built by these modules use this extension)
FIGFORMAT = "pdf"


def jackknifeSE(replicates,fullvalue):
    '''
    Jackknife standard error from a set of leave-one-out replicates.

    Follows the convention already used by getjack: squared deviations of each
    replicate from the FULL-SAMPLE value (not from the mean of the replicates),
    with prefactor (nsamples-1)/nsamples. Operates elementwise on any trailing
    shape, so 1D and bivariate histograms both use it.
    '''
    replicates = np.asarray(replicates)
    nsamples = len(replicates)
    deviations = replicates - fullvalue
    return np.sqrt((nsamples-1)/nsamples*np.sum(deviations**2,axis = 0))


def jackknifeHistogram(counts,fullinverse = None,jackinverses = None,primaryaxis = 0,
                       overflow = False,statistic = None):
    '''
    Pooled central value and separated jackknife error components for one histogram.

    Arguments:
        counts: per-rosette RAW count histograms, shape (nrosettes, ...). Works
            for 1D histograms and for 2D (bivariate) ones.
        fullinverse: full-sample incompleteness correction matrix from
            IncompletenessMatrix, or None for no correction.
        jackinverses: array of leave-one-out correction matrices, ordered to
            match `counts`. Supplying these is what produces a nonzero
            incompleteness error component.
        primaryaxis: for a 2D histogram, which axis holds the PRIMARY tracer.
            IncompletenessMatrix flattens primary-slow (flat = i*n_sec + k), so
            an axis order of (secondary, primary) needs a transpose. 0 means the
            histogram is already primary-slow.
        overflow: if True, the last bin along every axis of `counts` is the
            overflow state (counts above the range), matching the matrices'
            overflow state. It is used only to correct the in-range bins: every
            returned histogram -- corrected or not, central or replicate -- has
            it dropped and is renormalized over the in-range bins.
        statistic: optional function of the (corrected, in-range, normalized)
            distribution, e.g. its mean. If given, it is applied to the central
            value and to every replicate, so the returned values and errors are
            for the statistic rather than the histogram. This is how errors on a
            derived quantity have to be computed: the histogram bins are
            correlated, so propagating the per-bin errors would be wrong.

    Returns (central, err_total, err_sample, err_inc).

    The two error components are deliberately computed by holding one input
    fixed while the other varies -- that is what makes each attributable:
        err_sample: correction held at the full sample, data resampled
        err_inc:    data held at the full sample, correction resampled
    They are combined in quadrature, which drops the cross-term between them.
    That is valid when the correction is calibrated on a different sample than
    the histograms (e.g. a no-fiberassign/fiberassign pair versus the observed
    catalog); it would NOT hold if the correction and the data were built from
    the same objects over the same rosettes.
    '''
    counts = np.asarray(counts)
    nrosettes = len(counts)
    total = np.sum(counts,axis = 0)

    def dropoverflow(distribution):
        if overflow:
            distribution = distribution[tuple(slice(0,-1) for _ in np.shape(distribution))]
        return distribution/np.sum(distribution)

    def transform(pooledcounts,inverse):
        distribution = pooledcounts/np.sum(pooledcounts)
        if inverse is None:
            return dropoverflow(distribution)
        oriented = distribution.T if primaryaxis == 1 else distribution
        corrected = inverse @ np.ravel(oriented)
        corrected = np.reshape(corrected,np.shape(oriented))
        return dropoverflow(corrected.T if primaryaxis == 1 else corrected)

    if statistic is not None:
        histtransform = transform
        transform = lambda pooledcounts,inverse: statistic(histtransform(pooledcounts,inverse))

    central = transform(total,fullinverse)

    samplereplicates = [transform(total - counts[k],fullinverse) for k in np.arange(nrosettes)]
    err_sample = jackknifeSE(samplereplicates,central)

    if jackinverses is not None:
        increplicates = [transform(total,jackinverses[k]) for k in np.arange(len(jackinverses))]
        err_inc = jackknifeSE(increplicates,central)
    else:
        err_inc = np.zeros_like(central)

    return central, np.sqrt(err_sample**2 + err_inc**2), err_sample, err_inc


def meanCount(distribution):
    '''Mean count of a normalized 1D CiC distribution whose bin N holds count N.'''
    return np.sum(np.arange(len(distribution))*distribution)


class jackknifeCiCError:
    #makes histograms
    #computes CiC error by leave-one-out rosette jackknife
    def __init__(self,elgtables, lrgtables, binmax, matrices = None):
        '''
        Initializes jackknifeCiCError class. Makes histograms of counts in cylinders for each of several samples.
        Pools these into one histogram and computes a leave-one-out rosette jackknife error.
        Does so for each of four tracer combinations (ELG counts around ELGs, LRG counts around LRGs, ELG counts around LRGs, and LRG counts around ELGs)
        as well as for the bivariate distribution of ELG and LRG counts around ELGs and around LRGs.

        The error is reported as two components combined in quadrature:
        a sample variance from rosette scatter (*_CiCerr_sample) and an
        incompleteness-correction error (*_CiCerr_inc). See jackknifeHistogram
        for how each is isolated and what independence assumption that makes.

        Arguments:
            elgtables: list of tables with ELG CiC counts, one per rosette
            lrgtables: list of tables with LRG CiC counts, one per rosette
            binmax: maximum number of counts in cylinders to consider
            matrices: incompleteness correction matrices from IncompletenessMatrix,
                as six entries: [elgelg, lrglrg, elglrg, lrgelg, elgbivariate,
                lrgbivariate]. Each entry is what
                IncompletenessMatrix.leaveOneOutMatrices returns; the full-sample
                inverse and the leave-one-out inverse array are taken from it.
                Defaults to None, meaning no incompleteness correction is applied
                and *_CiCerr_inc is zero.

                These matrices are the only incompleteness correction this class
                supports. The older diagonal, separable per-bin weight arrays have
                been removed: they could represent neither bin migration nor the
                correlation between primary and secondary counts.

                The rosette ordering of the leave-one-out matrices MUST match
                the ordering of elgtables/lrgtables. That cannot be checked
                here and is the caller's responsibility.
        '''
        self.binmax = binmax
        #1D histograms
        ntables = len(elgtables)
        #print(ntables)
        #Half-integer edges, so bin N holds exactly count N. The last bin is an
        #OVERFLOW bin: counts are clipped to binmax, so it holds every count above
        #binmax-1. It exists only so the matrix correction can account for those
        #objects (the matrices carry the same overflow state); it is sliced off
        #every histogram this class stores or returns. Without matrices, slicing
        #it off reproduces the old behavior of dropping out-of-range counts.
        bins = np.arange(-0.5,binmax+1.5,step=1)

        def clipped(values):
            return np.minimum(np.asarray(values),binmax)

        def inrange(counts):
            #drop the overflow bin along every count axis (axis 0 is the rosette)
            return counts[(slice(None),) + tuple(slice(0,-1) for _ in np.shape(counts)[1:])]

        def matrixargs(index):
            '''
            Pull the full-sample and leave-one-out inverses for one histogram out of
            `matrices`, checking the shape.

            The matrices include the overflow state, so entries 0-3 (the 1D tracer
            combinations) must be (binmax+1, binmax+1) and entries 4-5 (bivariate)
            must be ((binmax+1)**2, (binmax+1)**2). binmax is NOT clamped to fit:
            truncating a deconvolution matrix is not a valid operation on it, so a
            mismatch is an error the caller has to fix.
            '''
            if matrices is None:
                return {'overflow': True}
            entry = matrices[index]
            jackinverses, fullinverse = entry[1], entry[3]
            expected = (binmax+1)**2 if index >= 4 else binmax+1
            if np.shape(fullinverse) != (expected,expected):
                raise ValueError("matrices[%d] has shape %s but binmax=%d requires (%d, %d), "
                                 "i.e. counts 0..%d plus the overflow state. Matrices built "
                                 "before the overflow state was added must be rebuilt."
                                 %(index,np.shape(fullinverse),binmax,expected,expected,binmax-1))
            if len(jackinverses) != ntables:
                raise ValueError("matrices[%d] has %d leave-one-out matrices but %d rosette "
                                 "tables were supplied; they must correspond one to one"
                                 %(index,len(jackinverses),ntables))
            return {'fullinverse': fullinverse, 'jackinverses': jackinverses, 'overflow': True}

        #per-rosette RAW counts, including the overflow bin
        elgcounts = np.array([np.histogram(clipped(elgtables[i]["N_CiC"]), bins = bins,
                                           density = False)[0] for i in range(ntables)])
        lrgcounts = np.array([np.histogram(clipped(lrgtables[i]["N_CiC"]), bins = bins,
                                           density = False)[0] for i in range(ntables)])
        elglrgcounts = np.array([np.histogram(clipped(elgtables[i]["N_lrgCiC"]), bins = bins,
                                              density = False)[0] for i in range(ntables)])
        lrgelgcounts = np.array([np.histogram(clipped(lrgtables[i]["N_elgCiC"]), bins = bins,
                                              density = False)[0] for i in range(ntables)])

        #stored per-rosette counts are in range only
        self.elghist_nodens = inrange(elgcounts)
        self.lrghist_nodens = inrange(lrgcounts)
        self.elglrghist_nodens = inrange(elglrgcounts)
        self.lrgelghist_nodens = inrange(lrgelgcounts)

        #2D raw counts. NOTE the two axis orders differ, and deliberately so:
        #both bivariate figures plot ELG secondaries on x and LRG secondaries on y,
        #which puts the PRIMARY tracer on axis 1 for the ELG-centered histogram and
        #on axis 0 for the LRG-centered one. primaryaxis below tracks this.
        elgbivariatecounts = np.array([np.histogram2d(clipped(elgtables[i]["N_lrgCiC"]),
                                                      clipped(elgtables[i]["N_CiC"]),
                                                      density = False,bins = bins)[0] for i in range(ntables)])
        lrgbivariatecounts = np.array([np.histogram2d(clipped(lrgtables[i]["N_CiC"]),
                                                      clipped(lrgtables[i]["N_elgCiC"]),
                                                      density = False,bins = bins)[0] for i in range(ntables)])

        #first index: rosette number
        #third index: lrg CiC
        #fourth index: elg CiC
        #kept per-rosette and density-normalized, as before, since these are read externally
        self.elgmultitracerhist = np.array([h/np.sum(h) for h in inrange(elgbivariatecounts)])
        self.lrgmultitracerhist = np.array([h/np.sum(h) for h in inrange(lrgbivariatecounts)])

        #pooled central values with the two jackknife error components
        self.elghistcomb, self.elg_CiCerr, self.elg_CiCerr_sample, self.elg_CiCerr_inc = \
            jackknifeHistogram(elgcounts,**matrixargs(0))
        self.lrghistcomb, self.lrg_CiCerr, self.lrg_CiCerr_sample, self.lrg_CiCerr_inc = \
            jackknifeHistogram(lrgcounts,**matrixargs(1))
        self.elglrghistcomb, self.elglrg_CiCerr, self.elglrg_CiCerr_sample, self.elglrg_CiCerr_inc = \
            jackknifeHistogram(elglrgcounts,**matrixargs(2))
        self.lrgelghistcomb, self.lrgelg_CiCerr, self.lrgelg_CiCerr_sample, self.lrgelg_CiCerr_inc = \
            jackknifeHistogram(lrgelgcounts,**matrixargs(3))

        self.elgbivariate, self.elgmultitracer_CiCerr, self.elgmultitracer_CiCerr_sample, \
            self.elgmultitracer_CiCerr_inc = \
            jackknifeHistogram(elgbivariatecounts,primaryaxis = 1,**matrixargs(4))
        self.lrgbivariate, self.lrgmultitracer_CiCerr, self.lrgmultitracer_CiCerr_sample, \
            self.lrgmultitracer_CiCerr_inc = \
            jackknifeHistogram(lrgbivariatecounts,primaryaxis = 0,**matrixargs(5))

        #average counts in cylinders, with jackknife errors computed on the mean
        #itself. The mean is over the in-range counts 0..binmax-1 only (the
        #overflow state holds no definite count), so binmax must be large enough
        #that the overflow bin is negligible; warn if it is not.
        for label, counts, index in [("elg",elgcounts,0),("lrg",lrgcounts,1),
                                     ("elglrg",elglrgcounts,2),("lrgelg",lrgelgcounts,3)]:
            mean, err, err_sample, err_inc = jackknifeHistogram(counts,statistic = meanCount,
                                                                **matrixargs(index))
            setattr(self,label+"_mean",mean)
            setattr(self,label+"_meanerr",err)
            setattr(self,label+"_meanerr_sample",err_sample)
            setattr(self,label+"_meanerr_inc",err_inc)
            overflowfraction = np.sum(counts[:,-1])/np.sum(counts)
            if overflowfraction > 1e-3:
                warnings.warn("%s: %.2g of raw counts are at or above binmax=%d and are left "
                              "out of the mean count; increase binmax"
                              %(label,overflowfraction,binmax))

        #uncorrected pooled histograms, so a corrected/uncorrected comparison does
        #not require building a second object
        def pooled(counts):
            total = np.sum(inrange(counts),axis = 0)
            return total/np.sum(total)
        self.elghistcomb_raw = pooled(elgcounts)
        self.lrghistcomb_raw = pooled(lrgcounts)
        self.elglrghistcomb_raw = pooled(elglrgcounts)
        self.lrgelghistcomb_raw = pooled(lrgelgcounts)
        self.elgbivariate_raw = pooled(elgbivariatecounts)
        self.lrgbivariate_raw = pooled(lrgbivariatecounts)

        '''def makenZhistogram(self, elgtables, lrgtables,zbins):
            bins = [np.arange(self.binmax),np.arange(self.binmax),zbins]
            self.elgnZhist = np.array([np.histogram2d(elgtables[i]["N_lrgCiC"],elgtables[i]["N_CiC"],elgtables['Z']
                                                  density=True,bins=bins) for i in range(ntables)],dtype='object')
            self.lrgnZhist = np.array([np.histogram2d(lrgtables[i]["N_CiC"],lrgtables[i]["N_elgCiC"],lrgtables['Z']
                                                  density=True,bins=bins) for i in range(ntables)],dtype='object')'''

def compare2CatalogsCiC(cat1, cat2, name1, name2, binmax, figdir=None, figtag="", xranges = [5,5,5,5],matrices = [None,None],plot_uncorrected=False,staroffset=0,
                        savepath1D=None, savepathBivariate=None, cellvalues=False,
                        savepathDistributions=None, savepathRatios=None):
    """Plot and save side-by-side comparison of two CiC distributions.

    Builds jackknifeCiCError objects for both catalogs, then produces two figures:
    a 1D figure comparing all four 1D CiC histograms with ratio panels, and a
    bivariate figure showing ELG- and LRG-centered 2D distributions as log-ratio
    color maps with per-cell uncertainty annotations.

    Error bars show the total error (sample variance and incompleteness
    correction combined in quadrature); the components are available separately
    on the catalog objects as *_CiCerr_sample and *_CiCerr_inc.

    Parameters
    ----------
    cat1, cat2 : tuple
        Argument tuples forwarded to jackknifeCiCError for each catalog.
    name1, name2 : str
        Legend labels for the two catalogs.
    binmax : int
        Maximum count bin passed to jackknifeCiCError.
    figdir : str, optional
        Directory where output figures are saved, as figdir+"CiC1D"+figtag+".pdf"
        and figdir+"Bivariate"+figtag+".pdf". Used only for a figure whose
        explicit save path below is not given. If None (and no explicit path is
        given), that figure is not saved.
    figtag : str, optional
        String appended to output figure filenames built from figdir.
    xranges : list of int, optional
        Display x-range for each of the four 1D histogram panels.
    matrices : list of two, optional
        Incompleteness correction matrices for each catalog, passed to
        jackknifeCiCError. Use None for a catalog that needs no correction.
    plot_uncorrected : bool, optional
        If True, also build uncorrected catalogs and overlay them on the ratio panels.
    staroffset : float, optional
        Coordinate offset for the significance stars (red: more than 2 sigma from
        a ratio of 1) in the bivariate panels.
    savepath1D, savepathBivariate : str, optional
        Full paths to save the 1D and bivariate figures to. Override figdir/figtag.
        The format follows the extension (use .pdf for vector figures).
    savepathDistributions, savepathRatios : str, optional
        If given, also save the top row (the four distributions) and the bottom
        row (the four ratios) of the 1D figure as two separate figures. Not made
        from figdir: only when a path is given.
    cellvalues : bool, optional
        If True, print each cell's ratio and its error in the bivariate panels.
        Off by default (the colour shows the ratio, and red stars mark cells
        more than 2 sigma from 1).
    """
    if savepath1D is None and figdir is not None:
        savepath1D = figdir+"CiC1D"+figtag+"."+FIGFORMAT
    if savepathBivariate is None and figdir is not None:
        savepathBivariate = figdir+"Bivariate"+figtag+"."+FIGFORMAT
    fontsize = LABELSIZE
    titlesize = TITLESIZE
    catalog1 = jackknifeCiCError(*cat1,binmax,matrices = matrices[0])
    catalog2 = jackknifeCiCError(*cat2,binmax,matrices = matrices[1])

    if plot_uncorrected:
        catalog_uncorrected1 = jackknifeCiCError(*cat1,binmax)
        catalog_uncorrected2 = jackknifeCiCError(*cat2,binmax)
    cmap = 'RdYlBu_r'
    bins = np.arange(-0.5,binmax+0.5,step=1)
    
    def getHist(catalog, tracers):
        match tracers:
            case ["ELG","ELG"]:
                return catalog.elghistcomb, catalog.elg_CiCerr
            case ["LRG","LRG"]:
                return catalog.lrghistcomb, catalog.lrg_CiCerr
            case ["ELG","LRG"]:
                return catalog.elglrghistcomb, catalog.elglrg_CiCerr
            case ["LRG","ELG"]:
                return catalog.lrgelghistcomb, catalog.lrgelg_CiCerr

    def drawDistribution(ax, tracers, xrange, xaxis):
        """Bars of both catalogs. xaxis: draw x ticks and label (False when a ratio panel sits below)."""
        hist1, err1 = getHist(catalog1, tracers)
        hist2, err2 = getHist(catalog2, tracers)
        ax.set_title(tracers[0]+" Counts\nAround "+tracers[1]+"s",fontsize=fontsize)
        if xaxis:
            ax.set_xticks(np.arange(xrange + 1))
        else:
            ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax.set_xlim(-0.5,xrange + 0.5)
        ax.set_ylim(1e-6,1.5)
        ax.bar(bins[:-1], hist1, label=name1, yerr = err1,align='edge',
                edgecolor='purple',ecolor='purple',capsize=2,color="none",hatch='///')
        ax.bar(bins[:-1], hist2, label=name2,alpha=0.6, yerr = err2,align='edge',
                edgecolor='green',ecolor='green',capsize=2,color='green')
        ax.set_yscale("log")

    def drawRatio(ax, tracers, xrange, title):
        """Ratio catalog1/catalog2 (and the uncorrected ratio if plot_uncorrected)."""
        def ratioAndError(c1, c2):
            hist1, err1 = getHist(c1, tracers)
            hist2, err2 = getHist(c2, tracers)
            return hist1/hist2, np.sqrt((err1/hist2)**2 + (hist1/hist2**2*err2)**2)
        if title:
            ax.set_title(tracers[0]+" Counts\nAround "+tracers[1]+"s",fontsize=fontsize)
        if plot_uncorrected:
            ratio_u, err_u = ratioAndError(catalog_uncorrected1, catalog_uncorrected2)
            ax.errorbar(bins[:-1]+0.5,ratio_u,yerr=err_u,color='gray',capsize=2,label='Uncorrected')
        ratio, ratio_err = ratioAndError(catalog1, catalog2)
        ax.errorbar(bins[:-1]+0.5,ratio,yerr=ratio_err,color='black',capsize=2,label='Corrected')
        ax.plot([-0.5,xrange+0.5],[1,1],color='black',linestyle='dotted')
        ax.set_xticks(np.arange(xrange + 1))
        ax.set_xlim(-0.5,xrange + 0.5)
        ax.set_ylim(0,2)

    panels = [(['LRG','LRG'], xranges[0]), (['ELG','ELG'], xranges[1]),
              (['LRG','ELG'], xranges[2]), (['ELG','LRG'], xranges[3])]
    ratioylabel = "Ratio of \n Mocks to SV3"

    #combined figure: distributions on top, ratios below
    #constrained layout keeps the large labels and titles from overlapping
    fig,ax = plt.subplots(2,4,gridspec_kw={'height_ratios': [2, 1]},figsize=(14,9),layout='constrained')
    fig.get_layout_engine().set(hspace=0, h_pad=0.02)
    fig.suptitle("Counts in Cylinders in SV3 and Mock Catalogs",fontsize=titlesize)
    fig.supxlabel("Counts in Cylinders",fontsize=fontsize)
    for i, (tracers, xrange) in enumerate(panels):
        drawDistribution(ax[0,i], tracers, xrange, xaxis=False)
        drawRatio(ax[1,i], tracers, xrange, title=False)
    ax[0,0].set_ylabel("Probability",fontsize=fontsize)
    ax[1,0].set_ylabel(ratioylabel,fontsize = fontsize)
    ax[0,3].legend()
    ax[1,3].legend()
    setTickSize(fig)
    if savepath1D is not None:
        fig.savefig(savepath1D, bbox_inches='tight')

    #the same two rows as separate figures
    if savepathDistributions is not None:
        fig,ax = plt.subplots(1,4,figsize=(14,6.5),layout='constrained')
        fig.suptitle("Counts in Cylinders in SV3 and Mock Catalogs",fontsize=titlesize)
        fig.supxlabel("Counts in Cylinders",fontsize=fontsize)
        for i, (tracers, xrange) in enumerate(panels):
            drawDistribution(ax[i], tracers, xrange, xaxis=True)
        ax[0].set_ylabel("Probability",fontsize=fontsize)
        ax[3].legend()
        setTickSize(fig)
        fig.savefig(savepathDistributions, bbox_inches='tight')
    if savepathRatios is not None:
        fig,ax = plt.subplots(1,4,figsize=(14,6),layout='constrained')
        fig.suptitle("Counts-in-Cylinders Distribution: Ratio of Mock Catalogs to SV3",fontsize=titlesize)
        fig.supxlabel("Counts in Cylinders",fontsize=fontsize)
        for i, (tracers, xrange) in enumerate(panels):
            drawRatio(ax[i], tracers, xrange, title=True)
        ax[0].set_ylabel(ratioylabel,fontsize=fontsize)
        ax[3].legend()
        setTickSize(fig)
        fig.savefig(savepathRatios, bbox_inches='tight')

    def round_to_2(x):
        return round(np.round(x,decimals=2), -int(floor(log10(x))-2))
    maxcounts = 7

    binsx = bins
    binsy = bins
    #ELG bivariate distribution
    hist1 = catalog1.elgbivariate
    hist2 = catalog2.elgbivariate
    diff = np.log(hist1)-np.log(hist2)
    #equal panels; the colour bar is attached to both (below), so it doesn't shrink only the right one
    fig, ax = plt.subplots(1,2,figsize=(12,7),layout='constrained')
    fig.get_layout_engine().set(h_pad=0.15)   #gap between the supertitle and the panel titles
    fig.suptitle("Bivariate Counts in Cylinders Distribution\nin SV3 and Mock Catalogs",fontsize=titlesize)
    #both panels share these axes, so each label is drawn once
    fig.supxlabel("Number of ELG Secondaries",fontsize=fontsize)
    #plt.tight_layout()
    pc = ax[0].pcolormesh(binsx,binsy,diff,vmax=np.log(8),vmin=-np.log(8),cmap=cmap)
    #cbar = plt.colorbar(pc,ticks = np.log([1/8,1/4,1/2,1,2,4,8]))
    #cbar.ax.set_yticklabels(['1/8','1/4',"1/2","1",'2','4','8'])
    ax[0].set_title("ELG-Centered Counts",fontsize=fontsize)
    ax[0].set_ylabel("Number of LRG\nSecondaries",fontsize=fontsize)
    ax[0].set_xlim(-0.5,maxcounts+0.5)
    ax[0].set_ylim(-0.5,maxcounts+0.5)
    ax[0].set_xticks(np.arange(0,6),labels=[str(i) for i in np.arange(0,6)])

    #elgerr = np.ndenumerate([[catalog1.elgmultitracer_CiCerr[i][j]/hist2[i][j] for j in range(maxcounts+1)]
                                  #for i in range(maxcounts+1)])
    for (i, j), z in np.ndenumerate(np.exp(diff[:maxcounts+1,:maxcounts+1])):
        if z > 0 and (hist2[i][j] != 0):
            errtoprint = np.sqrt((catalog1.elgmultitracer_CiCerr[i][j]/hist1[i][j])**2 + (catalog2.elgmultitracer_CiCerr[i][j]/hist2[i][j])**2)*hist1[i][j]/hist2[i][j]
            if np.abs(1 - z) > 2*errtoprint:
                ax[0].text(j+staroffset,i+staroffset,"*",color='red',size=22,ha='center',va='center',path_effects=[pe.withStroke(linewidth=2, foreground="white")],weight = 600)
            if cellvalues:
                ax[0].text((j+0.1)-0.5, (i+0.1)-0.5, "{:.2g}".format(z) +"\n" +r" $\pm$ "+ "{:g}".format(round_to_2(errtoprint)), ha='left', va='bottom',
                    color='black',path_effects=[pe.withStroke(linewidth=2, foreground="white")],weight=600)
            '''if z < errtoprint:
                ax[0].text(j+0.8-0.5,i+0.6-0.5,"*",color='black',path_effects=[pe.withStroke(linewidth=2, foreground="white")],weight = 600)'''

    ax[0].set_xlim(-0.5,5.5)
    ax[0].set_ylim(-0.5,5.5)
    #plt.savefig(figdir+"ELGbivariate"+figtag+".png")

    #LRG bivariate distribution
    hist1 = catalog1.lrgbivariate
    hist2 = catalog2.lrgbivariate
    diff = np.log(hist1)-np.log(hist2)
    #fig, ax = plt.subplots(1)
    pc = ax[1].pcolormesh(binsx,binsy,diff,vmax=np.log(8),vmin=-np.log(8),cmap=cmap)
    cbar = fig.colorbar(pc,ax=list(ax),ticks = np.log([1/8,1/4,1/2,1,2,4,8]))
    cbar.ax.set_yticklabels(['1/8','1/4',"1/2","1",'2','4','8'])
    cbar.set_label("Ratio of "+name1+"\nto "+name2, fontsize=fontsize)
    ax[1].set_title("LRG-Centered Counts",fontsize=fontsize)
    ax[1].set_xlim(-0.5,maxcounts+0.5)
    ax[1].set_ylim(-0.5,maxcounts+0.5)
    ax[1].set_xticks(np.arange(0,6),labels=[str(i) for i in np.arange(0,6)])

    #lrgerr = np.ndenumerate([[catalog1.lrgmultitracer_CiCerr[i][j]/hist2[i][j] for j in range(maxcounts+1)]
                                  #for i in range(maxcounts+1)])
    for (i, j), z in np.ndenumerate(np.exp(diff[:maxcounts+1,:maxcounts+1])):
        if z > 0 and (hist2[i][j] != 0) and (hist1[i][j] != 0):
            errtoprint = np.sqrt((catalog1.lrgmultitracer_CiCerr[i][j]/hist1[i][j])**2 + (catalog2.lrgmultitracer_CiCerr[i][j]/hist2[i][j])**2)*hist1[i][j]/hist2[i][j]
            if np.abs(1 - z) > 2*errtoprint:
                ax[1].text(j+staroffset,i+staroffset,"*",color='red',size=22,ha='center',va='center',path_effects=[pe.withStroke(linewidth=2, foreground="white")],weight = 600)
            if cellvalues:
                ax[1].text((j+0.1)-0.5, (i+0.1)-0.5, '{:.2g}'.format(z)+" \n"+r" $\pm$ "+'{:g}'.format(round_to_2(errtoprint)), ha='left', va='bottom',
                    color='black',path_effects=[pe.withStroke(linewidth=2, foreground="white")],weight=600)
            '''if z < errtoprint:
                ax[1].text(j+staroffset,i+staroffset,"*",color='black',size = 14,path_effects=[pe.withStroke(linewidth=2, foreground="white")],weight = 600)'''

    ax[1].set_xlim(-0.5,5.5)
    ax[1].set_ylim(-0.5,5.5)
    setTickSize(fig)
    if savepathBivariate is not None:
        fig.savefig(savepathBivariate, bbox_inches='tight')
    #the (matrix-corrected) catalog objects, so callers can reuse them without rebuilding
    return catalog1, catalog2


def plotCiCRatio(cat1, cat2, name="", title='', plot=True, savepath=None):
    """Plot the bin-by-bin ratio of two CiC distributions using jackknife errors.

    A general comparison of any two catalogs. Computes the ratio of catalog2 to
    catalog1 for each of the four 1D tracer combinations (ELG-ELG, LRG-LRG,
    ELG-LRG, LRG-ELG). Errors are estimated via a leave-one-out jackknife over
    the subsample tables.

    Returns (ratios, ratioerrs), each of shape (4, binmax) in the order
    [elgelg, lrglrg, elglrg, lrgelg], for the ratio catalog2 / catalog1 -- the
    same quantity that is plotted.

    These ratios are deliberately NOT incompleteness-matrix corrected: the
    function consumes the raw per-rosette count arrays (*hist_nodens), and a
    matrix correction is not a per-bin multiplier so it cannot be folded into
    counts. Comparing uncorrected distributions is the point when one catalog
    is complete and the other is not.

    This function used to also return the reciprocal as diagonal, separable
    incompleteness weights and save them to datafiles/. That has been removed
    along with the rest of the weights machinery; incompleteness is now
    corrected with the matrices from IncompletenessMatrix.

    Parameters
    ----------
    cat1, cat2 : jackknifeCiCError
        Pre-built catalog objects.
    name : str, optional
        Label used in the default output figure filename.
    title : str, optional
        Additional plot title text.
    plot : bool, optional
        If True, draw the ratio curves on the current axes.
    savepath : str or False, optional
        Path to save the figure to. If None, it is saved to the old default
        "forpaper/ratio"+name+".pdf". Pass False to not save it. Ignored when
        plot is False.
    """
    titlesize=TITLESIZE
    textsize=LABELSIZE
    def getHist(catalog,tracers):
        match tracers:
            case ["ELG","ELG"]:
                hist = catalog.elghist_nodens
                histcomb = catalog.elghistcomb
                #err = catalog.elg_CiCerr
            case ["LRG","LRG"]:
                hist = catalog.lrghist_nodens
                histcomb = catalog.lrghistcomb
                #err = catalog.lrg_CiCerr
            case ["ELG","LRG"]:
                hist = catalog.elglrghist_nodens
                histcomb = catalog.elglrghistcomb
                #err = catalog.elglrg_CiCerr
            case ["LRG","ELG"]:
                hist = catalog.lrgelghist_nodens
                histcomb = catalog.lrgelghistcomb
                #err = catalog.lrgelg_CiCerr
        return hist, histcomb
    def histRatio(cat1,cat2,tracers,plot=True, name = "sv3incompletenessratios"):
        def histratiojacks(h1,h2):
            #first index: jackknife slice
            #second index: N_CiC
            h1 = np.transpose(np.array(h1))
            h2 = np.transpose(np.array(h2))
            #now, first index is N_CiC, second is jackknife slice
            #per-rosette grand totals over all bins. These must be per-rosette, not
            #scalars: each leave-one-out replicate has to be normalized by its own
            #footprint's totals, or its numerator excludes a rosette while its
            #normalization still includes it.
            totals1 = np.sum(h1,axis = 0)
            totals2 = np.sum(h2,axis = 0)
            print("hist1counts: ", np.sum(totals1))
            print("hist2counts: ", np.sum(totals2))
            def notzero(n):
                if n == 0: return 1
                else: return n
            def getjack(counts1, counts2, totals1, totals2):
                '''
                Jackknife SE of the probability ratio P1/P2 for one count bin.

                counts1/counts2: per-rosette raw counts in this bin
                totals1/totals2: per-rosette raw totals over all bins
                '''
                nsamples = len(counts1)
                def probabilityratio(c1,c2,t1,t2):
                    return (c1/notzero(t1))/notzero(c2/notzero(t2))
                full = probabilityratio(np.sum(counts1),np.sum(counts2),
                                        np.sum(totals1),np.sum(totals2))
                replicates = [probabilityratio(np.sum(counts1)-counts1[i],np.sum(counts2)-counts2[i],
                                               np.sum(totals1)-totals1[i],np.sum(totals2)-totals2[i])
                              for i in range(nsamples)]
                return jackknifeSE(replicates,full)
            #error on the plotted ratio P2/P1. The reciprocal direction used to be
            #computed here too, purely to error-bar the diagonal correction weights;
            #those are gone, so one direction is all that is needed.
            return [getjack(h2[i],h1[i], totals2, totals1) for i in range(len(h1))]
        def histratiopoissonerrors(h1,h2,tracers,plot=True,name = "sv3incompletenessratios_poissonerror"):
            '''
            arguments
                h1: histogram of counts in cylinders (NOT divided into jackknife samples)
                h2: a second hist of CiC
                tracers: format ["ELG," "ELG"], ['ELG','LRG'], etc
            '''
            
        hist1,hist1comb = getHist(cat1,tracers)
        hist2,hist2comb = getHist(cat2,tracers)
        hist1list = [hist1[i] for i in range(len(hist1))]
        hist2list = [hist2[i] for i in range(len(hist1))]
        jackstoplot = histratiojacks(hist1list,hist2list)
        with np.errstate(divide='ignore', invalid='ignore'):
            histavg = hist2comb/hist1comb
        if plot:
            plt.errorbar(np.arange(len(histavg)),histavg,yerr=jackstoplot,label=tracers[0]+"-"+tracers[1],capsize=3)
        return histavg, np.array(jackstoplot)
        '''
        #print(len(hist1[0][0]))
        #print(np.shape(histratios))
        for i in range(len(hist1[0][0])):
            ratios = [histratios[j][i] for j in range(len(hist1))]
            #j: rosette number
            #i: N_CiC
            histerrs.append(np.std(ratios)*np.sqrt(len(hist1)-1))
            #histavg.append(np.average(ratios))
        #error = np.std(histratio)/np.sqrt(len(histratio))
        '''

    if plot:
        plt.figure()
    lrglrgrat, lrglrgerr = histRatio(cat1,cat2,["LRG","LRG"],plot=plot)
    elgelgrat, elgelgerr = histRatio(cat1,cat2,["ELG","ELG"],plot=plot)
    lrgelgrat, lrgelgerr = histRatio(cat1,cat2,["LRG","ELG"],plot=plot)
    elglrgrat, elglrgerr = histRatio(cat1,cat2,["ELG","LRG"],plot=plot)
    if plot:
        plt.legend()
        plt.title(title,fontsize=titlesize)
        plt.xlabel("Counts in Cylinders",fontsize=textsize)
        plt.ylabel(r"Ratio of $P_\mathrm{CiC,incomplete}$ to $P_\mathrm{CiC,complete}$",fontsize=textsize)
        #plt.yscale('log')
        plt.xlim(-0.5,6.5)
        plt.ylim(0,1.1)
        if savepath is None:
            savepath = "forpaper/ratio"+name+"."+FIGFORMAT
        setTickSize(plt.gcf())
        if savepath is not False:
            plt.savefig(savepath,bbox_inches='tight')
    ratios = np.array([elgelgrat, lrglrgrat, elglrgrat, lrgelgrat])
    ratioerrs = np.array([elgelgerr, lrglrgerr, elglrgerr, lrgelgerr])
    return ratios, ratioerrs

def plotAverageCountsBar(catalogs, names, errortype="total", categories=None,
                         title="Average Counts in Cylinders", ylabel="Average Counts",
                         savepath=None, ax=None):
    """Overlaid bar plot of average counts in cylinders for one or more catalogs.

    The averages and their errors are taken from the jackknifeCiCError objects
    (the *_mean and *_meanerr attributes), so they carry the same incompleteness
    correction and jackknife errors as the histograms. The bars for each catalog
    are drawn on top of each other at the same x positions: the first catalog as
    filled bars with a blue edge, each later catalog as unfilled hatched bars, so
    they can be compared directly.

    Parameters
    ----------
    catalogs : sequence of jackknifeCiCError
        Pre-built catalog objects.
    names : sequence of str
        Legend label for each catalog.
    errortype : {"total", "sample", "inc", None}, optional
        Which jackknife error component to draw: the total (both in quadrature),
        sample variance only, incompleteness correction only, or no error bars.
    categories : sequence of str, optional
        Bar labels for the tracer combinations, in the order
        [elgelg, lrglrg, elglrg, lrgelg]. Defaults to descriptive labels.
    title, ylabel : str, optional
        Plot title and y-axis label.
    savepath : str, optional
        If given, the figure is saved here.
    ax : matplotlib Axes, optional
        Axes to draw on. A new figure is made if None.

    Returns (ax, means, errors), where means and errors have shape
    (ncatalogs, 4) in the order [elgelg, lrglrg, elglrg, lrgelg]. errors is
    None if errortype is None.
    """
    if categories is None:
        categories = ["ELG counts \naround ELGs", "LRG counts \naround LRGs",
                      "ELG counts \naround LRGs", "LRG counts \naround ELGs"]
    labels = ["elg", "lrg", "elglrg", "lrgelg"]
    suffix = {"total": "_meanerr", "sample": "_meanerr_sample", "inc": "_meanerr_inc"}
    if errortype is not None and errortype not in suffix:
        raise ValueError("errortype must be 'total', 'sample', 'inc' or None, not %r" % (errortype,))
    means = np.array([[getattr(cat, l+"_mean") for l in labels] for cat in catalogs])
    errors = None
    if errortype is not None:
        errors = np.array([[getattr(cat, l+suffix[errortype]) for l in labels] for cat in catalogs])

    if ax is None:
        fig, ax = plt.subplots(figsize=(10,6.5))   #wide enough for the category labels at TICKSIZE
    hatches = ['///', '\\\\\\', 'xxx', '...']
    edgecolors = ['black', 'red', 'green', 'purple']
    for i, name in enumerate(names):
        err = None if errors is None else errors[i]
        if i == 0:
            ax.bar(categories, means[i], yerr=err, edgecolor='blue', capsize=2, label=name)
        else:
            ax.bar(categories, means[i], yerr=err, hatch=hatches[(i-1) % len(hatches)], color='none',
                   edgecolor=edgecolors[(i-1) % len(edgecolors)], capsize=2, label=name)
    ax.set_ylabel(ylabel, fontsize=LABELSIZE)
    ax.set_title(wrapTitle(title), fontsize=TITLESIZE)
    ax.legend()
    setTickSize(ax.figure)
    if savepath is not None:
        ax.figure.savefig(savepath, bbox_inches='tight')
    return ax, means, errors
