from mockfactory.desi.altmtl import run_mock
from astropy.table import Table
import fitsio
import glob

#make a fits file in the right format
targets_fn  = "/global/cfs/cdirs/desi/survey/catalogs/SV3/mocks/mockTargets_000_FirstGen_CutSky_alltracers_sv3bits.fits"

#make a fits file in the right format
targets_init_file  = "/global/cfs/cdirs/desi/survey/catalogs/SV3/mocks/mockTargets_000_FirstGen_CutSky_alltracers_sv3bits.fits"
targets_init = Table(fitsio.read(targets_init_file))

targets_init['SV3_BGS_TARGET'] = targets_init['BGS_TARGET']
targets_init['SV3_MWS_TARGET'] = targets_init['MWS_TARGET']
targets_init['SV3_BGS_TARGET'] = targets_init['BGS_TARGET']
targets_init.write('forfa/mockTargets_000_FirstGen_CutSky_alltracers_sv3bits.fits', format='fits',overwrite=True)

targets_fn = 'forfa/mockTargets_000_FirstGen_CutSky_alltracers_sv3bits.fits'

altmtl_dir = "./sv3test"
end_date = "20210611"
survey = 'sv3'

run_mock(targets_fn,altmtl_dir,end_date = end_date,survey=survey)