"""Extract 4 July VV on exactly the three local Sentinel grids."""
import json
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from fetch_public import DATA,REPO,PROXY,asset
def main():
    manifest=json.loads((REPO/'shared/p3/s1_rtc/manifest.json').read_text())
    url=asset('sentinel-1-rtc',manifest['scenes']['20260704']['id'],'vv')
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_TIMEOUT='40',
                      **({'GDAL_HTTP_PROXY':PROXY} if PROXY else {})),rasterio.open(url) as src:
        for key in ('chip','centre','quarter'):
            with rasterio.open(DATA/f'hengzhou_{key}.tif') as dst:
                assert dst.crs==src.crs
                prof=dst.profile.copy()
                a=src.read(1,window=from_bounds(*dst.bounds,src.transform),out_shape=dst.shape,boundless=True,fill_value=0)
            assert np.isfinite(a).all() and a.min()>0
            prof.update(count=1)
            with rasterio.open(DATA/f'vv_july04_{key}.tif','w',**prof) as target:
                target.write(a,1);target.set_band_description(1,'vv20260704')
if __name__=='__main__':main()
