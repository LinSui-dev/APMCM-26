"""Download public SCL inputs and 10 m local Sentinel extracts. No credentials stored."""
import json
import os
import sys
import time
from functools import lru_cache
from urllib.error import HTTPError
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = ROOT / 'data'
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
PROXY = os.getenv('HTTPS_PROXY') or os.getenv('https_proxy')
if PROXY:
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({'https': PROXY})))

def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=55) as response:
                return response.read()
        except OSError as err:
            if attempt == 4:
                raise
            delay = max(10, int(err.headers.get('Retry-After','30'))) if isinstance(err,HTTPError) and err.code==429 else 2**attempt
            time.sleep(delay)

@lru_cache(maxsize=32)
def get_json(url):
    return json.loads(get(url))

def asset(collection, item, band):
    url = f'{STAC}/collections/{collection}/items/{item}'
    record = get_json(url)
    href = record['assets'][band]['href']
    sas = get_json('https://planetarycomputer.microsoft.com/api/sas/v1/token/'+collection)['token']
    return href+'?'+sas

def main(case='hotspot'):
    s2 = json.loads((REPO/'shared/p3/s2_l2a/manifest.json').read_text())
    for date in ('2026-05-31','2026-04-09'):
        for item in s2['dates'][date]['granules']:
            if not any(tile in item for tile in ('T49QCE','T49QCF')):
                continue
            dest = DATA/(item+'_SCL.tif')
            if not dest.exists():
                blob = get(asset('sentinel-2-l2a',item,'SCL'))
                with rasterio.MemoryFile(blob) as mem, mem.open() as ds:
                    assert ds.crs.to_epsg()==32649 and ds.res==(20,20)
                dest.write_bytes(blob)
                print('SCL',item,flush=True)
    # Fixed 256 x 256 tile at the archived highest-occupied follow-up cluster.
    # The crop shares the SAR grid origin. No target truth is used to fit the model.
    # Controls are 256-cell windows beginning at the centre and the NW
    # quarter point of the old rectangle, independent of candidate values.
    row,col={'hotspot':(2200,1600),'centre':(2524,2855),'quarter':(1262,1427)}[case]
    x0, y0, n = 294180+col*10,2533850-row*10,256
    left,bottom,right,top = x0,y0-n*10,x0+n*10,y0
    sar = json.loads((REPO/'shared/p3/s1_rtc/manifest.json').read_text())
    def chip(collection,item,band):
        url = asset(collection,item,band)
        with rasterio.open(url) as ds:
            assert ds.crs.to_epsg()==32649
            win = from_bounds(left,bottom,right,top,ds.transform)
            a = ds.read(1,window=win,out_shape=(n,n),boundless=True,fill_value=0)
            return a
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='2',
                      GDAL_HTTP_TIMEOUT='40',**({'GDAL_HTTP_PROXY':PROXY} if PROXY else {})):
        layers={}
        for d in ('20260627','20260716'):
            layers['vv'+d]=chip('sentinel-1-rtc',sar['scenes'][d]['id'],'vv')
        for d in ('2026-05-31','2026-04-09'):
            # Derive which granule covers this chip from the cached GeoTIFF.
            green=np.zeros((n,n),dtype=np.uint16)
            nir=green.copy()
            red=green.copy()
            blue=green.copy()
            scl=np.zeros((n,n),np.uint8)
            for item in s2['dates'][d]['granules']:
                path=DATA/(item+'_SCL.tif')
                if not path.exists():
                    continue
                with rasterio.open(path) as ds:
                    if ds.bounds.right<=left or ds.bounds.left>=right or ds.bounds.top<=bottom or ds.bounds.bottom>=top:
                        continue
                    classes=ds.read(1,window=from_bounds(left,bottom,right,top,ds.transform),
                                    out_shape=(n,n),boundless=True,fill_value=0)
                if not np.any(np.isin(classes,[4,5,6])):
                    continue
                for band,out in [('B03',green),('B08',nir),('B02',blue),('B04',red)]:
                    a=chip('sentinel-2-l2a',item,band)
                    out[classes>0]=a[classes>0]
                scl[classes>0]=classes[classes>0]
            for k,a in [('green',green),('nir',nir),('scl',scl),('red',red),('blue',blue)]:
                layers[k+d.replace('-','')]=a
        dest='hengzhou_chip.tif' if case=='hotspot' else f'hengzhou_{case}.tif'
        with rasterio.open(DATA/dest,'w',driver='GTiff',height=n,width=n,count=len(layers),
                           dtype='float32',crs='EPSG:32649',transform=from_origin(x0,y0,10,10),compress='deflate') as dest:
            for i,(k,a) in enumerate(layers.items(),1):
                dest.write(a.astype('float32'),i)
                dest.set_band_description(i,k)
                print(k,np.count_nonzero(a>0),flush=True)
if __name__=='__main__':
    for case in sys.argv[1:] or ['hotspot','centre','quarter']:
        main(case)
