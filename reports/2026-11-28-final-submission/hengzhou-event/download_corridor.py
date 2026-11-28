"""Fetch public cloud-optimized rasters for the reservoir corridor."""
from pathlib import Path
import sys
import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.warp import reproject

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
EVIDENCE=REPO/'reports/2026-11-28-paper-evidence'
sys.path.insert(0,str(EVIDENCE))
from fetch_public import asset,PROXY

def main():
    left,top,nx,ny,res=315000,2544500,1000,770,20
    tr=from_origin(left,top,res,res)
    bounds=(left,top-ny*res,left+nx*res,top)
    optical=json.loads((REPO/'shared/p3/s2_l2a/manifest.json').read_text())
    radar=json.loads((REPO/'shared/p3/s1_rtc/manifest.json').read_text())
    originals=EVIDENCE/'data'
    id_sets={k.replace('-',''):[x for x in optical['dates'][k]['granules'] if 'T49QC' in x] for k in ['2026-05-31','2026-04-09']}
    id_sets['20260712']=[p.name[:-8] for p in sorted(originals.glob('*20260712*_SCL.tif'))]
    arrays={}
    fetched=[]
    def read_into(src,out,resample):
        if src.crs.to_epsg()!=32649: raise ValueError(src.crs)
        inside = rasterio.coords.disjoint_bounds(src.bounds,bounds)
        if inside: return
        win=from_bounds(*bounds,src.transform).round_offsets().round_lengths()
        a=src.read(1,window=win,boundless=True,fill_value=0)
        reproject(a,out,src_transform=src.window_transform(win),src_crs=src.crs,dst_transform=tr,dst_crs=src.crs,
                  src_nodata=0,dst_nodata=0,resampling=resample)
    def fetch(c,item,k,local=None):
        b=np.zeros((ny,nx),dtype=np.float32)
        with rasterio.open(local or asset(c,item,k)) as src:
            read_into(src,b,Resampling.nearest if k=='SCL' else Resampling.average)
        fetched.append(dict(collection=c,item=item,band=k,nonzero=int(np.count_nonzero(b))))
        return b
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='45',GDAL_HTTP_MAX_RETRY='2',
                      **({'GDAL_HTTP_PROXY':PROXY} if PROXY else {})):
        for d in ['20260627','20260704','20260716']:
            arrays[d+'_VV']=fetch('sentinel-1-rtc',radar['scenes'][d]['id'],'vv')
            print(d,'SAR',flush=True)
        for date,items in id_sets.items():
            bands=['B02','B03','B04','B08','SCL']
            if date=='20260712': bands+=['B11']
            outputs={k:np.zeros((ny,nx),dtype=np.float32) for k in bands}
            for item in items:
                p=originals/(item+'_SCL.tif')
                if not p.exists(): continue
                scl=fetch('sentinel-2-l2a',item,'SCL',local=p)
                take=(scl>0)&((outputs['SCL']==0)|np.isin(scl,[4,5,6]))
                if not take.any(): continue
                outputs['SCL'][take]=scl[take]
                for k in bands:
                    if k!='SCL':
                        b=fetch('sentinel-2-l2a',item,k)
                        outputs[k][take]=b[take]
            for k,a in outputs.items(): arrays[date+'_'+k]=a
            print(date,{k:int(np.count_nonzero(a)) for k,a in outputs.items()},flush=True)
    assert all(a.any() for a in arrays.values())
    path=HERE/'data'/'sentinel_corridor_20m.tif'
    with rasterio.open(path,'w',driver='GTiff',count=len(arrays),width=nx,height=ny,dtype='float32',
                       crs='EPSG:32649',transform=tr,compress='deflate') as dest:
        for i,(name,a) in enumerate(arrays.items(),1):
            dest.write(a,i);dest.set_band_description(i,name)
    (HERE/'data'/'sentinel_assets.json').write_text(json.dumps(fetched,indent=2))

if __name__=='__main__': main()
