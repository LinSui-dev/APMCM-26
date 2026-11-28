"""Spatially held-out retrospective detectability of the published July 6 footprint."""
from pathlib import Path
import json
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
import rasterio
from event_reference import get_geometry
from calibrate_transfer import fit,unet_prob
HERE=Path(__file__).resolve().parent
def main():
    with rasterio.open(HERE/'data/sentinel_corridor_20m.tif') as ds:
        lon,lat=get_geometry(ds);meta=ds.profile
        d=dict(zip(ds.descriptions,ds.read()))
    with rasterio.open(HERE/'results/event_reference_masks.tif') as ds:
        common,r6,*_=ds.read().astype(bool)
    clear=lambda a:np.isin(a,[4,5,6])
    may=clear(d['20260531_SCL'])
    pre=np.where(may,d['20260531_SCL'],d['20260409_SCL'])
    rgbn=np.stack([np.where(may,d['20260531_'+k],d['20260409_'+k]) for k in ['B04','B03','B02','B08']])
    p4=d['20260704_VV'];p16=d['20260716_VV']
    valid=clear(pre)&np.all(rgbn>0,axis=0)&(p16>0)&(p4>0)
    ndwi=lambda a,b:(a-b)/np.maximum(a+b,1)
    water=(pre==6)|(ndwi(rgbn[1],rgbn[3])>0)
    cov=valid&clear(d['20260712_SCL'])&(d['20260712_B11']>0)
    support=common&cov&~water
    # A 200 m erosion left the western belt without enough positive area.
    # Retain three belts with 80 m erosion and check a 40 m erosion.
    q16=10*np.log10(p16.clip(1e-9))
    prediction,frozen_cut=unet_prob(rgbn,q16,valid)
    delta=10*np.log10(nd.uniform_filter(p16,3).clip(1e-9)/nd.uniform_filter(p4,3).clip(1e-9))
    mi=ndwi(d['20260712_B08'],d['20260712_B11'])
    wi=ndwi(d['20260712_B03'],d['20260712_B08'])
    dist=np.minimum(700,nd.distance_transform_edt(~water)*20)
    features=np.stack([delta,q16,mi,wi,dist],axis=-1)
    enhanced=np.concatenate([features,prediction[...,None]],axis=-1)
    methods=['VV change threshold','frozen Q2 U-Net','target calibration','target calibration + Q2 score']
    outputs=[]
    for buf in [4,2]:
        reference=nd.binary_erosion(r6,iterations=buf)
        negatives=~nd.binary_dilation(r6,iterations=buf)
        eligible=support&(reference|negatives)
        folds=[]
        masks=np.zeros((4,*eligible.shape),bool)
        # Geographic belts fixed by the map crop, never by score.
        edges=[109.25,109.29,109.33,109.369]
        for l,r in zip(edges[:-1],edges[1:]):
            test=eligible&(lon>=l)&(lon<r)
            train=eligible&((lon<l-.0025)|(lon>=r+.0025))
            if (reference&test).sum()<25 or (reference&train).sum()<25:
                raise ValueError('Insufficient positive support in longitude belt')
            zone=(lon>=l)&(lon<r)&support
            for j,(name,(p,threshold,w)) in enumerate(zip(methods,[(delta<=-3,-3,[]),(prediction>=frozen_cut,frozen_cut,[]),
                                                                   fit(features,reference,train),fit(enhanced,reference,train)])):
                masks[j,zone]=p[zone]
                tp=int((p&reference&test).sum());fp=int((p&~reference&test).sum());fn=int((~p&reference&test).sum())
                folds.append(dict(west=l,east=r,method=name,cut=float(threshold),tp=tp,fp=fp,fn=fn,
                                  union=tp+fp+fn,valid_km2=float(test.sum()*.0004),coef=w))
        summary=[]
        for name in methods:
            f=[row for row in folds if row['method']==name]
            tp,fp,fn,u=[sum(row[k] for row in f) for k in ('tp','fp','fn','union')]
            summary.append(dict(method=name,iou=tp/u,area_bias_km2=(fp-fn)*.0004,
                                reference_km2=(tp+fn)*.0004,area_mae_km2=float(np.mean([abs(row['fp']-row['fn'])*.0004 for row in f]))))
        outputs.append(dict(buffer_m=buf*20,eligible_km2=float(eligible.sum()*.0004),folds=folds,summary=summary))
        if buf!=4:continue
        meta.update(count=6,dtype='uint8',nodata=None)
        with rasterio.open(HERE/'results/retrospective_models.tif','w',**meta) as ds:
            for i,(name,p) in enumerate(zip(['eligible','reference_core']+methods,[eligible,reference&eligible,*masks]),1):
                ds.write(p.astype('uint8'),i);ds.set_band_description(i,name)
        pix=np.where(eligible[...,None],np.array([244,239,218]),np.array([218,218,221]))
        pix[eligible&reference]=(80,68,149)
        pv=[pix]
        for p in masks[[0,2,3]]:
            c=pix.copy();c[eligible&p]=(223,134,48);c[eligible&p&reference]=(25,123,91)
            pv.append(c)
        rr,cc=np.where(common)
        canvas=Image.new('RGB',(1240,171),'white');dr=ImageDraw.Draw(canvas)
        for i,(a,name) in enumerate(zip(pv,['6 July reference core','16 July VV rule','Calibrated context','Calibrated context + Q2'])):
            im=Image.fromarray(a[rr.min():rr.max()+1,cc.min():cc.max()+1].astype('uint8'))
            im.thumbnail((307,150));canvas.paste(im,(i*310,20));dr.text((i*310+4,2),name,fill='black')
        canvas.save(HERE/'results/retrospective_transfer.png')
    (HERE/'results/retrospective_transfer.json').write_text(json.dumps(outputs,indent=2))
    print(json.dumps([dict(buffer=x['buffer_m'],summary=x['summary']) for x in outputs],indent=2))
if __name__=='__main__':main()
