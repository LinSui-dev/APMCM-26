"""Replay the trained weights and compare identically supported local candidate masks."""
import itertools
import json
import numpy as np
import rasterio
import torch
from scipy import ndimage as nd
from PIL import Image
from train_unet import UNetConcat,pool
from train_rank_model import OUT,HERE,table
from regional_checks import rows

def run_case(case,date):
    suffix='' if case=='hotspot' else '_'+case
    if date=='20260704':suffix+='_july04'
    source='chip' if case=='hotspot' else case
    with rasterio.open(HERE/f'data/hengzhou_{source}.tif') as ds: v=dict(zip(ds.descriptions,ds.read()));prof=ds.profile.copy()
    if not (OUT/f'local_transfer_masks{suffix}.tif').exists():
        return [dict(date=date,case=case,penalty=2,encoding='unobserved',support_km2=0,raw_km2=None,filtered_km2=None,change_km2=None,intersection_km2=None,jaccard=None)]
    with rasterio.open(OUT/f'local_transfer_masks{suffix}.tif') as ds:
        support,land,_,change=ds.read().astype(bool)
    ok=lambda t:np.isin(v['scl'+t],[4,5,6])&np.logical_and.reduce([v[b+t]>0 for b in ('red','green','blue','nir')])
    base=ok('20260409')|ok('20260531')
    post=v['vv20260716']
    if date=='20260704':
        with rasterio.open(HERE/f'data/vv_july04_{source}.tif') as ds:post=ds.read(1)
    valid=base&(post>0)&(v['vv20260627']>0)
    assert np.all(land<=nd.binary_erosion(valid,np.ones((5,5))))
    def stretch(a):
        lo,hi=np.percentile(a[valid],[2,98])
        out=np.clip((a-lo)/max(hi-lo,1e-8),0,1)
        out[~valid]=np.median(out[valid])
        return out
    rgbn=[stretch(np.where(ok('20260531'),v[b+'20260531'],v[b+'20260409'])) for b in ('red','green','blue','nir')]
    radar=stretch(10*np.log10(np.maximum(post,1e-10)))
    yy,xx=np.mgrid[-2:3,-2:3];disk=xx**2+yy**2<=4
    status=[];stack=[]
    for lam,ordering in itertools.product((0,2),('RGB_NIR','BGR_NIR','RGB_neutral')):
        state=torch.load(OUT/f'unet_lambda{lam}.pt',map_location='cpu',weights_only=True)
        model=UNetConcat();model.load_state_dict(state['state_dict']);model.eval()
        bands=list(rgbn)
        if ordering=='BGR_NIR':bands[:3]=bands[:3][::-1]
        if ordering=='RGB_neutral':bands[3]=np.full_like(bands[3],.5)
        a=pool(np.stack(bands+[radar])).astype(np.float32)
        with torch.no_grad(): score=model(torch.from_numpy(a[None])).sigmoid().numpy()[0,0]
        raw=np.repeat(np.repeat(score>state['cut'],8,0),8,1)&land
        lab,_=nd.label(nd.binary_opening(nd.binary_closing(raw,disk),disk)&land)
        keep=np.bincount(lab.ravel())>=25;keep[0]=False
        mask=keep[lab];stack.append(mask.astype('uint8'))
        u=(mask|change).sum(); inter=(mask&change).sum()
        status.append(dict(date=date,case=case,penalty=lam,encoding=ordering,support_km2=land.sum()*.0001,
                           raw_km2=raw.sum()*.0001,filtered_km2=mask.sum()*.0001,
                           change_km2=change.sum()*.0001,intersection_km2=inter*.0001,
                           jaccard=inter/u if u else None))
        if lam==2 and ordering=='RGB_NIR':
            cls=np.where(land,1,0);cls[mask]=2;cls[change]=3;cls[mask&change]=4
            palette=np.array([[205,206,208],[248,245,231],[65,105,167],[229,145,66],[0,123,95]],np.uint8)
            Image.fromarray(palette[cls]).resize((512,512),Image.Resampling.NEAREST).save(OUT/f'unet_overlap{suffix}.png')
    prof.update(count=len(stack),dtype='uint8',nodata=None)
    with rasterio.open(OUT/f'unet_chip_masks{suffix}.tif','w',**prof) as dst:
        dst.write(np.stack(stack))
        for i,r in enumerate(status,1):dst.set_band_description(i,f"lambda{r['penalty']}_{r['encoding']}")
    return status

def main():
    status=[r for date in ('20260704','20260716') for case in ('hotspot','centre','quarter') for r in run_case(case,date)]
    table(OUT/'unet_transfer.csv',status)
    base,new=[rows(OUT/f'unet_test_lambda{k}.csv') for k in (0,2)]
    assert [(r['id'],r['block']) for r in base]==[(r['id'],r['block']) for r in new]
    group={}
    for a,b in zip(base,new):
        diff=abs(float(b['pred_km2'])-float(b['ref_km2']))-abs(float(a['pred_km2'])-float(a['ref_km2']))
        group.setdefault(a['block'],[]).append(diff)
    blocks=list(group.values())
    boot=[np.mean(np.concatenate([blocks[i] for i in draw])) for draw in itertools.product(range(4),repeat=4)]
    obj=dict(grouped_MAE_difference_km2={k:np.mean(v) for k,v in group.items()},
             range_2_5_to_97_5_km2=np.quantile(boot,[.025,.975]).tolist(),transfer=status)
    (OUT/'unet_checks.json').write_text(json.dumps(obj,indent=2))
    print(json.dumps(obj,indent=2))
if __name__=='__main__': main()
