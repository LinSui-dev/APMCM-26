"""Measure optical water transitions and blockwise residual wetness."""
from pathlib import Path
import csv,json
import numpy as np
import rasterio
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent
def main():
    with rasterio.open(HERE/'data/sentinel_corridor_20m.tif') as ds:
        prof=ds.profile.copy();v=dict(zip(ds.descriptions,ds.read()))
    with rasterio.open(HERE/'results/event_reference_masks.tif') as ds:
        common,r6,r7a,r7b,_,_,_=ds.read().astype(bool)
    pre0=v['20260409_SCL'];pre1=v['20260531_SCL'];post=v['20260712_SCL']
    clear=lambda a:np.isin(a,[4,5,6])
    may=clear(pre1)
    pre=np.where(may,pre1,pre0)
    idx=lambda g,n:(g-n)/np.maximum(g+n,1)
    band=lambda b:np.where(may,v['20260531_'+b],v['20260409_'+b])
    pre_ndwi=idx(band('B03'),band('B08'))
    post_ndwi=idx(v['20260712_B03'],v['20260712_B08'])
    mndwi=idx(v['20260712_B03'],v['20260712_B11'])
    ndmi=idx(v['20260712_B08'],v['20260712_B11'])
    pre_ndvi=idx(band('B08'),band('B04'))
    valid=common&clear(pre)&clear(post)&(v['20260712_B11']>0)&(band('B08')>0)
    nz=lambda x:float(x.sum()*.0004)
    checks=[]
    mask_at_zero=None
    for threshold in [-.05,0,.05]:
        b=valid&((pre==6)|(pre_ndwi>=threshold))
        w=valid&((post==6)|(post_ndwi>=threshold))
        gain=w&~b
        rec=b&~w
        checks.append(dict(cutoff=threshold,valid_km2=nz(valid),baseline_water_km2=nz(b),
                           classified_water_km2=nz(w),new_km2=nz(gain),loss_km2=nz(rec),
                           net_km2=nz(gain)-nz(rec),new_pct=100*gain.sum()/valid.sum(),
                           new_inside_july6_km2=nz(gain&r6),new_inside_july7_union_km2=nz(gain&(r7a|r7b))))
        if threshold==0: mask_at_zero=gain
    assert mask_at_zero is not None
    dry=valid&(pre!=6)&(pre_ndwi<0)&(post_ndwi<0)&(post!=6)
    # Pair 500 m block medians using July 6 map cores vs outside all event
    # candidates. Matching uses geography, pre-event vegetation and distance
    # to baseline water. No July 12 value enters matching.
    rr,cc=np.mgrid[0:valid.shape[0],0:valid.shape[1]]
    distance=nd.distance_transform_edt(~((pre==6)|(pre_ndwi>=0)))*20
    pos=dry&nd.binary_erosion(r6,iterations=3)
    neg=dry&~nd.binary_dilation(r6|r7a|r7b,iterations=6)
    p,q=[],[]
    for r in range(0,valid.shape[0]-24,25):
        for c in range(0,valid.shape[1]-24,25):
            s=np.s_[r:r+25,c:c+25]
            for use,ls in [(pos,p),(neg,q)]:
                picked=use[s]
                if picked.sum()>=125:
                    ls.append([r,c,float(np.median(pre_ndvi[s][picked])),float(np.median(distance[s][picked])),
                               float(np.median(ndmi[s][picked])),int(picked.sum())])
    p=np.array(p);q=np.array(q)
    assert p.ndim==q.ndim==2
    scale=np.array([100,100,.1,300])
    tree=cKDTree(q[:,:4]/scale)
    d,ii=tree.query(p[:,:4]/scale)
    pairs=[]
    for i,j in enumerate(ii):
        if d[i]>2.5 or np.hypot(*(p[i,:2]-q[j,:2]))>100: continue
        pairs.append(dict(pos_row=int(p[i,0]),pos_col=int(p[i,1]),control_row=int(q[j,0]),control_col=int(q[j,1]),
                          inside_ndmi=p[i,4],outside_ndmi=q[j,4],diff_ndmi=p[i,4]-q[j,4],match_distance=d[i]))
    with (HERE/'results/wetness_pairs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=pairs[0]);writer.writeheader();writer.writerows(pairs)
    delta=np.array([k['diff_ndmi'] for k in pairs])
    result=dict(optical=checks,positive_blocks=len(p),control_blocks=len(q),
                pairs=len(pairs),unique_controls=len(set((k['control_row'],k['control_col']) for k in pairs)),
                median_ndmi_diff=float(np.median(delta)),p25_p75=np.quantile(delta,[.25,.75]).tolist(),
                positive_pairs=int((delta>0).sum()),alternative_index_positive_km2=nz(valid&(mndwi>0)&(pre!=6)&(pre_ndwi<0)))
    prof.update(count=4,dtype='float32',nodata=None)
    with rasterio.open(HERE/'results/optical_wetness.tif','w',**prof) as dst:
        for i,(n,a) in enumerate(zip(['clear_support','NDWI','MNDWI','NDMI'],[valid,post_ndwi,mndwi,ndmi]),1):
            dst.write(np.where(valid,a,-99).astype('float32'),i);dst.set_band_description(i,n)
    (HERE/'results/optical_checks.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
