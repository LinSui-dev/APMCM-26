"""Register the preview using pre-event reservoir cores, outside the scored corridor."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import rasterio
from scipy import ndimage as nd
from scipy.optimize import differential_evolution

HERE=Path(__file__).resolve().parent
def main():
    with rasterio.open(HERE/'data/sentinel_corridor_20m.tif') as ds:
        d=dict(zip(ds.descriptions,ds.read()))
    a=np.asarray(Image.open(HERE/'data/AIRSAT05_preview.png').convert('RGB')).astype(float)
    rgb=(a.max(2)-a.min(2))<12
    good=nd.binary_erosion((a.mean(2)>5)&rgb,iterations=2).astype(np.uint8)
    a=nd.gaussian_filter(a.mean(2),1.1)
    yy,xx=np.mgrid[0:770,0:1000]
    s=10*np.log10(d['20260704_VV'].clip(1e-9))
    scl=d['20260409_SCL']
    w=(s<-15)&(scl==6)
    distance=nd.distance_transform_edt(~w)
    reservoir=[(xx>203)&(xx<435)&(yy>140)&(yy<353),(xx>610)&(xx<705)&(yy>195)&(yy<328)]
    def coords(p,x,y):
        ox,oy,sx,sy,ang=p
        X=(x-ox)/sx;Y=(y-oy)/sy
        return [1780+np.sin(ang)*X+np.cos(ang)*Y,1040+np.cos(ang)*X-np.sin(ang)*Y]
    def score(p,flag):
        g=flag&((xx%2)==0)&((yy%2)==0)&((distance<1)|(distance>=3))
        dst=coords(p,xx[g],yy[g])
        ok=nd.map_coordinates(good,dst,order=0).astype(bool)
        vals=nd.map_coordinates(a,dst,order=1)
        wt=w[g]&ok;land=(distance[g]>=3)&ok
        if wt.sum()<30 or land.sum()<30:return -1,0,0
        pool=vals[land];quantile=np.interp(vals[wt],np.sort(pool),np.linspace(0,1,len(pool)))
        hit=float(np.mean(quantile<.20))
        return float(1-quantile.mean()),hit,float(np.mean(ok))
    # Fit one map transform to both reservoirs. The same-time check uses
    # only a southern corridor below the anchor locations.
    bounds=[(323,391),(272,366),(.55,.75),(.55,.75),(.08,.36)]
    reg=[]
    for tag,ii in [('west',[0]),('east',[1]),('both',[0,1])]:
        masks=[reservoir[i] for i in ii]
        fit=differential_evolution(lambda p:-np.mean([score(p,f)[0] for f in masks]),bounds,
                                   seed=54,popsize=12,maxiter=90,tol=.0006)
        reg.append(dict(group=tag,params=fit.x.tolist(),scores=[score(fit.x,f) for f in reservoir]))
        print(reg[-1],flush=True)
    p=reg[-1]['params']
    xy=coords(p,xx,yy)
    warp=nd.map_coordinates(a,xy,order=1)
    coverage=nd.map_coordinates(good,xy,order=0).astype(bool)
    a0=coords(p,np.array([350,500,650,750]),np.array([420,490,515,530]))
    disagreement=[]
    for row in reg[:2]:
        a1=coords(row['params'],np.array([350,500,650,750]),np.array([420,490,515,530]))
        disagreement.append(float(np.sqrt(((np.asarray(a1)-a0)**2).sum(0)).max()*np.mean(p[2:4])*20))
    def vis(x):
        lo,hi=np.quantile(x,[.02,.98]);return np.uint8(np.clip((x-lo)/(hi-lo)*255,0,255))
    Image.fromarray(np.vstack([vis(s),vis(warp)])).save(HERE/'results'/'anchor_alignment.png')
    np.savez_compressed(HERE/'results'/'reservoir_alignment.npz',air=warp,valid=coverage,params=p)
    record=dict(fits=reg,extent_disagreement_m=disagreement)
    (HERE/'results/'/'reservoir_registration.json').write_text(json.dumps(record,indent=2))
    print(record,flush=True)
if __name__=='__main__':main()
