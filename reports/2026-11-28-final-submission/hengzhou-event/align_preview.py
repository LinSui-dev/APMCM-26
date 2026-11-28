"""Estimate a display-image transform from stable northern terrain; validate by split."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import rasterio
from scipy import ndimage as nd
from scipy.optimize import differential_evolution

HERE=Path(__file__).resolve().parent
def main():
    with rasterio.open(HERE/'data'/'sentinel_corridor_20m.tif') as ds:
        s=10*np.log10(ds.read(2).clip(1e-9))
    a=np.asarray(Image.open(HERE/'data'/'AIRSAT05_preview.png').convert('RGB')).astype(float)
    rgb=(a.max(2)-a.min(2))<12
    good=nd.binary_erosion((a.mean(2)>5)&rgb,iterations=2)
    a=nd.gaussian_filter(a.mean(2),1.5)
    rr,cc=np.mgrid[0:s.shape[0],0:s.shape[1]]
    # Exclude the downstream floodplain. Each control fold uses opposite
    # east/west parts of the mountainous calibration strip.
    keep=(rr>73)&(rr<332)&(cc>78)&(cc<875)&((cc%4)==1)&((rr%4)==1)
    v=nd.gaussian_filter(s,1.3)
    hs=nd.gaussian_filter(s,1.4)-nd.gaussian_filter(s,6)
    hp=nd.gaussian_filter(a,1)-nd.gaussian_filter(a,4.3)
    href=nd.gaussian_filter(abs(hs),3)
    hsrc=nd.gaussian_filter(abs(hp),3)
    def coordinates(par,x,y):
        ox,oy,sx,sy,ang=par
        xx=(x-ox)/sx
        yy=(y-oy)/sy
        return [1780+np.sin(ang)*xx+np.cos(ang)*yy,1040+np.cos(ang)*xx-np.sin(ang)*yy]
    def stats(par,mask):
        coords=coordinates(par,cc[mask],rr[mask])
        w=nd.map_coordinates(good.astype(np.uint8),coords,order=0).astype(bool)
        av=nd.map_coordinates(a,coords,order=1)[w];sv=v[mask][w]
        t=nd.map_coordinates(hsrc,coords,order=1)[w];r=href[mask][w]
        if w.mean()<.68:return -2,0,0
        qs=np.quantile(sv,np.arange(1,12)/12);qa=np.quantile(av,np.arange(1,12)/12)
        p=np.bincount(12*np.searchsorted(qs,sv)+np.searchsorted(qa,av),minlength=144).reshape(12,12)/len(sv)
        exp=p.sum(1)[:,None]*p.sum(0)[None,:]; ix=p>0
        mi=(p[ix]*np.log(p[ix]/exp[ix])).sum()
        cor=np.corrcoef(r,t)[0,1]
        return mi+.18*max(cor,0),mi,cor
    logs=[]
    bounds=[(290,409),(240,365),(.49,.78),(.49,.78),(-.13,.13)]
    params=[]
    for label,train,test in [('west',keep&(cc<465),keep&(cc>=465)),('east',keep&(cc>=465),keep&(cc<465)),
                             ('combined',keep,keep)]:
        model=differential_evolution(lambda p:-stats(p,train)[0],bounds,seed=51,popsize=12,maxiter=90,tol=.007,polish=False)
        logs.append(dict(group=label,params=model.x.tolist(),train=stats(model.x,train),test=stats(model.x,test)))
        params.append(model.x)
        print(logs[-1],flush=True)
    disagreements=[]
    for p in params[:2]:
        aa=np.asarray(coordinates(p,np.array([240,420,630,810]),np.array([450,450,500,500])))
        bb=np.asarray(coordinates(params[2],np.array([240,420,630,810]),np.array([450,450,500,500])))
        disagreements.append(np.sqrt(np.sum((aa-bb)**2,axis=0)).max()*np.mean(p[2:4])*20)
    print('max ground disagreement m',disagreements,flush=True)
    xy=coordinates(params[2],cc,rr)
    warp=nd.map_coordinates(a,xy,order=1)
    coverage=nd.map_coordinates(good.astype(np.uint8),xy,order=0).astype(bool)
    def vis(z):
        lo,hi=np.quantile(z,[.02,.98]);return np.uint8(np.clip((z-lo)/(hi-lo)*255,0,255))
    Image.fromarray(np.hstack([vis(s),vis(warp)])).save(HERE/'results'/'aligned_air_check.png')
    np.savez_compressed(HERE/'results'/'aligned_air.npz',air=warp,valid=coverage,params=params[2])
    (HERE/'results'/'air_registration.json').write_text(json.dumps(dict(results=logs,extent_disagreement_m=disagreements),indent=2))
if __name__=='__main__':main()
