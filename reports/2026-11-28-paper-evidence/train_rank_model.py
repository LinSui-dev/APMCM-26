"""A CPU-reproducible matched experiment using observable optical/SAR ranks."""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE/'results'
sys.path.insert(0,str(REPO/'p1-unet-fusion'/'unet_fusion'))
from georef import parse_georef_pil, row_areas_m2

BINS = 8
K = BINS**3

def rank_bins(a, valid):
    values = a[valid]
    cuts = np.quantile(values,np.arange(1,BINS)/BINS)
    return np.searchsorted(cuts,a,side='left')

def feature_codes(green, power, valid):
    # Ranks absorb monotone DN transforms. Smoothing the radar rank also
    # avoids assuming that averaging digital numbers equals averaging power.
    g = rank_bins(green,valid)
    r = rank_bins(power,valid)
    n = uniform_filter((r*valid).astype(float),5,mode='reflect')
    mass = uniform_filter(valid.astype(float),5,mode='reflect')
    context = np.floor(n/np.maximum(mass,1e-12)+0.5).clip(0,BINS-1).astype(int)
    return (g*BINS+r)*BINS+context

def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def load_data(root,tiles):
    archives = {}
    for path in root.glob('Problem A Dataset */Dataset/*.zip'):
        z=ZipFile(path)
        idx={int(re.search(r'(\d+)\.tif$',n,re.I)[1]):n for n in z.namelist() if n.lower().endswith('.tif')}
        archives[path.name.split()[0]]=(z,idx)
    def fetch(key,i):
        z,idx=archives[key]
        b=z.read(idx[i])
        with Image.open(io.BytesIO(b)) as im:
            a=np.array(im)
        return a,b
    n,h,w,ref,ref_frac=[],[],[],[],[]
    for t in tiles:
        i=int(t['id'])
        green=fetch('pre-disaster',i)[0][:,:,1]
        radar,rb=fetch('post-disaster',i)
        mask,mb=fetch('label',i)
        pos=mask>0
        code=feature_codes(green,radar,np.ones_like(pos))
        ws=row_areas_m2(parse_georef_pil(rb))[:,None]*1e-6
        wy=row_areas_m2(parse_georef_pil(mb))[:,None]*1e-6
        n.append(np.bincount(code.ravel(),minlength=K))
        h.append(np.bincount(code[pos],minlength=K))
        w.append(np.bincount(code.ravel(),weights=np.broadcast_to(ws,pos.shape).ravel(),minlength=K))
        ref.append(float((pos*wy).sum()))
        ref_frac.append(ref[-1]/(wy.sum()*pos.shape[1]))
    for z,_ in archives.values(): z.close()
    return [np.asarray(a,dtype=float) for a in (n,h,w,ref,ref_frac)]

def main(root):
    with next((REPO/'p1-sar-baseline/outputs').glob('run_20261126_180431/split/spatial_split.csv')).open() as f:
        tiles=list(csv.DictReader(f))
    tr,va,te=[np.array([r['split']==s for r in tiles]) for s in ('train','val','test')]
    assert [x.sum() for x in (tr,va,te)]==[684,160,156]
    assert all(len({r['split'] for r in tiles if r['block_id']==b})==1 for b in {r['block_id'] for r in tiles})
    n,h,w,ref,rf=load_data(root,tiles)
    assert np.all(n.sum(axis=1)==65536) and abs(ref[te].sum()-175.072)<.002
    freq=n[tr]/65536; hit=h[tr]/65536; p=rf[tr]; frac=w[tr]/w[tr].sum(axis=1)[:,None]
    log=[]
    for lam in (0,2):
        def loss(z):
            q=expit(z)
            bce=np.mean(freq,axis=0)@np.logaddexp(0,z)-np.mean(hit,axis=0)@z
            den=freq@q+hit.sum(axis=1)+1/65536
            num=2*(hit@q)+1/65536
            d=frac@q-p
            hub=np.where(abs(d)<.025,d*d/.05,abs(d)-.0125)
            l=bce+np.mean(1-num/den)+lam*hub.mean()+1e-5*np.mean(z*z)
            grad=(freq.mean(axis=0)*q-hit.mean(axis=0) +
                  q*(1-q)*(freq.T@(num/den**2)-2*(hit.T@(1/den))+lam*frac.T@np.clip(d/.025,-1,1))/len(p)
                  +2e-5*z/K)
            return float(l),grad
        res=minimize(loss,np.zeros(K),jac=True,method='L-BFGS-B',options={'maxiter':400,'gtol':1e-7,'ftol':1e-11})
        q=expit(res.x)
        def metrics(sel,cut):
            pred=q>cut
            inter=h[sel]@pred
            detected=n[sel]@pred
            union=detected+h[sel].sum(axis=1)-inter
            err=w[sel]@pred-ref[sel]
            return dict(iou=float(inter.sum()/union.sum()),mae_km2=float(abs(err).mean()),bias_km2=float(err.sum()))
        sweep=[dict(cut=round(.1+k*.025,3),**metrics(va,round(.1+k*.025,3))) for k in range(33)]
        best=max(r['iou'] for r in sweep)
        cut=min((r for r in sweep if r['iou']>=best-.005),key=lambda r:(r['mae_km2'],-r['iou'],r['cut']))['cut']
        table(OUT/f'rank_val_lambda{lam}.csv',sweep)
        pred=q>cut
        np.savez_compressed(OUT/f'rank_lambda{lam}.npz',logits=res.x,cut=cut)
        rows=[]
        for i in np.flatnonzero(te):
            tp=int(h[i]@pred);total=int(n[i]@pred);truth=int(h[i].sum())
            rows.append(dict(id=tiles[i]['id'],block=tiles[i]['block_id'],tp=tp,fp=total-tp,fn=truth-tp,
                             pred_km2=float(w[i]@pred),ref_km2=float(ref[i])))
        table(OUT/f'rank_test_lambda{lam}.csv',rows)
        log.append(dict(penalty=lam,cut=cut,iterations=int(res.nit),stop=str(res.message),objective=float(res.fun),
                        val=metrics(va,cut),test=metrics(te,cut)))
    (OUT/'rank_fit.json').write_text(json.dumps(log,indent=2))
    print(json.dumps(log,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data_parent',type=Path)
    main(parser.parse_args().data_parent)
