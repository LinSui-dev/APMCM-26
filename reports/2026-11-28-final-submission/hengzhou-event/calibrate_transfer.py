"""Test local calibration of the frozen Q2 model against public event masks."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw
import rasterio
from scipy import ndimage as nd
from scipy.optimize import minimize
from scipy.special import expit
import torch
from event_reference import get_geometry

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
EVIDENCE=REPO/'reports/2026-11-28-paper-evidence'
sys.path.insert(0,str(EVIDENCE))
from train_unet import UNetConcat

def clipped(a,valid):
    low,high=np.quantile(a[valid],[.02,.98])
    out=np.clip((a-low)/max(high-low,1e-6),0,1)
    return np.where(valid,out,np.median(out[valid]))

def unet_prob(rgbn,air,valid):
    torch.set_num_threads(3)
    cp=torch.load(EVIDENCE/'results/unet_lambda2.pt',map_location='cpu',weights_only=True)
    model=UNetConcat();model.load_state_dict(cp['state_dict']);model.eval()
    H,W=air.shape
    s=np.zeros((H,W)); mass=np.zeros_like(s)
    weight=(.15+np.hanning(128))[:,None]*(.15+np.hanning(128))[None,:]
    for r in list(range(0,H-128,64))+[H-128]:
        for c in list(range(0,W-128,64))+[W-128]:
            idx=np.s_[r:r+128,c:c+128]
            ok=valid[idx]
            if ok.mean()<.20:continue
            a=np.stack([clipped(v[idx],ok) for v in (*rgbn,air)])
            a=a.reshape(5,32,4,32,4).mean(axis=(2,4)).astype(np.float32)
            with torch.inference_mode():
                p=model(torch.from_numpy(a[None])).sigmoid().numpy()[0,0]
            s[idx]+=weight*np.repeat(np.repeat(p,4,0),4,1)
            mass[idx]+=weight
    return s/np.maximum(mass,1e-9),cp['cut']

def fit(features,label,tr):
    x=features[tr];y=label[tr].astype(float)
    mu=x.mean(0);std=x.std(0).clip(1e-6)
    x=(x-mu)/std
    x=np.column_stack([np.ones(len(x)),x])
    n=len(y)
    def objective(w):
        z=x@w
        r=expit(z)-y
        cost=np.mean(np.logaddexp(0,z)-y*z)+.004*(w[1:]**2).sum()
        grad=(x.T@r)/n+np.r_[0,.008*w[1:]]
        return cost,grad
    result=minimize(objective,np.zeros(x.shape[-1]),method='L-BFGS-B',jac=True)
    assert result.success,result.message
    w=result.x
    prob=expit(w[0]+((features-mu)/std)@w[1:])
    vals=np.arange(.05,.96,.025)
    scores=[]
    for cut in vals:
        p=prob[tr]>=cut
        iou=np.count_nonzero(p&y.astype(bool))/np.count_nonzero(p|y.astype(bool))
        scores.append((iou,abs(p.mean()-y.mean()),cut))
    max_i=max(a[0] for a in scores)
    cut=min((a for a in scores if a[0]>=max_i-.01),key=lambda a:(a[1],-a[0]))[2]
    return prob>=cut,cut,w.tolist()

def main():
    align=json.loads((HERE/'results/air_registration.json').read_text())
    if max(align['extent_disagreement_m'])>250 or min(x['test'][1] for x in align['results'][:2])<.08:
        print('Registration gate failed. AIRSAT model quantitative validation skipped.')
        return
    with rasterio.open(HERE/'data/sentinel_corridor_20m.tif') as ds:
        lon,lat=get_geometry(ds);meta=ds.profile
        d=dict(zip(ds.descriptions,ds.read()))
    with rasterio.open(HERE/'results/event_reference_masks.tif') as ds:
        common,r6,ra,rb,_,_,_=ds.read().astype(bool)
    a=np.load(HERE/'results/aligned_air.npz')
    air=a['air'];coverage=a['valid']
    clear=lambda z:np.isin(z,[4,5,6])
    may=clear(d['20260531_SCL']);april=clear(d['20260409_SCL'])
    bas=np.where(may,d['20260531_SCL'],d['20260409_SCL'])
    rgbn=np.stack([np.where(may,d['20260531_'+k],d['20260409_'+k]) for k in ['B04','B03','B02','B08']])
    u_ok=(may|april)&coverage&np.all(rgbn>0,axis=0)
    score,old_cut=unet_prob(rgbn,air,u_ok)
    pwater=(bas==6)|(rgbn[1]>rgbn[3])
    support=common&u_ok&~pwater
    # A pixel is positively/negatively labelled only where both published
    # sensors agree. Exclude a 60 m boundary zone before computing metrics.
    core=nd.binary_erosion(ra&rb,iterations=3)
    background=~nd.binary_dilation(ra|rb,iterations=3)
    y=core; eligible=support&(core|background)
    s=clipped(air,u_ok)
    mean=nd.uniform_filter(s,5)
    dev=np.sqrt(np.maximum(0,nd.uniform_filter(s*s,5)-mean*mean))
    dist=np.minimum(nd.distance_transform_edt(~pwater)*20,500)
    baseline=np.stack([s,mean,dev,dist],-1)
    fused=np.concatenate([baseline,score[...,None]],-1)
    tmp=[]
    maps=[np.zeros_like(y) for _ in range(3)]
    breaks=[109.25,109.291,109.33,109.369]
    for i,(l,r) in enumerate(zip(breaks[:-1],breaks[1:])):
        test=eligible&(lon>=l)&(lon<r)
        train=eligible&((lon<l-.0025)|(lon>=r+.0025))
        assert y[test].sum()>10 and test.sum()>y[test].sum() and y[train].sum()>50
        outputs=[(score>old_cut,old_cut,[]),fit(baseline,y,train),fit(fused,y,train)]
        for j,(name,(p,t,w)) in enumerate(zip(['direct Q2','SAR/context calibration','Q2 + SAR/context calibration'],outputs)):
            zone=(lon>=l)&(lon<r)&support
            maps[j][zone]=p[zone]
            tp=(p&y&test).sum();fp=(p&~y&test).sum();fn=(~p&y&test).sum()
            tmp.append(dict(block=i+1,method=name,cut=float(t),test_km2=test.sum()*.0004,
                            tp=int(tp),fp=int(fp),fn=int(fn),ref_km2=(tp+fn)*.0004,
                            pred_km2=(tp+fp)*.0004,iou=float(tp/(tp+fp+fn)),coef=w))
    aggregate=[]
    for name in ['direct Q2','SAR/context calibration','Q2 + SAR/context calibration']:
        m=[r for r in tmp if r['method']==name];tp,fp,fn=[sum(r[k] for r in m) for k in ('tp','fp','fn')]
        aggregate.append(dict(method=name,iou=tp/(tp+fp+fn),
                              mae_km2=float(np.mean([abs(r['pred_km2']-r['ref_km2']) for r in m])),
                              signed_area_error_km2=(fp-fn)*.0004,reference_km2=(tp+fn)*.0004))
    meta.update(count=6,dtype='uint8',nodata=None)
    with rasterio.open(HERE/'results/event_transfer_masks.tif','w',**meta) as ds:
        for i,(name,p) in enumerate(zip(['eligible','consensus_positive_core','common_observed_land',
                                        'direct','sar_fit','unet_plus_sar_fit'],[eligible,core&eligible,support]+maps),1):
            ds.write(p.astype('uint8'),i);ds.set_band_description(i,name)
    resolution=eligible.sum()*.0004
    info=dict(folds=tmp,summary=aggregate,clear_land_km2=float(support.sum()*.0004),eligible_km2=float(resolution))
    (HERE/'results/calibration.json').write_text(json.dumps(info,indent=2))
    pix=np.where(eligible[...,None],np.array([242,235,214]),np.array([214,215,216]))
    pix[(eligible&core)]=(82,72,154)
    pv=[pix]
    for p in maps:
        c=pix.copy();c[eligible&p]=(235,149,53);c[eligible&p&core]=(25,134,103);pv.append(c)
    rr,cc=np.where(support)
    panels=Image.new('RGB',(1280,192),'white')
    draw=ImageDraw.Draw(panels)
    for j,(a,name) in enumerate(zip(pv,['Two-map reference core','Direct Q2','SAR and context','Q2 plus SAR and context'])):
        im=Image.fromarray(a[rr.min():rr.max()+1,cc.min():cc.max()+1].astype('uint8'))
        im.thumbnail((312,166));panels.paste(im,(320*j,21));draw.text((320*j+7,2),name,fill='black')
    panels.save(HERE/'results/heldout_transfer.png')
    print(json.dumps(info,indent=2))
if __name__=='__main__':main()
