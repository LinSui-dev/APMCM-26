"""Paired area-loss U-Nets; 32x32 area-pooled inputs and fractional supervision."""
import argparse
import copy
import csv
import io
import json
import re
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from train_rank_model import OUT, REPO, table
from georef import row_areas_m2,parse_georef_pil
from models import UNetConcat

def pool(x):
    return x.reshape(*x.shape[:-2],32,8,32,8).mean(axis=(-1,-3))
def data(root):
    path=REPO/'p1-sar-baseline/outputs/run_20261126_180431/split/spatial_split.csv'
    with path.open() as f: rows=list(csv.DictReader(f))
    files={}
    for p in root.glob('Problem A Dataset */Dataset/*.zip'):
        z=ZipFile(p); files[p.name.split()[0]]=(z,{int(re.search(r'(\d+)\.tif$',s,re.I)[1]):s for s in z.namelist() if s.lower().endswith('.tif')})
    def read(key,i):
        z,idx=files[key];b=z.read(idx[i])
        with Image.open(io.BytesIO(b)) as im: return np.asarray(im),b
    inputs=[];labels=[];areas=[];refs=[];fractions=[]
    for t in rows:
        i=int(t['id']);opt=read('pre-disaster',i)[0];sar,sb=read('post-disaster',i);lab,lb=read('label',i)
        assert opt.shape==(256,256,4)
        inputs.append(pool(np.concatenate([opt.transpose(2,0,1),sar[None]]))/255)
        mask=lab>0
        labels.append(pool(mask)[None])
        sw=np.broadcast_to(row_areas_m2(parse_georef_pil(sb))[:,None],mask.shape)*1e-6
        yw=np.broadcast_to(row_areas_m2(parse_georef_pil(lb))[:,None],mask.shape)*1e-6
        areas.append((pool(sw)*64)[None])
        refs.append(float(yw[mask].sum()));fractions.append(refs[-1]/yw.sum())
    for z,_ in files.values():z.close()
    return rows,*[torch.tensor(np.array(a),dtype=torch.float32) for a in [inputs,labels,areas,refs,fractions]]
def main(root):
    torch.set_num_threads(3)
    rows,x,y,weights,ref,truth=data(root)
    tri,vai,tei=[np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ('train','val','test')]
    assert list(map(len,[tri,vai,tei]))==[684,160,156] and abs(float(ref[tei].sum())-175.072)<.002
    summaries=[]
    for lam in (0,2):
        torch.manual_seed(42);rng=np.random.default_rng(42)
        model=UNetConcat().to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        epochs=55;sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
        def predict(ids):
            model.eval()
            with torch.inference_mode():
                return torch.cat([torch.sigmoid(model(x[idx].contiguous(memory_format=torch.channels_last))) for idx in np.array_split(ids,max(1,int(np.ceil(len(ids)/24))))])
        def values(ids,scores,cut):
            pred=(scores>cut).float()
            tp=(pred*y[ids]).sum((1,2,3))*64
            fp=pred.sum((1,2,3))*64-tp;fn=y[ids].sum((1,2,3))*64-tp
            a=(pred*weights[ids]).sum((1,2,3))
            return tp,fp,fn,a
        def evaluate(ids,scores,cut):
            tp,fp,fn,a=values(ids,scores,cut)
            return dict(iou=float(tp.sum()/(tp+fp+fn).sum()),mae_km2=float((a-ref[ids]).abs().mean()),bias_km2=float((a-ref[ids]).sum()))
        best=-1;history=[]
        for ep in range(1,epochs+1):
            start=time.monotonic();model.train();losses=[]
            for ids in rng.permutation(tri).reshape(-1,12):
                inputs=x[ids];label=y[ids];w=weights[ids]
                k=int(rng.integers(4));flip=bool(rng.integers(2))
                def aug(a):
                    a=torch.rot90(a,k,(-1,-2))
                    return torch.flip(a,[-1]) if flip else a
                inputs,label,w=map(aug,(inputs,label,w))
                opt.zero_grad(set_to_none=True)
                z=model(inputs.contiguous(memory_format=torch.channels_last));p=z.sigmoid()
                total=lambda a:a.sum(dim=(1,2,3))
                dice=1-((2*total(p*label)+1/64)/(total(p+label)+1/64)).mean()
                fraction=total(p*w)/total(w)
                loss=F.binary_cross_entropy_with_logits(z,label)+dice+lam*F.smooth_l1_loss(fraction,truth[ids],beta=.025)
                loss.backward();opt.step();losses.append(loss.detach().item())
            val=evaluate(vai,predict(vai),.5)
            history.append(dict(epoch=ep,lr=sch.get_last_lr()[0],loss=float(np.mean(losses)),val_iou=val['iou'],val_mae_km2=val['mae_km2']))
            sch.step()
            if val['iou']>best:
                best=val['iou'];bestep=ep;best_state=copy.deepcopy(model.state_dict())
            table(OUT/f'unet_history_lambda{lam}.csv',history)
            if ep in (1,10,25,40,55):print('lambda',lam,'epoch',ep,'seconds',round(time.monotonic()-start,1),flush=True)
        model.load_state_dict(best_state)
        scores=predict(vai)
        sweep=[dict(cut=round(.1+k*.025,3),**evaluate(vai,scores,round(.1+k*.025,3))) for k in range(33)]
        top=max(r['iou'] for r in sweep)
        chosen=min((r for r in sweep if r['iou']>=top-.005),key=lambda r:(r['mae_km2'],-r['iou'],r['cut']))
        cut=chosen['cut']
        table(OUT/f'unet_val_lambda{lam}.csv',sweep)
        torch.save(dict(state_dict=best_state,cut=cut,epoch=bestep),OUT/f'unet_lambda{lam}.pt')
        scores=predict(tei);tp,fp,fn,areas=values(tei,scores,cut)
        performances=[dict(id=rows[id]['id'],block=rows[id]['block_id'],tp=int(tp[i]),fp=int(fp[i]),fn=int(fn[i]),
                           pred_km2=float(areas[i]),ref_km2=float(ref[id])) for i,id in enumerate(tei)]
        table(OUT/f'unet_test_lambda{lam}.csv',performances)
        summaries.append(dict(penalty=lam,epoch=bestep,cut=cut,parameters=sum(p.numel() for p in model.parameters()),val=chosen,test=evaluate(tei,scores,cut)))
        (OUT/'unet_fit.json').write_text(json.dumps(summaries,indent=2))
        print(summaries[-1],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data_parent',type=Path);main(parser.parse_args().data_parent)
