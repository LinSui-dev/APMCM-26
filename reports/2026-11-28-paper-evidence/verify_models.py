"""Reload the saved checkpoints and independently reproduce test area, overlap and grades."""
import argparse
import json
import numpy as np
import torch
from train_unet import data,UNetConcat,OUT
from regional_checks import rows
from pathlib import Path

def main(root):
    torch.set_num_threads(3)
    tiles,x,y,w,ref,true_fraction=data(root)
    idx=np.array([i for i,r in enumerate(tiles) if r['split']=='test'])
    assert len(idx)==156
    real=ref[idx].numpy();frac=true_fraction[idx].numpy()
    cuts=np.array([3.214956,17.820838,78.915276])/100
    gt_grade=np.searchsorted(cuts,frac,side='right')
    labs=(y[idx,0].numpy()*64).astype('int64')
    sparse=(labs.sum(axis=(1,2))>0)&(labs.sum(axis=(1,2))<=.01*65536)
    assert sparse.sum()==29
    sum_area=w[idx,0].numpy().sum(axis=(1,2))
    details=[]
    for k in (0,2):
        cp=torch.load(OUT/f'unet_lambda{k}.pt',map_location='cpu',weights_only=True)
        model=UNetConcat().to(memory_format=torch.channels_last);model.load_state_dict(cp['state_dict']);model.eval()
        with torch.inference_mode():
            scores=torch.cat([model(x[i].contiguous(memory_format=torch.channels_last)).sigmoid() for i in np.array_split(idx,7)])[:,0].numpy()
        masks=scores>cp['cut'];a=(masks*w[idx,0].numpy()).sum(axis=(1,2))
        tp=(masks*labs).sum(axis=(1,2));pred=masks.sum(axis=(1,2))*64
        records=rows(OUT/f'unet_test_lambda{k}.csv')
        assert [r['id'] for r in records]==[tiles[i]['id'] for i in idx]
        assert np.array_equal(tp,[int(r['tp']) for r in records])
        assert np.array_equal(pred-tp,[int(r['fp']) for r in records])
        assert np.array_equal(labs.sum(axis=(1,2))-tp,[int(r['fn']) for r in records])
        assert np.allclose(a,[float(r['pred_km2']) for r in records],rtol=1e-6,atol=1e-6)
        grade=np.searchsorted(cuts,a/sum_area,side='right')
        details.append(dict(penalty=k,tiles=len(idx),sparse_tiles=int(sparse.sum()),
                            sparse_mae_km2=float(np.abs(a-real)[sparse].mean()),
                            wrong_grade=int((grade!=gt_grade).sum()),wrong_by_more_than_one=int((abs(grade-gt_grade)>1).sum())))
    (OUT/'checkpoint_replay.json').write_text(json.dumps(details,indent=2))
    print(json.dumps(details,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data_parent',type=Path);main(p.parse_args().data_parent)
