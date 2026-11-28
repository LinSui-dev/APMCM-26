"""Validate the delivered paper, source ledgers and mask-derived counts."""
import csv
import json
from pathlib import Path
import pymupdf
import numpy as np
import rasterio

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
def rows(name):
    with (OUT/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    paper=HERE.parent/'APMCM-2026-A-revised.pdf'
    with pymupdf.open(paper) as doc:
        assert len(doc)==26 and len(doc.get_toc())>=15
        pages=[p.get_text() for p in doc]
        assert all(f'Page {i} of 26' in page for i,page in enumerate(pages,1))
        assert 'Page 1 of 22' not in pages[0] and '0.06946' in pages[0]
        assert all(key in pages[p-1] for key,p in [('0.54%',1),('15 of those',4),('Table C1',23),
                           ('1,010.275',24),('782',24),('Table C3',25),('Table C5',26),('48.98%',26)])
        for p in doc:
            for w in p.get_text('words'):
                assert -1<w[0]<w[2]<p.rect.width+1 and -1<w[1]<w[3]<p.rect.height+1
    fits=json.loads((OUT/'unet_fit.json').read_text())
    for fit in fits:
        k=fit['penalty'];r=rows(f'unet_test_lambda{k}.csv')
        hist=rows(f'unet_history_lambda{k}.csv')
        assert len(hist)==55 and len(r)==156 and len({x['block'] for x in r})==4
        assert int(max(hist,key=lambda x:float(x['val_iou']))['epoch'])==fit['epoch']
        val=rows(f'unet_val_lambda{k}.csv')
        best=max(float(x['iou']) for x in val)
        chosen=min((x for x in val if float(x['iou'])>=best-.005),key=lambda x:(float(x['mae_km2']),-float(x['iou']),float(x['cut'])))
        assert float(chosen['cut'])==fit['cut']
        tp,fp,fn=[sum(int(x[key]) for x in r) for key in ('tp','fp','fn')]
        e=np.array([float(x['pred_km2'])-float(x['ref_km2']) for x in r])
        assert abs(tp/(tp+fp+fn)-fit['test']['iou'])<1e-6 and abs(abs(e).mean()-fit['test']['mae_km2'])<1e-6
        assert f"{fit['test']['mae_km2']:.4f}" in pages[22]
    with rasterio.open(OUT/'optical_transition_20m.tif') as ds:
        a=ds.read(1);assert ds.crs.to_epsg()==32649
        assert np.isclose((a>0).sum()*.0004,1010.2748) and np.isclose((a==3).sum()*.0004,21.2516)
    audit=rows('unet_transfer.csv');assert len(audit)==36
    for date in ['20260704','20260716']:
        for case in ['hotspot','centre','quarter']:
            suffix='' if case=='hotspot' else '_'+case
            if date=='20260704':suffix+='_july04'
            items=[x for x in audit if x['date']==date and x['case']==case]
            with rasterio.open(OUT/f'unet_chip_masks{suffix}.tif') as m,rasterio.open(OUT/f'local_transfer_masks{suffix}.tif') as g:
                assert m.crs==g.crs and m.transform==g.transform and g.shape==m.shape
                land,rule=g.read(2)>0,g.read(4)>0
                for i,x in enumerate(items,1):
                    pred=m.read(i)>0
                    assert not (pred&~land).any()
                    assert np.isclose(pred.sum()*.0001,float(x['filtered_km2']))
                    assert np.isclose((pred&rule).sum()*.0001,float(x['intersection_km2']))
                    assert np.isclose(land.sum()*.0001,float(x['support_km2']))
    assert np.isclose(float(rows('lane_stress.csv')[-1]['minimum_fill_pct']),48.9797887)
    assert len(rows('crossdate_clear_cells.csv'))==782
    print('PASS: 26 pages; 2 checkpoint selections; 312 test records; 36 local comparisons; SCL, grid and dispatch checks.')
if __name__=='__main__':main()
