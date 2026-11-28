"""Independent audits of SCL, local transfer, review budgets and dispatch feasibility."""
import csv
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy import ndimage as nd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from scipy.special import expit
from PIL import Image
from train_rank_model import feature_codes, table, REPO, OUT, HERE

def rows(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def optical():
    tr=from_origin(294180,2533850,20,20)
    date_maps={}
    for date in ['20260409','20260531','20260712','20260715']:
        mosaic=np.zeros((2524,2855),np.uint8)
        for p in sorted((HERE/'data').glob('*'+date+'*_SCL.tif')):
            with rasterio.open(p) as ds:
                a=np.zeros_like(mosaic)
                reproject(rasterio.band(ds,1),a,dst_crs='EPSG:32649',dst_transform=tr,resampling=Resampling.nearest)
                mosaic[a>0]=a[a>0]
        assert mosaic.any(),date
        date_maps[date]=mosaic
    clear=lambda a:np.isin(a,[4,5,6])
    base=np.where(clear(date_maps['20260531']),date_maps['20260531'],date_maps['20260409'])
    outcome=[]
    for d in ('20260712','20260715'):
        a=date_maps[d]
        usable=clear(base)&clear(a)
        old=usable&(base==6)
        new=usable&(base!=6)&(a==6)
        lost=old&(a!=6)
        outcome.append(dict(date=d,window_km2=a.size*.0004,observed_km2=(a>0).sum()*.0004,
                            clear_km2=clear(a).sum()*.0004,both_clear_km2=usable.sum()*.0004,
                            prewater_on_common_km2=old.sum()*.0004,
                            new_waterclass_km2=new.sum()*.0004 if usable.any() else None,
                            lost_waterclass_km2=lost.sum()*.0004 if usable.any() else None))
        if d=='20260712':
            classes=np.zeros(a.shape,np.uint8)
            classes[usable]=1;classes[old&(a==6)]=2;classes[new]=3;classes[lost]=4
            with rasterio.open(OUT/'optical_transition_20m.tif','w',driver='GTiff',width=a.shape[1],height=a.shape[0],
                               count=1,dtype='uint8',crs='EPSG:32649',transform=tr,nodata=0,compress='deflate') as dst:
                dst.write(classes,1)
            rgb=np.array([[210,210,208],[246,244,231],[42,94,139],[0,145,112],[200,121,60]],np.uint8)
            Image.fromarray(rgb[classes]).resize((570,505),Image.Resampling.NEAREST).save(OUT/'optical_map.png')
            # Keep only complete 500 m cells with 625 jointly clear optical
            # samples. SAR archive stores occupied cells; omitted cells are zero.
            sara=rows(REPO/'shared/p3/derived/p3_grid_final_20260716.csv')
            sar={(int(r['row']),int(r['col'])):float(r['area_ha'])/100 for r in sara}
            from rasterio.warp import transform as transform_xy
            lon,lat=transform_xy('EPSG:32649','EPSG:4326',
                                 [294180+(int(r['col'])+25)*10 for r in sara],
                                 [2533850-(int(r['row'])+25)*10 for r in sara])
            assert np.max(np.abs(np.array(lon)-[float(r['lon']) for r in sara]))<.00001
            assert np.max(np.abs(np.array(lat)-[float(r['lat']) for r in sara]))<.00001
            cells=[]
            for i in range(0,usable.shape[0]-24,25):
                for j in range(0,usable.shape[1]-24,25):
                    if usable[i:i+25,j:j+25].all():
                        cells.append(dict(row10=2*i,col10=2*j,optical_km2=new[i:i+25,j:j+25].sum()*.0004,
                                          sar_km2=sar.get((2*i,2*j),0)))
            table(OUT/'crossdate_clear_cells.csv',cells)
            o=np.array([r['optical_km2'] for r in cells]);s=np.array([r['sar_km2'] for r in cells])
            grid_result=[]
            for threshold in [0,.0025]:
                op=o>0 if threshold==0 else o>=threshold
                sp=s>0 if threshold==0 else s>=threshold
                grid_result.append(dict(threshold_km2=threshold,cells=len(cells),domain_km2=.25*len(cells),
                                        optical_km2=o.sum(),sar_km2=s.sum(),optical_occupied=int(op.sum()),
                                        sar_occupied=int(sp.sum()),intersection=int((op&sp).sum()),union=int((op|sp).sum()),
                                        jaccard=(op&sp).sum()/(op|sp).sum()))
            table(OUT/'crossdate_occupancy.csv',grid_result)
    table(OUT/'optical_support.csv',outcome)
    return outcome

def chip(case='hotspot',date='20260716'):
    suffix='' if case=='hotspot' else '_'+case
    if date=='20260704':suffix+='_july04'
    source='chip' if case=='hotspot' else case
    with rasterio.open(HERE/f'data/hengzhou_{source}.tif') as ds:
        v=dict(zip(ds.descriptions,ds.read()))
        prof=ds.profile.copy()
    green=v['green20260409'].copy();nir=v['nir20260409'].copy();s=v['scl20260409'].copy()
    ok=lambda t: np.isin(v['scl'+t],[4,5,6])&(v['green'+t]>0)&(v['nir'+t]>0)
    may=ok('20260531')
    for array,band in ((green,'green'),(nir,'nir'),(s,'scl')):
        array[may]=v[band+'20260531'][may]
    pre,post=v['vv20260627'],v['vv20260716']
    if date=='20260704':
        with rasterio.open(HERE/f'data/vv_july04_{source}.tif') as ds:post=ds.read(1)
    valid=(ok('20260409')|may)&np.isfinite(pre)&np.isfinite(post)&(pre>0)&(post>0)
    support=nd.binary_erosion(valid,structure=np.ones((5,5)))
    prewater=(green>nir)|(s==6)
    land=support&~prewater
    if not land.any():
        return dict(chip_km2=s.size*.0001,valid_km2=support.sum()*.0001,land_km2=0,rank_km2=None,change_km2=None,jaccard=None)
    codes=feature_codes(green,post,valid)
    w=np.load(OUT/'rank_lambda2.npz')
    rank=expit(w['logits'])[codes]>w['cut']
    avg=lambda a: nd.uniform_filter(a.astype(float),size=3,mode='nearest')
    ratio=avg(post)/np.maximum(avg(pre),1e-12)
    delta=ratio<=10**(-.3)
    yy,xx=np.mgrid[-2:3,-2:3]; disk=xx**2+yy**2<=4
    def clean(mask):
        a=nd.binary_opening(nd.binary_closing(mask&land,disk),disk)&land
        lab,_=nd.label(a)
        counts=np.bincount(lab.ravel());keep=counts>=25;keep[0]=False
        return keep[lab]
    rank,delta=clean(rank),clean(delta)
    c=rank&delta;u=rank|delta
    masks=np.stack([support,land,rank,delta]).astype('uint8')
    prof.update(count=4,dtype='uint8',nodata=None)
    with rasterio.open(OUT/f'local_transfer_masks{suffix}.tif','w',**prof) as dst:
        dst.write(masks)
        for i,k in enumerate(['common_observed','common_baseline_land','source_rank_model','VV_change_rule'],1):
            dst.set_band_description(i,k)
    palette=np.array([[205,206,208],[248,245,231],[65,105,167],[229,145,66],[0,123,95]],np.uint8)
    classes=np.where(land,1,0);classes[rank]=2;classes[delta]=3;classes[c]=4
    Image.fromarray(palette[classes]).save(OUT/f'local_overlap{suffix}.png')
    return dict(chip_km2=s.size*.0001,valid_km2=support.sum()*.0001,land_km2=land.sum()*.0001,
                rank_km2=rank.sum()*.0001,change_km2=delta.sum()*.0001,intersection_km2=c.sum()*.0001,
                jaccard=float(c.sum()/u.sum()) if u.any() else None)

def planning():
    cells=rows(REPO/'shared/p4/derived/p4_grid_1km_20260716.csv')
    cells.sort(key=lambda r:(int(r['row']),int(r['col'])))
    col=lambda k:np.array([float(r[k]) for r in cells])
    area=col('new_km2');p=area/col('area_km2');people=col('pop_exposed');road=col('road_flooded_km')
    cap=lambda a:np.minimum(1,a/np.quantile(a[a>0],.95))
    grades=np.searchsorted(np.quantile(p[p>0],[.5,.75,.9]),p,side='right')
    hazard=.15*cap(area)+.15*cap(p)+.10*grades/3
    result=[]
    for k in [74,148,296]:
        for method,score in [('flood',hazard),('composite',hazard+.35*cap(people)+.25*cap(road))]:
            ids=np.argsort(-score,kind='stable')[:k]
            result.append(dict(budget=k,method=method,**{name:100*a[ids].sum()/a.sum() for a,name in
                               [(people,'population_pct'),(road,'road_pct'),(area,'area_pct')]}))
    table(OUT/'budgets.csv',result)
    towns=[r for r in rows(REPO/'shared/p5/derived/p5_plan.csv') if r['scenario']=='S1']
    assert len(towns)==23
    coord=np.radians(np.array([[float(r['lon']),float(r['lat'])] for r in towns]))
    def distance(x,y):
        dlon, dlat=(x-y).T
        return 2*np.arcsin(np.sqrt(np.sin(dlat/2)**2+np.cos(x[:,1])*np.cos(y[1])*np.sin(dlon/2)**2))
    cellxy=np.radians(np.column_stack([col('lon'),col('lat')]))
    owners=np.argmin(np.column_stack([distance(cellxy,c) for c in coord]),axis=1)
    pop=np.bincount(owners,weights=people,minlength=23)
    assert abs(pop.sum()-13708.3)<.1
    locations=np.radians([[109.2576,22.6833],[109.3250,22.7067]])
    d=np.array([distance(coord,c) for c in locations])
    closest=d.argmin(axis=0)
    backup=d.max(axis=0)
    # Remove backup lanes from nodes with the longest alternative route first.
    order=np.argsort(-backup,kind='stable')
    demand=pop[:,None,None]*np.array([[15/8000]*3,[.5/8000]*3,[.25/400,0,0],[.02/2000,0,0]])[None,:,:]
    answer=[]
    for stock in [.55,.30]:
        for remove in [0,6,12,23]:
            lanes=np.ones((2,len(pop)),bool)
            rr=order[:remove];lanes[1-closest[rr],rr]=False
            variables=[(a,int(j),int(k),int(t)) for a in range(2) for j,k,t in zip(*np.where(demand>0)) if lanes[a,j]]
            indices={v:i for i,v in enumerate(variables)}
            matrix=[];rhs=[]
            def constraint(values,b):
                matrix.append(values);rhs.append(b)
            for j,k,t in zip(*np.where(demand>0)):
                ids=[indices[a,j,k,t] for a in range(2) if lanes[a,j]]
                constraint({**{i:-1 for i in ids},len(variables):demand[j,k,t]},0)
                constraint({i:1 for i in ids},demand[j,k,t])
            for a in range(2):
                for t in range(3):
                    constraint({i:1 for i,v in enumerate(variables) if v[0]==a and v[3]==t},12)
                for k in range(4):
                    constraint({i:1 for i,v in enumerate(variables) if v[0]==a and v[2]==k},stock*demand[:,k,:].sum())
            mat=lil_matrix((len(rhs),len(variables)+1))
            for row,terms in enumerate(matrix):
                for i,value in terms.items():mat[row,i]=value
            mat=mat.tocsr()
            obj=np.zeros(len(variables)+1);obj[-1]=-1
            fit=linprog(obj,A_ub=mat,b_ub=rhs,bounds=[(0,None)]*len(variables)+[(0,1)],method='highs')
            assert fit.success and (mat@fit.x-np.array(rhs)).max()<1e-6
            if remove==0: assert abs(fit.x[-1]-min(1,24/demand.sum(axis=(0,1)).max(),2*stock))<1e-6
            answer.append(dict(stock=stock,removed_backup_lanes=remove,active_lanes=int(lanes.sum()),
                               minimum_fill_pct=100*fit.x[-1]))
    table(OUT/'lane_stress.csv',answer)
    return result,answer

if __name__=='__main__':
    result={'optical':optical(),'chip':chip(),'controls':{key:chip(key) for key in ['centre','quarter']}}
    result['july04']={key:chip(key,'20260704') for key in ['hotspot','centre','quarter']}
    result['budgets'],result['lanes']=planning()
    (OUT/'regional.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
