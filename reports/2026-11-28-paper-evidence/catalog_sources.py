"""Record public item links and acquisition geometry; never persist signed URLs."""
from fetch_public import DATA,REPO,STAC,get_json
from pathlib import Path
import json,csv
def main():
    ids=[('sentinel-2-l2a',p.name.removesuffix('_SCL.tif')) for p in sorted(DATA.glob('*_SCL.tif'))]
    s=json.loads((REPO/'shared/p3/s1_rtc/manifest.json').read_text())
    ids+= [('sentinel-1-rtc',v['id']) for v in s['scenes'].values()]
    results=[]
    for coll,item in ids:
        url=f'{STAC}/collections/{coll}/items/{item}'
        info=get_json(url)['properties']
        results.append(dict(collection=coll,item=item,utc=info.get('datetime') or info.get('start_datetime'),
                            relative_orbit=info.get('sat:relative_orbit'),direction=info.get('sat:orbit_state'),
                            used_assets=('vv' if coll=='sentinel-1-rtc' else 'SCL' if '202607' in item else 'SCL B02 B03 B04 B08'),
                            stac=url))
    with (Path(__file__).parent/'data_sources.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print([(r['item'][:15],r['relative_orbit'],r['direction']) for r in results if r['collection']=='sentinel-1-rtc'])
if __name__=='__main__':main()
