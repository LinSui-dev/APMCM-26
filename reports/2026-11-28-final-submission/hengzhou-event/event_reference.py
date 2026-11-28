"""Digitize the published display polygons, with scale and position sensitivity."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
import rasterio
from rasterio.warp import transform
from scipy import ndimage as nd

HERE=Path(__file__).resolve().parent

def get_geometry(ds):
    row,col=np.mgrid[0:ds.height,0:ds.width]
    x,y=ds.transform * (col+.5,row+.5)
    lon,lat=transform(ds.crs,'EPSG:4326',x.ravel(),y.ravel())
    return np.reshape(lon,row.shape),np.reshape(lat,row.shape)

def draw_class(file,lon,lat,control,style,shift=(0,0)):
    a=np.asarray(Image.open(file).convert('RGB')).astype('int16')
    x1,x2,y0=control
    scale=(x2-x1)*12
    x=np.rint(x1+(lon-109.25)*scale+shift[0]).astype(int)
    y=np.rint(y0-(lat-(22+55/60))*scale/np.cos(np.radians(22+55/60))+shift[1]).astype(int)
    xy=(y.clip(0,a.shape[0]-1),x.clip(0,a.shape[1]-1))
    r,g,b=a[xy].transpose(2,0,1)
    domain=(lon>=109.25)&(lon<109.369)&(lat>=22.881)&(lat<22.934)
    annotations=(b>g+35)&(g>r+12) | ((g>r+35)&(b>r+25)) | ((r<45)&(g<45)&(b<45))
    blank=(r>249)&(g>249)&(b>249)
    if style=='red':
        classified=(r>g+62)&(r>b+56)&(g<110)&(r>120)
        # The right edge of the 6 July swath is blank. Separate its sloping
        # border from the 7 July basemap visible in the alternate figure.
        blank |= x > (1490+0.24*y)
    else:
        classified=(r>187)&(g>164)&(r-g>=5)&(r-g<52)&(g-b>31)&(g-b<78)
    valid=domain&~annotations&~blank
    return classified&valid,valid

def refs(lon,lat,shift=(0,0)):
    d=HERE/'data'
    r6,v6=draw_class(d/'figure3.png',lon,lat,(426,1309,664),'red',shift)
    ra,va=draw_class(d/'figure6.png',lon,lat,(415,1267,640),'yellow',shift)
    rb,vb=draw_class(d/'figure6.png',lon,lat,(411,1263,2016),'yellow',shift)
    return r6,v6,ra,va,rb,vb

def main():
    with rasterio.open(HERE/'data/sentinel_corridor_20m.tif') as ds:
        lon,lat=get_geometry(ds);p=ds.profile
        m=dict(zip(ds.descriptions,ds.read()))
    r6,v6,ra,va,rb,vb=refs(lon,lat)
    april=m['20260409_SCL'];may=m['20260531_SCL']; july=m['20260712_SCL']
    clear=lambda x:np.isin(x,[4,5,6])
    base=np.where(clear(may),may,april)
    use=(clear(july)&clear(base))
    water=(july==6)&(base!=6)&use
    common=v6&va&vb
    nz=lambda x:float(x.sum()*.0004)
    s=[]
    for dx,dy in [(0,0)]+[(a,b) for a in [-20,0,20] for b in [-20,0,20] if (a,b)!=(0,0)]:
        z,w,a,av,b,bv=refs(lon,lat,(dx,dy));valid=w&av&bv
        v12=valid&use
        s.append(dict(dx=dx,dy=dy,shared_km2=nz(valid),july6_km2=nz(z&valid),july7_a_km2=nz(a&valid),
                      july7_b_km2=nz(b&valid),july7_agreement_km2=nz(a&b&valid),clear12_km2=nz(v12),
                      july6_inside_clear12_km2=nz(v12&z),july7_agreement_inside_clear12_km2=nz(v12&a&b),
                      jul12_km2=nz(v12&water),jul12_inside6_km2=nz(v12&water&z),jul12_inside7_km2=nz(v12&water&(a|b))))
    p.update(count=7,dtype='uint8',nodata=None)
    with rasterio.open(HERE/'results/event_reference_masks.tif','w',**p) as ds:
        for i,(tag,v) in enumerate(zip(['joint_figures_valid','jul06_red','jul07_dianjian','jul07_dp15',
             'jul07_two_sensor_consensus','jul12_clear','jul12_SCL_new'],[common,r6,ra,rb,ra&rb,use,water]),1):
            ds.write(v.astype('uint8'),i);ds.set_band_description(i,tag)
    (HERE/'results'/'event_reference.json').write_text(json.dumps(s,indent=2))
    # Context layer is a pre-event S1 observation. No published basemap pixels
    # are reproduced in the generated overlay.
    gray=10*np.log10(m['20260704_VV'].clip(1e-8));lo,hi=np.quantile(gray,[.03,.97]);g=np.uint8(np.clip((gray-lo)/(hi-lo),0,1)*117+105)
    bs=np.repeat(g[...,None],3,axis=2)
    window=np.where((lon>=109.25)&(lon<109.369)&(lat>=22.881)&(lat<22.934))
    y0,y1=window[0].min(),window[0].max()+1;x0,x1=window[1].min(),window[1].max()+1
    panels=[]
    for title,mask,valid in [('6 July | Shenqi-2 publication',r6,common),('7 July | both published maps',ra&rb,common),('12 July | optical water-class gain',water,common&use)]:
        rgb=bs.copy();rgb[~valid]=(230,230,230);rgb[mask&valid]=(136,36,87)
        im=Image.fromarray(rgb[y0:y1,x0:x1]);im.thumbnail((420,200))
        panels.append((im,title))
    canvas=Image.new('RGB',(1260,239),'white');dd=ImageDraw.Draw(canvas)
    for j,(im,label) in enumerate(panels):
        canvas.paste(im,(j*420,27));dd.text((j*420+8,7),label,fill='black')
    canvas.save(HERE/'results/event_reference_panel.png')
    print(json.dumps(s,indent=2))
if __name__=='__main__':main()
