"""Check feature-based registration of the AIRSAT display image to Sentinel."""
from pathlib import Path
import numpy as np
import rasterio,cv2
from PIL import Image
HERE=Path(__file__).resolve().parent
def stretch(a):
    a=np.array(a,dtype=np.float32)
    a=20*np.log10(np.maximum(a,1e-6))
    lo,hi=np.quantile(a[np.isfinite(a)],[.01,.99])
    return np.uint8(np.clip((a-lo)/(hi-lo)*255,0,255))
def main():
    with rasterio.open(HERE/'data/sentinel_corridor_20m.tif') as ds:
        s1=stretch(ds.read(2))
    a=np.array(Image.open(HERE/'data/AIRSAT05_preview.png').convert('L'))
    t=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    det=cv2.SIFT_create(nfeatures=10000,contrastThreshold=.018)
    matcher=cv2.BFMatcher()
    b=t.apply(s1)
    q,d=det.detectAndCompute(b,None)
    results=[]
    for scale in [.4,.5,.6,.7,.85,1.,1.2]:
        a2=cv2.resize(a,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        p,z=det.detectAndCompute(t.apply(a2),None)
        m=[x for x,y in matcher.knnMatch(d,z,k=2) if x.distance<.78*y.distance]
        if len(m)<4: continue
        src=np.array([p[x.trainIdx].pt for x in m],np.float32)/scale
        dst=np.array([q[x.queryIdx].pt for x in m],np.float32)
        M,mask=cv2.estimateAffine2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=30000,confidence=.999)
        if M is None:continue
        n=int(mask.sum());print(scale,len(m),n,M,flush=True)
        results.append((n,scale,M,src,dst,mask.ravel().astype(bool)))
    n,scale,mat,src,dst,keep=max(results,key=lambda r:r[0])
    np.savez(HERE/'results'/'air_matching.npz',matrix=mat,src=src,dst=dst,inliers=keep,scale=scale)
    warp=cv2.warpAffine(a,mat,(s1.shape[1],s1.shape[0]))
    Image.fromarray(np.hstack([s1,warp])).save(HERE/'results'/'air_s1_match.png')
if __name__=='__main__':main()
