"""Reference-locked 2D geometry metrics; private labels are evaluator-only.

Oracle: normalized xyxy target bbox, optional pixel mask, reference size, and
camera_hash. Prediction: target mask rendered by the immutable evaluator camera.
Masks must come from geometric/material-ID selection, not object-name matching.
No hidden target coordinate is passed to agent. Empty target gets score 0.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from PIL import Image

def read_mask(path):return np.asarray(Image.open(path).convert('L'))>127
def mask_bbox(m):
    y,x=np.nonzero(m)
    if not len(x):return None
    h,w=m.shape
    return [float(x.min()/w),float(y.min()/h),float((x.max()+1)/w),float((y.max()+1)/h)]
def measure(pred,oracle,camera_hash):
    if camera_hash!=oracle['camera_hash']:raise ValueError('evaluation camera differs; reject adaptive-camera metric')
    if list(pred.shape[::-1])!=oracle['image_size']:raise ValueError('mask/reference size mismatch')
    g=oracle['bbox_xyxy'];b=mask_bbox(pred)
    if not b:return {'visible_target':False,'center_error':None,'scale_log_error':None,'anchor_score':0.0,'mask_iou':0.0}
    gx,gy=(g[0]+g[2])/2,(g[1]+g[3])/2;px,py=(b[0]+b[2])/2,(b[1]+b[3])/2
    center=math.hypot(gx-px,gy-py)/math.sqrt(2)
    ratio=[(b[2]-b[0])/(g[2]-g[0]),(b[3]-b[1])/(g[3]-g[1])]
    scale=sum(abs(math.log(x)) for x in ratio)/2
    # Transparent monotonic composite; individual metrics remain primary facts.
    score=math.exp(-center-oracle.get('scale_weight',1.0)*scale)
    out={'visible_target':True,'center_error':center,'width_ratio':ratio[0],'height_ratio':ratio[1],'scale_log_error':scale,'anchor_score':score}
    return out

def iou(a,b):
    if a.shape!=b.shape:raise ValueError('mask size mismatch')
    union=np.logical_or(a,b).sum();return float(np.logical_and(a,b).sum()/union) if union else 0.0

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prediction-mask',required=True);a.add_argument('--oracle',required=True);a.add_argument('--camera-hash',required=True);a.add_argument('--out',required=True);args=a.parse_args()
    o=json.loads(Path(args.oracle).read_text());m=read_mask(args.prediction_mask);r=measure(m,o,args.camera_hash)
    if o.get('mask'):r['mask_iou']=iou(m,read_mask(Path(args.oracle).parent/o['mask']))
    Path(args.out).write_text(json.dumps(r,indent=2));print(json.dumps(r))
