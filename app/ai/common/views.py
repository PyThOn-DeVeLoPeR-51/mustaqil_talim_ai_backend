"""Bounded, deterministic view separation and translation-invariant matching.

No learned model or network calls. Coordinates are half-open on the input mask.
"""
from __future__ import annotations
from functools import lru_cache
import cv2
import numpy as np


def without_sheet_border(ink: np.ndarray) -> np.ndarray:
    out = ink.copy()
    h, w = out.shape
    for axis, length in [(0, w), (1, h)]:
        kernel = (max(3, int(length * .78)), 1) if axis == 0 else (1, max(3, int(length * .78)))
        lines = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        if axis == 0:
            lines[int(h*.13):int(h*.87), :] = 0
        else:
            lines[:, int(w*.13):int(w*.87)] = 0
        out[cv2.dilate(lines, np.ones((3,3), np.uint8)) > 0] = 0
    return out


def ink_box(mask):
    pts = cv2.findNonZero(mask)
    if pts is None:
        return None
    x,y,w,h = cv2.boundingRect(pts)
    return x,y,x+w,y+h


def direction_evidence(mask):
    """Long, signed diagonal families distinguish axes from parallel section hatching."""
    mask = np.uint8(mask > 0) * 255
    h,w = mask.shape
    m = max(1,min(h,w))
    lines = cv2.HoughLinesP(mask, 1, np.pi/180, max(12,int(m*.10)), minLineLength=max(12,int(m*.18)), maxLineGap=max(2,int(m*.022)))
    sums = [0.,0.,0.,0.]
    longest = [0.,0.,0.,0.]
    for x,y,X,Y in ([] if lines is None else lines.reshape(-1,4)):
        dx,dy = int(X)-int(x),int(Y)-int(y)
        a = np.degrees(np.arctan2(dy,dx)) % 180
        k = 0 if a <= 12 or a >= 168 else 1 if 78 <= a <= 102 else 2 if 18 <= a <= 70 else 3 if 110 <= a <= 162 else None
        if k is not None:
            length = float(np.hypot(dx,dy))
            sums[k] += length
            longest[k] = max(longest[k], length/m)
    total = max(1.,sum(sums))
    shares = [v/total for v in sums]
    # A single diagonal family is insufficient (hatching, ramps, chamfers).
    spatial = min(shares[2],shares[3]) >= .10 and shares[2]+shares[3] >= .39 and shares[1] >= .10
    spatial = bool((spatial and longest[0] < .65) or (longest[0] < .30 and longest[1] >= .30 and min(longest[2:]) >= .30))
    return {"longest_axis_ratios":longest,"spatial_candidate":bool(spatial),"axis_shares":shares,"hv_ratio":shares[0]+shares[1],"diag_ratio":shares[2]+shares[3],"line_count":0 if lines is None else len(lines)}


def find_views(ink: np.ndarray, exclude=None, limit=8):
    """Keep thin lines; use modest dilation, never join separate boxes by distance alone."""
    h,w = ink.shape
    clean = without_sheet_border(ink)
    if exclude is not None:
        x,y,X,Y = map(int,exclude); clean[max(0,y):min(h,Y),max(0,x):min(w,X)] = 0
    unit = max(1,int(min(h,w)*.002))
    grouped = cv2.dilate(clean,cv2.getStructuringElement(cv2.MORPH_RECT,(2*unit+1,2*unit+1)))
    n,_,stats,_ = cv2.connectedComponentsWithStats(grouped,8)
    regions=[]
    for x,y,ww,hh,area in stats[1:]:
        x,y,ww,hh,area=map(int,(x,y,ww,hh,area))
        if min(ww,hh)<max(15,min(h,w)*.035) or ww*hh < h*w*.0015 or ww*hh>h*w*.78: continue
        box=ink_box(clean[y:y+hh,x:x+ww])
        if box is None: continue
        a,b,c,d=box; box=(x+a,y+b,x+c,y+d)
        regions.append(box)
    # Nested disconnected holes, dashed and center lines belong to the surrounding view.
    regions.sort(key=lambda b: (b[2]-b[0])*(b[3]-b[1]),reverse=True)
    kept=[]
    for b in regions:
        if any(b[0]>=a[0]-unit and b[1]>=a[1]-unit and b[2]<=a[2]+unit and b[3]<=a[3]+unit for a in kept): continue
        kept.append(b)
    if len(kept)>limit: return [],clean
    # Exclude strongly grid-like lower-right title block only if it touches sheet edges.
    out=[]
    for x,y,X,Y in kept:
        patch=clean[y:Y,x:X]
        if x>w*.50 and y>h*.65 and X>w*.92 and Y>h*.90:
            hor=cv2.morphologyEx(patch,cv2.MORPH_OPEN,np.ones((1,max(3,int((X-x)*.7))),np.uint8))
            ver=cv2.morphologyEx(patch,cv2.MORPH_OPEN,np.ones((max(3,int((Y-y)*.7)),1),np.uint8))
            def runs(a): return int(np.count_nonzero(np.diff(np.r_[False,a,False].astype(np.int8))==1))
            if runs((hor>0).sum(1)>(X-x)*.6)>=3 and runs((ver>0).sum(0)>(Y-y)*.6)>=3: continue
        out.append({"box":(x,y,X,Y),**direction_evidence(patch)})
    return sorted(out,key=lambda v:(v['box'][1],v['box'][0])),clean


def canonical(mask, size=224):
    h,w=mask.shape
    s=(size-12)/max(h,w)
    ww,hh=max(1,round(w*s)),max(1,round(h*s))
    im=cv2.resize(mask,(ww,hh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    im=(im>90).astype(np.uint8)*255
    out=np.zeros((size,size),np.uint8); x,y=(size-ww)//2,(size-hh)//2
    out[y:y+hh,x:x+ww]=im
    return out


def similarity(a,b,tol=3):
    a,b=a>0,b>0
    if not a.any() or not b.any(): return 0.
    da=cv2.distanceTransform((~a).astype(np.uint8),cv2.DIST_L2,3)
    db=cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,3)
    p=float((da[b]<=tol).mean()); r=float((db[a]<=tol).mean())
    return 2*p*r/max(p+r,1e-9)


def align_independent_views(ref_thr,stu_thr):
    """Conservative complete-sheet matching. Uncertain/missing regions use legacy route.

    Only translation is applied to recognized views. No stretching or rotation;
    a changed aspect ratio or differing view scale is not silently corrected.
    """
    ri,rm=find_views(255-ref_thr); si,sm=find_views(255-stu_thr)
    meta={"used":False,"reference_count":len(ri),"student_count":len(si),"matches":[]}
    if not 2<=len(ri)==len(si)<=8: return stu_thr,meta
    def patch(m,i):
        x,y,X,Y=i['box'];return canonical(m[y:Y,x:X])
    rr=[patch(rm,i) for i in ri]; ss=[patch(sm,i) for i in si]
    q=np.array([[similarity(a,b) for b in ss] for a in rr])
    n=len(ri)
    @lru_cache(None)
    def solve(i,used):
        if i==n:return 0.,()
        return max((q[i,j]+v,(j,)+p) for j in range(n) if not used>>j&1 for v,p in [solve(i+1,used|(1<<j))])
    _,order=solve(0,0)
    shifts=[]
    for i,j in enumerate(order):
        x,y,X,Y=ri[i]['box']; a,b,A,B=si[j]['box']
        score=float(q[i,j]); shift=(round((x+X-a-A)/2),round((y+Y-b-B)/2)); shifts.append(shift)
        meta['matches'].append({'reference_box':[x,y,X,Y],'student_box':[a,b,A,B],'similarity':round(score,4),'shift':list(shift)})
        if score<.83 or abs((X-x)/(A-a)-1)>.12 or abs((Y-y)/(B-b)-1)>.12: return stu_thr,meta
        # Competing near-identical views cannot be assigned reliably.
        if any(q[i,k]>=score-.025 for k in range(n) if k!=j): return stu_thr,meta
    if max(np.hypot(*v) for v in shifts)<8: return stu_thr,meta
    h,w=stu_thr.shape; result=stu_thr.copy(); pieces=[]
    # Assign a limited margin for nearby dimensions, without stealing a neighboring view.
    for j,info in enumerate(si):
        x,y,X,Y=info['box']; pad=max(4,round(min(h,w)*.025))
        for k,other in enumerate(si):
            if k==j: continue
            a,b,A,B=other['box']; gx=max(0,a-X,x-A); gy=max(0,b-Y,y-B)
            pad=min(pad,max(0,max(gx,gy)//2-1))
        a,b,A,B=max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)
        pieces.append((a,b,A,B,stu_thr[b:B,a:A].copy()));result[b:B,a:A]=255
    for i,j in enumerate(order):
        a,b,A,B,p=pieces[j]; dx,dy=shifts[i]; x,y=a+dx,b+dy; X,Y=A+dx,B+dy
        if x<0 or y<0 or X>w or Y>h:return stu_thr,meta
        result[y:Y,x:X]=np.minimum(result[y:Y,x:X],p)
    meta['used']=True
    return result,meta
