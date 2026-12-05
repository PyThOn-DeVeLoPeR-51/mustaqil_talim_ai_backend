"""Geometric sheet boundaries and bottom-right title zone (no text recognition)."""
from __future__ import annotations
import cv2
import numpy as np


def _runs(flags):
    changes = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    return [(int(a), int(b)) for a,b in zip(changes[::2], changes[1::2])]


def sheet_evidence(ink):
    ink = np.uint8(ink > 0)*255
    h,w = ink.shape
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,max(3,int(w*.70))),np.uint8))
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(3,int(h*.70)),1),np.uint8))
    ys = [int((a+b-1)/2) for a,b in _runs((hor>0).sum(1)>w*.70)]
    xs = [int((a+b-1)/2) for a,b in _runs((ver>0).sum(0)>h*.70)]
    left=[x for x in xs if x<w*.16]; right=[x for x in xs if x>w*.84]
    top=[y for y in ys if y<h*.16]; bottom=[y for y in ys if y>h*.84]
    frame = (max(left),max(top),min(right),min(bottom)) if all((left,right,top,bottom)) else None
    title = None
    if frame:
        l,t,r,b=frame
        # The title block can be an empty rectangle (only outline), or a grid.
        # A long horizontal edge and vertical left edge must meet the inner frame.
        pad=max(3,round(min(h,w)*.004)); width=r-l; height=b-t
        roi=ink[t:b+1,l:r+1]
        hh=cv2.morphologyEx(roi,cv2.MORPH_OPEN,np.ones((1,max(3,int(width*.17))),np.uint8))
        vv=cv2.morphologyEx(roi,cv2.MORPH_OPEN,np.ones((max(3,int(height*.055)),1),np.uint8))
        for ya,yb in _runs((hh>0).sum(1)>width*.17):
            y=(ya+yb-1)//2
            if not height*.65<y<height*.94: continue
            row=np.any(hh[max(0,y-pad):min(roi.shape[0],y+pad+1)]>0,axis=0)
            for xa,xb in _runs(row):
                if not (width*.38<xa<width*.83 and xb>=width-pad*2): continue
                col=vv[y:height+1,max(0,xa-pad):xa+pad+1]
                if col.size and np.any(col>0,axis=1).mean()>=.82:
                    title=(max(0,l+xa-pad),max(0,t+y-pad),min(w,r+pad+1),min(h,b+pad+1)); break
            if title: break
    return {'frame_box':frame,'title_box':title}
