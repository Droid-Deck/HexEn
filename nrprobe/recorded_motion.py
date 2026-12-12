"""Estimate conservative current-to-previous motion from recorded SDR color."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter


COLOR_LIMIT = 14/255
ROUND_TRIP_LIMIT = .85
MIN_TEXTURE = 5e-6
MIN_CUT_COVERAGE = .04


@dataclass(frozen=True)
class RecordedMotion:
    xy: np.ndarray
    confidence: np.ndarray
    round_trip: np.ndarray
    color_error: np.ndarray
    cut: bool


def sample(field, xy):
    return map_coordinates(field,np.stack((xy[...,1],xy[...,0])),order=1,mode="nearest",prefilter=False)


def grid(height,width):
    y,x = np.indices((height,width),dtype="f4")
    return np.stack((x,y),axis=-1)


def inside(xy, height, width):
    return (xy[...,0]>=0)&(xy[...,0]<=width-1)&(xy[...,1]>=0)&(xy[...,1]<=height-1)


def resize_flow(flow, shape):
    """Resize a pixel-center displacement and convert to the destination units."""
    height,width = shape
    step = np.array((width/flow.shape[1],height/flow.shape[0]),"f4")
    source = (grid(height,width)+.5)/step-.5
    return np.stack([sample(c,source) for c in np.moveaxis(flow,-1,0)],axis=-1)*step


def resize_scalar(field, shape):
    step = np.array((shape[1]/field.shape[1],shape[0]/field.shape[0]),"f4")
    return sample(field,(grid(*shape)+.5)/step-.5)


def pyramid(luma):
    levels = [gaussian_filter(luma,.65)]
    while min(levels[-1].shape)>=52 and len(levels)<4:
        levels.append(gaussian_filter(levels[-1],.9)[::2,::2])
    return levels


def track(current, previous):
    flow = None
    for target,old in zip(reversed(pyramid(current)),reversed(pyramid(previous)),strict=True):
        h,w = target.shape
        left = grid(h,w)
        flow = np.zeros_like(left) if flow is None else resize_flow(flow,(h,w))
        iy,ix = np.gradient(old)
        for _ in range(4):
            pos = left+flow
            d = target-sample(old,pos)
            gx,gy = sample(ix,pos),sample(iy,pos)
            robust = np.minimum(1.,.055/np.maximum(np.abs(d),1e-6))*inside(pos,h,w)
            xx = uniform_filter(robust*gx*gx,7)
            yy = uniform_filter(robust*gy*gy,7)
            xy = uniform_filter(robust*gx*gy,7)
            bx = uniform_filter(robust*gx*d,7)
            by = uniform_filter(robust*gy*d,7)
            det = (xx+1e-5)*(yy+1e-5)-xy*xy
            determinant = np.maximum(det,1e-10)
            dx = ((yy+1e-5)*bx-xy*by)/determinant
            dy = ((xx+1e-5)*by-xy*bx)/determinant
            delta = np.clip(np.stack((dx,dy),axis=-1),-2,2)
            flow += gaussian_filter(delta,(.6,.6,0))
    return flow


def luma(rgb):
    return rgb@np.array([.2126,.7152,.0722],"f4")


def estimate(current, previous):
    """Return image-derived flow and continuous confidence on the input lattice."""
    current,previous = (np.asarray(image,dtype="f4") for image in (current,previous))
    if (current.shape!=previous.shape or current.ndim!=3 or current.shape[-1]!=3
            or min(current.shape[:2])<32 or not np.isfinite(current).all() or not np.isfinite(previous).all()):
        raise ValueError("Use two finite RGB images on the same lattice")
    cur,old = luma(current),luma(previous)
    flow,forward = track(cur,old),track(old,cur)
    pos = grid(*cur.shape)+flow
    reverse = np.stack([sample(c,pos) for c in np.moveaxis(forward,-1,0)],axis=-1)
    round_trip = np.linalg.norm(flow+reverse,axis=-1)
    warped = np.stack([sample(c,pos) for c in np.moveaxis(previous,-1,0)],axis=-1)
    error = np.max(np.abs(current-warped),axis=-1)
    zero_error = np.max(np.abs(current-previous),axis=-1)
    gy,gx = np.gradient(gaussian_filter(cur,.65))
    xx,yy,xy = (uniform_filter(v,7) for v in (gx*gx,gy*gy,gx*gy))
    low_eigen = .5*(xx+yy-np.sqrt((xx-yy)**2+4*xy*xy))
    texture = np.clip((low_eigen-MIN_TEXTURE)/(.00008-MIN_TEXTURE),0,1)
    color = np.clip((COLOR_LIMIT-error)/(COLOR_LIMIT-.015),0,1)
    consistent = np.clip((ROUND_TRIP_LIMIT-round_trip)/(.85-.25),0,1)
    confidence = texture*color*consistent*inside(pos,*cur.shape)*(error<=zero_error+.011)
    # Repeated RGB should keep a zero displacement, including textureless locations.
    if np.array_equal(current,previous):
        confidence.fill(1)
        flow.fill(0)
    support = float(np.mean(confidence>.18))
    cut = support<MIN_CUT_COVERAGE and float(np.median(zero_error))>.07
    if cut:
        confidence.fill(0)
    return RecordedMotion(flow,confidence,round_trip,error,cut)
