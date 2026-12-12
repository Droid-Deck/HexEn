"""Bind a supplied motion and validity buffer to the exact captured color frames."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nrprobe.recorded_motion import grid, inside, resize_flow, resize_scalar


@dataclass(frozen=True)
class MotionSequence:
    xy: np.ndarray
    valid: np.ndarray
    reset: np.ndarray

    def frame(self, index, size):
        xy = resize_flow(self.xy[index],size)
        # Interpolating across an invalid source sample cannot make a new valid one.
        support = resize_scalar(self.valid[index].astype("f4"),size)
        valid = (support>=.99999)&inside(grid(*size)+xy,*size)&~self.reset[index]
        return xy,valid,bool(self.reset[index])


def load(path, color_hashes):
    """Require pixel-center XY motion in its own lattice units and explicit resets."""
    with np.load(Path(path),allow_pickle=False) as fields:
        ids = fields["source_sha256"]
        xy,valid,reset = (fields[k] for k in ("motion_xy","valid","reset"))
    count = len(color_hashes)
    if (ids.dtype.kind!="U" or ids.shape!=(count,) or ids.tolist()!=list(color_hashes)):
        raise ValueError("Motion is not bound to these exact ordered RGB inputs")
    if (xy.ndim!=4 or xy.shape[0]!=count or xy.shape[-1]!=2 or xy.dtype.kind!="f"
            or xy.shape[1]*16!=xy.shape[2]*9 or min(xy.shape[1:3])<32):
        raise ValueError("Expected motion [frame, height, width, 2] on a 16:9 pixel-center lattice")
    if valid.shape!=xy.shape[:3] or valid.dtype!=np.bool_ or reset.shape!=(count,) or reset.dtype!=np.bool_:
        raise ValueError("Expected Boolean per-pixel validity and per-frame reset flags")
    if not count or not reset[0] or np.any(valid[reset]) or not np.isfinite(xy[valid]).all():
        raise ValueError("Reset frames must be invalid and valid motion must be finite")
    clean = np.where(valid[...,None],xy,0).astype("f4")
    if not np.isfinite(clean).all():
        raise ValueError("The vector magnitude exceeds Float32 range")
    return MotionSequence(clean,valid,reset)
