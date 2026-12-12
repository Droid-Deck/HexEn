"""Source-only student adapter for a motion-aligned previous RGB frame."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from scripts.replay_preset_b_history import five_taps


def aligned(rgb, motion):
    """Sample a previous image using current-to-previous motion in pixel centers."""
    height,width = rgb.shape[:2]
    y,x = np.indices((height,width),dtype="f4")
    finite = np.all(np.isfinite(motion),axis=-1)
    x += np.where(finite,motion[...,0],0)
    y += np.where(finite,motion[...,1],0)
    inside = finite & (x>=0)&(y>=0)&(x<=width-1)&(y<=height-1)
    sampled = five_taps(rgb.astype("f4",copy=False),np.clip(x,0,width-1),np.clip(y,0,height-1))
    return sampled,inside


def pre_features(source, current_edit, enhanced, previous_source):
    diff = enhanced-source
    return np.concatenate((diff,enhanced-previous_source,current_edit*diff,np.abs(diff)),axis=-1)


def blend_features(source, conditioned, enhanced, previous_source, motion):
    source_change = np.mean(np.abs(source-previous_source),axis=-1)
    enhanced_change = np.mean(np.abs(conditioned-enhanced),axis=-1)
    current_luma = source.mean(axis=-1)
    speed = np.minimum(np.linalg.norm(motion,axis=-1)/32,1.)
    return np.stack((source_change,enhanced_change,current_luma,speed,np.ones_like(speed)),axis=-1)


@dataclass(frozen=True)
class HistoryState:
    index: int
    source: np.ndarray
    enhanced: np.ndarray


class TemporalStudent:
    """Run one spatial student evaluation and add conditional pre/post history paths."""

    def __init__(self, spatial, pre_weights, blend_weights, blend_cap, *, use_input=True,use_blend=True,
                 max_blend=1.,preserve_source=False):
        self.spatial = spatial
        self.pre_weights = np.asarray(pre_weights,dtype="f4")
        self.blend_weights = np.asarray(blend_weights,dtype="f4")
        self.blend_cap = np.float32(blend_cap)
        self.max_blend = np.float32(max_blend)
        if (self.pre_weights.shape!=(12,3) or self.blend_weights.shape!=(5,)
                or not np.isfinite(self.pre_weights).all() or not np.isfinite(self.blend_weights).all()
                or not 0<=self.blend_cap<=1 or not 0<=self.max_blend<=1):
            raise ValueError("Invalid history conditioning parameters")
        self.use_input,self.use_blend = use_input,use_blend
        self.preserve_source = preserve_source
        self.state = None

    def step(self, rgb, index, *, motion=None, valid=None, pre_motion=None, pre_valid=None,
             confidence=None,reset=False,strength=1.):
        source = np.asarray(rgb,dtype="f4")
        if source.ndim!=3 or source.shape[-1]!=3 or not np.isfinite(source).all():
            raise ValueError("Expected a finite HWC RGB frame")
        if not np.isfinite(strength) or strength<0:
            raise ValueError("Edit strength must be finite and nonnegative")
        if strength==0:
            self.state = None
            return source.copy()
        native = np.asarray(self.spatial(source),dtype="f4")
        if native.shape!=source.shape or not np.isfinite(native).all():
            raise ValueError("The spatial student returned an invalid RGB frame")
        active = (not reset and self.state is not None and self.state.index==index-1
                  and self.state.source.shape==source.shape and motion is not None and valid is not None)
        result = native
        if active:
            motion = self.check_motion(motion,source)
            valid = self.check_mask(valid,source)
            candidate = native
            if self.use_input:
                shift = motion if pre_motion is None else self.check_motion(pre_motion,source)
                input_valid = valid if pre_valid is None else valid & self.check_mask(pre_valid,source)
                pre,pre_inside = aligned(self.state.enhanced,shift)
                previous_source,_ = aligned(self.state.source,shift)
                mask = pre_inside & input_valid
                adjustment = pre_features(source,native-source,pre,previous_source)@self.pre_weights
                candidate = np.where(mask[...,None],np.clip(native+adjustment,0,1),native)
            if self.use_blend:
                history,inside = aligned(self.state.enhanced,motion)
                previous_source,_ = aligned(self.state.source,motion)
                finite_motion = np.where(np.isfinite(motion),motion,0)
                logit = blend_features(source,candidate,history,previous_source,finite_motion)@self.blend_weights
                alpha = np.minimum(self.blend_cap*expit(logit),self.max_blend)
                if confidence is not None:
                    gain = np.asarray(confidence,dtype="f4")
                    if (gain.shape!=source.shape[:2] or not np.isfinite(gain).all()
                            or np.any((gain<0)|(gain>1))):
                        raise ValueError("Expected a finite per-pixel motion confidence in [0, 1]")
                    alpha *= gain
                target = source+(history-previous_source) if self.preserve_source else history
                result = np.where((inside&valid)[...,None],
                    np.clip(candidate+alpha[...,None]*(target-candidate),0,1),candidate)
            else:
                result = candidate
        self.state = HistoryState(index,source.copy(),np.clip(result,0,1).astype("f2"))
        return np.clip(source+np.float32(strength)*(result-source),0,1) if strength!=1 else result

    @staticmethod
    def check_motion(motion, source):
        motion = np.asarray(motion,dtype="f4")
        if motion.shape!=(*source.shape[:2],2):
            raise ValueError("Motion must provide a current-to-previous XY vector per pixel")
        return motion

    @staticmethod
    def check_mask(mask, source):
        mask = np.asarray(mask)
        if mask.shape!=source.shape[:2] or mask.dtype!=np.bool_:
            raise ValueError("History validity must be a per-pixel Boolean mask")
        return mask
