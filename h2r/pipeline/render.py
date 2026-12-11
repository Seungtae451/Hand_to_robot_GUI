"""Render the robot from the video camera and composite it onto the hand-free background (MuJoCo, Apache-2.0)."""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")


class Compositor:
    def __init__(self, rm, width, height, hide=()):
        """hide: bodies not drawn (e.g. the robot's own head when the video camera sits inside it)."""
        import mujoco

        self.rm, self.w, self.h = rm, width, height
        self.r = mujoco.Renderer(rm.model, height, width)
        self.opt = mujoco.MjvOption()
        ids = {rm.body(b) for b in hide if rm.body(b) >= 0}
        for g in range(rm.model.ngeom):
            if rm.model.geom_bodyid[g] in ids:
                rm.model.geom_group[g] = 5
        self.opt.geomgroup[5] = 0

    def render(self, q, names, T_world_cam, K):
        rm = self.rm
        rm.set(names, q)
        rm.set_camera(T_world_cam, K, self.w, self.h)
        self.r.disable_segmentation_rendering()
        self.r.update_scene(rm.data, camera=rm.cam_id, scene_option=self.opt)
        rgb = self.r.render().copy()
        self.r.enable_segmentation_rendering()
        self.r.update_scene(rm.data, camera=rm.cam_id, scene_option=self.opt)
        seg = self.r.render()
        self.r.disable_segmentation_rendering()
        mask = seg[..., 0] >= 0
        return rgb, mask

    @staticmethod
    def composite(bg, rgb, mask, edge=0.8):
        from scipy.ndimage import gaussian_filter

        a = gaussian_filter(mask.astype(np.float32), edge)
        a = a[..., None]
        return (bg * (1 - a) + rgb * a).astype(np.uint8)

    def close(self):
        self.r.close()
