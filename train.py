# MIT License

# Copyright (c) 2023 OPPO

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import gc
import torch
from itertools import combinations
from random import randint
import random 
import sys 
import uuid
import time 
import json

import torchvision
import numpy as np 
import torch.nn.functional as F
import cv2
from tqdm import tqdm


sys.path.append("./thirdparty/gaussian_splatting")
from torch import Tensor
from typing import Dict, List, Optional, Tuple, Union
from typing_extensions import Literal, assert_never

from thirdparty.gaussian_splatting.utils.loss_utils import l1_loss, ssim, l2_loss, rel_loss
from helper_train import getrenderpip, getmodel, getloss, controlgaussians, reloadhelper, trbfunction, setgtisint8, getgtisint8
from thirdparty.gaussian_splatting.scene import Scene
from argparse import Namespace
from thirdparty.gsplat.gsplat.rendering import rasterization
from typing import Optional, Callable


from thirdparty.gaussian_splatting.helper3dg import getparser, getrenderparts
from thirdparty.gaussian_splatting.lpipsPyTorch import lpips
from thirdparty.gaussian_splatting.utils.image_utils import psnr, psnr_contiguous

from gsfixer.cogvideo.inference import GSFixer
from thirdparty.gaussian_splatting.scene.cameras import Camera


from os import makedirs
from PIL import Image
from pathlib import Path
import math
from torchvision.utils import save_image, make_grid

from camera_utils import (
    sample_novel_crop_views,
    to_numpy,
    project_to_rotation_matrix,
    get_camera_center_from_RT,
    get_translation_from_RC,
    check_same_camera_intrinsics,
    sample_interpolate_camera,
    get_camera_positions,
    get_ordered_camera_pair,
    fov_to_K,
)
from repair_utils import build_repair_cache
from eval_utils import render_set, compute_overall_metrics


def freezweights(model, screenlist):
    for k in screenlist:
        grad_tensor = getattr(getattr(model, k), 'grad')
        newgrad = torch.zeros_like(grad_tensor)
        setattr(getattr(model, k), 'grad', newgrad)
    return  


# temporal rasterize_splats
def rasterize_splats(
        self,
        timestamp: float,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Optional[Tensor] = None,
        rasterize_mode: Optional[Literal["classic", "antialiased"]] = None,
        camera_model: Optional[Literal["pinhole", "ortho", "fisheye"]] = None,
        basicfunction: Optional[Callable[[Tensor], Tensor]] = None,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        
        #screenspace_points = torch.zeros_like(self.get_xyz, dtype=self.get_xyz.dtype, requires_grad=True, device="cuda") + 0
        # try:
        #     screenspace_points.retain_grad()
        # except:
        #     pass
    
        means3D = self.get_xyz
        pointopacity = self.get_opacity

        trbfcenter = self.get_trbfcenter
        trbfscale = self.get_trbfscale
        pointtimes = torch.ones((self.get_xyz.shape[0],1), dtype=self.get_xyz.dtype, requires_grad=False, device="cuda") + 0 # 
        
        trbfdistanceoffset = timestamp * pointtimes - trbfcenter
        trbfdistance =  trbfdistanceoffset / torch.exp(trbfscale) 
        trbfoutput = basicfunction(trbfdistance)
        opacities = pointopacity * trbfoutput
    
    
         
        
        # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
        # rasterization does normalization internally
        tforpoly = trbfdistanceoffset.detach()
        means = means3D +  self._motion[:, 0:3] * tforpoly + self._motion[:, 3:6] * tforpoly * tforpoly + self._motion[:, 6:9] * tforpoly * tforpoly * tforpoly

        quats = self._rotation + tforpoly * self._omega  # unnormalized 
        #self.get_rotation(tforpoly)     #self.splats["quats"]  # [N, 4]
        scales = self.get_scaling               # torch.exp(self.splats["scales"])  # [N, 3]
        #opacities = torch.sigmoid(self.splats["opacities"])  # [N,]

        image_ids = kwargs.pop("image_ids", None)
        
        colors_precomp = self.get_features(tforpoly)
        
        colors = colors_precomp
        #colors = colors.unsqueeze(-1) # B, 3 , 1
        
        #torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        rasterize_mode = "classic"
        camera_model = camera_model
        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities.squeeze(-1),
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds)[None, :, :],  # [B, 4, 4]
            Ks=Ks[None, :, :],  # [B, 3, 3]
            width=width,
            height=height,
            packed=False,
            absgrad=False,
            sparse_grad=False,
            rasterize_mode=rasterize_mode,
            distributed=False,
            camera_model="pinhole",
            with_ut=False,
            with_eval3d=False,
            **kwargs,
        )
        if masks is not None:
            render_colors[~masks] = 0
        #
        #
        #        {
            # global batch and camera ids
        #     "batch_ids": batch_ids,
        #     "camera_ids": camera_ids,
        #     # local gaussian_ids
        #     "gaussian_ids": gaussian_ids,
        #     "radii": radii,
        #     "means2d": means2d,
        #     "depths": depths,
        #     "conics": conics,
        #     "opacities": opacities,
        # }
        #
        #info.update({"screenspace_points":screenspace_points})
        
        
        return render_colors, render_alphas, info


def gsplat_render(viewpoint_cam, gaussians):
    near_plane = 0.01
    far_plane = 100.0
    world_to_view = viewpoint_cam.world_view_transform
    width = viewpoint_cam.image_width
    height = viewpoint_cam.image_height
    image_ids = viewpoint_cam.image_name
    
    cam_to_world = torch.linalg.inv(world_to_view.transpose(0, 1))
    
    # compute from R.T 
    # w2c = np.zeros((4, 4))
    # w2c[:3, :3] = viewpoint_cam.R.transpose()
    # w2c[:3, 3] = viewpoint_cam.T
    # w2c[3, 3] = 1.0
    # cam_to_world = np.linalg.inv(w2c)
    # cam_to_world = torch.from_numpy(cam_to_world).cuda().float()
    
    Ks = fov_to_K(viewpoint_cam.FoVx, viewpoint_cam.FoVy , width, height)
    
    # RGB+ED
    renders, alphas, info = rasterize_splats(
        self=gaussians,
        timestamp=viewpoint_cam.timestamp,
        camtoworlds=cam_to_world,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=None,
        near_plane=near_plane,
        far_plane=far_plane,
        image_ids=image_ids,
        render_mode="RGB",
        masks=None,
        basicfunction = trbfunction,
    ) 
    renders = torch.permute(renders.squeeze(0), (2,0,1))
    return renders, alphas, info 


def train(dataset, opt, pipe, saving_iterations, debug_from, densify=0, duration=50, rgbfunction="rgbv1", rdpip="v2"):
    
    gsfixer = GSFixer(opt)

    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    first_iter = 0
    render, GRsetting, GRzer = getrenderpip(rdpip)

    print("use model {}".format(dataset.model))
    GaussianModel = getmodel(dataset.model) # gmodel, gmodelrgbonly
    
    gaussians = GaussianModel(dataset.sh_degree, rgbfunction)
    gaussians.trbfslinit = -1*opt.trbfslinit # 
    gaussians.preprocesspoints = opt.preprocesspoints 
    gaussians.addsphpointsscale = opt.addsphpointsscale 
    gaussians.raystart = opt.raystart

    rbfbasefunction = trbfunction
    scene = Scene(dataset, gaussians, duration=duration, loader=dataset.loader)
    

    currentxyz = gaussians._xyz 
    maxx, maxy, maxz = torch.amax(currentxyz[:,0]), torch.amax(currentxyz[:,1]), torch.amax(currentxyz[:,2])# z wrong...
    minx, miny, minz = torch.amin(currentxyz[:,0]), torch.amin(currentxyz[:,1]), torch.amin(currentxyz[:,2])
     

    if os.path.exists(opt.prevpath):
        print("load from " + opt.prevpath)
        reloadhelper(gaussians, opt, maxx, maxy, maxz,  minx, miny, minz)
   
    maxbounds = [maxx, maxy, maxz]
    minbounds = [minx, miny, minz]

    gaussians.training_setup(opt)
    
    numchannel = 9 

    bg_color = [1, 1, 1] if dataset.white_background else [0 for i in range(numchannel)]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    #if freeze != 1:
    first_iter = 0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    flag = 0
    flagtwo = 0
    depthdict = {}

    traincameralist = scene.getTrainCameras().copy()
    traincamdict = {}
    
    # testcameralist = scene.getTestCameras().copy()
    # testcamdict = {}
    
    test_views = scene.getTestCameras().copy()[0]

    # test_views_center =  get_camera_positions(test_views.R, test_views.T)
    
    # not used for research
    # train_camera_center_dict = {}
    # for cam in traincameralist:
    #     if cam.image_name not in train_camera_center_dict:
    #         train_camera_center_dict[cam.image_name] = np.sum(np.abs(get_camera_positions(cam.R,cam.T)-test_views_center)**2)
          
    
    
    # sorted_keys = sorted(train_camera_center_dict, key=train_camera_center_dict.get)
    #good_list = sorted_keys[:2] # 4

    
    # ============================================================
    # traincamdict[timeindex] = 当前时间点所有训练相机
    # good_list: 对训练相机 image_name 两两组合，供 GSFixer 插值
    # good_dict[group_idx][timeindex] = [cam0, cam1]
    # ============================================================
    traincamdict = {}
    for i in range(duration):
        traincamdict[i] = [
            cam for cam in traincameralist
            if cam.timestamp == i / duration
        ]

    def _camera_name_sort_key(name: str):
        try:
            return (0, int(name))
        except ValueError:
            return (1, name)

    # 从任一时间步取出当前训练集相机名（与 loader 划分一致，如 N3D: 1/10/13/20）
    train_camera_names = sorted(
        {cam.image_name for cam in traincamdict[0]},
        key=_camera_name_sort_key,
    )
    assert len(train_camera_names) >= 2, (
        f"GSFixer 至少需要 2 个训练相机，当前只有: {train_camera_names}"
    )

    good_list = [list(pair) for pair in combinations(train_camera_names, 2)]

    good_dict = {}
    for group_idx, camera_pair in enumerate(good_list):
        good_dict[group_idx] = {}

        for i in range(duration):
            good_dict[group_idx][i] = get_ordered_camera_pair(
                traincameralist=traincameralist,
                timestep=i,
                duration=duration,
                camera_pair=camera_pair,
            )

    repair_frame_interval = max(1, int(getattr(opt, "repair_frame_interval", 5)))
    repair_timesteps = list(range(0, duration, repair_frame_interval))

    print(f"train_camera_names: {train_camera_names}")
    print(f"good_list ({len(good_list)} pairs): {good_list}")
    print(f"good_dict group length: {len(good_dict)}")
    print(f"good_dict[0] timestep length: {len(good_dict[0])}")
    print(
        f"repair_frame_interval={repair_frame_interval}, "
        f"repair_timesteps ({len(repair_timesteps)}/{duration}): {repair_timesteps}"
    )

    for group_idx in good_dict:
        if 0 in good_dict[group_idx]:
            print(
                f"good_dict[{group_idx}][0] cameras: "
                f"{[cam.image_name for cam in good_dict[group_idx][0]]}"
            )

    print(f"traincamdict[0] cameras: {[cam.image_name for cam in traincamdict[0]]}")
    print(f"traincamdict length: {len(traincamdict)}")
    print(f"traincamdict[0] length: {len(traincamdict[0])}")
    
    if gaussians.ts is None :
        H,W = traincameralist[0].image_height, traincameralist[0].image_width
        gaussians.ts = torch.ones(1,1,H,W).cuda()

    scene.recordpoints(0, "start training")
                                                     
    flagems = 0  
    emscnt = 0
    lossdiect = {}
    ssimdict = {}
    depthdict = {}
    validdepthdict = {}
    emsstartfromiterations = opt.emsstart   



    selectedlength = 2
    lasterems = 0 
    gtisint8 = getgtisint8()
    
    print(f"gtisint8: {gtisint8}")
    

    
    for i in range(duration): # 0 to 4, -> (0.0, to 0.8)
        traincamdict[i] = [cam for cam in traincameralist if cam.timestamp == i/duration]
    
    testcamdict = {}
    for i in range(duration): # 0 to 4, -> (0.0, to 0.8)
        testcamdict[i] = [cam for cam in scene.getTestCameras().copy() if cam.timestamp == i/duration]
        
    repair_cache = {}
    valid_index_cache = {}

    for iteration in range(first_iter, opt.iterations + 1):
        #print(f"\n=== Iteration {iteration}/{opt.iterations} ===")        
        if iteration ==  opt.emsstart:
            flagems = 1 # start ems

        iter_start.record()
        gaussians.update_learning_rate(iteration)
        
        if (iteration - 1) == debug_from:
            pipe.debug = True
        if gaussians.rgbdecoder is not None:
            gaussians.rgbdecoder.train()

        if opt.batch > 1:
            gaussians.zero_gradient_cache()
            
            # ============================================================
            # 新增逻辑：
            #     随机选择一个相机组 repair_group_idx
            #
            # 后面 repair loss 使用：
            #     good_dict[repair_group_idx][timeindex]
            #     repair_cache[repair_group_idx][timeindex]
            # ============================================================
            timeindex = randint(0, duration - 1) # 0 to 49；GT 仍覆盖全部时间步
            repair_group_idx = randint(0, len(good_list) - 1)
            # repair 伪标签按 repair_frame_interval 稀疏采样，与 GT 时间步解耦
            repair_timeindex = random.choice(repair_timesteps)

            #timeindex = 0
            viewpointset = traincamdict[timeindex]
            camindex = random.sample(viewpointset, opt.batch)
            #repaired_rgb = None
            
            if(
                opt.repair
                and iteration >= opt.start_diffusion_iter
                and iteration < opt.diffusion_until_iter
                and (iteration - opt.start_diffusion_iter) % opt.diffusion_interval == 0
            ):
                print(
                    f"[CACHE] Refreshing repair cache at iteration {iteration} "
                    f"(repair_frame_interval={repair_frame_interval}, "
                    f"timesteps={len(repair_timesteps)})"
                )
                repair_cache.clear()
                valid_index_cache.clear()
                gc.collect()
                repair_cache, valid_index_cache = build_repair_cache(
                    gaussians,
                    good_dict,
                    duration,
                    gsfixer,
                    opt,
                    gsplat_render_fn=gsplat_render,
                    save_visualization=True,
                    visualization_root=os.path.join(
                        scene.model_path,
                        "repair_cache_visualization",
                    ),
                    cache_iter=iteration,
                    repair_timesteps=repair_timesteps,
                )
            
            if(opt.repair and iteration > opt.start_diffusion_iter and iteration < opt.diffusion_until_iter):
                
                regviewpointset = good_dict[repair_group_idx][repair_timeindex]
                
                if regviewpointset is None or len(regviewpointset) < 2:
                    repair_loss = 0.0

                else:
                    regcamindex = sample_interpolate_camera(
                        regviewpointset[0],
                        regviewpointset[1],
                        num_cameras=opt.diffusion_num_views,
                        include_endpoints=False,
                        generate_rays=False,
                        check_intrinsics=True,
                        name_prefix=f"diffusion_g{repair_group_idx}_t{repair_timeindex}",
                    )

                    frame_tensor_list = []
                    repair_loss = 0.0

                    try:
                        if regcamindex and len(regcamindex) > 0:
                            cached_valid_indices = None
                            if (
                                repair_group_idx in valid_index_cache
                                and repair_timeindex in valid_index_cache[repair_group_idx]
                            ):
                                cached_valid_indices = set(
                                    valid_index_cache[repair_group_idx][repair_timeindex]
                                )

                            for nv_idx, novel_cam in enumerate(regcamindex):
                                if (
                                    cached_valid_indices is not None
                                    and nv_idx not in cached_valid_indices
                                ):
                                    continue
                                try:
                                    rendering, _, _ = gsplat_render(novel_cam, gaussians)
                                    frame_tensor_list.append(torch.clamp(rendering, 0.0, 1.0))
                                except Exception:
                                    pass

                        if (
                            len(frame_tensor_list) > 0
                            and repair_group_idx in repair_cache
                            and repair_timeindex in repair_cache[repair_group_idx]
                        ):
                            predicted_novel_frames = torch.nn.functional.interpolate(
                                torch.stack(frame_tensor_list, dim=0),
                                size=(opt.diffusion_height, opt.diffusion_width),
                                mode="bilinear",
                                align_corners=False,
                            )

                            repaired_novel_frames = repair_cache[repair_group_idx][repair_timeindex].to(
                                device=predicted_novel_frames.device,
                                dtype=predicted_novel_frames.dtype,
                            )

                            if predicted_novel_frames.shape == repaired_novel_frames.shape:
                                # Same photometric combo as GT loss (reg=0):
                                # (1 - λ) * L1 + λ * (1 - SSIM)
                                Ll1_repair = l1_loss(
                                    predicted_novel_frames,
                                    repaired_novel_frames,
                                )
                                repair_loss = (
                                    (1.0 - opt.lambda_dssim) * Ll1_repair
                                    + opt.lambda_dssim
                                    * (
                                        1.0
                                        - ssim(
                                            predicted_novel_frames,
                                            repaired_novel_frames,
                                        )
                                    )
                                )

                    except Exception as e:
                        print(f"[WARN] repair loss computation failed: {e}")
                        repair_loss = 0.0
                        
            for i in range(opt.batch):
            
                viewpoint_cam = camindex[i]
                
                image, alphas, info  = gsplat_render(viewpoint_cam, gaussians)
                #image = image.clamp(0,1)
                radii = torch.sum(info["radii"].squeeze(0).squeeze(-1),dim=1)                 
                info["means2d"].retain_grad()
                viewspace_point_tensor = info["means2d"] 
                #viewspace_point_tensor.retain_grad()
                
                #viewspace_point_tensor = info["means2d"].squeeze(0) #info["screenspace_points"]
                #viewspace_point_tensor.retain_grad() # to enable means2d
                if gtisint8:
                    gt_image = viewpoint_cam.original_image.cuda().float()/255.0
                else:
                    gt_image = viewpoint_cam.original_image.float().cuda()   
                    
                if opt.gtmask: # for training with undistorted immerisve image, masking black pixels in undistorted image. 
                    mask = torch.sum(gt_image, dim=0) == 0
                    mask = mask.float()
                    image = image * (1- mask) +  gt_image * (mask)

                if opt.reg == 2:
                    Ll1 = l2_loss(image, gt_image)
                    loss = Ll1
                elif opt.reg == 3:
                    Ll1 = rel_loss(image, gt_image)
                    loss = Ll1
                else:
                    Ll1 = l1_loss(image, gt_image)
                    loss = getloss(opt, Ll1, ssim, image, gt_image, gaussians, radii)

                if flagems == 1:
                    if viewpoint_cam.image_name not in lossdiect:
                        lossdiect[viewpoint_cam.image_name] = loss.item()
                        ssimdict[viewpoint_cam.image_name] = ssim(image.clone().detach(), gt_image.clone().detach()).item()
                        
                if (i == 0 and opt.repair and iteration > opt.start_diffusion_iter and iteration < opt.diffusion_until_iter):
                    # Sinusoidal repair weight over the diffusion window: 0 → 1 → 0
                    #   w = sin(π * (iter - start) / (until - start)) * repair_weight
                    # repair_weight is the peak scale (default 1.0).
                    repair_total = max(
                        1, int(opt.diffusion_until_iter) - int(opt.start_diffusion_iter)
                    )
                    repair_step = int(iteration) - int(opt.start_diffusion_iter)
                    repair_step = min(max(repair_step, 0), repair_total)
                    scheduled_repair_weight = (
                        math.sin(math.pi * float(repair_step) / float(repair_total))
                        * float(opt.repair_weight)
                    )
                    loss += opt.batch * scheduled_repair_weight * repair_loss
                loss.backward()
                gaussians.cache_gradient()
                grad_viewspace = info["means2d"].grad.squeeze(0) # visibility_filter = radii > 0
                # https://github.com/nerfstudio-project/gsplat/issues/298
                # https://github.com/nerfstudio-project/gsplat/blob/5fc940b648e32218ba0979355d7e4d7910f54476/gsplat/strategy/default.py#L201-L207
                grad_viewspace[..., 0] *= info["width"] / 2.0 # normlize gradient
                grad_viewspace[..., 1] *= info["height"] / 2.0 
                
                #grad_viewspace += grad_viewspace_first
                
                #grad_viewspace_first = grad_viewspace.clone()
                gaussians.optimizer.zero_grad(set_to_none = True)# 

            
            iter_end.record()
            gaussians.set_batch_gradient(opt.batch)
             # note we retrieve the correct gradient except the mask
        else:
            raise NotImplementedError("Batch size 1 is not supported")
        
        if opt.freeze ==1:
            freezweights(gaussians, ["_omega"])#
                
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, duration)

            # Densification and pruning heremotion_threshold
            visibility_filter = radii > 0
            if iteration < opt.densify_until_iter :
                # 76537
                # 428323
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats_by_grad(grad_viewspace, visibility_filter)
                
                # onetime
                #gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                #gaussians.add_densification_stats_by_grad(grad_viewspace, visibility_filter)
                
            #flag = controlgaussians(opt, gaussians, densify, iteration, scene,  visibility_filter, radii, viewspace_point_tensor, flag,  traincamerawithdistance=None, maxbounds=maxbounds,minbounds=minbounds)
            
            if iteration < opt.densify_until_iter :
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    if flag < opt.desicnt :
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        gaussians.densify_pruneclone(opt.densify_grad_threshold, opt.opthr, scene.cameras_extent, size_threshold)
                        #gaussians.densify_pruneclone_remove_max(opt.densify_grad_threshold, opt.opthr, scene.cameras_extent, size_threshold)
                        flag+=1
                    else:
                        if iteration > 1000 and iteration % opt.opacity_reset_interval > 1000  and iteration < 6000 :  # 9000 6000 10000
                            prune_mask   = (gaussians.get_opacity < opt.opthr).squeeze()                                
                            gaussians.prune_points(prune_mask)
                            torch.cuda.empty_cache()
                            scene.recordpoints(iteration, "addionally prune_mask")
                        else:
                            pass 
                                                            
            if iteration % opt.opacity_reset_interval == 0 and iteration < 6000 : # 10000
                    scene.gaussians.reset_opacity()
            
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                
                gaussians.optimizer.zero_grad(set_to_none = True)
            
            #if iteration == opt.iterations: #opt.iterations: # opt.iterations  opt.iteration
            # if iteration == opt.iterations : # 25000
            #     render_set(testcamdict, duration, dataset, scene.model_path, "test", iteration, scene.getTestCameras(), scene.gaussians, pipe, background, rbfbasefunction, rdpip, False)
                
            if iteration == opt.iterations:
                compute_overall_metrics(
                    iteration=iteration,
                    scene=scene,
                    traincamdict=traincamdict,
                    testcamdict=testcamdict,
                    duration=duration,
                    dataset=dataset,
                    pipe=pipe,
                    background=background,
                    rbfbasefunction=rbfbasefunction,
                    rdpip=rdpip,
                    original_int8=False,
                    gsplat_render_fn=gsplat_render,
                )
                            
                        
if __name__ == "__main__":
    
    # args from 3dgs
    args, lp_extract, op_extract, pp_extract = getparser()
    setgtisint8(op_extract.gtisint8)
    os.environ['usemvaw'] = str(op_extract.usemvaw)
    
    os.environ["WORLD_SCALE"] = str("1.0")
    train(lp_extract, op_extract, pp_extract, args.save_iterations, args.debug_from, densify=args.densify, duration=args.duration, rgbfunction=args.rgbfunction, rdpip=args.rdpip)

    # All done
    print("\nTraining complete.")
