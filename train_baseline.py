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
import torch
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
from os import makedirs
from PIL import Image
from pathlib import Path
import math

def freezweights(model, screenlist):
    for k in screenlist:
        grad_tensor = getattr(getattr(model, k), 'grad')
        newgrad = torch.zeros_like(grad_tensor)
        setattr(getattr(model, k), 'grad', newgrad)
    return  




def fov_to_K(fov_x, fov_y, width, height):
    fx = width  / (2 * math.tan(fov_x * 0.5))
    fy = height / (2 * math.tan(fov_y * 0.5))
    cx = width * 0.5
    cy = height * 0.5
    return torch.tensor([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]
    ]).cuda()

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
    
def train(dataset, opt, pipe, saving_iterations, debug_from, densify=0, duration=50, rgbfunction="rgbv1", rdpip="v2"):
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
    
    test_views = scene.getTestCameras().copy()[0]
    
    # print(f"len(train_views): {len(scene.getTrainCameras())}")
    
    # print("="*60)
    # print("【1. 整体对象类型】")
    # print(f"test_views 类型: {type(test_views)}")
    # print("="*60)

    # # ========== 1. 图像相关：GT真值图、分辨率、掩码 ==========
    # print("\n【2. 图像数据信息】")
    # if hasattr(test_views, "original_image") and test_views.original_image is not None:
    #     img = test_views.original_image
    #     print(f"original_image 数据类型: {type(img)}")
    #     print(f"original_image tensor shape [C,H,W]: {img.shape}")
    #     print(f"original_image dtype: {img.dtype}, device: {img.device}")
    #     print(f"图像像素值域 min={img.min().item():.4f}, max={img.max().item():.4f}")
    # else:
    #     print("original_image=None（nogt推理模式，无真值图像）")

    # # 修正宽高字段
    # w = test_views.image_width
    # h = test_views.image_height
    # print(f"图像宽(image_width): {w}, 图像高(image_height): {h}")

    # if hasattr(test_views, "gt_alpha_mask") and test_views.gt_alpha_mask is not None:
    #     mask = test_views.gt_alpha_mask
    #     print(f"gt_alpha_mask shape [1,H,W]: {mask.shape}, dtype:{mask.dtype}")
    # else:
    #     print("gt_alpha_mask = None，无alpha掩码")

    # # ========== 2. 相机C2W外参(R/T) ==========
    # print("\n【3. 相机C2W外参(R/T)】")
    # R = test_views.R
    # T = test_views.T
    # print(f"R(旋转矩阵) 类型:{type(R)}, shape={R.shape}")
    # print(f"R = \n{R}")
    # print(f"T(平移向量) 类型:{type(T)}, shape={T.shape}")
    # print(f"T = {T}")

    # # ========== 3. 内参FOV、归一化主点cxr/cyr ==========
    # print("\n【4. 视场角&归一化主点】")
    # print(f"FoVX(水平视场角rad): {test_views.FoVx:.6f}, FoVY(垂直视场角rad): {test_views.FoVy:.6f}")
    # if hasattr(test_views, "cxr") and hasattr(test_views, "cyr"):
    #     print(f"cxr(归一化cx偏移): {test_views.cxr:.4f}, cyr(归一化cy偏移): {test_views.cyr:.4f}")
    # else:
    #     print("cxr/cyr：使用默认中心投影，无自定义偏移参数")

    # # ========== 4. 4D时序timestamp ==========
    # print("\n【5. 时序参数（4D关键）】")
    # print(f"timestamp(归一化0~1): {test_views.timestamp:.6f}")

    # # ========== 5. 真实光栅远近裁剪znear/zfar（替换原near/far） ==========
    # print("\n【6. 光栅真实远近裁剪面】")
    # print(f"znear: {test_views.znear:.4f}, zfar: {test_views.zfar:.4f}")

    # # ========== 6. 相机编号标识 ==========
    # print("\n【7. 相机标识信息】")
    # print(f"image_name(相机编号字符串): {test_views.image_name}")
    # print(f"uid: {test_views.uid}, colmap_id: {test_views.colmap_id}")

    # # ========== 7. 光线参数 rayo / rayd ==========
    # print("\n【8. 自定义光线参数】")
    # print(f"rayo = {test_views.rayo is not None}, rayd={test_views.rayd is not None}")
    # if test_views.rayo is not None:
    #     print(f"rayo tensor shape: {test_views.rayo.shape}")
    #     print(f"rayd tensor shape: {test_views.rayd.shape}")
    # print("="*60)
    
        
    def get_camera_positions(R, t):
        Rt = np.zeros((4, 4))
        Rt[:3, :3] = R.transpose()
        Rt[:3, 3] = t
        Rt[3, 3] = 1.0

        C2W = np.linalg.inv(Rt)
        cam_center = C2W[:3, 3]
        return cam_center
    
    
    test_views_center =  get_camera_positions(test_views.R, test_views.T)
    
    # not used for research
    train_camera_center_dict = {}
    for cam in traincameralist:
        if cam.image_name not in train_camera_center_dict:
            train_camera_center_dict[cam.image_name] = np.sum(np.abs(get_camera_positions(cam.R,cam.T)-test_views_center)**2)
          
    
    
    sorted_keys = sorted(train_camera_center_dict, key=train_camera_center_dict.get)
    good_list = sorted_keys[:2] # 4
            
    
    good_dict = {}
    for i in range(duration): # 0 to 4, -> (0.0, to 0.8)
        traincamdict[i] = [cam for cam in traincameralist if cam.timestamp == i/duration]
        #traincamdict[i] = [cam for cam in traincameralist if cam.timestamp == i/duration and cam.image_name not in good_list]
        good_dict[i] = [cam for cam in traincameralist if cam.timestamp == i/duration and cam.image_name in good_list]
    
    print(f"good_list: {good_list}")
    print(f"good_dict length:{len(good_dict)}")
    print(f"good_dict keys length: {len(good_dict[0])}")
    
    print(f"good_dict[0] cameras: {[cam.image_name for cam in good_dict[0]]}")
    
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
        
    for iteration in range(first_iter, opt.iterations + 1):        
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
            timeindex = randint(0, duration-1) # 0 to 49
            viewpointset = traincamdict[timeindex]
            camindex = random.sample(viewpointset, opt.batch)
            
             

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
            if iteration == opt.iterations: # 25000
                render_set(testcamdict, duration, dataset, scene.model_path, "test", iteration, scene.getTestCameras(), scene.gaussians, pipe, background, rbfbasefunction, rdpip, False)
                return 
            
            
            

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
        




def render_set(maskdict, duration, dataset, model_path, name, iteration, views, gaussians, pipeline, background, rbfbasefunction, rdpip, original_int8):
    render, GRsetting, GRzer = getrenderpip(rdpip) 
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    render_path_gamma = os.path.join(model_path, name, "ours_{}".format(iteration), "renders_gamma")
    gts_path_gamma = os.path.join(model_path, name, "ours_{}".format(iteration), "gt_gamma")
    
    
    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    
    makedirs(render_path_gamma, exist_ok=True)
    makedirs(gts_path_gamma, exist_ok=True)
    
    
    # if gaussians.rgbdecoder is not None:
    #     gaussians.rgbdecoder.cuda()
    #     gaussians.rgbdecoder.eval()
    statsdict = {}

    scales = gaussians.get_scaling

    scalemax = torch.amax(scales).item()
    scalesmean = torch.amin(scales).item()
     
    op = gaussians.get_opacity
    opmax = torch.amax(op).item()
    opmean = torch.mean(op).item()

    statsdict["scales_max"] = scalemax
    statsdict["scales_mean"] = scalesmean

    statsdict["op_max"] = opmax
    statsdict["op_mean"] = opmean 


    statspath = os.path.join(model_path, "stat_" + str(iteration) + ".json")
    with open(statspath, 'w') as fp:
            json.dump(statsdict, fp, indent=True)


    psnrs = []
    lpipss = []
    lpipssvggs = []

    full_dict = {}
    per_view_dict = {}
    ssims = []
    ssimsv2 = []
    scene_dir = model_path
    image_names = []
    times = []

    full_dict[scene_dir] = {}
    per_view_dict[scene_dir] = {}
    
    
    ssims_gamma = []
    lpipss_gamma = []
    lpipssvggs_gamma = []
    psnrs_gamma = []
  

    full_dict[scene_dir][iteration] = {}
    per_view_dict[scene_dir][iteration] = {}


    if rdpip == "train_ours_full":
        # full model faster now when use fuse the rendering part (MLP) into cuda, same as 3dgs and instant-NGP. 
        render, GRsetting, GRzer = getrenderpip("test_ours_full_fused")
    elif rdpip == "train_ours_lite":
        render, GRsetting, GRzer = getrenderpip("test_ours_lite") 
    elif rdpip == "train_ours_fullss":
        render, GRsetting, GRzer = getrenderpip("test_ours_fullss_fused") # 
    elif rdpip == "train_ours_litess":
        render, GRsetting, GRzer = getrenderpip("test_ours_litess") # 
    
    else:
        render, GRsetting, GRzer = getrenderpip(rdpip) 

    sorted_views = sorted(views, key=lambda x: x.timestamp)
    
    

    
    start_index = os.path.basename(dataset.source_path)
    start_index = int(start_index.removeprefix("colmap_"))
    
    def linear_to_srgb(img):
        img = torch.clamp(img, 0.0, 1.0)
        return torch.where(
            img <= 0.0031308,
            12.92 * img,
            1.055 * torch.pow(img, 1.0 / 2.4) - 0.055
        )


    def gamma_correct(img, gamma=2.2):
        return torch.clamp(img, 0.0, 1.0) ** (1.0 / gamma)

    for idx, view in enumerate(tqdm(views, desc="Rendering and metric progress")):
        #renderingpkg = render(view, gaussians, pipeline, background, scaling_modifier=1.0, basicfunction=rbfbasefunction,  GRsetting=GRsetting, GRzer=GRzer) # C x H x W
        #rendering = renderingpkg["render"]
        rendering, alphas, info = gsplat_render(view, gaussians)
        rendering = torch.clamp(rendering, 0, 1.0)
        gt = view.original_image[0:3, :, :].cuda().float()
        ssims.append(ssim(rendering.unsqueeze(0),gt.unsqueeze(0))) 
        
        #
        psnrs.append(psnr_contiguous(rendering.unsqueeze(0), gt.unsqueeze(0)))
        lpipss.append(lpips(rendering.unsqueeze(0), gt.unsqueeze(0), net_type='alex')) #
        lpipssvggs.append( lpips(rendering.unsqueeze(0), gt.unsqueeze(0), net_type='vgg'))

        rendernumpy = rendering.permute(1,2,0).detach().cpu().numpy()
        gtnumpy = gt.permute(1,2,0).detach().cpu().numpy()
        



        
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(start_index+idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(start_index+idx) + ".png"))
        image_names.append('{0:05d}'.format(start_index+idx) + ".png")

    
    
    for idx, view in enumerate(tqdm(views, desc="Rendering and metric progress")):
        #renderingpkg = render(view, gaussians, pipeline, background, scaling_modifier=1.0, basicfunction=rbfbasefunction,  GRsetting=GRsetting, GRzer=GRzer) # C x H x W
        #rendering = renderingpkg["render"]
        rendering, alphas, info  = gsplat_render(view, gaussians)
        
        rendering = torch.clamp(rendering, 0, 1.0)
        gt = view.original_image[0:3, :, :].cuda().float()
        
        #ssims.append(ssim(rendering.unsqueeze(0),gt.unsqueeze(0))) 

        # psnrs.append(psnr(rendering.unsqueeze(0), gt.unsqueeze(0)))
        # lpipss.append(lpips(rendering.unsqueeze(0), gt.unsqueeze(0), net_type='alex')) #
        # lpipssvggs.append( lpips(rendering.unsqueeze(0), gt.unsqueeze(0), net_type='vgg'))


        rendering_g = gamma_correct(rendering)
        gt_g = gamma_correct(gt)

        ssims_gamma.append(
            ssim(rendering_g.unsqueeze(0), gt_g.unsqueeze(0))
        )

        psnrs_gamma.append(
            psnr_contiguous(rendering_g.unsqueeze(0), gt_g.unsqueeze(0))
        )

        lpipss_gamma.append(
            lpips(rendering_g.unsqueeze(0), gt_g.unsqueeze(0), net_type='alex')
        )

        lpipssvggs_gamma.append(
            lpips(rendering_g.unsqueeze(0), gt_g.unsqueeze(0), net_type='vgg')
        )


        torchvision.utils.save_image(rendering_g, os.path.join(render_path_gamma, '{0:05d}'.format(start_index+idx) + ".png"))
        torchvision.utils.save_image(gt_g, os.path.join(gts_path_gamma, '{0:05d}'.format(start_index+idx) + ".png"))
        image_names.append('{0:05d}'.format(start_index+idx) + ".png")
        


    for idx, view in enumerate(tqdm(views, desc="release gt images cuda memory for timing")):
        view.original_image = None #.detach()  
        torch.cuda.empty_cache()

    # start timing
    for _ in range(4):
        for idx, view in enumerate(tqdm(views, desc="timing ")):

            renderpack = render(view, gaussians, pipeline, background, scaling_modifier=1.0, basicfunction=rbfbasefunction,  GRsetting=GRsetting, GRzer=GRzer)#["time"] # C x H x W
            render_cost = renderpack["cost"]
            if idx > 10: #warm up
                times.append(render_cost)

    print(np.mean(np.array(times)))
    if len(views) > 0:
        full_dict[model_path][iteration].update({"num_views": len(views), "SSIM": torch.tensor(ssims).mean().item(),
                                        "PSNR": torch.tensor(psnrs).mean().item(),
                                        "LPIPS": torch.tensor(lpipss).mean().item(),
                                        "ssimsv2": None,
                                        "LPIPSVGG": torch.tensor(lpipssvggs).mean().item(),
                                        
                                        "SSIMGAMA": torch.tensor(ssims_gamma).mean().item(),
                                        "PSNRGAMA": torch.tensor(psnrs_gamma).mean().item(),
                                        "LPIPSGAMA": torch.tensor(lpipss_gamma).mean().item(),
                                        "LPIPSVGGGAMA": torch.tensor(lpipssvggs).mean().item(),
                                        
                                        "times": torch.tensor(times).mean().item() if times else None})
        
        per_view_dict[model_path][iteration].update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                                                                "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                                                                "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)},
                                                                "ssimsv2": {name: v for v, name in zip(torch.tensor(ssimsv2).tolist(), image_names)},
                                                                "LPIPSVGG": {name: lpipssvgg for lpipssvgg, name in zip(torch.tensor(lpipssvggs).tolist(), image_names)},})
        
            
            
        with open(model_path + "/" + str(iteration) + "_runtimeresults.json", 'w') as fp:
            json.dump(full_dict, fp, indent=True)

        with open(model_path + "/" + str(iteration) + "_runtimeperview.json", 'w') as fp:
            json.dump(per_view_dict, fp, indent=True)
            
            
if __name__ == "__main__":
    
    # args from 3dgs
    args, lp_extract, op_extract, pp_extract = getparser()
    setgtisint8(op_extract.gtisint8)
    os.environ['usemvaw'] = str(op_extract.usemvaw)
    
    os.environ["WORLD_SCALE"] = str("1.0")
    train(lp_extract, op_extract, pp_extract, args.save_iterations, args.debug_from, densify=args.densify, duration=args.duration, rgbfunction=args.rgbfunction, rdpip=args.rdpip)

    # All done
    print("\nTraining complete.")
