#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from utils.graphics_utils import BasicPointCloud
import glob
import natsort
from simple_knn._C import distCUDA2
import torch
from helper_scene import get_world_scale, get_down_sample_density
class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    near: float
    far: float
    timestamp: float
    pose: np.array 
    hpdirecitons: np.array
    cxr: float
    cyr: float
    

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str
    
# def getNerfppNorm(cam_info):
#     def get_center_and_diag(cam_centers):
#         cam_centers = np.hstack(cam_centers)
#         avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
#         center = avg_cam_center
#         dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
#         diagonal = np.max(dist)
#         return center.flatten(), diagonal

#     cam_centers = []

#     for cam in cam_info:
#         W2C = getWorld2View2(cam.R, cam.T)
#         C2W = np.linalg.inv(W2C)
#         cam_centers.append(C2W[:3, 3:4])

#     center, diagonal = get_center_and_diag(cam_centers)
#     radius = diagonal * 1.1

#     translate = -center

#     return {"translate": translate, "radius": radius}



def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center
    world_scale = get_world_scale()
    
    return {"translate": translate, "radius": radius*world_scale}


def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):
    cam_infos = []

    # pose in llff. pipeline by hypereel 
    originnumpy = os.path.join(os.path.dirname(os.path.dirname(images_folder)), "poses_bounds.npy")
    with open(originnumpy, 'rb') as numpy_file:
        poses_bounds = np.load(numpy_file)


        poses = poses_bounds[:, :15].reshape(-1, 3, 5)
        bounds = poses_bounds[:, -2:]


        near = bounds.min() * 0.95
        far = bounds.max() * 1.05
        
        poses = poses_bounds[:, :15].reshape(-1, 3, 5) # 19, 3, 5





        H, W, focal = poses[0, :, -1]
        cx, cy = W / 2.0, H / 2.0

        K = np.eye(3)
        K[0, 0] = focal * W / W / 2.0
        K[0, 2] = cx * W / W / 2.0
        K[1, 1] = focal * H / H / 2.0
        K[1, 2] = cy * H / H / 2.0
        
        imageH = int (H//2) # note hard coded to half of the original image size
        imageW = int (W//2)
      
    totalcamname = []
    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        totalcamname.append(extr.name)
    
    sortedtotalcamelist =  natsort.natsorted(totalcamname)
    sortednamedict = {}
    for i in  range(len(sortedtotalcamelist)):
        sortednamedict[sortedtotalcamelist[i]] = i # map each cam with a number
     

    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]




        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)
        
            #rot = im.R() GSplat
            #trans = im.tvec.reshape(3, 1)
            #w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            #w2c_mats.append(w2c)
            #

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"



       
        for j in range(startime, startime+ int(duration)):
            image_path = os.path.join(images_folder, os.path.basename(extr.name))
            image_name = os.path.basename(image_path).split(".")[0]
            image_path = image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)
            assert os.path.exists(image_path), "Image {} does not exist!".format(image_path)
            image = Image.open(image_path)
            if j == startime:
                # cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=hpposes[sortednamedict[os.path.basename(extr.name)]], hpdirecitons=hpdirecitons,cxr=0.0, cyr=0.0)
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=1, hpdirecitons=1,cxr=0.0, cyr=0.0)

            else:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=None, hpdirecitons=None, cxr=0.0, cyr=0.0)
            cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos


def readColmapCamerasTechnicolor(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):

    cam_infos = []
    totalcamname = []
    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        totalcamname.append(extr.name)
    
    sortedtotalcamelist =  natsort.natsorted(totalcamname)
    sortednamedict = {}
    for i in  range(len(sortedtotalcamelist)):
        sortednamedict[sortedtotalcamelist[i]] = i # map each cam with a number

    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"



       
        for j in range(startime, startime+ int(duration)):
            image_path = os.path.join(images_folder, os.path.basename(extr.name))
            image_name = os.path.basename(image_path).split(".")[0]
            image_path = image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)


        
            cxr =   ((intr.params[2] )/  width - 0.5) 
            cyr =   ((intr.params[3] ) / height - 0.5) 

            K = np.eye(3)
            K[0, 0] = focal_length_x #* 0.5
            K[0, 2] = intr.params[2] #* 0.5 
            K[1, 1] = focal_length_y #* 0.5
            K[1, 2] = intr.params[3] #* 0.5



            halfH = round(height / 2.0 )
            halfW = round(width / 2.0 )
            
            assert os.path.exists(image_path), "Image {} does not exist!".format(image_path)

            
            image = Image.open(image_path)


            if j == startime:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=1, hpdirecitons=1, cxr=cxr, cyr=cyr)
            else:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=None, hpdirecitons=None,  cxr=cxr, cyr=cyr)
            cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos



def normalize(v):
    return v / np.linalg.norm(v)


def readColmapCamerasMv(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):
    cam_infos = []
    from utils.graphics_utils import getWorld2View2, getProjectionMatrix, getProjectionMatrixCV


    for idx, key in enumerate(cam_extrinsics): 
        sys.stdout.write('\r')
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]

        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)
        
        world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()

        cxr =   ((intr.params[2] )/  width - 0.5) 
        cyr =   ((intr.params[3] ) / height - 0.5) 
 
        if extr.name == "cam00.png":
            if intr.model=="SIMPLE_PINHOLE":
                focal_length_x = intr.params[0]
                FovY = focal2fov(focal_length_x, height)
                FovX = focal2fov(focal_length_x, width)
            elif intr.model=="PINHOLE":
                focal_length_x = intr.params[0]
                focal_length_y = intr.params[1]
                FovY = focal2fov(focal_length_y, height)
                FovX = focal2fov(focal_length_x, width)
            else:
                assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

            if cyr != 0.0 :
                cxr = cxr
                cyr = cyr
                projection_matrix = getProjectionMatrixCV(znear=0.01, zfar=100.0, fovX=FovX, fovY=FovY, cx=cxr, cy=cyr).transpose(0,1).cuda()
            else:
                projection_matrix = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=FovX, fovY=FovY).transpose(0,1).cuda()

            camera_center = world_view_transform.inverse()[3, :3]

            projectinverse = projection_matrix.T.inverse()
            camera2wold = world_view_transform.T.inverse()
            
            ndccamera = torch.Tensor((0, 0, 1, 1)).cuda()
            ndccamera = ndccamera.unsqueeze(0) # 1, 4
            projected = ndccamera @ projectinverse.T # 1, 4,  @ 4,4 
            diretioninlocal = projected / projected[:,3:] #v 
            direction = diretioninlocal[:,:3] @ camera2wold[:3,:3].T 
            rays_d = torch.nn.functional.normalize(direction, p=2.0, dim=-1)  

            target = camera_center + rays_d * 30.0
            break 

        
    radiace = 1.0

    for i in range(240):
        theta = i / 240.0 * 4 * np.pi
        newcameracenter = camera_center + radiace * torch.Tensor((np.cos(theta), np.sin(theta), 2.0 + 2.0*np.sin(theta))).cuda()
        
        newforward_vector = target - newcameracenter
        newforward_vector = newforward_vector.cpu().numpy()

        right_vector = R[:, 0]  # First column
        up_vector = R[:, 1]    # Second column
        forward_vector = R[:, 2]  # Third column

        newright = normalize(np.cross(up_vector, newforward_vector))
        up = normalize(np.cross(newforward_vector, newright))

        newR = np.eye(3)
        newR[:, 0] = newright 
        newR[:, 1] = up
        newR[:, 2] = normalize(newforward_vector) 


        C2W = np.zeros((4, 4))
        C2W[:3, :3] = newR
        C2W[:3, 3] = newcameracenter.cpu().numpy()
        C2W[3, 3] = 1.0
        rt = np.linalg.inv(C2W)  
        newt = rt[:3, 3]
        
        image_name = "mv_" + str(i)
        uid = i

        time = (i)/240
        cam_info = CameraInfo(uid=uid, R=newR, T=newt, FovY=FovY, FovX=FovX, image=None, image_path=None, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=time, pose=1, hpdirecitons=0, cxr=0.0, cyr=0.0)
        
        cam_infos.append(cam_info)
        
    sys.stdout.write('\n')
    return cam_infos


def readColmapCamerasImmersive(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):
    cam_infos = []

      
    totalcamname = []
    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        totalcamname.append(extr.name)
    
    sortedtotalcamelist =  natsort.natsorted(totalcamname)
    sortednamedict = {}
    for i in  range(len(sortedtotalcamelist)):
        sortednamedict[sortedtotalcamelist[i]] = i # map each cam with a number

    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"


        # if extr.name not in ["camera_0005.png", "camera_0001.png"]:
        #         continue 
       
        for j in range(startime, startime+ int(duration)):
            # image_path = os.path.join(images_folder, os.path.basename(extr.name))
            # image_name = os.path.basename(image_path).split(".")[0]
            # image_path = image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)

            parentfolder = os.path.dirname(images_folder)
            parentfolder = os.path.dirname(parentfolder)
            image_name = extr.name.split(".")[0]

            rawvideofolder = os.path.join(parentfolder,os.path.basename(image_name))

            image_path = os.path.join(rawvideofolder, str(j) + ".png")
            
            #image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)
            
            # K = np.eye(3)
            # K[0, 0] = focal_length_x * 0.5
            # K[0, 2] = intr.params[2] * 0.5 
            # K[1, 1] = focal_length_y * 0.5
            # K[1, 2] = intr.params[3] * 0.5


        
            cxr =   ((intr.params[2] )/  width - 0.5) 
            cyr =   ((intr.params[3] ) / height - 0.5) 

            K = np.eye(3)
            K[0, 0] = focal_length_x #* 0.5
            K[0, 2] = intr.params[2] #* 0.5 
            K[1, 1] = focal_length_y #* 0.5
            K[1, 2] = intr.params[3] #* 0.5


            if not os.path.exists(image_path):
                image_path = image_path.replace("_S14","")
            assert os.path.exists(image_path), "Image {} does not exist!".format(image_path)
            image = Image.open(image_path)
            if j == startime:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=1, hpdirecitons=1, cxr=cxr, cyr=cyr)
            else:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=None, hpdirecitons=None,  cxr=cxr, cyr=cyr)
            cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos





def readColmapCamerasImmersiveTestonly(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):
    cam_infos = []

      
    totalcamname = []
    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        totalcamname.append(extr.name)
    
    sortedtotalcamelist =  natsort.natsorted(totalcamname)
    sortednamedict = {}
    for i in  range(len(sortedtotalcamelist)):
        sortednamedict[sortedtotalcamelist[i]] = i # map each cam with a number

    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)
        # T[1] = T[1] + 0.2  # y incrase by 1
        # T[2] = T[2] + 0.65 
        # T[0] = T[0] + 0.65 # x by 0.65
        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"



       
        for j in range(startime, startime+ int(duration)):
            # image_path = os.path.join(images_folder, os.path.basename(extr.name))
            # image_name = os.path.basename(image_path).split(".")[0]
            # image_path = image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)

            parentfolder = os.path.dirname(images_folder)
            parentfolder = os.path.dirname(parentfolder)
            image_name = extr.name.split(".")[0]

            rawvideofolder = os.path.join(parentfolder,os.path.basename(image_name))

            image_path = os.path.join(rawvideofolder, str(j) + ".png")
            
            #image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)
            
            # K = np.eye(3)
            # K[0, 0] = focal_length_x * 0.5
            # K[0, 2] = intr.params[2] * 0.5 
            # K[1, 1] = focal_length_y * 0.5
            # K[1, 2] = intr.params[3] * 0.5


        
            cxr =   ((intr.params[2] )/  width - 0.5) 
            cyr =   ((intr.params[3] ) / height - 0.5) 

            K = np.eye(3)
            K[0, 0] = focal_length_x #* 0.5
            K[0, 2] = intr.params[2] #* 0.5 
            K[1, 1] = focal_length_y #* 0.5
            K[1, 2] = intr.params[3] #* 0.5



            #halfH = round(height / 2.0 )
            #halfW = round(width / 2.0 )
            if not os.path.exists(image_path):
                image_path = image_path.replace("_S14","")
            assert os.path.exists(image_path), "Image {} does not exist!".format(image_path)

            if image_name == "camera_0001":
                image = Image.open(image_path)
            else:
                image = None 
            if j == startime:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=1, hpdirecitons=1, cxr=cxr, cyr=cyr)
            else:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=None, hpdirecitons=None,  cxr=cxr, cyr=cyr)
            cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    times = np.vstack([vertices['t']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals, times=times)

def storePly(path, xyzt, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),('t','f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    xyz = xyzt[:, :3]
    normals = np.zeros_like(xyz)

    elements = np.empty(xyzt.shape[0], dtype=dtype)
    attributes = np.concatenate((xyzt, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfoImmersive(path, images, eval, llffhold=8, multiview=False, duration=50, testonly=False ):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    
    near = 0.01
    far = 100

    starttime = os.path.basename(path).split("_")[1] # colmap_0, 
    assert starttime.isdigit(), "Colmap folder name must be colmap_<startime>_<duration>!"
    starttime = int(starttime)
    
    # readColmapCamerasImmersiveTestonly
    if testonly:
        cam_infos_unsorted = readColmapCamerasImmersiveTestonly(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), near=near, far=far, startime=starttime, duration=duration)
    else:
        cam_infos_unsorted = readColmapCamerasImmersive(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), near=near, far=far, startime=starttime, duration=duration)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
     

    if eval:
        train_cam_infos =  cam_infos[duration:]  # + cam_infos[:duration] # for demo only
        test_cam_infos = cam_infos[:duration]
        uniquecheck = []
        for cam_info in test_cam_infos:
            if cam_info.image_name not in uniquecheck:
                uniquecheck.append(cam_info.image_name)
        assert len(uniquecheck) == 1 
        
        sanitycheck = []
        for cam_info in train_cam_infos:
            if cam_info.image_name not in sanitycheck:
                sanitycheck.append(cam_info.image_name)
        for testname in uniquecheck:
            assert testname not in sanitycheck
    else:  
        train_cam_infos = cam_infos # for demo without eval
        test_cam_infos = cam_infos[:duration]




    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    totalply_path = os.path.join(path, "sparse/0/points3D_total" + str(duration) + ".ply")
    
    # if os.path.exists(ply_path):
    #     os.remove(ply_path)
    
    
    # if os.path.exists(totalply_path):
    #     os.remove(totalply_path)
    
    if not os.path.exists(totalply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        totalxyz = []
        totalrgb = []
        totaltime = []

        takeoffset = 0
        for i in range(starttime, starttime + duration):
            thisbin_path = os.path.join(path, "sparse/0/points3D.bin").replace("colmap_"+ str(starttime), "colmap_" + str(i), 1)
            xyz, rgb, _ = read_points3D_binary(thisbin_path)
            
            totalxyz.append(xyz)
            totalrgb.append(rgb)
            totaltime.append(np.ones((xyz.shape[0], 1)) * (i-starttime) / duration)
        xyz = np.concatenate(totalxyz, axis=0)
        rgb = np.concatenate(totalrgb, axis=0)
        totaltime = np.concatenate(totaltime, axis=0)
        assert xyz.shape[0] == rgb.shape[0]  
        xyzt =np.concatenate( (xyz, totaltime), axis=1)     
        storePly(totalply_path, xyzt, rgb)
    try:
        pcd = fetchPly(totalply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=totalply_path)
    return scene_info


# def readsimpleSceneInfo(path, images, eval, llffhold=8, multiview=False, duration=50):
#     starttime = int(os.path.basename(path))
#     parent_dir = os.path.dirname(path)
#     near, far = 0.01, 100.0

#     cam_infos_unsorted = []
#     for t in range(starttime, starttime + duration):
#         time_dir = os.path.join(parent_dir, str(t))
#         if not os.path.isdir(time_dir):
#             raise RuntimeError(f"时间步目录 {time_dir} 不存在")
#         images_dir, camera_dir = os.path.join(time_dir, "images"), os.path.join(time_dir, "camera")
#         if not os.path.isdir(images_dir) or not os.path.isdir(camera_dir):
#             raise RuntimeError(f"{time_dir} 中缺少 images 或 camera 目录")
#         image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
#         if not image_files:
#             raise RuntimeError(f"{images_dir} 中没有png图片")
#         for idx, img_file in enumerate(image_files):
#             img_path = os.path.join(images_dir, img_file)
#             cam_path = os.path.join(camera_dir, os.path.splitext(img_file)[0] + ".txt")
#             if not os.path.isfile(cam_path):
#                 raise RuntimeError(f"相机参数文件 {cam_path} 不存在")
#             with open(cam_path, 'r') as f:
#                 lines = f.readlines()
#             if len(lines) < 5:
#                 raise RuntimeError(f"相机参数文件 {cam_path} 格式错误")
#             intrinsics = list(map(float, lines[0].strip().split()))
#             if len(intrinsics) != 9:
#                 raise RuntimeError(f"内参格式错误 {cam_path}")
#             fx, _, cx, _, fy, cy, _, _, _ = intrinsics
#             R_w2c = np.array([list(map(float, line.strip().split())) for line in lines[1:4]])
#             t_w2c = np.array(list(map(float, lines[4].strip().split())))
#             R, T = R_w2c.T, t_w2c
#             try:
#                 with Image.open(img_path) as img:
#                     width, height = img.size
#                     image = img.copy()
#             except Exception as e:
#                 raise RuntimeError(f"无法打开图片 {img_path}: {e}")
#             FovY, FovX = focal2fov(fy, height), focal2fov(fx, width)
#             cxr, cyr = (cx / width) - 0.5, (cy / height) - 0.5
#             timestamp = (t - starttime) / duration
#             pose_val = 1 if t == starttime else None
#             hpdirecitons_val = 1 if t == starttime else None
#             cam_infos_unsorted.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
#                 image_path=img_path, image_name=os.path.splitext(img_file)[0], width=width, height=height,
#                 near=near, far=far, timestamp=timestamp, pose=pose_val, hpdirecitons=hpdirecitons_val, cxr=cxr, cyr=cyr))

#     if not cam_infos_unsorted:
#         raise RuntimeError(f"未成功读取任何相机信息，路径: {path}")

#     cam_infos = sorted(cam_infos_unsorted, key=lambda x: x.image_name)

#     if eval:
#         train_cam_infos, test_cam_infos = cam_infos[duration:], cam_infos[:duration]
#         uniquecheck = list({ci.image_name for ci in test_cam_infos})
#         assert len(uniquecheck) == 1, f"测试集包含多个相机: {uniquecheck}"
#         sanitycheck = list({ci.image_name for ci in train_cam_infos})
#         for testname in uniquecheck:
#             assert testname not in sanitycheck, f"测试相机 {testname} 出现在训练集中"
#     else:
#         train_cam_infos, test_cam_infos = cam_infos, cam_infos[::duration]

#     nerf_normalization = getNerfppNorm(train_cam_infos)

#     totalply_path = os.path.join(path, f"points3D_total{duration}.ply")
#     # 始终重新生成点云（无论文件是否存在）
#     totalxyz, totalrgb, totaltime = [], [], []
#     for t in range(starttime, starttime + duration):
#         ply_path = os.path.join(parent_dir, str(t), "point3D.ply")
#         if not os.path.exists(ply_path):
#             raise RuntimeError(f"点云文件 {ply_path} 不存在")
#         try:
#             xyz, rgb = fetchPlyPositionsColors(ply_path)
#             rgb = rgb*255.0
#         except Exception as e:
#             raise RuntimeError(f"读取点云 {ply_path} 失败: {e}")
#         totalxyz.append(xyz)
#         totalrgb.append(rgb)
#         totaltime.append(np.ones((xyz.shape[0], 1)) * (t - starttime) / duration)
#     if not totalxyz:
#         raise RuntimeError(f"点云合并失败：未读取到任何时间步的点云")
#     xyz = np.concatenate(totalxyz, axis=0)
#     rgb = np.concatenate(totalrgb, axis=0)
#     totaltime = np.concatenate(totaltime, axis=0)
#     assert xyz.shape[0] == rgb.shape[0]
#     storePly(totalply_path, np.concatenate((xyz, totaltime), axis=1), rgb)

#     try:
#         pcd = fetchPly(totalply_path)
#     except:
#         pcd = None

#     return SceneInfo(point_cloud=pcd, train_cameras=train_cam_infos, test_cameras=test_cam_infos,
#                      nerf_normalization=nerf_normalization, ply_path=totalply_path)


# def readsimpleSceneInfo(path, images, eval, llffhold=8, multiview=False, duration=50):
#     starttime = int(os.path.basename(path))
#     parent_dir = os.path.dirname(path)
#     near, far = 0.01, 100.0

#     cam_infos_unsorted = []
#     for t in range(starttime, starttime + duration):
#         time_dir = os.path.join(parent_dir, str(t))
#         if not os.path.isdir(time_dir):
#             raise RuntimeError(f"时间步目录 {time_dir} 不存在")
#         images_dir, camera_dir = os.path.join(time_dir, "images"), os.path.join(time_dir, "camera")
#         if not os.path.isdir(images_dir) or not os.path.isdir(camera_dir):
#             raise RuntimeError(f"{time_dir} 中缺少 images 或 camera 目录")
#         image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
#         if not image_files:
#             raise RuntimeError(f"{images_dir} 中没有png图片")
#         for idx, img_file in enumerate(image_files):
#             img_path = os.path.join(images_dir, img_file)
#             cam_path = os.path.join(camera_dir, os.path.splitext(img_file)[0] + ".txt")
#             if not os.path.isfile(cam_path):
#                 raise RuntimeError(f"相机参数文件 {cam_path} 不存在")
#             with open(cam_path, 'r') as f:
#                 lines = f.readlines()
#             if len(lines) < 5:
#                 raise RuntimeError(f"相机参数文件 {cam_path} 格式错误")
#             intrinsics = list(map(float, lines[0].strip().split()))
#             if len(intrinsics) != 9:
#                 raise RuntimeError(f"内参格式错误 {cam_path}")
#             fx, _, cx, _, fy, cy, _, _, _ = intrinsics
#             R_w2c = np.array([list(map(float, line.strip().split())) for line in lines[1:4]])
#             t_w2c = np.array(list(map(float, lines[4].strip().split())))
#             R, T = R_w2c.T, t_w2c
#             try:
#                 with Image.open(img_path) as img:
#                     width, height = img.size
#                     image = img.copy()
#             except Exception as e:
#                 raise RuntimeError(f"无法打开图片 {img_path}: {e}")
#             FovY, FovX = focal2fov(fy, height), focal2fov(fx, width)
#             #print(f"Camera {img_file}: fx={fx}, fy={fy}, cx={cx}, cy={cy}, width={width}, height={height}")
#             cxr, cyr = (cx / width) - 0.5, (cy / height) - 0.5
#             #print(f"cxr: {cxr}, cyr: {cyr}")
#             timestamp = (t - starttime) / duration
#             pose_val = 1 if t == starttime else None
#             hpdirecitons_val = 1 if t == starttime else None
#             cam_infos_unsorted.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
#                 image_path=img_path, image_name=os.path.splitext(img_file)[0], width=width, height=height,
#                 near=near, far=far, timestamp=timestamp, pose=pose_val, hpdirecitons=hpdirecitons_val, cxr=cxr, cyr=cyr))

#     if not cam_infos_unsorted:
#         raise RuntimeError(f"未成功读取任何相机信息，路径: {path}")

#     TEST_CAMERA_ID = 0  # 你想测试哪个相机，就改这里，例如 0、1、29、49

#     def get_camera_id(cam_info):
#         """
#         cam_info.image_name 通常来自图片名:
#             0.png  -> image_name = "0"
#             29.png -> image_name = "29"
#         这里转成 int，避免字符串排序导致 "10" 排在 "2" 前面的问题。
#         """
#         try:
#             return int(cam_info.image_name)
#         except ValueError:
#             raise RuntimeError(
#                 f"image_name={cam_info.image_name} 不能转换成整数，"
#                 f"请确认图片命名是否为 0.png ~ 49.png 这种格式"
#             )

#     # 按 camera_id 和 timestamp 排序，保证同一个相机的所有时间帧排在一起
#     cam_infos = sorted(cam_infos_unsorted, key=lambda x: (get_camera_id(x), x.timestamp))

#     if eval:
#         # 检查测试相机 ID 是否在 0~49 范围内
#         assert 0 <= TEST_CAMERA_ID <= 49, \
#             f"TEST_CAMERA_ID={TEST_CAMERA_ID} 不在 0~49 范围内"

#         # 测试集：指定 camera_id 的所有时间帧
#         test_cam_infos = [
#             cam for cam in cam_infos
#             if get_camera_id(cam) == TEST_CAMERA_ID
#         ]

#         # 训练集：除了指定 camera_id 之外的所有相机、所有时间帧
#         train_cam_infos = [
#             cam for cam in cam_infos
#             if get_camera_id(cam) != TEST_CAMERA_ID
#         ]

#         # 检查测试相机是否真的存在
#         assert len(test_cam_infos) > 0, \
#             f"没有找到测试相机 {TEST_CAMERA_ID}，请检查 images 目录下是否存在 {TEST_CAMERA_ID}.png"

#         # 如果每个测试相机应该有 duration 个时间帧，那么这里可以强校验
#         assert len(test_cam_infos) == duration, \
#             f"测试相机 {TEST_CAMERA_ID} 的帧数为 {len(test_cam_infos)}，但 duration={duration}，请检查数据是否完整"

#         # 检查训练集中不能出现测试相机
#         train_camera_ids = {get_camera_id(cam) for cam in train_cam_infos}
#         assert TEST_CAMERA_ID not in train_camera_ids, \
#             f"测试相机 {TEST_CAMERA_ID} 出现在训练集中"

#         # 可选：检查是否只使用 0~49 的相机
#         all_camera_ids = {get_camera_id(cam) for cam in cam_infos}
#         invalid_camera_ids = [cid for cid in all_camera_ids if cid < 0 or cid > 49]
#         assert len(invalid_camera_ids) == 0, \
#             f"发现不在 0~49 范围内的相机编号: {invalid_camera_ids}"

#         print(f"[Eval Split] Test camera id: {TEST_CAMERA_ID}")
#         print(f"[Eval Split] Number of test frames: {len(test_cam_infos)}")
#         print(f"[Eval Split] Number of train frames: {len(train_cam_infos)}")
#         print(f"[Eval Split] Train camera ids: {sorted(train_camera_ids)}")

#     else:
#         # 非 eval 模式保持原逻辑：
#         # 所有相机、所有时间帧都用于训练；
#         # 每个相机取第一个时间帧作为 test/visualization。
#         train_cam_infos = cam_infos
#         test_cam_infos = cam_infos[::duration]


#     nerf_normalization = getNerfppNorm(train_cam_infos)

#     totalply_path = os.path.join(path, f"points3D_total{duration}.ply")
#     # 始终重新生成点云（无论文件是否存在）
#     totalxyz, totalrgb, totaltime = [], [], []
#     for t in range(starttime, starttime + duration):
#         ply_path = os.path.join(parent_dir, str(t), "point3D.ply")
#         if not os.path.exists(ply_path):
#             raise RuntimeError(f"点云文件 {ply_path} 不存在")
#         try:
#             xyz, rgb = fetchPlyPositionsColors(ply_path)
#             rgb = rgb*255.0
#         except Exception as e:
#             raise RuntimeError(f"读取点云 {ply_path} 失败: {e}")
#         totalxyz.append(xyz)
#         totalrgb.append(rgb)
#         totaltime.append(np.ones((xyz.shape[0], 1)) * (t - starttime) / duration)
#     if not totalxyz:
#         raise RuntimeError(f"点云合并失败：未读取到任何时间步的点云")
#     xyz = np.concatenate(totalxyz, axis=0)
#     rgb = np.concatenate(totalrgb, axis=0)
#     totaltime = np.concatenate(totaltime, axis=0)
#     assert xyz.shape[0] == rgb.shape[0]
#     storePly(totalply_path, np.concatenate((xyz, totaltime), axis=1), rgb)

#     try:
#         pcd = fetchPly(totalply_path)
#     except:
#         pcd = None

#     return SceneInfo(point_cloud=pcd, train_cameras=train_cam_infos, test_cameras=test_cam_infos,
#                      nerf_normalization=nerf_normalization, ply_path=totalply_path)


def readsimpleSceneInfo(path, images, eval, llffhold=8, multiview=False, duration=50):
    starttime = int(os.path.basename(path))
    parent_dir = os.path.dirname(path)
    near, far = 0.01, 100.0

    cam_infos_unsorted = []

    for t in range(starttime, starttime + duration):
        time_dir = os.path.join(parent_dir, str(t))

        if not os.path.isdir(time_dir):
            raise RuntimeError(f"时间步目录 {time_dir} 不存在")

        images_dir = os.path.join(time_dir, "images")
        camera_dir = os.path.join(time_dir, "camera")

        if not os.path.isdir(images_dir) or not os.path.isdir(camera_dir):
            raise RuntimeError(f"{time_dir} 中缺少 images 或 camera 目录")

        image_files = sorted(
            [f for f in os.listdir(images_dir) if f.endswith(".png")],
            key=lambda x: int(os.path.splitext(x)[0])
        )

        if not image_files:
            raise RuntimeError(f"{images_dir} 中没有 png 图片")

        for idx, img_file in enumerate(image_files):
            img_path = os.path.join(images_dir, img_file)
            cam_path = os.path.join(camera_dir, os.path.splitext(img_file)[0] + ".txt")

            if not os.path.isfile(cam_path):
                raise RuntimeError(f"相机参数文件 {cam_path} 不存在")

            with open(cam_path, "r") as f:
                lines = f.readlines()

            if len(lines) < 5:
                raise RuntimeError(f"相机参数文件 {cam_path} 格式错误")

            intrinsics = list(map(float, lines[0].strip().split()))

            if len(intrinsics) != 9:
                raise RuntimeError(f"内参格式错误 {cam_path}")

            fx, _, cx, _, fy, cy, _, _, _ = intrinsics

            R_w2c = np.array([
                list(map(float, line.strip().split()))
                for line in lines[1:4]
            ])

            t_w2c = np.array(
                list(map(float, lines[4].strip().split()))
            )

            # 注意：这里保持你原来的逻辑不变
            R, T = R_w2c.T, t_w2c

            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    image = img.copy()
            except Exception as e:
                raise RuntimeError(f"无法打开图片 {img_path}: {e}")

            FovY = focal2fov(fy, height)
            FovX = focal2fov(fx, width)

            cxr = (cx / width) - 0.5
            cyr = (cy / height) - 0.5

            timestamp = (t - starttime) / duration

            pose_val = 1 if t == starttime else None
            hpdirecitons_val = 1 if t == starttime else None

            cam_infos_unsorted.append(
                CameraInfo(
                    uid=idx,
                    R=R,
                    T=T,
                    FovY=FovY,
                    FovX=FovX,
                    image=image,
                    image_path=img_path,
                    image_name=os.path.splitext(img_file)[0],
                    width=width,
                    height=height,
                    near=near,
                    far=far,
                    timestamp=timestamp,
                    pose=pose_val,
                    hpdirecitons=hpdirecitons_val,
                    cxr=cxr,
                    cyr=cyr
                )
            )

    if not cam_infos_unsorted:
        raise RuntimeError(f"未成功读取任何相机信息，路径: {path}")

    # ============================================================
    # N3D sparse-view split (simple / mvsanywhere loader):
    #   train cameras: 1, 10, 13, 20
    #   test cameras:  all remaining views
    # image_name comes from simple layout files, e.g. 0001.png -> "0001" -> 1
    # ============================================================
    TRAIN_CAMERA_IDS = {1, 10, 13, 20}

    def get_camera_id(cam_info):
        """
        cam_info.image_name 通常来自图片名:
            0001.png -> image_name = "0001"
            10.png   -> image_name = "10"

        转成 int，避免字符串排序导致 "10" 排在 "2" 前面。
        """
        try:
            return int(cam_info.image_name)
        except ValueError:
            raise RuntimeError(
                f"image_name={cam_info.image_name} 不能转换成整数，"
                f"请确认图片命名是否为 0000.png / 0.png 这类数字名"
            )

    # 按 camera_id 和 timestamp 排序，保证同一个相机的所有时间帧排在一起
    cam_infos = sorted(
        cam_infos_unsorted,
        key=lambda x: (get_camera_id(x), x.timestamp)
    )

    if eval:
        all_camera_ids = {get_camera_id(cam) for cam in cam_infos}

        # ------------------------------------------------------------
        # 1. 检查指定的训练相机是否都存在
        # ------------------------------------------------------------
        missing_train_ids = sorted(TRAIN_CAMERA_IDS - all_camera_ids)

        assert len(missing_train_ids) == 0, \
            f"指定的训练相机不存在: {missing_train_ids}，当前数据中存在的相机为: {sorted(all_camera_ids)}"

        # ------------------------------------------------------------
        # 2. 训练集：只包含指定 camera_id 的所有时间帧
        # ------------------------------------------------------------
        train_cam_infos = [
            cam for cam in cam_infos
            if get_camera_id(cam) in TRAIN_CAMERA_IDS
        ]

        # ------------------------------------------------------------
        # 3. 测试集：除了指定训练相机之外的所有相机、所有时间帧
        # ------------------------------------------------------------
        test_cam_infos = [
            cam for cam in cam_infos
            if get_camera_id(cam) not in TRAIN_CAMERA_IDS
        ]

        # ------------------------------------------------------------
        # 4. 检查训练集和测试集是否为空
        # ------------------------------------------------------------
        assert len(train_cam_infos) > 0, \
            f"训练集为空，请检查 TRAIN_CAMERA_IDS={sorted(TRAIN_CAMERA_IDS)} 是否正确"

        assert len(test_cam_infos) > 0, \
            f"测试集为空，说明所有相机都被放入训练集了，请检查 TRAIN_CAMERA_IDS={sorted(TRAIN_CAMERA_IDS)}"

        # ------------------------------------------------------------
        # 5. 检查每个训练相机是否都有 duration 帧
        # ------------------------------------------------------------
        for train_id in sorted(TRAIN_CAMERA_IDS):
            num_frames = sum(
                1 for cam in train_cam_infos
                if get_camera_id(cam) == train_id
            )

            assert num_frames == duration, \
                f"训练相机 {train_id} 的帧数为 {num_frames}，但 duration={duration}，请检查数据是否完整"

        # ------------------------------------------------------------
        # 6. 检查训练集和测试集没有重叠
        # ------------------------------------------------------------
        train_camera_ids = {get_camera_id(cam) for cam in train_cam_infos}
        test_camera_ids = {get_camera_id(cam) for cam in test_cam_infos}

        overlap_ids = train_camera_ids & test_camera_ids

        assert len(overlap_ids) == 0, \
            f"训练集和测试集存在重叠相机编号: {sorted(overlap_ids)}"

        invalid_camera_ids = [cid for cid in all_camera_ids if cid < 0]
        assert len(invalid_camera_ids) == 0, \
            f"发现非法相机编号: {invalid_camera_ids}"

        print(f"[Eval Split] Train camera ids: {sorted(train_camera_ids)}")
        print(f"[Eval Split] Test camera ids: {sorted(test_camera_ids)}")
        print(f"[Eval Split] Number of train frames: {len(train_cam_infos)}")
        print(f"[Eval Split] Number of test frames: {len(test_cam_infos)}")

    else:
        # 非 eval 模式保持原逻辑：
        # 所有相机、所有时间帧都用于训练；
        # 每个相机取第一个时间帧作为 test/visualization。
        train_cam_infos = cam_infos
        test_cam_infos = cam_infos[::duration]

    nerf_normalization = getNerfppNorm(train_cam_infos)

    totalply_path = os.path.join(path, f"points3D_total{duration}.ply")

    # 始终重新生成点云
    totalxyz, totalrgb, totaltime = [], [], []

    for t in range(starttime, starttime + duration):
        ply_path = os.path.join(parent_dir, str(t), "point3D.ply")

        if not os.path.exists(ply_path):
            raise RuntimeError(f"点云文件 {ply_path} 不存在")

        try:
            xyz, rgb = fetchPlyPositionsColors(ply_path)
            rgb = rgb * 255.0
        except Exception as e:
            raise RuntimeError(f"读取点云 {ply_path} 失败: {e}")

        totalxyz.append(xyz)
        totalrgb.append(rgb)

        time_value = (t - starttime) / duration
        totaltime.append(np.ones((xyz.shape[0], 1)) * time_value)

    if not totalxyz:
        raise RuntimeError("点云合并失败：未读取到任何时间步的点云")

    xyz = np.concatenate(totalxyz, axis=0)
    rgb = np.concatenate(totalrgb, axis=0)
    totaltime = np.concatenate(totaltime, axis=0)

    assert xyz.shape[0] == rgb.shape[0]

    storePly(
        totalply_path,
        np.concatenate((xyz, totaltime), axis=1),
        rgb
    )

    try:
        pcd = fetchPly(totalply_path)
    except:
        pcd = None

    return SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=totalply_path
    )


def readColmapSceneInfo(path, images, eval, llffhold=8, multiview=False, duration=50):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    parentdir = os.path.dirname(path)

    near = 0.01
    far = 100

    starttime = os.path.basename(path).split("_")[1] # colmap_0, 
    assert starttime.isdigit(), "Colmap folder name must be colmap_<startime>_<duration>!"
    starttime = int(starttime)
    

    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), near=near, far=far, startime=starttime, duration=duration)
    
    # natsort.natsorted(totalcamname)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
     

    if eval:
        train_cam_infos =  cam_infos[duration:] 
        test_cam_infos = cam_infos[:duration]
        uniquecheck = []
        for cam_info in test_cam_infos:
            if cam_info.image_name not in uniquecheck:
                uniquecheck.append(cam_info.image_name)
        assert len(uniquecheck) == 1 
        
        sanitycheck = []
        for cam_info in train_cam_infos:
            if cam_info.image_name not in sanitycheck:
                sanitycheck.append(cam_info.image_name)
        for testname in uniquecheck:
            assert testname not in sanitycheck
    else:
        train_cam_infos = cam_infos
        test_cam_infos = cam_infos[::duration] #[:duration*2] #dummy

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    totalply_path = os.path.join(path, "sparse/0/points3D_total" + str(duration) + ".ply")
    

    
    if not os.path.exists(totalply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        totalxyz = []
        totalrgb = []
        totaltime = []
        for i in range(starttime, starttime + duration):
            thisbin_path = os.path.join(path, "sparse/0/points3D.bin").replace("colmap_"+ str(starttime), "colmap_" + str(i), 1)
            xyz, rgb, _ = read_points3D_binary(thisbin_path)
            totalxyz.append(xyz)
            totalrgb.append(rgb)
            totaltime.append(np.ones((xyz.shape[0], 1)) * (i-starttime) / duration)
        xyz = np.concatenate(totalxyz, axis=0)
        rgb = np.concatenate(totalrgb, axis=0)
        totaltime = np.concatenate(totaltime, axis=0)
        assert xyz.shape[0] == rgb.shape[0]  
        xyzt =np.concatenate( (xyz, totaltime), axis=1)     
        storePly(totalply_path, xyzt, rgb)
    try:
        pcd = fetchPly(totalply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=totalply_path)
    return scene_info



# def readColmapSceneInfoTechnicolor(path, images, eval, llffhold=8, multiview=False, duration=50):
#     try:
#         cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
#         cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
#         cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
#         cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
#     except:
#         cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
#         cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
#         cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
#         cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

#     reading_dir = "images" if images == None else images
#     parentdir = os.path.dirname(path)


#     starttime = os.path.basename(path).split("_")[1] # colmap_0, 
#     assert starttime.isdigit(), "Colmap folder name must be colmap_<startime>_<duration>!"
#     starttime = int(starttime)
    
#     near = 0.01
#     far = 100
#     cam_infos_unsorted = readColmapCamerasTechnicolor(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), near=near, far=far, startime=starttime, duration=duration)
#     cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
     
#     # for cam in cam_infos:
#     #     print(cam.image_name)
#     # for cam_info in cam_infos:
#     #     print(cam_info.uid, cam_info.R, cam_info.T, cam_info.FovY, cam_info.image_name)


#     if eval:
#             train_cam_infos = [_ for _ in cam_infos if "cam10" not in _.image_name]
#             test_cam_infos = [_ for _ in cam_infos if "cam10" in _.image_name]
#             if len(test_cam_infos) > 0:
#                 uniquecheck = []
#                 for cam_info in test_cam_infos:
#                     if cam_info.image_name not in uniquecheck:
#                         uniquecheck.append(cam_info.image_name)
#                 assert len(uniquecheck) == 1 
                
#                 sanitycheck = []
#                 for cam_info in train_cam_infos:
#                     if cam_info.image_name not in sanitycheck:
#                         sanitycheck.append(cam_info.image_name)
#                 for testname in uniquecheck:
#                     assert testname not in sanitycheck
#             else:
#                 first_cam = cam_infos[0].image_name
#                 print("do custom loader training, select first cam as test frame: ", first_cam)
#                 cam_infos = natsort.natsorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
#                 train_cam_infos = [_ for _ in cam_infos if first_cam not in _.image_name]
#                 test_cam_infos = [_ for _ in cam_infos if first_cam in _.image_name]
#     else:
#         train_cam_infos = cam_infos
#         # first_cam = cam_infos[0].image_name
#         # print("do custom loader training, select first cam as test frame: ", first_cam)
#         # cam_infos = natsort.natsorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
#         # test_cam_infos = [_ for _ in cam_infos if first_cam in _.image_name]
#         test_cam_infos = [_ for _ in cam_infos if "50" in _.image_name]
#         # 41 # 50

#     nerf_normalization = getNerfppNorm(train_cam_infos)

#     ply_path = os.path.join(path, "sparse/0/points3D.ply")
#     bin_path = os.path.join(path, "sparse/0/points3D.bin")
#     txt_path = os.path.join(path, "sparse/0/points3D.txt")
#     totalply_path = os.path.join(path, "sparse/0/points3D_total" + str(duration) + ".ply")
    
#     if os.path.exists(totalply_path):
#         os.remove(totalply_path)

#     #if not os.path.exists(totalply_path):
    
#     def and_list(list_numpy):
#         first = list_numpy[0]
#         assert len(list_numpy) >1
#         for e in list_numpy[1:]:
#             first = np.logical_and(first,e)
#         return first
#     if True:
#         # print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
#         totalxyz = []
#         totalrgb = []
#         totaltime = []
#         # for i in range(starttime, starttime + duration):
            
#         #     plydata = PlyData.read(trained_ply_path)
            
#         #     xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
#         #             np.asarray(plydata.elements[0]["y"]),
#         #             np.asarray(plydata.elements[0]["z"])),  axis=1)
            
#         #     opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
#         #     trbf_scale = np.asarray(plydata.elements[0]["trbf_scale"])[..., np.newaxis]
            
#         #     scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
#         #     scales = np.zeros((xyz.shape[0], len(scale_names)))
#         #     for idx, attr_name in enumerate(scale_names):
#         #         scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

#         #     rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
#         #     rots = np.zeros((xyz.shape[0], len(rot_names)))
#         #     for idx, attr_name in enumerate(rot_names):
#         #         rots[:, idx] = np.asarray(plydata.elements[0][attr_name])


            
#         #     rgb = np.zeros((xyz.shape[0], 3))
#         #     for axis in range(3):
#         #         rgb[:, axis] = np.asarray(plydata.elements[0]["f_dc_"+str(axis)])
                
            
#         #     #xyz, rgb, _ =plydata = PlyData.read(path)
            
#         #     maxz,minz = 2, -2
#         #     maxx,minx = 2, -2
            
#         #     mask1 = xyz[:,0] > minx
#         #     mask2 = xyz[:,0] < maxx
#         #     mask3 = xyz[:,2] > minz
#         #     mask4 = xyz[:,2] < maxz
            
#         #     totalmask = and_list([mask1,mask2,mask3,mask4])
#         #     totalxyz.append(xyz[totalmask])
#         #     totalrgb.append(rgb[totalmask])
#         #     totaltime.append(np.ones((xyz.shape[0], 1))[totalmask] * (i-starttime) / duration)
#         # xyz = np.concatenate(totalxyz, axis=0)
#         # rgb = np.concatenate(totalrgb, axis=0)
#         # totaltime = np.concatenate(totaltime, axis=0)
#         # assert xyz.shape[0] == rgb.shape[0]  
#         # xyzt =np.concatenate((xyz, totaltime), axis=1)     
#         # storePly(totalply_path, xyzt, rgb)
        
#         for i in range(starttime, starttime + duration):
#             thisbin_path = os.path.join(path, "sparse/0/points3D.bin").replace("colmap_"+ str(starttime), "colmap_" + str(i), 1)
#             xyz, rgb, _ = read_points3D_binary(thisbin_path)
#             totalxyz.append(xyz)
#             totalrgb.append(rgb)
#             totaltime.append(np.ones((xyz.shape[0], 1)) * (i-starttime) / duration)
             
#         xyz = np.concatenate(totalxyz, axis=0)
#         rgb = np.concatenate(totalrgb, axis=0)
#         totaltime = np.concatenate(totaltime, axis=0)
#         assert xyz.shape[0] == rgb.shape[0]  
#         xyzt =np.concatenate( (xyz, totaltime), axis=1)     
#         storePly(totalply_path, xyzt, rgb)
#     try:
#         pcd = fetchPly(totalply_path)
#     except:
#         pcd = None

#     scene_info = SceneInfo(point_cloud=pcd,
#                            train_cameras=train_cam_infos,
#                            test_cameras=test_cam_infos,
#                            nerf_normalization=nerf_normalization,
#                            ply_path=totalply_path)
#     return scene_info

def fetchPlyPositionsColors(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    #normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return positions, colors


def voxel_downsample(xyz, rgb, voxel_size):
    # 计算每个点所在的体素索引
    voxel_idx = np.floor(xyz / voxel_size).astype(np.int64)
    
    # 把 array 转成 tuple（才能 hash，用于去重）
    voxel_keys = [tuple(v) for v in voxel_idx]

    # 找每个 voxel 第一个出现的点（最快）
    voxel_dict = {}
    for i, key in enumerate(voxel_keys):
        if key not in voxel_dict:
            voxel_dict[key] = i

    # 获得保留的点
    indices = list(voxel_dict.values())
    return xyz[indices],rgb[indices]


def readColmapSceneInfoTechnicolor(path, images, eval, llffhold=8, multiview=False, duration=50):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    parentdir = os.path.dirname(path)


    starttime = os.path.basename(path).split("_")[1] # colmap_0, 
    assert starttime.isdigit(), "Colmap folder name must be colmap_<startime>_<duration>!"
    starttime = int(starttime)
    
    near = 0.01
    far = 100
    cam_infos_unsorted = readColmapCamerasTechnicolor(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), near=near, far=far, startime=starttime, duration=duration)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
     

    
    start_path = os.path.basename(path).split("_")[-1]
    start_frame = int(start_path)
    root = Path(os.path.dirname(path))
    
    
    # extri_yaml = root / "test_extri.yml"
    intri_yaml = root / "train_intri.yml"
    extri_yaml = root / "train_extri.yml"
    
    

    # test_camera_info = build_cameras_for_frame_test_only(root, intri_yaml, extri_yaml, image_ext="jpg",
    #                                 extrinsic_type="w2c")
    
    test_cam = [""]
    
    
    # cam_infos_with_center = [(cam.image_name, -cam.R.T @ cam.T) for cam in cam_infos]
    name_center_list = []
    name_seen = []
    for cam in cam_infos:
        if cam.image_name not in name_seen:
            name_center_list.append((cam.image_name, -cam.R.T @ cam.T))
            name_seen.append(cam.image_name)
            
    sorted_camera_center =  sorted(name_center_list.copy(), key = lambda x : x[1][0])
    #train_cameras_names = [cam[0] for cam in sorted_camera_center[::2]]
    train_cameras_names = [cam[0] for cam in sorted_camera_center]

    # single one 
    # train_cam_infos = [cam for cam in cam_infos if cam.image_name in  train_cameras_names if cam.image_name not in ["10","11","12", "20", "26", "28", "34", "36", "44", "48"]]
    # test_cam_infos =  [cam for cam in cam_infos if cam.image_name in  ['50','58']] 
    # train_cam_infos = train_cam_infos+ 4*[cam for cam in cam_infos if cam.image_name in  ['50',"58"]] 
    

    train_cam_infos = [cam for cam in cam_infos if cam.image_name in  train_cameras_names]
    test_cam_infos =  [cam for cam in cam_infos if cam.image_name in  ['50','58']] 
    
    
    
    # 10 11 12 20 26 28 34 36 44 48
    # 30 

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/points3D.ply")
    bin_path = os.path.join(path, "sparse/points3D.bin")
    txt_path = os.path.join(path, "sparse/points3D.txt")
    totalply_path = os.path.join(path, "sparse/points3D_4dgs" + str(duration) + ".ply")
    if os.path.exists(totalply_path):
        os.remove(totalply_path)

    if True:
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        totalxyz = []
        totalrgb = []
        totaltime = []
        
        
        scene_name = path.split("/")[7]
        # import pdb 
        # pdb.set_trace()
    
    
        # for white 
        xmin= -1.385
        ymin= -2.973
        zmin= 4.234

        xmax= 1.725
        ymax= 0.81 #
        zmax= 5.8 
        
        
        # for red girl
        
        # xmin= -0.58
        # ymin= -1.14
        # zmin= 1.31

        # xmax= 0.55
        # ymax= 0.68
        # zmax= 2.08
        
        
        
        # red girl
        # xmin= -1.2 
        # ymin= -2.973 
        # zmin= 3.234

        # xmax= 1.4 
        # ymax= 1 #
        # zmax= 4.9 
        
        
        
        dynamic_density, still_density = get_down_sample_density()
        for i in range(starttime, starttime + duration):
            
            thisbin_ply_path = os.path.join(path, "fused.ply").replace("colmap_"+ str(starttime), "colmap_" + str(i), 1)
            xyz, rgb = fetchPlyPositionsColors(thisbin_ply_path)
            rgb = rgb*255.0
            
        

            center_mask = (
                (xyz[:, 0] >= xmin) & (xyz[:, 0] <= xmax) &
                (xyz[:, 1] >= ymin) & (xyz[:, 1] <= ymax) &
                (xyz[:, 2] >= zmin) & (xyz[:, 2] <= zmax)
            )

            # ===== 2. 分离中心点与外围点 =====
            xyz_center = xyz[center_mask]
            rgb_center = rgb[center_mask]

            xyz_outer  = xyz[~center_mask]
            rgb_outer  = rgb[~center_mask]
            
            #xyz_center, rgb_center = voxel_downsample(xyz_center,rgb_center,0.01)
            
            
            xyz_center, rgb_center = voxel_downsample(xyz_center,rgb_center, dynamic_density)
            #xyz_center, rgb_center = xyz_center,rgb_center#, dynamic_density)
            xyz_outer, rgb_outer  = voxel_downsample(xyz_outer,rgb_outer, still_density)
            
            # xyz_center, rgb_center = voxel_downsample(xyz_center,rgb_center, 0.04)
            # xyz_outer, rgb_outer  = voxel_downsample(xyz_outer,rgb_outer,0.2)
            
            xyz = np.vstack([xyz_center, xyz_outer])
            rgb = np.vstack([rgb_center, rgb_outer])
            
            

                
            if xyz is not None:
                totalxyz.append(xyz)
                totalrgb.append(rgb)
                totaltime.append(np.ones((xyz.shape[0], 1)) * (i-starttime) / duration)
                
        xyz = np.concatenate(totalxyz, axis=0)
        rgb = np.concatenate(totalrgb, axis=0)
        totaltime = np.concatenate(totaltime, axis=0)
        assert xyz.shape[0] == rgb.shape[0]  
        xyzt =np.concatenate( (xyz, totaltime), axis=1)     
        storePly(totalply_path, xyzt, rgb)
            
    try:
        pcd = fetchPly(totalply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=totalply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            matrix = np.linalg.inv(np.array(frame["transform_matrix"]))
            R = -np.transpose(matrix[:3,:3])
            R[:,0] = -R[:,0]
            T = -matrix[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx
            
            for j in range(20):
                cam_infos.append(CameraInfo(uid=idx*20 + j, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                                image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png", multiview=False):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info









def readColmapCamerasImmersivev2Testonly(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):
    cam_infos = []

      
    totalcamname = []
    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        totalcamname.append(extr.name)
    
    sortedtotalcamelist =  natsort.natsorted(totalcamname)
    sortednamedict = {}
    for i in  range(len(sortedtotalcamelist)):
        sortednamedict[sortedtotalcamelist[i]] = i # map each cam with a number

    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"



       
        for j in range(startime, startime+ int(duration)):
            image_path = os.path.join(images_folder, os.path.basename(extr.name))
            image_name = os.path.basename(image_path).split(".")[0]
            image_path = image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)

            # parentfolder = os.path.dirname(images_folder)
            # parentfolder = os.path.dirname(parentfolder)
            # image_name = extr.name.split(".")[0]

            #rawvideofolder = os.path.join(parentfolder,os.path.basename(image_name))

            #image_path = os.path.join(rawvideofolder, str(j) + ".png")


            cxr =   ((intr.params[2] )/  width - 0.5) 
            cyr =   ((intr.params[3] ) / height - 0.5) 

            K = np.eye(3)
            K[0, 0] = focal_length_x #* 0.5
            K[0, 2] = intr.params[2] #* 0.5 
            K[1, 1] = focal_length_y #* 0.5
            K[1, 2] = intr.params[3] #* 0.5



            #halfH = round(height / 2.0 )
            #halfW = round(width / 2.0 )
            
            assert os.path.exists(image_path), "Image {} does not exist!".format(image_path)

            if image_name == "camera_0001":
                image = Image.open(image_path)
            else:
                image = None 
            if j == startime:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=1, hpdirecitons=1, cxr=cxr, cyr=cyr)
            else:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=None, hpdirecitons=None,  cxr=cxr, cyr=cyr)
            cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos



def readColmapCamerasImmersivev2(cam_extrinsics, cam_intrinsics, images_folder, near, far, startime=0, duration=50):
    cam_infos = []

      
    totalcamname = []
    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        totalcamname.append(extr.name)
    
    sortedtotalcamelist =  natsort.natsorted(totalcamname)
    sortednamedict = {}
    for i in  range(len(sortedtotalcamelist)):
        sortednamedict[sortedtotalcamelist[i]] = i # map each cam with a number

    for idx, key in enumerate(cam_extrinsics): # first is cam20_ so we strictly sort by camera name
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"



       
        for j in range(startime, startime+ int(duration)):
            # image_path = os.path.join(images_folder, os.path.basename(extr.name))
            # image_name = os.path.basename(image_path).split(".")[0]
            # image_path = image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)

            parentfolder = os.path.dirname(images_folder)
            parentfolder = os.path.dirname(parentfolder)
            image_name = extr.name.split(".")[0]

            rawvideofolder = os.path.join(parentfolder,os.path.basename(image_name))

            image_path = os.path.join(rawvideofolder, str(j) + ".png")
            
            #image_path.replace("colmap_"+str(startime), "colmap_{}".format(j), 1)
            
            # K = np.eye(3)
            # K[0, 0] = focal_length_x * 0.5
            # K[0, 2] = intr.params[2] * 0.5 
            # K[1, 1] = focal_length_y * 0.5
            # K[1, 2] = intr.params[3] * 0.5


        
            cxr =   ((intr.params[2] )/  width - 0.5) 
            cyr =   ((intr.params[3] ) / height - 0.5) 




            hpdirecitons = 1.0
            
            assert os.path.exists(image_path), "Image {} does not exist!".format(image_path)
            image = Image.open(image_path)
            if j == startime:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=1, hpdirecitons=hpdirecitons, cxr=cxr, cyr=cyr)
            else:
                cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image, image_path=image_path, image_name=image_name, width=width, height=height, near=near, far=far, timestamp=(j-startime)/duration, pose=None, hpdirecitons=None,  cxr=cxr, cyr=cyr)
            cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos
    
sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Immersive": readColmapSceneInfoImmersive,
    "Blender" : readNerfSyntheticInfo, 
    "Technicolor": readColmapSceneInfoTechnicolor,
    "mvsanywhere": readsimpleSceneInfo,
}


