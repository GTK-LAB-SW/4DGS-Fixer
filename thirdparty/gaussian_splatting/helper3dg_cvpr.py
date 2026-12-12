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
import torch
from random import randint
import random 
import sys 
import uuid
import time 
import json

import numpy as np 
import cv2
from tqdm import tqdm
import shutil

sys.path.append("./thirdparty/gaussian_splatting")

from thirdparty.gaussian_splatting.utils.general_utils import safe_state
from argparse import ArgumentParser, Namespace
from thirdparty.gaussian_splatting.arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args


def getparser():
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser) #we put more parameters in optimization params, just for convenience.
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6029)
    parser.add_argument('--debug_from', type=int, default=-2)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000, 25000, 90_000, 100_000,200_000,300000])
    parser.add_argument("--test_iterations", default=-1, type=int)

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--densify", type=int, default=1, help="densify =1, we control points on N3d dataset")
    parser.add_argument("--duration", type=int, default=5, help="5 debug , 50 used")
    parser.add_argument("--basicfunction", type=str, default = "gaussian")
    parser.add_argument("--rgbfunction", type=str, default = "rgbv1")
    parser.add_argument("--rdpip", type=str, default = "v2")
    parser.add_argument("--configpath", type=str, default = "None")

    
    
    # 1. Get default values
    defaults = vars(parser.parse_args([]))

    # 2. Get actual user-provided args
    args = parser.parse_args()

    # Optional: append current iteration to save list
    args.save_iterations.append(args.iterations)  # Only if you use this logic elsewhere

    # 3. Load config if provided
    if os.path.exists(args.configpath) and args.configpath != "None":
        print("Overriding from config:", args.configpath)
        with open(args.configpath) as f:
            config = json.load(f)

        for k, v in config.items():
            if hasattr(args, k):
                current_val = getattr(args, k)
                default_val = defaults.get(k)

                if current_val == default_val:
                    setattr(args, k, v)
                    
                else:
                    print(f"Kept CLI override for '{k}': {current_val}")
            else:
                print(f"Unknown config key '{k}', skipping.")

        print("Finished loading config.")

    #
    print(args)
    print("Optimizing", args.model_path)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    if not os.path.exists(args.model_path):
        os.makedirs(args.model_path)


    return args, lp.extract(args), op.extract(args), pp.extract(args)

def getrenderparts(render_pkg):
    return render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]




def gettestparse():
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--test_iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--multiview", action="store_true")
    parser.add_argument("--duration", default=50, type=int)
    parser.add_argument("--rgbfunction", type=str, default = "rgbv1")
    parser.add_argument("--rdpip", type=str, default = "v3")
    parser.add_argument("--valloader", type=str, default = "colmap")
    parser.add_argument("--configpath", type=str, default = "1")

    parser.add_argument("--quiet", action="store_true")
    
    # record default value 
    defaults = vars(parser.parse_args([]))

    # update newest terminal command
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)
    safe_state(args.quiet)
    multiview = True if args.valloader.endswith("mv") else False

    # if config file exisits
    if os.path.exists(args.configpath) and args.configpath != "None":
        print("overload config from " + args.configpath)
        config = json.load(open(args.configpath))
        for k, v in config.items():
            # not passed in by user
            if hasattr(args, k) and getattr(args, k) == defaults.get(k):
                setattr(args, k, v)
            else:
                print(f"Keeping command line value for '{k}'")

        print("finish load config from " + args.configpath)
        print("args: " + str(args))

    return args, model.extract(args), pipeline.extract(args), multiview
    
def getcolmapsinglen3d(folder, offset):
    
    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)
    # --SiftExtraction.use_gpu 0 
    featureextract = "colmap feature_extractor --database_path " + dbfile+ " --image_path " + inputimagefolder

    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)
 
    # --SiftMatching.use_gpu 0 
    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

   # threshold is from   https://github.com/google-research/multinerf/blob/5b4d4f64608ec8077222c52fdf814d40acc10bc1/scripts/local_colmap_and_resize.sh#L62
    triandmap = "colmap point_triangulator --database_path "+   dbfile  + " --image_path "+ inputimagefolder + " --output_path " + distortedmodel \
    + " --input_path " + manualinputfolder + " --Mapper.ba_global_function_tolerance=0.000001"
   
    exit_code = os.system(triandmap)
    if exit_code != 0:
       exit(exit_code)
    print(triandmap)


    img_undist_cmd = "colmap" + " image_undistorter --image_path " + inputimagefolder + " --input_path " + distortedmodel  + " --output_path " + folder  \
    + " --output_type COLMAP" 
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    removeinput = "rm -r " + inputimagefolder
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    for file in files:
        if file == '0':
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)



# colmap patch_match_stereo \
#   --workspace_path . \
#   --workspace_format COLMAP \
#   --PatchMatchStereo.max_image_size 4000 \
#   --PatchMatchStereo.geom_consistency false
# colmap stereo_fusion \
#   --workspace_path . \
#   --workspace_format COLMAP \
#   --input_type photometric \
#   --output_path ./fused.ply

def getcolmapsinglen3d_dense(folder, offset):
    
    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    # ========== 1. feature extraction ==========
    featureextract = (
        "colmap feature_extractor "
        f"--database_path {dbfile} "
        f"--image_path {inputimagefolder}"
    )
    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)

    # ========== 2. exhaustive matcher ==========
    featurematcher = (
        "colmap exhaustive_matcher "
        f"--database_path {dbfile}"
    )
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

    # ========== 3. triangulation ==========
    triandmap = (
        "colmap point_triangulator "
        f"--database_path {dbfile} "
        f"--image_path {inputimagefolder} "
        f"--output_path {distortedmodel} "
        f"--input_path {manualinputfolder} "
        "--Mapper.ba_global_function_tolerance=0.000001"
    )
    exit_code = os.system(triandmap)
    if exit_code != 0:
        exit(exit_code)
    print(triandmap)

    # ========== 4. undistort images ==========
    img_undist_cmd = (
        "colmap image_undistorter "
        f"--image_path {inputimagefolder} "
        f"--input_path {distortedmodel} "
        f"--output_path {folder} "
        "--output_type COLMAP"
    )
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    # ========== 5. remove raw input ==========
    removeinput = f"rm -r {inputimagefolder}"
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    # ========== 6. move sparse -> sparse/0 ==========
    sparse_dir = os.path.join(folder, "sparse")
    files = os.listdir(sparse_dir)
    os.makedirs(os.path.join(sparse_dir, "0"), exist_ok=True)

    # for file in files:
    #     if file == "0":
    #         continue
    #     source_file = os.path.join(sparse_dir, file)
    #     dest_file = os.path.join(sparse_dir, "0", file)
    #     shutil.move(source_file, dest_file)

    # ======================================================================
    # ========== 7. PatchMatch stereo (PHOTOMETRIC) ==========
    # ======================================================================
    #   colmap patch_match_stereo \
    #       --workspace_path <folder> \
    #       --workspace_format COLMAP \
    #       --PatchMatchStereo.max_image_size 4000 \
    #       --PatchMatchStereo.geom_consistency false
    
    patch_match_cmd = (
        "colmap patch_match_stereo "
        f"--workspace_path {folder} "
        "--workspace_format COLMAP "
        "--PatchMatchStereo.max_image_size 2000 "
        "--PatchMatchStereo.geom_consistency false"
    )
    exit_code = os.system(patch_match_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(patch_match_cmd)

    # ======================================================================
    # ========== 8. Stereo fusion ==========
    # ======================================================================
    #   colmap stereo_fusion \
    #       --workspace_path <folder> \
    #       --workspace_format COLMAP \
    #       --input_type photometric \
    #       --output_path <folder>/fused.ply

    fused_output = os.path.join(folder, "fused.ply")
    fusion_cmd = (
        "colmap stereo_fusion "
        f"--workspace_path {folder} "
        "--workspace_format COLMAP "
        "--input_type photometric "
        f"--output_path {fused_output}"
    )
    exit_code = os.system(fusion_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(fusion_cmd)





def getcolmapsinglen3d_dense_v2(folder, offset):
    
    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    # ========== 1. feature extraction ==========
    featureextract = (
        "colmap feature_extractor "
        f"--database_path {dbfile} "
        f"--image_path {inputimagefolder}"
    )
    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)

    # ========== 2. exhaustive matcher ==========
    featurematcher = (
        "colmap exhaustive_matcher "
        f"--database_path {dbfile}"
    )
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)

    # ========== 3. triangulation ==========
    triandmap = (
        "colmap point_triangulator "
        f"--database_path {dbfile} "
        f"--image_path {inputimagefolder} "
        f"--output_path {distortedmodel} "
        f"--input_path {manualinputfolder} "
        "--Mapper.ba_global_function_tolerance=0.000001"
    )
    exit_code = os.system(triandmap)
    if exit_code != 0:
        exit(exit_code)
    print(triandmap)

    # ========== 4. undistort images ==========
    img_undist_cmd = (
        "colmap image_undistorter "
        f"--image_path {inputimagefolder} "
        f"--input_path {distortedmodel} "
        f"--output_path {folder} "
        "--output_type COLMAP"
    )
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    # ========== 5. remove raw input ==========
    removeinput = f"rm -r {inputimagefolder}"
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    # ========== 6. move sparse -> sparse/0 ==========
    sparse_dir = os.path.join(folder, "sparse")
    files = os.listdir(sparse_dir)
    os.makedirs(os.path.join(sparse_dir, "0"), exist_ok=True)

    # for file in files:
    #     if file == "0":
    #         continue
    #     source_file = os.path.join(sparse_dir, file)
    #     dest_file = os.path.join(sparse_dir, "0", file)
    #     shutil.move(source_file, dest_file)

    # ======================================================================
    # ========== 7. PatchMatch stereo (PHOTOMETRIC) ==========
    # ======================================================================
    #   colmap patch_match_stereo \
    #       --workspace_path <folder> \
    #       --workspace_format COLMAP \
    #       --PatchMatchStereo.max_image_size 4000 \
    #       --PatchMatchStereo.geom_consistency false
    
    patch_match_cmd = (
        "colmap patch_match_stereo "
        f"--workspace_path {folder} "
        "--workspace_format COLMAP "
        "--PatchMatchStereo.max_image_size 3000 "
        "--PatchMatchStereo.geom_consistency false"
    )
    exit_code = os.system(patch_match_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(patch_match_cmd)

    # ======================================================================
    # ========== 8. Stereo fusion ==========
    # ======================================================================
    #   colmap stereo_fusion \
    #       --workspace_path <folder> \
    #       --workspace_format COLMAP \
    #       --input_type photometric \
    #       --output_path <folder>/fused.ply

    fused_output = os.path.join(folder, "fused.ply")
    fusion_cmd = (
        "colmap stereo_fusion "
        f"--workspace_path {folder} "
        "--workspace_format COLMAP "
        "--input_type photometric "
        f"--output_path {fused_output}"
    )
    exit_code = os.system(fusion_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(fusion_cmd)





# def getcolmapsinglen3d_dense_v2(folder, offset):
    
#     folder = os.path.join(folder, "colmap_" + str(offset))
#     assert os.path.exists(folder)

#     dbfile = os.path.join(folder, "input.db")
#     inputimagefolder = os.path.join(folder, "input")
#     distortedmodel = os.path.join(folder, "distorted/sparse")
#     step2model = os.path.join(folder, "tmp")
#     if not os.path.exists(step2model):
#         os.makedirs(step2model)

#     manualinputfolder = os.path.join(folder, "manual")
#     if not os.path.exists(distortedmodel):
#         os.makedirs(distortedmodel)

#     # ========== 1. feature extraction ==========
    
#         #     "--SiftExtraction.max_num_features 8000 "
#         # "--SiftExtraction.estimate_affine_shape true "
#         # "--SiftExtraction.domain_size_pooling true"
        
        
#     featureextract = (
#         "colmap feature_extractor "
#         f"--database_path {dbfile} "
#         "--SiftExtraction.max_num_features 16000 "
#         f"--image_path {inputimagefolder}"
#     )
#     exit_code = os.system(featureextract)
#     if exit_code != 0:
#         exit(exit_code)

#     # ========== 2. exhaustive matcher ==========
#     featurematcher = (
#         "colmap exhaustive_matcher "
#         f"--database_path {dbfile}"
#     )
#     exit_code = os.system(featurematcher)
#     if exit_code != 0:
#         exit(exit_code)

#     # ========== 3. triangulation ==========
#     triandmap = (
#         "colmap point_triangulator "
#         f"--database_path {dbfile} "
#         f"--image_path {inputimagefolder} "
#         f"--output_path {distortedmodel} "
#         f"--input_path {manualinputfolder} "
#         "--Mapper.ba_global_function_tolerance=0.000001"
#     )
#     exit_code = os.system(triandmap)
#     if exit_code != 0:
#         exit(exit_code)
#     print(triandmap)

#     # ========== 4. undistort images ==========
#     img_undist_cmd = (
#         "colmap image_undistorter "
#         f"--image_path {inputimagefolder} "
#         f"--input_path {distortedmodel} "
#         f"--output_path {folder} "
#         "--output_type COLMAP"
#     )
#     exit_code = os.system(img_undist_cmd)
#     if exit_code != 0:
#         exit(exit_code)
#     print(img_undist_cmd)

#     # ========== 5. remove raw input ==========
#     removeinput = f"rm -r {inputimagefolder}"
#     exit_code = os.system(removeinput)
#     if exit_code != 0:
#         exit(exit_code)

#     # ========== 6. move sparse -> sparse/0 ==========
#     sparse_dir = os.path.join(folder, "sparse")
#     files = os.listdir(sparse_dir)
#     os.makedirs(os.path.join(sparse_dir, "0"), exist_ok=True)

#     # for file in files:
#     #     if file == "0":
#     #         continue
#     #     source_file = os.path.join(sparse_dir, file)
#     #     dest_file = os.path.join(sparse_dir, "0", file)
#     #     shutil.move(source_file, dest_file)

#     # ======================================================================
#     # ========== 7. PatchMatch stereo (PHOTOMETRIC) ==========
#     # ======================================================================
#     #   colmap patch_match_stereo \
#     #       --workspace_path <folder> \
#     #       --workspace_format COLMAP \
#     #       --PatchMatchStereo.max_image_size 4000 \
#     #       --PatchMatchStereo.geom_consistency false
    
#     # patch_match_cmd = (
#     #     "colmap patch_match_stereo "
#     #     f"--workspace_path {folder} "
#     #     "--workspace_format COLMAP "
#     #     "--PatchMatchStereo.max_image_size 3000 "
#     #     "--PatchMatchStereo.geom_consistency false"
#     # )
    
#     patch_match_cmd = (
#         "colmap patch_match_stereo "
#         f"--workspace_path {folder} "
#         "--workspace_format COLMAP "
#         "--PatchMatchStereo.max_image_size 3000 "
#         "--PatchMatchStereo.geom_consistency true "
#         "--PatchMatchStereo.filter true "
#         "--PatchMatchStereo.filter_min_ncc 0.1 "
#         "--PatchMatchStereo.filter_min_triangulation_angle 1 "
#         "--PatchMatchStereo.filter_min_num_consistent 2"
#     )
        
#     exit_code = os.system(patch_match_cmd)
#     if exit_code != 0:
#         exit(exit_code)
#     print(patch_match_cmd)

#     # ======================================================================
#     # ========== 8. Stereo fusion ==========
#     # ======================================================================
#     #   colmap stereo_fusion \
#     #       --workspace_path <folder> \
#     #       --workspace_format COLMAP \
#     #       --input_type photometric \
#     #       --output_path <folder>/fused.ply

#     fused_output = os.path.join(folder, "fused.ply")
#     # fusion_cmd = (
#     #     "colmap stereo_fusion "
#     #     f"--workspace_path {folder} "
#     #     "--workspace_format COLMAP "
#     #     "--input_type photometric "
#     #     f"--output_path {fused_output}"
#     # )
    
#     # fusion_cmd = (
#     #     "colmap stereo_fusion "
#     #     f"--workspace_path {folder} "
#     #     "--workspace_format COLMAP "
#     #     "--input_type photometric "
#     #     "--StereoFusion.min_num_pixels 3 "
#     #     "--StereoFusion.max_reproj_error 2 "
#     #     "--StereoFusion.max_depth_error 0.02 "
#     #     "--StereoFusion.max_normal_error 15 "
#     #     f"--output_path {fused_output}"
#     # )
    
#     fusion_cmd = (
#         "colmap stereo_fusion "
#         f"--workspace_path {folder} "
#         "--workspace_format COLMAP "
#         "--input_type photometric "
#         f"--output_path {fused_output}"
#     )
        
#     exit_code = os.system(fusion_cmd)
#     if exit_code != 0:
#         exit(exit_code)
#     print(fusion_cmd)




def getcolmapsingleimundistort(folder, offset):
    
    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = "colmap feature_extractor SiftExtraction.max_image_size 6000 --database_path " + dbfile+ " --image_path " + inputimagefolder 

    
    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)
    

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)


    triandmap = "colmap point_triangulator --database_path "+   dbfile  + " --image_path "+ inputimagefolder + " --output_path " + distortedmodel \
    + " --input_path " + manualinputfolder + " --Mapper.ba_global_function_tolerance=0.000001"
   
    exit_code = os.system(triandmap)
    if exit_code != 0:
       exit(exit_code)
    print(triandmap)


 

    img_undist_cmd = "colmap" + " image_undistorter --image_path " + inputimagefolder + " --input_path " + distortedmodel + " --output_path " + folder  \
    + " --output_type COLMAP "  # --blank_pixels 1
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    removeinput = "rm -r " + inputimagefolder
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    #Copy each file from the source directory to the destination directory
    for file in files:
        if file == '0':
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)
   



def getcolmapsingleimdistort(folder, offset):
    
    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = "colmap feature_extractor SiftExtraction.max_image_size 6000 --database_path " + dbfile+ " --image_path " + inputimagefolder 
    
    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)
    

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)


    triandmap = "colmap point_triangulator --database_path "+   dbfile  + " --image_path "+ inputimagefolder + " --output_path " + distortedmodel \
    + " --input_path " + manualinputfolder + " --Mapper.ba_global_function_tolerance=0.000001"
   
    exit_code = os.system(triandmap)
    if exit_code != 0:
       exit(exit_code)
    print(triandmap)

    img_undist_cmd = "colmap" + " image_undistorter --image_path " + inputimagefolder + " --input_path " + distortedmodel + " --output_path " + folder  \
    + " --output_type COLMAP "  # --blank_pixels 1
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)

    removeinput = "rm -r " + inputimagefolder
    exit_code = os.system(removeinput)
    if exit_code != 0:
        exit(exit_code)

    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    for file in files:
        if file == '0':
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)
        

def getcolmapsingletechni(folder, offset):
    
    folder = os.path.join(folder, "colmap_" + str(offset))
    assert os.path.exists(folder)

    dbfile = os.path.join(folder, "input.db")
    inputimagefolder = os.path.join(folder, "input")
    distortedmodel = os.path.join(folder, "distorted/sparse")
    step2model = os.path.join(folder, "tmp")
    if not os.path.exists(step2model):
        os.makedirs(step2model)

    manualinputfolder = os.path.join(folder, "manual")
    if not os.path.exists(distortedmodel):
        os.makedirs(distortedmodel)

    featureextract = "colmap feature_extractor --database_path " + dbfile+ " --image_path " + inputimagefolder 

    
    exit_code = os.system(featureextract)
    if exit_code != 0:
        exit(exit_code)
    

    featurematcher = "colmap exhaustive_matcher --database_path " + dbfile
    exit_code = os.system(featurematcher)
    if exit_code != 0:
        exit(exit_code)


    triandmap = "colmap point_triangulator --database_path "+   dbfile  + " --image_path "+ inputimagefolder + " --output_path " + distortedmodel \
    + " --input_path " + manualinputfolder + " --Mapper.ba_global_function_tolerance=0.000001"
   
    exit_code = os.system(triandmap)
    if exit_code != 0:
       exit(exit_code)
    print(triandmap)

    img_undist_cmd = "colmap" + " image_undistorter --image_path " + inputimagefolder + " --input_path " + distortedmodel + " --output_path " + folder  \
    + " --output_type COLMAP "  #
    exit_code = os.system(img_undist_cmd)
    if exit_code != 0:
        exit(exit_code)
    print(img_undist_cmd)


    files = os.listdir(folder + "/sparse")
    os.makedirs(folder + "/sparse/0", exist_ok=True)
    for file in files:
        if file == '0':
            continue
        source_file = os.path.join(folder, "sparse", file)
        destination_file = os.path.join(folder, "sparse", "0", file)
        shutil.move(source_file, destination_file)
    
    return 
    
