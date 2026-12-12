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

from argparse import ArgumentParser, Namespace
import sys
import os
import torch

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

    def export_changed_args_to_json(self, args): 
        defaults = {}
        for arg in vars(args).items():
            try:
                if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                    defaultvalue = getattr(self, arg[0])
                    # defaults[ arg[0] ] = defaultvalue
                    if defaultvalue != arg[1]:
                        defaults[arg[0]] = arg[1]
            except:
                pass 
               
        return defaults


class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.veryrify_llff = 0
        self.eval = False
        self.model = "gmodel" # 
        self.loader = "colmap" #


        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 15000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.featuret_lr = 0.001
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005

        self.trbfc_lr = 0.0001 # 
        self.trbfs_lr = 0.03
        self.trbfslinit = 0.0 # 
        self.batch = 2    ######
        self.movelr = 3.5

        self.omega_lr = 0.0001
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3_000
        self.opacity_reset_at = 10000
        self.densify_from_iter = 500
        self.densify_until_iter = 9000
        self.densify_grad_threshold = 0.0002
        self.rgb_lr = 0.0001
        self.desicnt = 6
        self.reg = 0 
        self.regl = 0.0001 
        self.shrinkscale = 2.0 
        self.randomfeature = 0 
        self.emstype = 0
        self.radials = 10.0
        self.farray = 2 # 
        self.emsstart = 1600 #small for debug
        self.losstart = 200
        self.saveemppoints = 0 #
        self.prunebysize = 0 
        self.emsthr = 0.6  
        self.opthr = 0.005
        self.selectiveview = 0  
        self.preprocesspoints = 0  
        self.fzrotit = 8001
        self.addsphpointsscale = 0.8  
        self.gnumlimit = 330000 
        self.rayends = 7.5
        self.raystart = 0.7
        self.shuffleems = 1
        self.prevpath = "1"
        self.loadall = 0
        self.removescale = 5
        self.gtmask = 0 # 0 means not train with mask for undistorted gt image; 1 means 
        self.gtisint8 = 0 # 0 means gt is used as float . 
        self.usemvaw = 0 
        self.freeze = 0
        self.motion_threshold = 3.0 
        
        #cogvideo parameters
        self.diffusion_crop_width = 1352
        self.diffusion_crop_height = 1014
        self.diffusion_width = 720
        self.diffusion_height = 480
        # Total train iters=15000; repair window [10000, 15000): ~5000 steps.
        # diffusion_interval=25000 → effectively refresh cache once at start.
        self.start_diffusion_iter = 10000
        self.diffusion_until_iter = 15000
        self.diffusion_interval = 25000
        self.diffusion_num_views = 47
        # Temporal stride for GSFixer cache generation:
        #   interval=1  → repair all duration frames (e.g. 50/50)
        #   interval=5  → repair every 5th frame   (e.g. 10/50)
        #   interval=10 → repair every 10th frame  (e.g. 5/50)
        self.repair_frame_interval = 5
        self.repair = True
        # 对应 --model_name
        self.model_name = "./checkpoints/CogVideoX-5b-I2V"
        # 对应 --blip_path
        self.blip_path = "./checkpoints/blip2-opt-2.7b"
        # 对应 --dinov2_ckpt
        self.dinov2_ckpt = "./checkpoints/dinov2-with-registers-large"
        # 对应 --vggt_ckpt
        self.vggt_ckpt = "./checkpoints/VGGT-1B/model.pt"
        # 对应 --transformer_path
        self.transformer_path = "./checkpoints/GSFixer"
        # 对应 --device
        self.device = "cuda:0"
        # 对应 --weight_dtype
        # help: weight_dtype to use
        self.weight_dtype = torch.bfloat16
        # 对应 --low_gpu_memory_mode
        # help: Enable low GPU memory mode
        self.low_gpu_memory_mode = False
        # 对应 --save_dir
        self.save_dir = "./gsfixerresults"
        # 对应 --refine_prompt
        # help: Prompt for video generation
        self.refine_prompt = "The video is of high quality, and the view is very clear. High quality, masterpiece, best quality, highres, ultra-detailed, fantastic."
        # 对应 --images_root
        # help: data
        self.images_root = "./data"
        # 对应 --seed
        # help: Random seed for reproducibility
        self.seed = 66
        # 对应 --sample_size (nargs=2, [height, width])
        self.sample_size = [480, 720]
        # 对应 --diffusion_guidance_scale
        self.diffusion_guidance_scale = 6.0
        # 对应 --diffusion_inference_steps
        self.diffusion_inference_steps = 25
        # 对应 --negative_prompt
        self.negative_prompt = "The video is not of a high quality, it has a low resolution. Watermark present in each frame. The background is solid. Strange body and strange trajectory. Distortion."
        # 对应 --num_frames
        self.num_frames = 49
        # Peak scale for sinusoidal repair schedule:
        #   sin(π * (iter - start_diffusion_iter) / (diffusion_until_iter - start_diffusion_iter))
        # goes 0 → 1 → 0 over the repair window; multiplied by repair_weight.
        self.repair_weight = 1.0
                
    
        self.DYDENSITY = 0.01
        self.STILLDENSITY = 0.08
        
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
