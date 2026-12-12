# MIT License
#
# Copyright (c) 2023 OPPO
# Copyright (C) 2023, Inria GRAPHDECO research group
#
# Unified evaluation / rendering entry (merged from test.py, testn3d.py,
# and render_novel_views_long.py).

import sys

sys.path.append("./thirdparty/gaussian_splatting")

import glob
import json
import os
import re
import warnings
from os import makedirs

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from tqdm import tqdm

from helper_train import getmodel, getrenderpip, trbfunction
from thirdparty.gaussian_splatting.arguments import ModelParams, PipelineParams
from thirdparty.gaussian_splatting.helper3dg import gettestparse
from thirdparty.gaussian_splatting.lpipsPyTorch import lpips
from thirdparty.gaussian_splatting.scene import Scene
from thirdparty.gaussian_splatting.scene.cameras import Camera
from thirdparty.gaussian_splatting.utils.image_utils import psnr, psnr_with_mask
from thirdparty.gaussian_splatting.utils.loss_utils import ssim

warnings.filterwarnings("ignore")


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.findall(r"\d+|\D+", s)]


def write_video_from_images(
    folder: str,
    out_path: str = "out.mp4",
    fps: int = 30,
    patterns=("*.png", "*.jpg", "*.jpeg", "*.bmp"),
):
    paths = []
    for p in patterns:
        paths.extend(glob.glob(os.path.join(folder, p)))
    paths = sorted(paths, key=natural_key)
    if not paths:
        raise RuntimeError(f"No images found in: {folder}")

    first_frame = None
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is not None:
            first_frame = img
            break
    if first_frame is None:
        raise RuntimeError("Images found, but none were readable by OpenCV.")

    h, w = first_frame.shape[:2]
    ext = os.path.splitext(out_path)[1].lower()
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if ext == ".mp4" else "XVID"))
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter.")

    count_written = 0
    for p in paths:
        frame = cv2.imread(p, cv2.IMREAD_COLOR)
        if frame is None:
            print(f"[warn] Skipping unreadable image: {p}")
            continue
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(frame)
        count_written += 1

    writer.release()
    print(f"Done. Wrote {count_written} frames to {out_path} at {fps} FPS ({w}x{h}).")


def save_tensor_as_image(tensor, save_path, quality=95):
    tensor = tensor.detach().cpu().clamp(0, 1)
    array = (tensor * 255).byte().permute(1, 2, 0).numpy()
    img = Image.fromarray(array)
    ext = os.path.splitext(save_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        img.save(save_path, quality=quality, subsampling=0, optimize=True)
    else:
        img.save(save_path)


def _resolve_render_pipeline(rdpip):
    if rdpip == "train_ours_full":
        return getrenderpip("test_ours_full_fused")
    if rdpip == "train_ours_lite":
        return getrenderpip("train_ours_lite")
    if rdpip == "train_ours_fullss":
        return getrenderpip("test_ours_fullss_fused")
    if rdpip == "train_ours_litess":
        return getrenderpip("test_ours_litess")
    return getrenderpip(rdpip)


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, rbfbasefunction, rdpip):
    render, GRsetting, GRzer = _resolve_render_pipeline(rdpip)
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    if gaussians.rgbdecoder is not None:
        gaussians.rgbdecoder.cuda()
        gaussians.rgbdecoder.eval()

    scales = gaussians.get_scaling
    op = gaussians.get_opacity
    statsdict = {
        "scales_max": torch.amax(scales).item(),
        "scales_mean": torch.amin(scales).item(),
        "op_max": torch.amax(op).item(),
        "op_mean": torch.mean(op).item(),
    }
    with open(os.path.join(model_path, "stat_" + str(iteration) + ".json"), "w") as fp:
        json.dump(statsdict, fp, indent=True)

    psnrs, lpipss, lpipssvggs, ssims, ssimsv2, image_names, times = [], [], [], [], [], [], []
    full_dict = {model_path: {iteration: {}}}
    per_view_dict = {model_path: {iteration: {}}}

    for idx, view in enumerate(tqdm(views, desc="Rendering and metric progress")):
        renderingpkg = render(
            view,
            gaussians,
            pipeline,
            background,
            scaling_modifier=1.0,
            basicfunction=rbfbasefunction,
            GRsetting=GRsetting,
            GRzer=GRzer,
        )
        rendering = torch.clamp(renderingpkg["render"], 0, 1.0)
        gt = view.original_image[0:3, :, :].cuda().float()
        ssims.append(ssim(rendering.unsqueeze(0), gt.unsqueeze(0)))
        psnrs.append(psnr(rendering.unsqueeze(0), gt.unsqueeze(0)))
        lpipss.append(lpips(rendering.unsqueeze(0), gt.unsqueeze(0), net_type="alex"))
        lpipssvggs.append(lpips(rendering.unsqueeze(0), gt.unsqueeze(0), net_type="vgg"))

        name_png = "{0:05d}".format(idx) + ".png"
        torchvision.utils.save_image(rendering, os.path.join(render_path, name_png))
        torchvision.utils.save_image(gt, os.path.join(gts_path, name_png))
        image_names.append(name_png)

    for view in tqdm(views, desc="release gt images cuda memory for timing"):
        view.original_image = None
        torch.cuda.empty_cache()

    for _ in range(4):
        for idx, view in enumerate(tqdm(views, desc="timing ")):
            renderpack = render(
                view,
                gaussians,
                pipeline,
                background,
                scaling_modifier=1.0,
                basicfunction=rbfbasefunction,
                GRsetting=GRsetting,
                GRzer=GRzer,
            )
            duration = renderpack.get("duration", 0) if isinstance(renderpack, dict) else 0
            if idx > 10:
                times.append(duration)

    if times:
        print(np.mean(np.array(times)))

    if len(views) > 0:
        full_dict[model_path][iteration].update(
            {
                "SSIM": torch.tensor(ssims).mean().item(),
                "PSNR": torch.tensor(psnrs).mean().item(),
                "LPIPS": torch.tensor(lpipss).mean().item(),
                "ssimsv2": torch.tensor(ssimsv2).mean().item() if ssimsv2 else 0.0,
                "LPIPSVGG": torch.tensor(lpipssvggs).mean().item(),
                "times": torch.tensor(times).mean().item() if times else 0.0,
            }
        )
        per_view_dict[model_path][iteration].update(
            {
                "SSIM": {n: v for v, n in zip(torch.tensor(ssims).tolist(), image_names)},
                "PSNR": {n: v for v, n in zip(torch.tensor(psnrs).tolist(), image_names)},
                "LPIPS": {n: v for v, n in zip(torch.tensor(lpipss).tolist(), image_names)},
                "LPIPSVGG": {
                    n: v for v, n in zip(torch.tensor(lpipssvggs).tolist(), image_names)
                },
            }
        )
        with open(model_path + "/" + str(iteration) + "_runtimeresults.json", "w") as fp:
            json.dump(full_dict, fp, indent=True)
        with open(model_path + "/" + str(iteration) + "_runtimeperview.json", "w") as fp:
            json.dump(per_view_dict, fp, indent=True)


def render_setnogt(
    dataset,
    name,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
    rbfbasefunction,
    rdpip,
    duration,
    start_index,
    image_ext="jpg",
):
    """Multiview free-view dump (optionally compare against GT + mask)."""
    model_path = dataset.model_path
    render, GRsetting, GRzer = getrenderpip(rdpip)
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    source_path = dataset.source_path
    source_path_contain_gt = source_path.replace("_train", "", 1)
    source_path_contain_gt = "/".join(source_path_contain_gt.split("/")[:-1])
    makedirs(render_path, exist_ok=True)

    if gaussians.rgbdecoder is not None:
        gaussians.rgbdecoder.cuda()
        gaussians.rgbdecoder.eval()

    psnrs, image_names = [], []
    full_dict = {model_path: {iteration: {}}}
    per_view_dict = {model_path: {iteration: {}}}

    for view in tqdm(views, desc="Rendering progress"):
        rendering = render(
            view,
            gaussians,
            pipeline,
            background,
            scaling_modifier=1.0,
            basicfunction=rbfbasefunction,
            GRsetting=GRsetting,
            GRzer=GRzer,
        )["render"]

        folder_name = view.image_name.replace(".jpg", "").replace(".png", "")
        time_idx = str(int(view.timestamp * duration + start_index))
        save_path = f"{render_path}/{folder_name}/{time_idx}.{image_ext}"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_tensor_as_image(rendering, save_path)

        original_name = time_idx.zfill(6)
        gt_image_path = f"{source_path_contain_gt}/images/{folder_name}/{original_name}.{image_ext}"
        if not os.path.exists(gt_image_path):
            continue

        print("have gt image")
        resolution = (rendering.shape[2], rendering.shape[1])
        gt_mask_path = f"{source_path_contain_gt}/masks/{folder_name}/{original_name}.png"
        gt_image = Image.open(gt_image_path).resize(resolution)
        gt_mask = Image.open(gt_mask_path).resize(resolution)
        gt_image_data = np.array(gt_image.convert("RGBA"))[:, :, 0:3] / 255.0
        gt_mask_np = np.array(gt_mask.convert("RGBA"))[:, :, 0:3] / 255.0
        masked_gt = gt_image_data * gt_mask_np

        rendering_torch = torch.clamp(rendering, 0, 1.0)
        masked_gt = torch.from_numpy(masked_gt).permute(2, 0, 1).cuda().float()
        gt_mask_tensor = torch.from_numpy(gt_mask_np).permute(2, 0, 1).cuda()
        psnrs.append(
            psnr_with_mask(rendering_torch.unsqueeze(0), masked_gt.unsqueeze(0), gt_mask_tensor)
        )
        torchvision.utils.save_image(
            masked_gt, f"{render_path}/{folder_name}/{time_idx}_gt.jpg"
        )

    if psnrs:
        full_dict[model_path][iteration].update({"PSNR": torch.tensor(psnrs).mean().item()})
        per_view_dict[model_path][iteration].update(
            {"PSNR": {n: v for v, n in zip(torch.tensor(psnrs).tolist(), image_names)}}
        )
        with open(model_path + "/" + str(iteration) + "_runtimeresults.json", "w") as fp:
            json.dump(full_dict, fp, indent=True)
        with open(model_path + "/" + str(iteration) + "_runtimeperview.json", "w") as fp:
            json.dump(per_view_dict, fp, indent=True)


def render_novel_views(
    dataset,
    iteration,
    scene,
    gaussians,
    pipeline,
    background,
    rbfbasefunction,
    rdpip,
    novel_delta=0.3,
    video_fps=30,
):
    """Axis-aligned novel-view sweep + mp4 export (from render_novel_views_long)."""
    translations = [
        (0.0, 0.0, 0.0),
        (novel_delta, 0.0, 0.0),
        (-novel_delta, 0.0, 0.0),
        (0.0, novel_delta, 0.0),
        (0.0, -novel_delta, 0.0),
        (0.0, 0.0, novel_delta),
        (0.0, 0.0, -novel_delta),
    ]

    test_cams = scene.getTestCameras()
    num_test = len(test_cams)
    fovx = test_cams[0].FoVx
    fovy = test_cams[0].FoVy
    render, GRsetting, GRzer = getrenderpip(rdpip)
    if gaussians.rgbdecoder is not None:
        gaussians.rgbdecoder.cuda()
        gaussians.rgbdecoder.eval()

    viewpoint_duration = []
    for view_idx, (tx, ty, tz) in enumerate(translations):
        render_cameras = [
            Camera(
                R=np.eye(3),
                T=np.array([tx, ty, tz], dtype=float),
                colmap_id=2,
                FoVx=fovx,
                FoVy=fovy,
                gt_alpha_mask=None,
                image=(1920, 1080),
                image_name=None,
                uid=i,
                timestamp=i / max(1, num_test),
            )
            for i in range(num_test)
        ]

        name = f"custom_{iteration}/novel_view_{view_idx:02d}"
        render_path = os.path.join(
            dataset.model_path, name, "ours_{}".format(scene.loaded_iter), "renders"
        )
        makedirs(render_path, exist_ok=True)

        rendering_time = []
        for idx, view in enumerate(tqdm(render_cameras, desc=f"novel_view_{view_idx:02d}")):
            rendering_out = render(
                view,
                gaussians,
                pipeline,
                background,
                scaling_modifier=1.0,
                basicfunction=rbfbasefunction,
                GRsetting=GRsetting,
                GRzer=GRzer,
            )
            rendering_time.append(rendering_out["duration"])
            torch.cuda.synchronize()
            torchvision.utils.save_image(
                rendering_out["render"],
                os.path.join(render_path, "{0:05d}".format(idx) + ".png"),
            )

        avg_duration = float(np.mean(rendering_time)) if rendering_time else 0.0
        viewpoint_duration.append(avg_duration)

        out_video_dir = os.path.join(dataset.model_path, f"custom_{iteration}/render_videos")
        os.makedirs(out_video_dir, exist_ok=True)
        write_video_from_images(
            render_path,
            os.path.join(out_video_dir, f"novel_view_{view_idx:02d}.mp4"),
            fps=video_fps,
        )

    if viewpoint_duration and np.mean(viewpoint_duration) > 0:
        rendering_fps = 1.0 / np.mean(viewpoint_duration)
        eval_result_dir = os.path.join(dataset.model_path, f"evaluation_{iteration}")
        os.makedirs(eval_result_dir, exist_ok=True)
        with open(os.path.join(eval_result_dir, "rendering_fps.txt"), "w") as f:
            f.write(f"Rendering FPS: {rendering_fps}\n")


def run_test(
    dataset: ModelParams,
    iteration: int,
    pipeline: PipelineParams,
    skip_train: bool,
    skip_test: bool,
    multiview: bool,
    duration: int,
    rgbfunction="rgbv1",
    rdpip="v2",
    loader="colmap",
    image_ext="jpg",
    novel_views=False,
    novel_delta=0.3,
    video_fps=30,
):
    with torch.no_grad():
        print("use model {}".format(dataset.model))
        GaussianModel = getmodel(dataset.model)
        gaussians = GaussianModel(dataset.sh_degree, rgbfunction)
        scene = Scene(
            dataset,
            gaussians,
            load_iteration=iteration,
            shuffle=False,
            multiview=multiview,
            duration=duration,
            loader=loader,
        )
        rbfbasefunction = trbfunction
        background = torch.tensor([0 for _ in range(9)], dtype=torch.float32, device="cuda")

        if gaussians.ts is None:
            cameraslit = scene.getTestCameras()
            h, w = cameraslit[0].image_height, cameraslit[0].image_width
            gaussians.ts = torch.ones(1, 1, h, w).cuda()

        if not skip_train and not multiview and not novel_views:
            render_set(
                dataset.model_path,
                "train",
                scene.loaded_iter,
                scene.getTrainCameras(),
                gaussians,
                pipeline,
                background,
                rbfbasefunction,
                rdpip,
            )

        if not skip_test and not novel_views:
            render_set(
                dataset.model_path,
                "test",
                scene.loaded_iter,
                scene.getTestCameras(),
                gaussians,
                pipeline,
                background,
                rbfbasefunction,
                rdpip,
            )

        if multiview and not novel_views:
            try:
                start_index = int(
                    os.path.basename(dataset.source_path).replace("colmap_", "")
                )
            except ValueError:
                start_index = 0
            render_setnogt(
                dataset,
                "test",
                scene.loaded_iter,
                scene.getTestCameras(),
                gaussians,
                pipeline,
                background,
                rbfbasefunction,
                rdpip,
                duration,
                start_index,
                image_ext=image_ext,
            )

        if novel_views:
            render_novel_views(
                dataset,
                iteration if iteration > 0 else scene.loaded_iter,
                scene,
                gaussians,
                pipeline,
                background,
                rbfbasefunction,
                rdpip,
                novel_delta=novel_delta,
                video_fps=video_fps,
            )


if __name__ == "__main__":
    args, model_extract, pp_extract, multiview = gettestparse()
    os.environ["usemvaw"] = str(args.usemvaw)

    if getattr(args, "multiview", False):
        multiview = True

    if args.test_iterations:
        iterations = list(args.test_iterations)
    else:
        iterations = [args.test_iteration]

    for iteration in iterations:
        run_test(
            model_extract,
            iteration,
            pp_extract,
            args.skip_train,
            args.skip_test,
            multiview,
            args.duration,
            rgbfunction=args.rgbfunction,
            rdpip=args.rdpip,
            loader=args.valloader,
            image_ext=args.image_ext,
            novel_views=args.novel_views,
            novel_delta=args.novel_delta,
            video_fps=args.video_fps,
        )
