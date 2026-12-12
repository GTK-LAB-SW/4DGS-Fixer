"""
评估与指标计算工具模块。

包含以下功能：
- render_set: 渲染所有视角，保存图像，计算 SSIM/PSNR/LPIPS 指标（含 gamma 校正版），
  并保存 summary 和 per-view 的 JSON 结果。
- weighted_average_metric: 按 view 数量加权平均 train/test 指标。
- compute_overall_metrics: 执行最终评估，渲染 train+test 视角，计算加权平均指标，
  并保存 overall metrics JSON。
"""

import os
import json

import torch
import torchvision
import numpy as np
from tqdm import tqdm
from os import makedirs

from helper_train import getrenderpip
from thirdparty.gaussian_splatting.utils.loss_utils import ssim
from thirdparty.gaussian_splatting.lpipsPyTorch import lpips
from thirdparty.gaussian_splatting.utils.image_utils import psnr_contiguous


def render_set(
    maskdict,
    duration,
    dataset,
    model_path,
    name,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
    rbfbasefunction,
    rdpip,
    original_int8,
    gsplat_render_fn=None,
):
    """
    渲染所有视角，保存图像并计算指标。

    参数
    ----------
    maskdict:
        时间步索引到相机列表的字典（用于兼容旧接口，当前实现未直接使用）。
    duration:
        时间步总数，用于生成文件名中的 time_id。
    dataset:
        数据集 Namespace（兼容旧接口）。
    model_path:
        模型输出根目录。
    name:
        split 名称，例如 "train" 或 "test"。
    iteration:
        当前训练迭代次数。
    views:
        要渲染的相机列表。
    gaussians:
        高斯模型实例。
    pipeline:
        渲染管线参数 Namespace。
    background:
        背景颜色 Tensor。
    rbfbasefunction:
        TRBF 基函数。
    rdpip:
        渲染管线名称。
    original_int8:
        GT 图像是否为 uint8 编码。
    gsplat_render_fn:
        渲染函数，签名 (viewpoint_cam, gaussians) -> (rendering, alphas, info)。
        如果为 None，则从调用方所在模块导入 gsplat_render。

    返回
    ----------
    dict:
        当前 split 的平均指标 summary。
    """

    if gsplat_render_fn is None:
        from train import gsplat_render as gsplat_render_fn

    render, GRsetting, GRzer = getrenderpip(rdpip)

    render_path = os.path.join(
        model_path,
        name,
        "ours_{}".format(iteration),
        "renders",
    )
    gts_path = os.path.join(
        model_path,
        name,
        "ours_{}".format(iteration),
        "gt",
    )

    render_path_gamma = os.path.join(
        model_path,
        name,
        "ours_{}".format(iteration),
        "renders_gamma",
    )
    gts_path_gamma = os.path.join(
        model_path,
        name,
        "ours_{}".format(iteration),
        "gt_gamma",
    )

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(render_path_gamma, exist_ok=True)
    makedirs(gts_path_gamma, exist_ok=True)

    # ------------------------------------------------------------
    # 保存 Gaussian 状态统计
    # ------------------------------------------------------------
    statsdict = {}

    scales = gaussians.get_scaling
    scalemax = torch.amax(scales).item()
    scalesmean = torch.mean(scales).item()

    op = gaussians.get_opacity
    opmax = torch.amax(op).item()
    opmean = torch.mean(op).item()

    statsdict["scales_max"] = scalemax
    statsdict["scales_mean"] = scalesmean
    statsdict["op_max"] = opmax
    statsdict["op_mean"] = opmean

    statspath = os.path.join(
        model_path,
        f"stat_{name}_{iteration}.json",
    )

    with open(statspath, "w") as fp:
        json.dump(statsdict, fp, indent=True)

    # ------------------------------------------------------------
    # 指标缓存
    # ------------------------------------------------------------
    psnrs = []
    ssims = []
    lpipss = []
    lpipssvggs = []

    psnrs_gamma = []
    ssims_gamma = []
    lpipss_gamma = []
    lpipssvggs_gamma = []

    times = []
    image_names = []

    scene_dir = model_path

    full_dict = {}
    per_view_dict = {}

    full_dict[scene_dir] = {}
    per_view_dict[scene_dir] = {}

    full_dict[scene_dir][iteration] = {}
    per_view_dict[scene_dir][iteration] = {}

    # ------------------------------------------------------------
    # 测试时切换对应 render pipeline
    # ------------------------------------------------------------
    if rdpip == "train_ours_full":
        render, GRsetting, GRzer = getrenderpip("test_ours_full_fused")
    elif rdpip == "train_ours_lite":
        render, GRsetting, GRzer = getrenderpip("test_ours_lite")
    elif rdpip == "train_ours_fullss":
        render, GRsetting, GRzer = getrenderpip("test_ours_fullss_fused")
    elif rdpip == "train_ours_litess":
        render, GRsetting, GRzer = getrenderpip("test_ours_litess")
    else:
        render, GRsetting, GRzer = getrenderpip(rdpip)

    # ------------------------------------------------------------
    # 文件名：timestamp + camera_name + idx
    # 例如：
    #   t000_cam0004_idx00000.png
    #   t001_cam0004_idx00020.png
    # ------------------------------------------------------------
    def make_save_name(view, idx, duration):
        try:
            time_id = int(round(float(view.timestamp) * duration))
        except Exception:
            time_id = idx

        cam_name = str(view.image_name)
        cam_name = cam_name.replace("/", "_").replace("\\", "_")

        return f"t{time_id:03d}_cam{cam_name}_idx{idx:05d}.png"

    def gamma_correct(img, gamma=2.2):
        return torch.clamp(img, 0.0, 1.0) ** (1.0 / gamma)

    def safe_metric_mean(values):
        if len(values) == 0:
            return None

        tensor_values = []
        for v in values:
            if isinstance(v, torch.Tensor):
                tensor_values.append(v.detach().float().reshape(-1).mean())
            else:
                tensor_values.append(torch.tensor(float(v)).float())

        return torch.stack(tensor_values).mean().item()

    def metric_list_to_float(values):
        output = []
        for v in values:
            if isinstance(v, torch.Tensor):
                output.append(v.detach().float().reshape(-1).mean().item())
            else:
                output.append(float(v))
        return output

    # ------------------------------------------------------------
    # 渲染 + 保存 + 计算指标
    # 这里一次循环同时计算 normal 和 gamma，避免重复 render
    # ------------------------------------------------------------
    with torch.no_grad():
        for idx, view in enumerate(tqdm(views, desc=f"Rendering {name} views")):

            if view.original_image is None:
                print(
                    f"[WARN] {name} view idx={idx}, "
                    f"image_name={getattr(view, 'image_name', 'unknown')} "
                    f"original_image is None, skip metric."
                )
                continue

            rendering, alphas, info = gsplat_render_fn(view, gaussians)
            rendering = torch.clamp(rendering, 0.0, 1.0)

            gt = view.original_image[0:3, :, :].cuda().float()

            if original_int8:
                gt = gt / 255.0

            gt = torch.clamp(gt, 0.0, 1.0)

            save_name = make_save_name(view, idx, duration)

            # ----------------------------
            # normal 指标
            # ----------------------------
            curr_ssim = ssim(
                rendering.unsqueeze(0),
                gt.unsqueeze(0),
            )

            curr_psnr = psnr_contiguous(
                rendering.unsqueeze(0),
                gt.unsqueeze(0),
            )

            curr_lpips = lpips(
                rendering.unsqueeze(0),
                gt.unsqueeze(0),
                net_type="alex",
            )

            curr_lpip_vgg = lpips(
                rendering.unsqueeze(0),
                gt.unsqueeze(0),
                net_type="vgg",
            )

            ssims.append(curr_ssim)
            psnrs.append(curr_psnr)
            lpipss.append(curr_lpips)
            lpipssvggs.append(curr_lpip_vgg)

            # ----------------------------
            # gamma 指标
            # ----------------------------
            rendering_g = gamma_correct(rendering)
            gt_g = gamma_correct(gt)

            curr_ssim_gamma = ssim(
                rendering_g.unsqueeze(0),
                gt_g.unsqueeze(0),
            )

            curr_psnr_gamma = psnr_contiguous(
                rendering_g.unsqueeze(0),
                gt_g.unsqueeze(0),
            )

            curr_lpips_gamma = lpips(
                rendering_g.unsqueeze(0),
                gt_g.unsqueeze(0),
                net_type="alex",
            )

            curr_lpip_vgg_gamma = lpips(
                rendering_g.unsqueeze(0),
                gt_g.unsqueeze(0),
                net_type="vgg",
            )

            ssims_gamma.append(curr_ssim_gamma)
            psnrs_gamma.append(curr_psnr_gamma)
            lpipss_gamma.append(curr_lpips_gamma)
            lpipssvggs_gamma.append(curr_lpip_vgg_gamma)

            # ----------------------------
            # 保存 normal 图像
            # ----------------------------
            torchvision.utils.save_image(
                rendering,
                os.path.join(render_path, save_name),
            )

            torchvision.utils.save_image(
                gt,
                os.path.join(gts_path, save_name),
            )

            # ----------------------------
            # 保存 gamma 图像
            # ----------------------------
            torchvision.utils.save_image(
                rendering_g,
                os.path.join(render_path_gamma, save_name),
            )

            torchvision.utils.save_image(
                gt_g,
                os.path.join(gts_path_gamma, save_name),
            )

            image_names.append(save_name)

    # ------------------------------------------------------------
    # 释放 GT 图像显存，用于 timing
    # 注意：这是最终 evaluation 阶段才建议做。
    # 如果你后面还要继续用 original_image，则不要释放。
    # ------------------------------------------------------------
    for idx, view in enumerate(tqdm(views, desc=f"Release {name} gt images cuda memory")):
        view.original_image = None
        torch.cuda.empty_cache()

    # ------------------------------------------------------------
    # timing
    # ------------------------------------------------------------
    with torch.no_grad():
        for _ in range(4):
            for idx, view in enumerate(tqdm(views, desc=f"Timing {name} views")):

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

                if isinstance(renderpack, dict) and "cost" in renderpack:
                    render_cost = renderpack["cost"]

                    if idx > 10:
                        times.append(render_cost)

    if len(times) > 0:
        print(f"[{name}] average render time: {np.mean(np.array(times))}")

    # ------------------------------------------------------------
    # 汇总当前 split 的平均指标
    # ------------------------------------------------------------
    metrics_summary = {
        "split": name,
        "iteration": iteration,
        "num_views": len(image_names),

        "SSIM": safe_metric_mean(ssims),
        "PSNR": safe_metric_mean(psnrs),
        "LPIPS": safe_metric_mean(lpipss),
        "LPIPSVGG": safe_metric_mean(lpipssvggs),

        "SSIMGAMA": safe_metric_mean(ssims_gamma),
        "PSNRGAMA": safe_metric_mean(psnrs_gamma),
        "LPIPSGAMA": safe_metric_mean(lpipss_gamma),
        "LPIPSVGGGAMA": safe_metric_mean(lpipssvggs_gamma),

        "times": safe_metric_mean(times),
    }

    full_dict[scene_dir][iteration].update(metrics_summary)

    # ------------------------------------------------------------
    # 每个 view 的指标
    # ------------------------------------------------------------
    ssims_float = metric_list_to_float(ssims)
    psnrs_float = metric_list_to_float(psnrs)
    lpipss_float = metric_list_to_float(lpipss)
    lpipssvggs_float = metric_list_to_float(lpipssvggs)

    ssims_gamma_float = metric_list_to_float(ssims_gamma)
    psnrs_gamma_float = metric_list_to_float(psnrs_gamma)
    lpipss_gamma_float = metric_list_to_float(lpipss_gamma)
    lpipssvggs_gamma_float = metric_list_to_float(lpipssvggs_gamma)

    per_view_dict[scene_dir][iteration].update({
        "SSIM": {
            name_i: value
            for name_i, value in zip(image_names, ssims_float)
        },
        "PSNR": {
            name_i: value
            for name_i, value in zip(image_names, psnrs_float)
        },
        "LPIPS": {
            name_i: value
            for name_i, value in zip(image_names, lpipss_float)
        },
        "LPIPSVGG": {
            name_i: value
            for name_i, value in zip(image_names, lpipssvggs_float)
        },

        "SSIMGAMA": {
            name_i: value
            for name_i, value in zip(image_names, ssims_gamma_float)
        },
        "PSNRGAMA": {
            name_i: value
            for name_i, value in zip(image_names, psnrs_gamma_float)
        },
        "LPIPSGAMA": {
            name_i: value
            for name_i, value in zip(image_names, lpipss_gamma_float)
        },
        "LPIPSVGGGAMA": {
            name_i: value
            for name_i, value in zip(image_names, lpipssvggs_gamma_float)
        },
    })

    # ------------------------------------------------------------
    # 分别保存 train/test 的 json，避免互相覆盖
    # ------------------------------------------------------------
    runtime_result_path = os.path.join(
        model_path,
        f"{iteration}_{name}_runtimeresults.json",
    )

    runtime_perview_path = os.path.join(
        model_path,
        f"{iteration}_{name}_runtimeperview.json",
    )

    with open(runtime_result_path, "w") as fp:
        json.dump(full_dict, fp, indent=True)

    with open(runtime_perview_path, "w") as fp:
        json.dump(per_view_dict, fp, indent=True)

    print("=" * 80)
    print(f"[EVAL][{name}] metrics summary")
    print(json.dumps(metrics_summary, indent=2))
    print(f"[EVAL][{name}] saved summary to: {runtime_result_path}")
    print(f"[EVAL][{name}] saved per-view to: {runtime_perview_path}")
    print("=" * 80)

    return metrics_summary


def weighted_average_metric(train_metrics, test_metrics, key):
    """
    按 view 数量加权平均 train/test 指标。

    不是简单平均 train/test 两个数，
    而是按照各自 view 数量加权平均。

    参数
    ----------
    train_metrics:
        train split 的指标 summary dict。
    test_metrics:
        test split 的指标 summary dict。
    key:
        要加权平均的指标键名，例如 "SSIM"、"PSNR"、"LPIPS"。

    返回
    ----------
    float or None:
        加权平均值，如果无有效数据则返回 None。
    """
    train_n = train_metrics.get("num_views", 0)
    test_n = test_metrics.get("num_views", 0)

    train_v = train_metrics.get(key, None)
    test_v = test_metrics.get(key, None)

    valid_sum = 0.0
    valid_count = 0

    if train_v is not None and train_n > 0:
        valid_sum += train_v * train_n
        valid_count += train_n

    if test_v is not None and test_n > 0:
        valid_sum += test_v * test_n
        valid_count += test_n

    if valid_count == 0:
        return None

    return valid_sum / valid_count


def compute_overall_metrics(
    iteration,
    scene,
    traincamdict,
    testcamdict,
    duration,
    dataset,
    pipe,
    background,
    rbfbasefunction,
    rdpip,
    original_int8,
    gsplat_render_fn=None,
):
    """
    执行最终评估：渲染 train + test 视角，计算加权平均指标，保存 JSON。

    参数
    ----------
    iteration:
        当前训练迭代次数。
    scene:
        Scene 对象，用于获取 train/test cameras 和 model_path。
    traincamdict:
        train 时间步索引到相机列表的字典。
    testcamdict:
        test 时间步索引到相机列表的字典。
    duration:
        时间步总数。
    dataset:
        数据集 Namespace。
    pipe:
        渲染管线参数 Namespace。
    background:
        背景颜色 Tensor。
    rbfbasefunction:
        TRBF 基函数。
    rdpip:
        渲染管线名称。
    original_int8:
        GT 图像是否为 uint8 编码。
    gsplat_render_fn:
        渲染函数，签名 (viewpoint_cam, gaussians) -> (rendering, alphas, info)。
        如果为 None，则从调用方所在模块导入 gsplat_render。

    返回
    ----------
    dict:
        overall_metrics 字典。
    """
    if gsplat_render_fn is None:
        from train import gsplat_render as gsplat_render_fn

    print("=" * 80)
    print("[FINAL EVAL] Start rendering train and test views")
    print("=" * 80)

    train_views = scene.getTrainCameras().copy()
    test_views = scene.getTestCameras().copy()

    # ------------------------------------------------------------
    # 1. 保存所有训练相机结果，并计算 train 平均指标
    # ------------------------------------------------------------
    print("=" * 80)
    print("[FINAL EVAL] Rendering TRAIN views")
    print("=" * 80)

    train_metrics = render_set(
        traincamdict,
        duration,
        dataset,
        scene.model_path,
        "train",
        iteration,
        train_views,
        scene.gaussians,
        pipe,
        background,
        rbfbasefunction,
        rdpip,
        original_int8,
        gsplat_render_fn=gsplat_render_fn,
    )

    # ------------------------------------------------------------
    # 2. 保存所有测试相机结果，并计算 test 平均指标
    # ------------------------------------------------------------
    print("=" * 80)
    print("[FINAL EVAL] Rendering TEST views")
    print("=" * 80)

    test_metrics = render_set(
        testcamdict,
        duration,
        dataset,
        scene.model_path,
        "test",
        iteration,
        test_views,
        scene.gaussians,
        pipe,
        background,
        rbfbasefunction,
        rdpip,
        original_int8,
        gsplat_render_fn=gsplat_render_fn,
    )

    # ------------------------------------------------------------
    # 3. 计算 train + test 加权平均指标
    # ------------------------------------------------------------
    overall_metrics = {
        "iteration": iteration,

        "train_num_views": train_metrics.get("num_views", 0),
        "test_num_views": test_metrics.get("num_views", 0),
        "all_num_views": (
            train_metrics.get("num_views", 0)
            + test_metrics.get("num_views", 0)
        ),

        "train": train_metrics,
        "test": test_metrics,

        "all_train_test_average": {
            "SSIM": weighted_average_metric(
                train_metrics,
                test_metrics,
                "SSIM",
            ),
            "PSNR": weighted_average_metric(
                train_metrics,
                test_metrics,
                "PSNR",
            ),
            "LPIPS": weighted_average_metric(
                train_metrics,
                test_metrics,
                "LPIPS",
            ),
            "LPIPSVGG": weighted_average_metric(
                train_metrics,
                test_metrics,
                "LPIPSVGG",
            ),

            "SSIMGAMA": weighted_average_metric(
                train_metrics,
                test_metrics,
                "SSIMGAMA",
            ),
            "PSNRGAMA": weighted_average_metric(
                train_metrics,
                test_metrics,
                "PSNRGAMA",
            ),
            "LPIPSGAMA": weighted_average_metric(
                train_metrics,
                test_metrics,
                "LPIPSGAMA",
            ),
            "LPIPSVGGGAMA": weighted_average_metric(
                train_metrics,
                test_metrics,
                "LPIPSVGGGAMA",
            ),

            "times": weighted_average_metric(
                train_metrics,
                test_metrics,
                "times",
            ),
        },
    }

    overall_metric_path = os.path.join(
        scene.model_path,
        f"{iteration}_train_test_average_metrics.json",
    )

    with open(overall_metric_path, "w") as fp:
        json.dump(overall_metrics, fp, indent=True)

    print("=" * 80)
    print("[FINAL EVAL] Train/Test/Overall metrics")
    print(json.dumps(overall_metrics, indent=2))
    print(f"[FINAL EVAL] Saved overall metrics to: {overall_metric_path}")
    print("=" * 80)

    return overall_metrics
