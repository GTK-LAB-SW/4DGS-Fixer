"""
GSFixer 修复缓存与可视化工具模块。

包含以下功能：
- to_float01_image_tensor: 将图像 Tensor 转成 float32, NCHW/CHW, [0, 1]
- save_repair_visualization: 保存 GSFixer 修复前/修复后/对比图
- build_repair_cache: 为所有相机组、按 repair_frame_interval 采样的时间步生成 GSFixer 修复伪标签缓存
"""

import os
import gc

import torch
import torch.nn.functional as F
from torchvision.utils import save_image, make_grid

from camera_utils import sample_interpolate_camera


def to_float01_image_tensor(x):
    """
    将图像 Tensor 转成 float32, NCHW/CHW, [0, 1]，用于保存图片。
    支持：
        CHW / HWC
        NCHW / NHWC
        uint8 [0,255]
        float [-1,1]
        float [0,1]
    """
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)

    x = x.detach()

    # NHWC -> NCHW
    if x.ndim == 4 and x.shape[-1] in (1, 3, 4):
        x = x.permute(0, 3, 1, 2).contiguous()

    # HWC -> CHW
    if x.ndim == 3 and x.shape[-1] in (1, 3, 4):
        x = x.permute(2, 0, 1).contiguous()

    # RGBA -> RGB
    if x.ndim == 4 and x.shape[1] == 4:
        x = x[:, :3]

    if x.ndim == 3 and x.shape[0] == 4:
        x = x[:3]

    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    else:
        x = x.float()

    # 兼容 [-1, 1] 输出
    if x.numel() > 0:
        x_min = float(x.min().cpu())
        x_max = float(x.max().cpu())

        if x_min < -0.01 and x_max <= 1.01:
            x = (x + 1.0) / 2.0
        elif x_max > 2.0:
            x = x / 255.0

    return x.clamp(0.0, 1.0).cpu()


def save_repair_visualization(
    rendered_novel_frames,
    repaired_novel_frames,
    valid_novel_indices,
    save_root,
    group_idx,
    timestep,
    cache_iter,
):
    """
    保存 GSFixer 修复前 / 修复后 / 对比图。

    rendered_novel_frames:
        [N, 3, H, W]，修复前的插值视角渲染图

    repaired_novel_frames:
        [N, 3, H, W]，GSFixer 修复后的插值视角图

    valid_novel_indices:
        每个有效 novel view 对应的原始插值相机下标

    cache_iter:
        当前缓存刷新对应的训练迭代步数，用于区分不同轮次的缓存可视化。
    """

    rendered_novel_frames = to_float01_image_tensor(rendered_novel_frames)
    repaired_novel_frames = to_float01_image_tensor(repaired_novel_frames)

    if rendered_novel_frames.ndim != 4:
        raise ValueError(
            f"rendered_novel_frames 应该是 4D Tensor, "
            f"但得到 {rendered_novel_frames.shape}"
        )

    if repaired_novel_frames.ndim != 4:
        raise ValueError(
            f"repaired_novel_frames 应该是 4D Tensor, "
            f"但得到 {repaired_novel_frames.shape}"
        )

    if rendered_novel_frames.shape[0] != repaired_novel_frames.shape[0]:
        raise ValueError(
            f"修复前后帧数不一致: "
            f"rendered={rendered_novel_frames.shape[0]}, "
            f"repaired={repaired_novel_frames.shape[0]}"
        )

    save_dir = os.path.join(
        save_root,
        f"iter_{cache_iter:06d}",
        f"group_{group_idx:03d}",
        f"timestep_{timestep:04d}",
    )
    os.makedirs(save_dir, exist_ok=True)

    pair_images = []

    for i in range(rendered_novel_frames.shape[0]):
        if i < len(valid_novel_indices):
            novel_idx = valid_novel_indices[i]
        else:
            novel_idx = i

        before_img = rendered_novel_frames[i]
        after_img = repaired_novel_frames[i]

        before_path = os.path.join(
            save_dir,
            f"novel_{novel_idx:03d}_before_render.png",
        )
        after_path = os.path.join(
            save_dir,
            f"novel_{novel_idx:03d}_after_repair.png",
        )
        compare_path = os.path.join(
            save_dir,
            f"novel_{novel_idx:03d}_compare.png",
        )

        save_image(before_img, before_path)
        save_image(after_img, after_path)

        # 横向拼接：左边修复前，右边修复后
        compare_img = torch.cat(
            [before_img, after_img],
            dim=-1,
        )
        save_image(compare_img, compare_path)

        pair_images.append(compare_img)

    # 保存当前 group + timestep 的总览图
    if len(pair_images) > 0:
        pair_images = torch.stack(pair_images, dim=0)

        grid = make_grid(
            pair_images,
            nrow=1,
            padding=4,
        )

        grid_path = os.path.join(
            save_dir,
            "all_novel_views_compare.png",
        )
        save_image(grid, grid_path)

    print(
        f"[VIS] group={group_idx}, timestep={timestep} "
        f"修复前后对比图已保存到: {save_dir}"
    )


# ============================================================
# build_repair_cache 支持多组相邻相机。
#
# 输入：
#     good_dict[group_idx][timestep] = [cam0, cam1]
#
# 输出：
#     repair_cache[group_idx][timestep] = 修复后的中间视角伪标签
#     valid_index_cache[group_idx][timestep] = 缓存阶段成功渲染的中间视角 index
#
# 时间采样：
#     repair_frame_interval (opt) 控制时间步间隔。
#     interval=1 → 修全部 duration 帧；interval=5 → 只修 0,5,10,...
# ============================================================
def build_repair_cache(
    gaussians,
    good_dict,
    duration,
    gsfixer,
    opt,
    gsplat_render_fn,
    save_visualization=False,
    visualization_root=None,
    cache_iter=0,
    repair_timesteps=None,
):
    """
    为所有相机组、按采样间隔选定的时间步生成 GSFixer 修复伪标签。

    参数
    ----------
    gaussians:
        高斯模型实例。
    good_dict:
        good_dict[group_idx][timestep] = [cam0, cam1]
    duration:
        时间步总数。
    gsfixer:
        GSFixer 实例，用于修复中间视角。
    opt:
        训练配置 Namespace；读取 repair_frame_interval（默认 5）。
    gsplat_render_fn:
        渲染函数，签名 (viewpoint_cam, gaussians) -> (rendering, alphas, info)。
    save_visualization:
        是否保存修复可视化结果。
    visualization_root:
        可视化结果保存根目录。
    cache_iter:
        当前缓存刷新对应的训练迭代步数，用于区分不同轮次的缓存。
    repair_timesteps:
        可选，显式指定要修复的时间步列表；默认按
        range(0, duration, repair_frame_interval) 生成。

    返回
    ----------
    repair_cache[group_idx][timestep]:
        [N_valid_novel, C, H, W]
        保存在 CPU，float16

    valid_index_cache[group_idx][timestep]:
        当前相机组、当前时间步成功渲染的插值相机下标
    """

    repair_cache = {}
    valid_index_cache = {}

    frame_interval = max(1, int(getattr(opt, "repair_frame_interval", 5)))
    if repair_timesteps is None:
        repair_timesteps = list(range(0, duration, frame_interval))
    else:
        repair_timesteps = sorted({int(t) for t in repair_timesteps if 0 <= int(t) < duration})

    if visualization_root is None:
        if hasattr(opt, "model_path"):
            visualization_root = os.path.join(
                opt.model_path,
                "repair_cache_visualization",
            )
        else:
            visualization_root = "repair_cache_visualization"

    if save_visualization:
        os.makedirs(visualization_root, exist_ok=True)
        print(f"[VIS] 修复可视化结果将保存到: {visualization_root}")

    print("=" * 80)
    print(
        f"[CACHE] 开始生成多组相机 GSFixer 修复缓存 "
        f"(duration={duration}, repair_frame_interval={frame_interval}, "
        f"repair_timesteps={len(repair_timesteps)}: {repair_timesteps})"
    )
    print("=" * 80)

    for group_idx in good_dict.keys():

        repair_cache[group_idx] = {}
        valid_index_cache[group_idx] = {}

        first_pair = good_dict[group_idx].get(0, [])
        print(
            f"[CACHE] 开始处理 camera_group={group_idx}, "
            f"pair={[cam.image_name for cam in first_pair]}"
        )

        for timestep in repair_timesteps:

            frame_tensor_list = []
            valid_novel_indices = []

            regviewpointset = good_dict[group_idx].get(timestep, None)

            if regviewpointset is None or len(regviewpointset) < 2:
                print(
                    f"[WARN] group={group_idx}, timestep={timestep} "
                    f"的参考相机不足两个，跳过"
                )
                continue

            regcamindex = sample_interpolate_camera(
                regviewpointset[0],
                regviewpointset[1],
                num_cameras=opt.diffusion_num_views,
                include_endpoints=False,
                generate_rays=False,
                check_intrinsics=True,
                name_prefix=f"diffusion_g{group_idx}_t{timestep}",
            )

            if regcamindex is None or len(regcamindex) == 0:
                print(
                    f"[WARN] group={group_idx}, timestep={timestep} "
                    f"未生成插值相机，跳过"
                )
                continue

            try:
                with torch.inference_mode():

                    ref_first_tensor = (
                        regviewpointset[0]
                        .original_image
                        .detach()
                    )

                    frame_tensor_list.append(ref_first_tensor)

                    print(
                        f"[CACHE] group={group_idx}, timestep={timestep}, "
                        f"开始渲染 {len(regcamindex)} 个插值视角"
                    )

                    for nv_idx, novel_cam in enumerate(regcamindex):
                        try:
                            rendering, alphas, info_n = gsplat_render_fn(
                                novel_cam,
                                gaussians,
                            )

                            rendering = torch.clamp(
                                rendering,
                                min=0.0,
                                max=1.0,
                            )

                            frame_tensor_list.append(
                                rendering.detach()
                            )

                            valid_novel_indices.append(nv_idx)

                        except Exception as e:
                            print(
                                f"[WARN] group={group_idx}, "
                                f"timestep={timestep}, "
                                f"novel_index={nv_idx} 渲染失败：{e}"
                            )

                    if len(valid_novel_indices) == 0:
                        print(
                            f"[WARN] group={group_idx}, timestep={timestep} "
                            f"没有成功渲染任何插值视角"
                        )
                        continue

                    ref_last_tensor = (
                        regviewpointset[1]
                        .original_image
                        .detach()
                    )

                    frame_tensor_list.append(ref_last_tensor)

                    expected_count = len(valid_novel_indices) + 2

                    assert len(frame_tensor_list) == expected_count, (
                        f"帧数异常：actual={len(frame_tensor_list)}, "
                        f"expected={expected_count}"
                    )

                    batch_frames = torch.stack(
                        frame_tensor_list,
                        dim=0,
                    )

                    print(
                        f"[CACHE] group={group_idx}, timestep={timestep}, "
                        f"原始输入形状={batch_frames.shape}"
                    )

                    batch_frames_resized = F.interpolate(
                        batch_frames,
                        size=(
                            opt.diffusion_height,
                            opt.diffusion_width,
                        ),
                        mode="bilinear",
                        align_corners=False,
                    )

                    gsfixer_input_frame = (
                        batch_frames_resized
                        .detach()
                        .contiguous()
                    )

                    print(
                        f"[CACHE] group={group_idx}, timestep={timestep}, "
                        f"GSFixer 输入形状={gsfixer_input_frame.shape}"
                    )

                    repaired_rgb = gsfixer.repair(
                        gsfixer_input_frame
                    )

                    if not isinstance(repaired_rgb, torch.Tensor):
                        repaired_rgb = torch.as_tensor(
                            repaired_rgb
                        )

                    print(
                        f"[CACHE] group={group_idx}, timestep={timestep}, "
                        f"GSFixer 原始输出形状：{repaired_rgb.shape}"
                    )

                    # GSFixer 如果输出 NHWC，则转为 NCHW
                    if (
                        repaired_rgb.ndim == 4
                        and repaired_rgb.shape[-1] in (1, 3, 4)
                    ):
                        repaired_rgb = repaired_rgb.permute(
                            0,
                            3,
                            1,
                            2,
                        ).contiguous()

                    if repaired_rgb.ndim != 4:
                        raise ValueError(
                            "GSFixer 输出不是四维张量："
                            f"{repaired_rgb.shape}"
                        )

                    if repaired_rgb.shape[1] == 4:
                        repaired_rgb = repaired_rgb[:, :3]

                    if repaired_rgb.shape[0] != expected_count:
                        raise ValueError(
                            f"GSFixer 输出帧数不一致："
                            f"output={repaired_rgb.shape[0]}, "
                            f"expected={expected_count}"
                        )

                    rendered_novel_frames = batch_frames_resized[1:-1]

                    # 只保留中间插值视角的修复结果，不保留首尾参考帧
                    repaired_novel_frames = repaired_rgb[1:-1]

                    if save_visualization:
                        save_repair_visualization(
                            rendered_novel_frames=rendered_novel_frames,
                            repaired_novel_frames=repaired_novel_frames,
                            valid_novel_indices=valid_novel_indices,
                            save_root=visualization_root,
                            group_idx=group_idx,
                            timestep=timestep,
                            cache_iter=cache_iter,
                        )

                    repair_cache[group_idx][timestep] = (
                        repaired_novel_frames
                        .detach()
                        .to(
                            device="cpu",
                            dtype=torch.float16,
                        )
                        .contiguous()
                    )

                    valid_index_cache[group_idx][timestep] = (
                        valid_novel_indices
                    )

                    print(
                        f"[CACHE] group={group_idx}, timestep={timestep} 完成，"
                        f"CPU 缓存形状="
                        f"{repair_cache[group_idx][timestep].shape}"
                    )

            except torch.cuda.OutOfMemoryError:
                print(
                    f"[ERROR] group={group_idx}, timestep={timestep} "
                    f"生成缓存时 CUDA OOM"
                )

                print(
                    f"allocated="
                    f"{torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB, "
                    f"reserved="
                    f"{torch.cuda.memory_reserved() / 1024 ** 3:.2f} GiB"
                )

                raise

            finally:
                frame_tensor_list.clear()

                for variable_name in [
                    "batch_frames",
                    "batch_frames_resized",
                    "gsfixer_input_frame",
                    "rendered_novel_frames",
                    "repaired_rgb",
                    "repaired_novel_frames",
                    "rendering",
                    "alphas",
                    "info_n",
                ]:
                    if variable_name in locals():
                        del locals()[variable_name]

                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    total_valid = sum(
        len(repair_cache[group_idx])
        for group_idx in repair_cache
    )

    print("=" * 80)
    print(
        f"[CACHE] 缓存生成完成，"
        f"有效 group-time 缓存数量：{total_valid}"
    )
    print("=" * 80)

    return repair_cache, valid_index_cache
