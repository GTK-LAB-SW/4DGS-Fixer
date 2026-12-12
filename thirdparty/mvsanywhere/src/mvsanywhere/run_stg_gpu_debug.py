import datetime
import os
import random
import string
import re
import json
import traceback
import time
from pathlib import Path
import math
import threading
import queue
import concurrent.futures

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# 添加open3d CUDA版本用于GPU体素下采样
try:
    import open3d as o3d
    import open3d.core as o3c
    OPEN3D_CUDA_AVAILABLE = True
    print("Open3D CUDA版本可用，将使用GPU加速的体素下采样")
except ImportError:
    print("警告: 未安装open3d-cuda，将使用CPU版本的体素下采样")
    try:
        import open3d as o3d
        OPEN3D_CUDA_AVAILABLE = False
        print("使用CPU版本的Open3D")
    except ImportError:
        print("警告: 未安装open3d，将无法进行体素下采样")
        OPEN3D_CUDA_AVAILABLE = False

import mvsanywhere.options as options
from mvsanywhere.utils.dataset_utils import get_dataset
from mvsanywhere.utils.generic_utils import to_gpu
from mvsanywhere.utils.model_utils import get_model_class, load_model_inference


class ImmediateErrorHandler:
    def __init__(self):
        self.last_error = None
        self.error_context = {}
    
    def handle_error(self, error_msg, context=None):
        self.last_error = error_msg
        if context:
            self.error_context = context
        
        print(f"错误: {error_msg}")
        if context:
            for key, value in context.items():
                print(f"  {key}: {value}")
        
        raise RuntimeError(error_msg)


def init_model(opts):
    model_class_to_use = get_model_class(opts)
    model = load_model_inference(opts, model_class_to_use)
    model = model.cuda().eval()
    
    # 启用CUDA优化
    torch.backends.cudnn.benchmark = True
    
    return model


def extract_number_from_folder_name(folder_name):
    match = re.search(r'(\d+)', folder_name)
    if match:
        return match.group(1)
    else:
        return folder_name


def get_scan_dirs(base_path):
    base_dir = Path(base_path)
    
    if not base_dir.exists():
        raise FileNotFoundError(f"基础目录不存在: {base_path}")
    
    scan_dirs = []
    for item in base_dir.iterdir():
        if item.is_dir():
            images_dir = item / "images"
            camera_dir = item / "camera"  
            
            if (images_dir.exists() and camera_dir.exists()):  
                scan_dirs.append(item)
    
    def sort_key(path):
        num = extract_number_from_folder_name(path.name)
        try:
            return int(num)
        except ValueError:
            return float('inf')
    
    scan_dirs.sort(key=sort_key)
    return scan_dirs


def prepare_all_scans_files(opts, scan_dirs):
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    random_string = "".join(random.choices(string.ascii_letters + string.digits, k=10))
    tmp_metadata_folder = Path("/tmp") / f"fmvs_all_{random_string}_{current_time}"
    tmp_metadata_folder.mkdir(parents=True, exist_ok=True)
    
    tuple_info_file_location = tmp_metadata_folder / "tuples"
    tuple_info_file_location.mkdir(parents=True, exist_ok=True)
    
    mv_tuple_file_suffix = "_auto_generated.txt"
    merged_tuple_file = tuple_info_file_location / f"test{mv_tuple_file_suffix}"
    
    all_scans = []
    all_tuple_lines = []
    
    for scan_path in scan_dirs:
        scan_name = scan_path.name
        all_scans.append(scan_name)
        
        images_dir = scan_path / "images"
        if not images_dir.exists():
            raise FileNotFoundError(f"{scan_name} 的images目录不存在: {images_dir}")
            
        image_files = sorted(images_dir.glob("*.png"))
        frame_ids = [f.stem for f in image_files]
        
        if not frame_ids:
            raise FileNotFoundError(f"{scan_name} 中没有找到PNG图像")
        
        # === 修改：只选取首、中、尾三个关键帧 ===
        if len(frame_ids) >= 3:
            # 计算首、中、尾帧的索引
            indices = [0, len(frame_ids) // 2, len(frame_ids) - 1]
            selected_frame_ids = [frame_ids[i] for i in indices]
        else:
            # 如果帧数少于3，使用所有帧
            selected_frame_ids = frame_ids
        
        # 只为选中的关键帧生成元组
        for i, ref_frame in enumerate(selected_frame_ids):
            src_frames = []
            for j, frame in enumerate(selected_frame_ids):
                if j != i:
                    src_frames.append(frame)
            
            if len(src_frames) < 2:
                # 如果选中的帧不足3个，可能无法满足2个源帧的要求
                if len(selected_frame_ids) < 2:
                    raise ValueError(f"场景 {scan_name} 有效帧不足2个，无法生成元组")
                else:
                    # 如果只有2个帧，每个参考帧只有1个源帧，需要特殊处理
                    # 这里我们复制源帧来满足要求（虽然不理想，但可以工作）
                    if len(src_frames) == 1:
                        src_frames.append(src_frames[0])  # 重复使用唯一的源帧
            
            tuple_line = f"{scan_name} {ref_frame} " + " ".join(src_frames[:2])
            all_tuple_lines.append(tuple_line)
    
    if not all_tuple_lines:
        raise ValueError("没有生成任何有效的元组数据")
    
    with open(merged_tuple_file, 'w') as f:
        for line in all_tuple_lines:
            f.write(line + "\n")
    
    dataset_scan_split_file = tmp_metadata_folder / "scans.txt"
    with open(dataset_scan_split_file, "w") as f:
        for scan_name in all_scans:
            f.write(scan_name + "\n")
    
    base_opts = opts.datasets[0]
    base_opts.dataset = "simple_images"
    base_opts.dataset_path = str(scan_dirs[0].parent)
    base_opts.single_debug_scan_id = None
    base_opts.tuple_info_file_location = str(tuple_info_file_location)
    base_opts.dataset_scan_split_file = str(dataset_scan_split_file)
    base_opts.mv_tuple_file_suffix = mv_tuple_file_suffix
    base_opts.num_images_in_tuple = 3
    
    print(f"生成的元组文件包含 {len(all_tuple_lines)} 个元组")
    
    return base_opts, all_scans


def create_unified_dataset(opts, scan_dirs, error_handler):
    dataset_opts, all_scans = prepare_all_scans_files(opts, scan_dirs)
    opts.datasets[0] = dataset_opts
    
    dataset_class, scans = get_dataset(
        dataset_opts.dataset, dataset_opts.dataset_scan_split_file, opts.single_debug_scan_id
    )
    
    dataset = dataset_class(
        dataset_opts.dataset_path,
        split=dataset_opts.split,
        mv_tuple_file_suffix=dataset_opts.mv_tuple_file_suffix,
        limit_to_scan_id=None,
        include_full_res_depth=True,
        tuple_info_file_location=dataset_opts.tuple_info_file_location,
        num_images_in_tuple=dataset_opts.num_images_in_tuple,
        shuffle_tuple=opts.shuffle_tuple,
        include_high_res_color=opts.dump_depth_visualization,
        include_full_depth_K=True,
        skip_frames=opts.skip_frames,
        skip_to_frame=opts.skip_to_frame,
        image_width=opts.image_width,
        image_height=opts.image_height,
        pass_frame_id=True,
        disable_flip=True,
        rotate_images=opts.rotate_images,
        matching_scale=opts.matching_scale,
        prediction_scale=opts.prediction_scale,
        prediction_num_scales=opts.prediction_num_scales,
    )
    
    if len(dataset) == 0:
        error_handler.handle_error("统一数据集为空")
    
    print(f"创建统一数据集，包含 {len(dataset)} 个样本")
    
    return dataset, all_scans


class PointCloudProcessor:
    """点云处理器类，用于管理GPU上的点云处理"""
    
    def __init__(self, extrinsic_type="cam_to_world", voxel_size=0.2):
        self.extrinsic_type = extrinsic_type
        self.voxel_size = voxel_size
        self.extrinsic_info_printed = False
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    def depth_to_pointcloud_batch(self, depth_maps, Ks, cam_T_worlds, color_imgs, min_depth=0.1, max_depth=100.0):
        """
        批量处理点云生成 - GPU向量化优化版本
        depth_maps: [B, H, W] 深度图批次
        Ks: [B, 3, 3] 内参矩阵批次  
        cam_T_worlds: [B, 4, 4] 外参矩阵批次
        color_imgs: [B, 3, H, W] 彩色图像批次
        """
        B, H, W = depth_maps.shape
        device = depth_maps.device
        
        # 只在第一次调用时打印外参信息
        if not self.extrinsic_info_printed:
            if self.extrinsic_type == "world_to_cam":
                print(f"使用世界到相机外参，将进行矩阵求逆")
            elif self.extrinsic_type == "cam_to_world":
                print(f"使用相机到世界外参")
            self.extrinsic_info_printed = True
        
        # 根据外参类型处理变换矩阵
        if self.extrinsic_type == "world_to_cam":
            # 如果外参是世界到相机，需要求逆得到相机到世界的变换
            world_T_cams = cam_T_worlds  # 实际是世界到相机的变换
            cam_T_worlds = torch.inverse(world_T_cams)  # 求逆得到相机到世界的变换
        elif self.extrinsic_type == "cam_to_world":
            # 已经是相机到世界的变换，直接使用
            pass
        else:
            raise ValueError(f"未知的外参类型: {self.extrinsic_type}")
        
        # 创建像素网格（一次性生成，共享）
        u = torch.arange(W, device=device).float()
        v = torch.arange(H, device=device).float()
        u, v = torch.meshgrid(u, v, indexing='xy')  # [H, W]
        u = u.unsqueeze(0).expand(B, -1, -1)  # [B, H, W]
        v = v.unsqueeze(0).expand(B, -1, -1)
        
        # 归一化坐标
        fx = Ks[:, 0, 0].view(B, 1, 1)  # [B, 1, 1]
        fy = Ks[:, 1, 1].view(B, 1, 1)
        cx = Ks[:, 0, 2].view(B, 1, 1)
        cy = Ks[:, 1, 2].view(B, 1, 1)
        
        x_norm = (u - cx) / fx
        y_norm = (v - cy) / fy
        
        # 相机坐标系点云
        points_cam = torch.stack([x_norm * depth_maps, y_norm * depth_maps, depth_maps], dim=-1)  # [B, H, W, 3]
        
        # 有效掩码
        valid_mask = (depth_maps > min_depth) & (depth_maps < max_depth)  # [B, H, W]
        
        # 为每个批次项分别处理（由于点数不同，无法完全向量化）
        batch_points = []
        batch_colors = []
        
        for i in range(B):
            points_cam_i = points_cam[i][valid_mask[i]]  # [N_i, 3]
            if points_cam_i.numel() == 0:
                batch_points.append(torch.empty((0, 3), device=device))
                batch_colors.append(torch.empty((0, 3), device=device))
                continue
            
            # 转换到世界坐标系
            points_cam_homo = torch.cat([
                points_cam_i, 
                torch.ones((points_cam_i.shape[0], 1), device=device)
            ], dim=1)  # [N_i, 4]
            
            points_world = (cam_T_worlds[i] @ points_cam_homo.t()).t()[:, :3]  # [N_i, 3]
            
            # 颜色处理
            if color_imgs is not None:
                # 反归一化ImageNet标准化
                mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
                color_img_denorm = color_imgs[i] * std + mean
                color_img_denorm = torch.clamp(color_img_denorm, 0, 1)
                
                # 调整维度并提取有效像素的颜色
                color_img_denorm = color_img_denorm.permute(1, 2, 0)  # [H, W, 3]
                colors_i = color_img_denorm[valid_mask[i]]  # [N_i, 3]
            else:
                colors_i = torch.ones((points_world.shape[0], 3), device=device) * 0.5
            
            batch_points.append(points_world)
            batch_colors.append(colors_i)
        
        return batch_points, batch_colors


def save_pointcloud_binary(points, colors, filepath):
    """将点云数据保存为二进制PLY文件 - 显著提高I/O速度"""
    points_cpu = points.cpu().numpy().astype(np.float32)
    colors_cpu = (colors.cpu().numpy() * 255).astype(np.uint8)
    
    # 组合点云数据
    vertex_data = np.empty(len(points_cpu), dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
    ])
    
    vertex_data['x'] = points_cpu[:, 0]
    vertex_data['y'] = points_cpu[:, 1]
    vertex_data['z'] = points_cpu[:, 2]
    vertex_data['red'] = colors_cpu[:, 0]
    vertex_data['green'] = colors_cpu[:, 1]
    vertex_data['blue'] = colors_cpu[:, 2]
    
    # 创建PLY文件头
    ply_header = f"""ply
format binary_little_endian 1.0
element vertex {len(points_cpu)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    
    # 写入文件
    with open(filepath, 'wb') as f:
        f.write(ply_header.encode('ascii'))
        f.write(vertex_data.tobytes())


def voxel_downsample_pointcloud_gpu(points, colors, voxel_size=0.2):
    """使用Open3D CUDA在GPU上进行体素下采样"""
    if not OPEN3D_CUDA_AVAILABLE:
        print("警告: Open3D CUDA不可用，尝试使用CPU下采样")
        return voxel_downsample_pointcloud_cpu(points, colors, voxel_size)
    
    if len(points) == 0:
        return points, colors
    
    try:
        # 确保数据在GPU上
        if points.is_cuda:
            points_gpu = points
            colors_gpu = colors
        else:
            points_gpu = points.cuda()
            colors_gpu = colors.cuda()
        
        # 转换为numpy数组（Open3D CUDA需要）
        points_np = points_gpu.cpu().numpy()
        colors_np = colors_gpu.cpu().numpy()
        
        # 创建Open3D CUDA点云对象
        pcd = o3d.t.geometry.PointCloud()
        pcd.point.positions = o3c.Tensor(points_np, dtype=o3c.float32)
        pcd.point.colors = o3c.Tensor(colors_np, dtype=o3c.float32)
        
        # 在GPU上进行体素下采样
        downsampled_pcd = pcd.voxel_down_sample(voxel_size)
        
        if len(downsampled_pcd.point.positions) == 0:
            print("警告: GPU体素下采样后点云为空，使用原始点云")
            return points, colors
        
        # 获取下采样后的点云数据
        downsampled_points_np = downsampled_pcd.point.positions.numpy()
        downsampled_colors_np = downsampled_pcd.point.colors.numpy()
        
        # 转换回torch tensor
        downsampled_points = torch.from_numpy(downsampled_points_np).float()
        downsampled_colors = torch.from_numpy(downsampled_colors_np).float()
        
        original_count = len(points)
        downsampled_count = len(downsampled_points)
        reduction_ratio = (original_count - downsampled_count) / original_count * 100
        
        print(f"GPU体素下采样: {original_count} -> {downsampled_count} 点 ({reduction_ratio:.1f}% 减少)")
        
        return downsampled_points, downsampled_colors
        
    except Exception as e:
        print(f"GPU体素下采样失败: {e}，回退到CPU下采样")
        return voxel_downsample_pointcloud_cpu(points, colors, voxel_size)


def voxel_downsample_pointcloud_cpu(points, colors, voxel_size=0.2):
    """使用CPU进行体素下采样（备用方案）"""
    if not OPEN3D_CUDA_AVAILABLE:
        try:
            import open3d as o3d
        except ImportError:
            print("警告: open3d不可用，跳过体素下采样")
            return points, colors
    
    if len(points) == 0:
        return points, colors
    
    # 确保数据在CPU上
    if points.is_cuda:
        points = points.cpu()
    if colors.is_cuda:
        colors = colors.cpu()
    
    # 转换为open3d点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.numpy())
    pcd.colors = o3d.utility.Vector3dVector(colors.numpy())
    
    # 体素下采样
    downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    
    if len(downsampled_pcd.points) == 0:
        print("警告: 体素下采样后点云为空，使用原始点云")
        return points, colors
    
    # 转换回tensor
    downsampled_points = torch.from_numpy(np.asarray(downsampled_pcd.points))
    downsampled_colors = torch.from_numpy(np.asarray(downsampled_pcd.colors))
    
    original_count = len(points)
    downsampled_count = len(downsampled_points)
    reduction_ratio = (original_count - downsampled_count) / original_count * 100
    
    print(f"CPU体素下采样: {original_count} -> {downsampled_count} 点 ({reduction_ratio:.1f}% 减少)")
    
    return downsampled_points, downsampled_colors


def process_batch_with_pointcloud_generation(model, batch_data, scan_ids, opts, error_handler, batch_idx, scene_pointclouds, pointcloud_processor):
    cur_data, src_data = batch_data
    
    opts.global_sample_index = batch_idx * opts.batch_size
    
    cur_data = to_gpu(cur_data, key_ignores=["frame_id_string"])
    if src_data:
        src_data = to_gpu(src_data, key_ignores=["frame_id_string"])
    
    with torch.no_grad():
        outputs = model(
            phase="test",
            cur_data=cur_data,
            src_data=src_data,
            unbatched_matching_encoder_forward=(not opts.fast_cost_volume),
            return_mask=True,
            num_refinement_steps=1,
        )
    
    save_pointclouds_from_batch(outputs, cur_data, scan_ids, opts, error_handler, batch_idx, scene_pointclouds, pointcloud_processor)
    
    return outputs


def save_pointclouds_from_batch(outputs, cur_data, scan_ids, opts, error_handler, batch_idx, scene_pointclouds, pointcloud_processor):
    if "depth_pred_s0_b1hw" not in outputs:
        error_handler.handle_error("输出中没有 depth_pred_s0_b1hw")
    
    batch_size = outputs["depth_pred_s0_b1hw"].shape[0]
    
    # 批量收集相机参数
    depth_maps = outputs["depth_pred_s0_b1hw"].squeeze(1)  # [B, H, W]
    
    # 获取内参矩阵批次
    if "K_s0_b44" in cur_data:
        Ks = cur_data["K_s0_b44"][:, :3, :3]  # [B, 3, 3]
    elif "K_full_depth_b44" in cur_data:
        Ks = cur_data["K_full_depth_b44"][:, :3, :3]
    else:
        k_keys = [k for k in cur_data.keys() if "K" in k and k.endswith("_b44")]
        if k_keys:
            Ks = cur_data[k_keys[0]][:, :3, :3]
            if batch_idx == 0:
                print(f"使用备选内参键: {k_keys[0]}")
        else:
            error_handler.handle_error(f"找不到内参矩阵键，可用键: {list(cur_data.keys())}")
            return
    
    # 获取外参矩阵批次
    if "cam_T_world_b44" not in cur_data:
        error_handler.handle_error("找不到 cam_T_world_b44 键")
        return
    cam_T_worlds = cur_data["cam_T_world_b44"]  # [B, 4, 4]
    
    # 获取彩色图像批次
    if "image_b3hw" not in cur_data:
        error_handler.handle_error("找不到 image_b3hw 键")
        return
    color_imgs = cur_data["image_b3hw"]  # [B, 3, H, W]
    
    # 批量生成点云
    batch_points_list, batch_colors_list = pointcloud_processor.depth_to_pointcloud_batch(
        depth_maps, Ks, cam_T_worlds, color_imgs
    )
    
    # 按场景组织点云
    for i in range(batch_size):
        points = batch_points_list[i]
        colors = batch_colors_list[i]
        
        if points.numel() == 0:
            continue
        
        global_index = batch_idx * opts.batch_size + i
        
        # 获取场景ID
        if i < len(cur_data["frame_id_string"]):
            frame_id_info = cur_data["frame_id_string"][i]
            
            if isinstance(frame_id_info, tuple) and len(frame_id_info) >= 2:
                scan_id = frame_id_info[0]
            elif isinstance(frame_id_info, str):
                if '/' in frame_id_info:
                    scan_id = frame_id_info.split('/')[0]
                elif ' ' in frame_id_info:
                    scan_id = frame_id_info.split(' ')[0]
                else:
                    scene_index = global_index // 3
                    scan_id = scan_ids[scene_index] if scene_index < len(scan_ids) else f"{scene_index}"
            else:
                scene_index = global_index // 3
                scan_id = scan_ids[scene_index] if scene_index < len(scan_ids) else f"{scene_index}"
            
            scan_id = extract_number_from_folder_name(scan_id)
        else:
            scene_index = global_index // 3
            scan_id = scan_ids[scene_index] if scene_index < len(scan_ids) else f"{scene_index}"
            scan_id = extract_number_from_folder_name(scan_id)
        
        # 添加到场景点云字典
        if scan_id not in scene_pointclouds:
            scene_pointclouds[scan_id] = {'points': [], 'colors': []}
        
        scene_pointclouds[scan_id]['points'].append(points)
        scene_pointclouds[scan_id]['colors'].append(colors)


def save_merged_pointclouds_parallel(scene_pointclouds, opts):
    """并行保存合并后的点云文件（每个场景一个文件）- 使用GPU下采样"""
    voxel_size = getattr(opts, 'voxel_size', 0.2)
    
    # 创建输出目录
    for scan_id in scene_pointclouds.keys():
        output_path = Path(opts.output_base_path) / scan_id / "pointclouds"
        output_path.mkdir(parents=True, exist_ok=True)
    
    # 准备保存任务
    save_tasks = []
    for scan_id, data in scene_pointclouds.items():
        if not data['points']:
            continue
        
        # 合并该场景的所有点云
        merged_points = torch.cat(data['points'], dim=0)
        merged_colors = torch.cat(data['colors'], dim=0)
        
        if merged_points.numel() == 0:
            print(f"警告: 场景 {scan_id} 合并后点云为空")
            continue
        
        # 创建输出路径
        output_path = Path(opts.output_base_path) / scan_id / "pointclouds"
        ply_filepath = output_path / f"{scan_id}_merged.ply"
        
        save_tasks.append((scan_id, merged_points, merged_colors, str(ply_filepath), voxel_size))
    
    # 使用多线程并行处理点云保存
    def process_single_pointcloud(task):
        scan_id, points, colors, filepath, voxel_size = task
        
        try:
            # 使用GPU进行体素下采样
            if OPEN3D_CUDA_AVAILABLE and voxel_size > 0:
                downsampled_points, downsampled_colors = voxel_downsample_pointcloud_gpu(
                    points, colors, voxel_size
                )
            else:
                # 回退到CPU下采样
                downsampled_points, downsampled_colors = voxel_downsample_pointcloud_cpu(
                    points.cpu(), colors.cpu(), voxel_size
                )
            
            # 保存点云文件
            save_pointcloud_binary(downsampled_points, downsampled_colors, filepath)
            return filepath, len(downsampled_points), None
        except Exception as e:
            return filepath, 0, str(e)
    
    # 使用更少的线程数，避免资源竞争
    max_workers = min(8, len(save_tasks), max(1, os.cpu_count() // 2))
    print(f"使用 {max_workers} 个线程并行保存点云")
    
    # 分批处理，避免一次性提交过多任务
    batch_size = max_workers * 2  # 每个worker处理2个任务
    total_tasks = len(save_tasks)
    
    with tqdm(total=total_tasks, desc="保存点云进度") as pbar:
        for i in range(0, total_tasks, batch_size):
            batch_tasks = save_tasks[i:i + batch_size]
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 提交当前批次的任务
                future_to_task = {executor.submit(process_single_pointcloud, task): task for task in batch_tasks}
                
                # 等待当前批次完成
                for future in concurrent.futures.as_completed(future_to_task):
                    task = future_to_task[future]
                    scan_id = task[0]
                    
                    try:
                        filepath, point_count, error = future.result()
                        if error:
                            print(f"错误: 保存点云 {filepath} 失败: {error}")
                        else:
                            print(f"已保存合并点云: {filepath} (点数: {point_count})")
                    except Exception as e:
                        print(f"错误: 处理场景 {scan_id} 时发生异常: {e}")
                    
                    pbar.update(1)
            
            # 批次之间短暂休息，避免资源竞争
            time.sleep(0.1)


def main(opts):
    error_handler = ImmediateErrorHandler()
    
    print("预加载模型...")
    model = init_model(opts)
    
    base_dir = Path(opts.scan_parent_directory)
    
    scan_dirs = get_scan_dirs(base_dir)
    
    if not scan_dirs:
        error_handler.handle_error(f"在目录 {base_dir} 中未找到有效的场景文件夹")
    
    print(f"找到 {len(scan_dirs)} 个场景")
    
    # 创建输出目录结构
    for scan_dir in scan_dirs:
        scan_id = extract_number_from_folder_name(scan_dir.name)
        results_path = Path(opts.output_base_path) / scan_id / "pointclouds"
        results_path.mkdir(parents=True, exist_ok=True)
    
    dataset, all_scans = create_unified_dataset(opts, scan_dirs, error_handler)
    
    # 优化DataLoader配置
    num_workers = getattr(opts, 'num_workers', min(32, os.cpu_count() // 2))
    prefetch_factor = getattr(opts, 'prefetch_factor', 2)
    
    print(f"使用 {num_workers} 个数据加载worker，预取因子: {prefetch_factor}")
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=opts.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        prefetch_factor=prefetch_factor,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    total_batches = len(dataloader)
    processed_samples = 0
    
    # 用于缓存每个场景的点云
    scene_pointclouds = {}
    
    # 创建点云处理器
    extrinsic_type = getattr(opts, 'extrinsic_type', 'cam_to_world')
    voxel_size = getattr(opts, 'voxel_size', 0.2)
    pointcloud_processor = PointCloudProcessor(extrinsic_type, voxel_size)
    
    print(f"开始处理，共 {total_batches} 个批次")
    print(f"将生成合并的点云文件，保存到: {opts.output_base_path}")
    print(f"外参矩阵类型: {extrinsic_type}")
    if OPEN3D_CUDA_AVAILABLE:
        print(f"GPU体素下采样大小: {voxel_size}")
    else:
        print(f"CPU体素下采样大小: {voxel_size}")
    
    with tqdm(total=total_batches, desc="处理进度") as pbar:
        for batch_idx, batch_data in enumerate(dataloader):
            process_batch_with_pointcloud_generation(
                model, batch_data, all_scans, opts, error_handler, batch_idx, 
                scene_pointclouds, pointcloud_processor
            )
            processed_samples += opts.batch_size
            pbar.update(1)
    
    # 并行保存合并的点云文件
    print("正在并行保存合并的点云文件...")
    save_merged_pointclouds_parallel(scene_pointclouds, opts)
    
    print(f"处理完成: {processed_samples} 个样本")
    print(f"所有合并点云文件已保存到: {opts.output_base_path}")
    
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.set_grad_enabled(False)

    option_handler = options.OptionsHandler()
    
    # 添加新参数
    if not any(hasattr(action, 'option_strings') and '--num_workers' in action.option_strings 
               for action in option_handler.parser._actions):
        option_handler.parser.add_argument(
            "--num_workers", 
            type=int, 
            default=min(32, os.cpu_count() // 2),
            help="Number of data loading workers"
        )
    
    if not any(hasattr(action, 'option_strings') and '--prefetch_factor' in action.option_strings 
               for action in option_handler.parser._actions):
        option_handler.parser.add_argument(
            "--prefetch_factor", 
            type=int, 
            default=2,
            help="Number of batches prefetched per worker"
        )
    
    # 添加体素大小参数
    if not any(hasattr(action, 'option_strings') and '--voxel_size' in action.option_strings 
               for action in option_handler.parser._actions):
        option_handler.parser.add_argument(
            "--voxel_size", 
            type=float, 
            default=0.2,
            help="Voxel size for point cloud downsampling (0 to disable)"
        )
    
    # 添加外参类型参数
    if not any(hasattr(action, 'option_strings') and '--extrinsic_type' in action.option_strings 
               for action in option_handler.parser._actions):
        option_handler.parser.add_argument(
            "--extrinsic_type", 
            type=str, 
            default="cam_to_world",
            choices=["cam_to_world", "world_to_cam"],
            help="Extrinsic matrix type: cam_to_world or world_to_cam"
        )
    
    option_handler.parse_and_merge_options()
    opts = option_handler.options

    # 设置默认值（如果参数不存在）
    if not hasattr(opts, 'num_workers'):
        opts.num_workers = min(32, os.cpu_count() // 2)
    
    if not hasattr(opts, 'prefetch_factor'):
        opts.prefetch_factor = 2
    
    if not hasattr(opts, 'voxel_size'):
        opts.voxel_size = 0.2
        
    if not hasattr(opts, 'extrinsic_type'):
        opts.extrinsic_type = "cam_to_world"

    if opts.gpus == 0:
        opts.precision = 32

    if not hasattr(opts, 'scan_parent_directory') or not opts.scan_parent_directory:
        print("错误: 必须通过 --scan_parent_directory 参数指定数据目录")
        exit(1)
        
    if not hasattr(opts, 'output_base_path') or not opts.output_base_path:
        print("错误: 必须通过 --output_base_path 参数指定输出目录")
        exit(1)
        
    if not hasattr(opts, 'load_weights_from_checkpoint') or not opts.load_weights_from_checkpoint:
        print("错误: 必须通过 --load_weights_from_checkpoint 参数指定模型权重文件")
        exit(1)

    main(opts)
