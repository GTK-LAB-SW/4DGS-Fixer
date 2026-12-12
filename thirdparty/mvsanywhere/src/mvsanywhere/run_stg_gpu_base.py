import datetime
import os
import random
import string
import re
import json
import traceback
from pathlib import Path
import math
import threading
import queue

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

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
        
        #print(f"场景 {scan_name}: 选中帧 {selected_frame_ids} (总帧数: {len(frame_ids)})")
        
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


def depth_to_pointcloud_gpu(depth_map, K, cam_T_world, color_img, min_depth=0.1, max_depth=100.0):
    """
    在GPU上直接将深度图转换为点云
    depth_map: [H, W] 深度图
    K: [3, 3] 相机内参矩阵
    cam_T_world: [4, 4] 相机到世界的变换矩阵
    color_img: [3, H, W] 彩色图像 (已经过ImageNet归一化，需要反归一化)
    """
    H, W = depth_map.shape
    
    # 创建像素网格
    u = torch.arange(W, device=depth_map.device, dtype=torch.float32)
    v = torch.arange(H, device=depth_map.device, dtype=torch.float32)
    u, v = torch.meshgrid(u, v, indexing='xy')
    
    # 将像素坐标转换为归一化坐标
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy
    
    # 转换为3D点（相机坐标系）
    points_cam = torch.stack([x_norm * depth_map, y_norm * depth_map, depth_map], dim=-1)  # [H, W, 3]
    
    # 过滤无效深度点
    valid_mask = (depth_map > min_depth) & (depth_map < max_depth)
    points_cam_valid = points_cam[valid_mask]  # [N, 3]
    
    if points_cam_valid.numel() == 0:
        return torch.empty((0, 3), device=depth_map.device), torch.empty((0, 3), device=depth_map.device)
    
    # 将点转换为齐次坐标
    points_cam_homogeneous = torch.cat([
        points_cam_valid, 
        torch.ones((points_cam_valid.shape[0], 1), device=depth_map.device)
    ], dim=1)  # [N, 4]
    
    # 使用相机到世界的变换矩阵
    cam_T_world_gpu = cam_T_world.to(depth_map.device)
    points_world = torch.matmul(cam_T_world_gpu, points_cam_homogeneous.t()).t()[:, :3]  # [N, 3]
    
    # 处理颜色图像 - 关键修复：反归一化ImageNet标准化
    if color_img is not None:
        # 反归一化ImageNet标准化
        # ImageNet标准化参数：mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        mean = torch.tensor([0.485, 0.456, 0.406], device=color_img.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=color_img.device).view(3, 1, 1)
        
        # 反归一化：color = (normalized_color * std) + mean
        color_img_denorm = color_img * std + mean
        
        # 确保颜色在[0,1]范围内
        color_img_denorm = torch.clamp(color_img_denorm, 0, 1)
        
        # 调整维度并提取有效像素的颜色
        color_img_denorm = color_img_denorm.permute(1, 2, 0)  # [H, W, 3]
        colors_valid = color_img_denorm[valid_mask]  # [N, 3]
    else:
        colors_valid = torch.ones((points_world.shape[0], 3), device=depth_map.device) * 0.5
    
    return points_world, colors_valid


def save_pointcloud_gpu(points, colors, filepath):
    """将GPU上的点云数据保存为PLY文件"""
    # 将数据转移到CPU
    points_cpu = points.cpu().numpy()
    colors_cpu = colors.cpu().numpy()
    
    # 确保颜色在[0,255]范围内 - 现在颜色已经是[0,1]范围，直接乘以255
    colors_cpu = np.clip(colors_cpu * 255, 0, 255).astype(np.uint8)
    
    # 创建PLY文件头
    ply_header = f"""ply
format ascii 1.0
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
    with open(filepath, 'w') as f:
        f.write(ply_header)
        for i in range(len(points_cpu)):
            x, y, z = points_cpu[i]
            r, g, b = colors_cpu[i]
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


def process_batch_with_pointcloud_generation(model, batch_data, scan_ids, opts, error_handler, batch_idx):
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
    
    save_pointclouds_from_batch(outputs, cur_data, scan_ids, opts, error_handler, batch_idx)
    
    return outputs


def save_pointclouds_from_batch(outputs, cur_data, scan_ids, opts, error_handler, batch_idx):
    if "depth_pred_s0_b1hw" not in outputs:
        error_handler.handle_error("输出中没有 depth_pred_s0_b1hw")
    
    batch_size = outputs["depth_pred_s0_b1hw"].shape[0]
    
    # 调试：打印cur_data的键，帮助诊断问题
    if batch_idx == 0 and batch_size > 0:
        print("cur_data keys:", list(cur_data.keys()))
        # 打印包含"K"的键
        k_keys = [k for k in cur_data.keys() if "K" in k]
        print("Keys containing 'K':", k_keys)
    
    # 批量处理优化
    save_tasks = []
    
    for i in range(batch_size):
        depth_pred = outputs["depth_pred_s0_b1hw"][i].squeeze(0)  # [H, W]
        
        global_index = batch_idx * opts.batch_size + i
        
        # 获取场景ID和帧ID
        if i < len(cur_data["frame_id_string"]):
            frame_id_info = cur_data["frame_id_string"][i]
            
            if isinstance(frame_id_info, tuple):
                if len(frame_id_info) >= 2:
                    scan_id = frame_id_info[0]
                    frame_id = frame_id_info[1]
                else:
                    scene_index = global_index // 3
                    if scene_index < len(scan_ids):
                        scan_id = scan_ids[scene_index]
                    else:
                        scan_id = f"{scene_index}"
                    frame_index = global_index % 3
                    frame_id = f"frame_{frame_index}"
            elif isinstance(frame_id_info, str):
                if '/' in frame_id_info:
                    parts = frame_id_info.split('/')
                    scan_id = parts[0]
                    frame_id = parts[1] if len(parts) > 1 else f"frame_{i}"
                elif ' ' in frame_id_info:
                    parts = frame_id_info.split(' ')
                    scan_id = parts[0]
                    frame_id = parts[1] if len(parts) > 1 else f"frame_{i}"
                else:
                    scene_index = global_index // 3
                    if scene_index < len(scan_ids):
                        scan_id = scan_ids[scene_index]
                    else:
                        scan_id = f"{scene_index}"
                    frame_index = global_index % 3
                    frame_id = f"frame_{frame_index}"
            else:
                scene_index = global_index // 3
                if scene_index < len(scan_ids):
                    scan_id = scan_ids[scene_index]
                else:
                    scan_id = f"{scene_index}"
                frame_index = global_index % 3
                frame_id = f"frame_{frame_index}"
            
            frame_id = frame_id.replace('/', '_').replace('\\', '_')
            frame_id = os.path.splitext(frame_id)[0]
            
            scan_id = extract_number_from_folder_name(scan_id)
        else:
            scene_index = global_index // 3
            if scene_index < len(scan_ids):
                scan_id = scan_ids[scene_index]
            else:
                scan_id = f"{scene_index}"
            frame_index = global_index % 3
            frame_id = f"frame_{frame_index}"
            
            scan_id = extract_number_from_folder_name(scan_id)
        
        # 获取相机参数和彩色图像 - 使用正确的键名
        # 根据数据集代码，内参矩阵的键名应该是 "K_s0_b44" 而不是 "K_b44"
        if "K_s0_b44" in cur_data:
            K = cur_data["K_s0_b44"][i, :3, :3]  # [3, 3] 内参矩阵
        elif "K_full_depth_b44" in cur_data:
            K = cur_data["K_full_depth_b44"][i, :3, :3]  # 备选键名
        else:
            # 如果都没有找到，尝试查找其他可能的键
            k_keys = [k for k in cur_data.keys() if "K" in k and k.endswith("_b44")]
            if k_keys:
                K = cur_data[k_keys[0]][i, :3, :3]
                print(f"使用备选内参键: {k_keys[0]}")
            else:
                error_handler.handle_error(f"找不到内参矩阵键，可用键: {list(cur_data.keys())}")
                return
        
        # 外参矩阵
        if "cam_T_world_b44" in cur_data:
            cam_T_world = cur_data["cam_T_world_b44"][i]  # [4, 4] 相机到世界的变换
        else:
            error_handler.handle_error("找不到 cam_T_world_b44 键")
            return
        
        # 彩色图像
        if "image_b3hw" in cur_data:
            color_img = cur_data["image_b3hw"][i]  # [3, H, W] 彩色图像
        else:
            error_handler.handle_error("找不到 image_b3hw 键")
            return
        
        # 在GPU上生成点云
        points, colors = depth_to_pointcloud_gpu(depth_pred, K, cam_T_world, color_img)
        
        if points.numel() == 0:
            print(f"警告: 场景 {scan_id} 帧 {frame_id} 没有有效的点云数据")
            continue
        
        # 创建输出目录
        output_path = Path(opts.output_base_path) / scan_id / "pointclouds"
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存点云文件
        ply_filepath = output_path / f"{frame_id}.ply"
        save_tasks.append((points, colors, str(ply_filepath)))
    
    # 使用多线程保存点云文件
    if save_tasks:
        import concurrent.futures
        
        def save_pointcloud_task(args):
            points, colors, filepath = args
            try:
                save_pointcloud_gpu(points, colors, filepath)
                return filepath
            except Exception as e:
                print(f"保存点云文件失败 {filepath}: {e}")
                return None
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(save_tasks))) as executor:
            futures = [executor.submit(save_pointcloud_task, task) for task in save_tasks]
            
            for future in concurrent.futures.as_completed(futures):
                try:
                    filepath = future.result()
                    if filepath:
                        print(f"已保存点云: {filepath}")
                except Exception as e:
                    print(f"点云保存任务失败: {e}")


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
    
    print(f"开始处理，共 {total_batches} 个批次")
    print(f"将直接生成点云文件，保存到: {opts.output_base_path}")
    
    with tqdm(total=total_batches, desc="处理进度") as pbar:
        for batch_idx, batch_data in enumerate(dataloader):
            process_batch_with_pointcloud_generation(model, batch_data, all_scans, opts, error_handler, batch_idx)
            processed_samples += opts.batch_size
            
            pbar.update(1)
    
    print(f"处理完成: {processed_samples} 个样本")
    print(f"所有点云文件已保存到: {opts.output_base_path}")
    
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.set_grad_enabled(False)

    option_handler = options.OptionsHandler()
    
    # 只添加不存在的参数，避免冲突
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
    
    option_handler.parse_and_merge_options()
    opts = option_handler.options

    # 设置默认值（如果参数不存在）
    if not hasattr(opts, 'num_workers'):
        opts.num_workers = min(32, os.cpu_count() // 2)
    
    if not hasattr(opts, 'prefetch_factor'):
        opts.prefetch_factor = 2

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
