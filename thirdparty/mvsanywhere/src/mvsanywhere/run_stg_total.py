#顺序生成点云


import datetime
import os
import random
import string
import re
import traceback
from pathlib import Path

import numpy as np
import cv2
import torch
from tqdm import tqdm
import open3d as o3d
import gc

import mvsanywhere.options as options
from mvsanywhere.utils.dataset_utils import get_dataset
from mvsanywhere.utils.generic_utils import to_gpu
from mvsanywhere.utils.model_utils import get_model_class, load_model_inference


class ImmediateErrorHandler:
    def __init__(self):
        self.last_error = None
    
    def handle_error(self, error_msg):
        self.last_error = error_msg
        print(f"错误: {error_msg}")
        raise RuntimeError(error_msg)


def init_model(opts):
    model_class_to_use = get_model_class(opts)
    model = load_model_inference(opts, model_class_to_use)
    model = model.cuda().eval()
    torch.backends.cudnn.benchmark = True
    return model


def extract_number_from_folder_name(folder_name):
    match = re.search(r'(\d+)', folder_name)
    return match.group(1) if match else folder_name


def get_scan_dirs(base_path):
    base_dir = Path(base_path)
    if not base_dir.exists():
        raise FileNotFoundError(f"基础目录不存在: {base_path}")
    
    scan_dirs = []
    for item in base_dir.iterdir():
        if item.is_dir():
            images_dir = item / "images"
            camera_dir = item / "camera"  
            if images_dir.exists() and camera_dir.exists():  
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
    frame_mapping = {}
    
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
        
        frame_mapping[scan_name] = frame_ids
        
        if len(frame_ids) >= 3:
            indices = [0, len(frame_ids) // 2, len(frame_ids) - 1]
            selected_frame_ids = [frame_ids[i] for i in indices]
        else:
            selected_frame_ids = frame_ids
        
        for i, ref_frame in enumerate(selected_frame_ids):
            src_frames = [frame for j, frame in enumerate(selected_frame_ids) if j != i]
            
            if len(src_frames) < 2:
                if len(selected_frame_ids) < 2:
                    raise ValueError(f"场景 {scan_name} 有效帧不足2个，无法生成元组")
                else:
                    if len(src_frames) == 1:
                        src_frames.append(src_frames[0])
            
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
    return base_opts, all_scans, frame_mapping


def create_unified_dataset(opts, scan_dirs, error_handler):
    dataset_opts, all_scans, frame_mapping = prepare_all_scans_files(opts, scan_dirs)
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
        include_high_res_color=True,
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
    return dataset, all_scans, frame_mapping


def depth_to_pointcloud(depth_map, K, cam_T_world, color_img):
    """从深度图生成点云"""
    h, w = depth_map.shape
    
    y, x = np.mgrid[0:h, 0:w]
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    x_norm = (x - cx) / fx
    y_norm = (y - cy) / fy
    
    points_cam = np.dstack((x_norm * depth_map, y_norm * depth_map, depth_map))
    
    valid_mask = depth_map > 0
    points_cam_valid = points_cam[valid_mask]
    colors_valid = color_img[valid_mask] / 255.0
    
    if len(points_cam_valid) == 0:
        return np.array([]), np.array([])
    
    points_cam_homogeneous = np.concatenate([
        points_cam_valid, 
        np.ones((points_cam_valid.shape[0], 1))
    ], axis=1)
    
    try:
        points_world = (cam_T_world @ points_cam_homogeneous.T).T[:, :3]
        return points_world, colors_valid
    except Exception as e:
        print(f"坐标变换失败: {e}")
        return np.array([]), np.array([])


def load_camera_params(camera_path):
    """加载相机参数"""
    with open(camera_path, 'r') as f:
        lines = f.readlines()
    
    if len(lines) < 5:
        raise ValueError(f"相机参数文件格式错误: {camera_path}")
    
    # 内参矩阵
    intrinsics_line = lines[0].strip().split()
    if len(intrinsics_line) != 9:
        raise ValueError(f"内参矩阵格式错误: {camera_path}")
    
    fx = float(intrinsics_line[0])
    fy = float(intrinsics_line[4])
    cx = float(intrinsics_line[2])
    cy = float(intrinsics_line[5])
    
    # 外参矩阵
    extrinsics = np.eye(4, dtype=np.float32)
    for row_idx in range(3):
        row_data = lines[row_idx + 1].strip().split()
        if len(row_data) != 3:
            raise ValueError(f"外参矩阵格式错误: {camera_path}")
        for col_idx in range(3):
            extrinsics[row_idx, col_idx] = float(row_data[col_idx])
    
    translation_data = lines[4].strip().split()
    if len(translation_data) != 3:
        raise ValueError(f"平移向量格式错误: {camera_path}")
    for col_idx in range(3):
        extrinsics[col_idx, 3] = float(translation_data[col_idx])
    
    extrinsics[3, 3] = 1.0
    return fx, fy, cx, cy, extrinsics


class PointCloudAccumulator:
    """累积点云并定期保存"""
    def __init__(self, output_base="/workspace/ply_output", save_interval=50, voxel_size=0.01):
        self.output_base = Path(output_base)
        self.save_interval = save_interval
        self.voxel_size = voxel_size
        self.accumulated_points = []
        self.accumulated_colors = []
        self.current_scene_count = 0
        self.total_scene_count = 0
        
    def add_pointcloud(self, points, colors):
        """添加点云到累积器"""
        if len(points) > 0:
            self.accumulated_points.append(points)
            self.accumulated_colors.append(colors)
    
    def add_scene(self):
        """标记一个场景处理完成"""
        self.current_scene_count += 1
        self.total_scene_count += 1
        
        # 达到保存间隔时保存
        if self.current_scene_count >= self.save_interval:
            self.save_accumulated()
            self.current_scene_count = 0
    
    def save_accumulated(self):
        """保存累积的点云"""
        if not self.accumulated_points:
            return
        
        try:
            all_points = np.vstack(self.accumulated_points)
            all_colors = np.vstack(self.accumulated_colors)
            
            # 创建点云对象
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(all_points)
            pcd.colors = o3d.utility.Vector3dVector(all_colors)
            
            # 体素下采样
            if self.voxel_size > 0:
                pcd = pcd.voxel_down_sample(self.voxel_size)
            
            # 保存
            self.output_base.mkdir(parents=True, exist_ok=True)
            output_file = self.output_base / f"total_{self.total_scene_count}_scenes.ply"
            
            o3d.io.write_point_cloud(str(output_file), pcd, write_ascii=False)
            print(f"已保存点云: {output_file} (包含 {len(pcd.points)} 个点)")
            
            # 清空累积器
            self.accumulated_points = []
            self.accumulated_colors = []
        except Exception as e:
            print(f"保存点云时出错: {e}")
    
    def finalize(self):
        """处理剩余的点云"""
        if self.accumulated_points:
            self.save_accumulated()


def process_batch(model, batch_data, scan_ids, opts, batch_idx, pointcloud_accumulator, 
                 extrinsic_type="world_to_cam", frame_mapping=None):
    """处理批次数据并生成点云"""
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
    
    generate_pointclouds(outputs, cur_data, scan_ids, opts, batch_idx, 
                        pointcloud_accumulator, extrinsic_type, frame_mapping)
    return outputs


def generate_pointclouds(outputs, cur_data, scan_ids, opts, batch_idx,
                        pointcloud_accumulator, extrinsic_type="world_to_cam",
                        frame_mapping=None):
    """从batch数据生成点云"""
    if "depth_pred_s0_b1hw" not in outputs:
        raise RuntimeError("输出中没有 depth_pred_s0_b1hw")
    
    batch_size = outputs["depth_pred_s0_b1hw"].shape[0]
    processed_scenes_in_batch = set()
    
    for i in range(batch_size):
        depth_pred = outputs["depth_pred_s0_b1hw"][i].squeeze(0).cpu().numpy()
        global_index = batch_idx * opts.batch_size + i
        
        # 跳过无效深度图
        if depth_pred.max() <= 0:
            continue
        
        # 从cur_data中获取真实的帧信息
        if i < len(cur_data["frame_id_string"]):
            frame_id_info = cur_data["frame_id_string"][i]
            
            # 解析帧信息格式：通常是 "scan_id frame_id" 或 (scan_id, frame_id)
            if isinstance(frame_id_info, tuple) and len(frame_id_info) >= 2:
                scan_id = frame_id_info[0]
                real_frame_id = frame_id_info[1]
            elif isinstance(frame_id_info, str) and ' ' in frame_id_info:
                parts = frame_id_info.split(' ')
                scan_id = parts[0] if len(parts) > 0 else f"scene_{global_index // 3}"
                real_frame_id = parts[1] if len(parts) > 1 else f"frame_{global_index % 3}"
            else:
                # 如果无法解析，使用回退逻辑
                scene_index = global_index // 3
                if scene_index < len(scan_ids):
                    scan_id = scan_ids[scene_index]
                    if frame_mapping and scan_id in frame_mapping:
                        frame_ids = frame_mapping[scan_id]
                        frame_index_in_scene = global_index % 3
                        if len(frame_ids) >= 3:
                            indices = [0, len(frame_ids) // 2, len(frame_ids) - 1]
                            if frame_index_in_scene < len(indices):
                                actual_frame_index = indices[frame_index_in_scene]
                                real_frame_id = frame_ids[actual_frame_index]
                            else:
                                real_frame_id = f"frame_{frame_index_in_scene}"
                        else:
                            if frame_index_in_scene < len(frame_ids):
                                real_frame_id = frame_ids[frame_index_in_scene]
                            else:
                                real_frame_id = f"frame_{frame_index_in_scene}"
                    else:
                        frame_index_in_scene = global_index % 3
                        real_frame_id = f"frame_{frame_index_in_scene}"
                else:
                    scan_id = f"scene_{scene_index}"
                    frame_index_in_scene = global_index % 3
                    real_frame_id = f"frame_{frame_index_in_scene}"
        else:
            # 回退逻辑
            scene_index = global_index // 3
            if scene_index < len(scan_ids):
                scan_id = scan_ids[scene_index]
                if frame_mapping and scan_id in frame_mapping:
                    frame_ids = frame_mapping[scan_id]
                    frame_index_in_scene = global_index % 3
                    if len(frame_ids) >= 3:
                        indices = [0, len(frame_ids) // 2, len(frame_ids) - 1]
                        if frame_index_in_scene < len(indices):
                            actual_frame_index = indices[frame_index_in_scene]
                            real_frame_id = frame_ids[actual_frame_index]
                        else:
                            real_frame_id = f"frame_{frame_index_in_scene}"
                    else:
                        if frame_index_in_scene < len(frame_ids):
                            real_frame_id = frame_ids[frame_index_in_scene]
                        else:
                            real_frame_id = f"frame_{frame_index_in_scene}"
                else:
                    frame_index_in_scene = global_index % 3
                    real_frame_id = f"frame_{frame_index_in_scene}"
            else:
                scan_id = f"scene_{scene_index}"
                frame_index_in_scene = global_index % 3
                real_frame_id = f"frame_{frame_index_in_scene}"
        
        # 清理帧ID
        real_frame_id = str(real_frame_id).replace('/', '_').replace('\\', '_')
        real_frame_id = os.path.splitext(real_frame_id)[0]
        
        try:
            # 读取图像和相机参数
            data_base_dir = Path(opts.scan_parent_directory)
            color_path = data_base_dir / scan_id / "images" / f"{real_frame_id}.png"
            camera_path = data_base_dir / scan_id / "camera" / f"{real_frame_id}.txt"
            
            if not color_path.exists():
                print(f"图像文件不存在: {color_path}")
                continue
            
            if not camera_path.exists():
                print(f"相机参数文件不存在: {camera_path}")
                continue
            
            color_img = cv2.imread(str(color_path))
            if color_img is None:
                print(f"无法读取图像: {color_path}")
                continue
            
            # 加载相机参数
            fx, fy, cx, cy, extrinsics = load_camera_params(str(camera_path))
            
            # 转换外参矩阵
            if extrinsic_type == "cam_to_world":
                cam_T_world = extrinsics
            else:  # world_to_cam
                cam_T_world = np.linalg.inv(extrinsics)
            
            # 调整内参以匹配深度图分辨率
            depth_h, depth_w = depth_pred.shape
            orig_h, orig_w = color_img.shape[:2]
            scale_x = depth_w / orig_w
            scale_y = depth_h / orig_h
            
            fx_scaled = fx * scale_x
            fy_scaled = fy * scale_y
            cx_scaled = cx * scale_x
            cy_scaled = cy * scale_y
            
            K = np.array([
                [fx_scaled, 0, cx_scaled],
                [0, fy_scaled, cy_scaled],
                [0, 0, 1]
            ])
            
            # 调整图像大小
            if color_img.shape[0] != depth_h or color_img.shape[1] != depth_w:
                color_img = cv2.resize(color_img, (depth_w, depth_h))
            
            # 生成点云
            points, colors = depth_to_pointcloud(depth_pred, K, cam_T_world, color_img)
            
            if len(points) == 0:
                continue
            
            # 添加到累积器
            pointcloud_accumulator.add_pointcloud(points, colors)
            
            # 标记场景处理
            if scan_id not in processed_scenes_in_batch:
                pointcloud_accumulator.add_scene()
                processed_scenes_in_batch.add(scan_id)
                
        except Exception as e:
            print(f"处理场景 {scan_id} 帧 {real_frame_id} 时出错: {e}")
            continue


def main(opts):
    error_handler = ImmediateErrorHandler()
    
    print("预加载模型...")
    model = init_model(opts)
    
    base_dir = Path(opts.scan_parent_directory)
    scan_dirs = get_scan_dirs(base_dir)
    
    if not scan_dirs:
        error_handler.handle_error(f"在目录 {base_dir} 中未找到有效的场景文件夹")
    
    print(f"找到 {len(scan_dirs)} 个场景")
    
    # 获取配置参数
    ply_output_base = getattr(opts, 'ply_output_base', '/workspace/ply_output')
    extrinsic_type = getattr(opts, 'extrinsic_type', 'world_to_cam')
    save_interval = getattr(opts, 'save_interval', 50)
    voxel_size = getattr(opts, 'voxel_size', 0.01)
    
    print(f"点云保存路径: {ply_output_base}")
    print(f"外参矩阵类型: {extrinsic_type}")
    print(f"保存间隔: {save_interval} 个场景")
    print(f"体素大小: {voxel_size}")
    
    # 创建点云累积器
    pointcloud_accumulator = PointCloudAccumulator(ply_output_base, save_interval, voxel_size)
    
    dataset, all_scans, frame_mapping = create_unified_dataset(opts, scan_dirs, error_handler)
    
    # 配置数据加载器
    num_workers = getattr(opts, 'num_workers', min(8, os.cpu_count() // 4))
    prefetch_factor = getattr(opts, 'prefetch_factor', 1)
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=opts.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        prefetch_factor=prefetch_factor,
        persistent_workers=num_workers > 0,
    )
    
    total_batches = len(dataloader)
    print(f"开始处理，共 {total_batches} 个批次")
    
    try:
        with tqdm(total=total_batches, desc="处理进度") as pbar:
            for batch_idx, batch_data in enumerate(dataloader):
                process_batch(
                    model, batch_data, all_scans, opts, batch_idx,
                    pointcloud_accumulator, extrinsic_type, frame_mapping
                )
                pbar.update(1)
                
                # 定期清理内存
                if batch_idx % 10 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        # 保存剩余的点云
        pointcloud_accumulator.finalize()
        print(f"处理完成，点云已保存到: {ply_output_base}")
        
    except Exception as e:
        print(f"处理过程中出现异常: {e}")
        traceback.print_exc()
        pointcloud_accumulator.finalize()
    
    # 检查输出
    output_dir = Path(ply_output_base)
    if output_dir.exists():
        ply_files = list(output_dir.glob("*.ply"))
        print(f"生成 {len(ply_files)} 个PLY文件")
        for ply_file in ply_files:
            print(f"  - {ply_file}")
    
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.set_grad_enabled(False)

    option_handler = options.OptionsHandler()
    
    # 只添加不存在的参数
    existing_args = [action.dest for action in option_handler.parser._actions]
    
    if 'num_workers' not in existing_args:
        option_handler.parser.add_argument(
            "--num_workers", type=int, default=min(32, os.cpu_count() // 2),
            help="Number of data loading workers"
        )
    
    if 'prefetch_factor' not in existing_args:
        option_handler.parser.add_argument(
            "--prefetch_factor", type=int, default=2,
            help="Number of batches prefetched per worker"
        )
    
    if 'ply_output_base' not in existing_args:
        option_handler.parser.add_argument(
            "--ply_output_base", type=str, default="/workspace/ply_output",
            help="Base directory for saving point clouds"
        )
    
    if 'extrinsic_type' not in existing_args:
        option_handler.parser.add_argument(
            "--extrinsic_type", type=str, choices=["cam_to_world", "world_to_cam"],
            default="world_to_cam", help="Extrinsic matrix type"
        )
    
    if 'save_interval' not in existing_args:
        option_handler.parser.add_argument(
            "--save_interval", type=int, default=50,
            help="Number of scenes to accumulate before saving"
        )
    
    if 'voxel_size' not in existing_args:
        option_handler.parser.add_argument(
            "--voxel_size", type=float, default=0.2,
            help="Voxel size for downsampling point clouds"
        )
    
    option_handler.parse_and_merge_options()
    opts = option_handler.options

    # 检查必要参数
    if not hasattr(opts, 'scan_parent_directory') or not opts.scan_parent_directory:
        print("错误: 必须通过 --scan_parent_directory 参数指定数据目录")
        exit(1)
        
    if not hasattr(opts, 'load_weights_from_checkpoint') or not opts.load_weights_from_checkpoint:
        print("错误: 必须通过 --load_weights_from_checkpoint 参数指定模型权重文件")
        exit(1)

    main(opts)
