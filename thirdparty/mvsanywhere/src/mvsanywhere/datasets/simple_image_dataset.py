import logging
import os
from pathlib import Path
import numpy as np
import PIL.Image as pil
import torch
from torchvision import transforms

from mvsanywhere.datasets.generic_mvs_dataset import GenericMVSDataset
from mvsanywhere.utils.generic_utils import (
    read_image_file,
    imagenet_normalize,
)

logger = logging.getLogger(__name__)

class SimpleImageDataset(GenericMVSDataset):
    """
    简单图像数据集类，支持多场景处理
    
    数据目录结构：
    dataset_path/ (父目录)
        1/ (数字命名的文件夹)
            images/
                0000.png
                0001.png
                0002.png
            camera/
                0000.txt (第一行: 内参 fx fy cx cy, 后面四行: 外参矩阵 - cam_T_world)
                0001.txt
                0002.txt
        2/
            images/
            camera/
        ...
    """

    def __init__(
        self,
        dataset_path,
        split,
        mv_tuple_file_suffix,
        include_full_res_depth=False,
        limit_to_scan_id=None,
        num_images_in_tuple=None,
        tuple_info_file_location=None,
        image_height=480,
        image_width=640,
        high_res_image_width=None,
        high_res_image_height=None,
        image_depth_ratio=2,
        shuffle_tuple=False,
        include_full_depth_K=False,
        include_high_res_color=False,
        pass_frame_id=False,
        skip_frames=None,
        skip_to_frame=None,
        verbose_init=True,
        disable_flip=False,
        rotate_images=False,
        matching_scale=0.25,
        prediction_scale=0.5,
        prediction_num_scales=5,
    ):
        # 保存父目录路径和扫描ID
        self.parent_dataset_path = Path(dataset_path)
        self.scan_id = limit_to_scan_id
        
        # 如果是多场景处理，dataset_path应该是父目录
        # 我们需要根据scan_id确定实际的数据路径
        if self.scan_id and self.scan_id != "scene":
            # 检查是否存在以scan_id命名的子目录
            scan_path = self.parent_dataset_path / str(self.scan_id)
            if scan_path.exists():
                self.actual_data_path = scan_path
                logger.info(f"使用扫描子目录: {self.actual_data_path}")
            else:
                # 如果没有找到特定扫描目录，使用父目录（可能是单场景情况）
                self.actual_data_path = self.parent_dataset_path
        else:
            # 如果没有指定scan_id，使用父目录
            self.actual_data_path = self.parent_dataset_path
        
        # 设置数据集路径为实际的数据路径
        dataset_path = str(self.actual_data_path)
        
        super().__init__(
            dataset_path=dataset_path,
            split=split,
            mv_tuple_file_suffix=mv_tuple_file_suffix,
            include_full_res_depth=include_full_res_depth,
            limit_to_scan_id=limit_to_scan_id,
            num_images_in_tuple=num_images_in_tuple,
            tuple_info_file_location=tuple_info_file_location,
            image_height=image_height,
            image_width=image_width,
            high_res_image_width=high_res_image_width,
            high_res_image_height=high_res_image_height,
            image_depth_ratio=image_depth_ratio,
            shuffle_tuple=shuffle_tuple,
            include_full_depth_K=include_full_depth_K,
            include_high_res_color=include_high_res_color,
            pass_frame_id=pass_frame_id,
            skip_frames=skip_frames,
            skip_to_frame=skip_to_frame,
            verbose_init=verbose_init,
            disable_flip=disable_flip,
            rotate_images=rotate_images,
            matching_scale=matching_scale,
            prediction_scale=prediction_scale,
            prediction_num_scales=prediction_num_scales,
        )

    def get_sub_folder_dir(self, split):
        """返回扫描数据所在的子目录"""
        return ""

    def get_valid_frame_path(self, split, scan):
        """返回有效帧列表文件路径"""
        # 对于简单数据集，我们动态计算有效帧，不需要文件
        return Path(self.dataset_path) / "valid_frames.txt"

    def get_valid_frame_ids(self, split, scan, store_computed=True):
        """动态计算有效帧ID，只选取首、中、尾三个帧"""
        # 确定实际的数据路径
        if self.scan_id and self.scan_id != "scene":
            dataset_path = self.parent_dataset_path / str(self.scan_id)
        else:
            dataset_path = self.parent_dataset_path
        
        images_dir = dataset_path / "images"
        
        if not images_dir.exists():
            raise ValueError(f"Images directory not found: {images_dir}")
        
        # 获取所有PNG图像文件
        image_files = sorted(images_dir.glob("*.png"))
        
        if len(image_files) == 0:
            logger.warning(f"No PNG images found in {images_dir}")
            return []
        
        # 只选取首、中、尾三个帧
        if len(image_files) >= 3:
            indices = [0, len(image_files) // 2, len(image_files) - 1]
            selected_files = [image_files[i] for i in indices]
        else:
            # 如果少于3个文件，使用所有文件
            selected_files = image_files
        
        valid_frames = []
        
        for img_file in selected_files:
            frame_id = img_file.stem  # 例如 "0000"
            
            # 检查相机参数文件是否存在
            camera_file = dataset_path / "camera" / f"{frame_id}.txt"
            if not camera_file.exists():
                logger.warning(f"Camera file not found: {camera_file}")
                continue
            
            # 检查相机参数文件是否有效
            try:
                camera_data = self._load_camera_file(camera_file)
                intrinsics, extrinsics = camera_data
                
                # 检查内参是否有效
                if intrinsics.shape != (4,) or np.any(np.isnan(intrinsics)) or np.any(np.isinf(intrinsics)):
                    logger.warning(f"Invalid intrinsics in {camera_file}")
                    continue
                
                # 检查外参矩阵是否有效
                if extrinsics.shape != (4, 4) or np.any(np.isnan(extrinsics)) or np.any(np.isinf(extrinsics)):
                    logger.warning(f"Invalid extrinsics matrix in {camera_file}")
                    continue
                    
            except Exception as e:
                logger.warning(f"Error loading camera data from {camera_file}: {e}")
                continue
            
            # 帧有效
            valid_frames.append(f"{scan} {frame_id} 0")
        
        logger.info(f"Found {len(valid_frames)} valid frames (first, middle, last) out of {len(image_files)} total images")
        
        return valid_frames

    def _load_camera_file(self, camera_file_path):
        """从相机参数文件加载内参和外参"""
        with open(camera_file_path, 'r') as f:
            lines = f.readlines()
    
        if len(lines) < 5:
            raise ValueError(f"Camera file should have at least 5 lines, got {len(lines)}")
    
        # 第一行：内参 (fx, fy, cx, cy)
        intrinsics_line = lines[0].strip().split()
        if len(intrinsics_line) != 9:
            raise ValueError(f"Intrinsics line should have 9 values, got {len(intrinsics_line)}")
    
        # 提取 fx, fy, cx, cy (格式为: fx 0 cx 0 fy cy 0 0 1)
        fx = float(intrinsics_line[0])
        fy = float(intrinsics_line[4])
        cx = float(intrinsics_line[2])
        cy = float(intrinsics_line[5])
        intrinsics = np.array([fx, fy, cx, cy], dtype=np.float32)
    
        # 构建完整的4x4外参矩阵
        extrinsics = np.eye(4, dtype=np.float32)
    
        # 前三行：旋转部分 (3x3)
        for i in range(3):
            row_data = lines[i + 1].strip().split()
            if len(row_data) != 3:
                raise ValueError(f"Rotation line {i+1} should have 3 values, got {len(row_data)}")
        
            for j in range(3):
                extrinsics[i, j] = float(row_data[j])
    
        # 第四行：平移部分
        translation_data = lines[4].strip().split()
        if len(translation_data) != 3:
            raise ValueError(f"Translation line should have 3 values, got {len(translation_data)}")
    
        # 修正：平移向量应该放在第4列的前3行，而不是第4行
        for j in range(3):
            extrinsics[j, 3] = float(translation_data[j])
    
        # 第4行保持为 [0, 0, 0, 1]
        extrinsics[3, 3] = 1.0
    
        return intrinsics, extrinsics


    def get_color_filepath(self, scan_id, frame_id):
        """返回RGB图像文件路径"""
        # 根据scan_id确定正确的数据路径
        if scan_id and scan_id != "scene":
            dataset_path = self.parent_dataset_path / str(scan_id)
        else:
            dataset_path = self.parent_dataset_path
        
        return str(dataset_path / "images" / f"{frame_id}.png")

    def get_high_res_color_filepath(self, scan_id, frame_id):
        """返回高分辨率RGB图像文件路径"""
        return self.get_color_filepath(scan_id, frame_id)

    def load_intrinsics(self, scan_id, frame_id=None, flip=None):
        """加载相机内参矩阵"""
        output_dict = {}
        
        # 根据scan_id确定正确的数据路径
        if scan_id and scan_id != "scene":
            dataset_path = self.parent_dataset_path / str(scan_id)
        else:
            dataset_path = self.parent_dataset_path
        
        # 加载相机参数文件
        camera_file = dataset_path / "camera" / f"{frame_id}.txt"
        try:
            intrinsics_params, _ = self._load_camera_file(camera_file)
            fx, fy, cx, cy = intrinsics_params
        except Exception as e:
            raise ValueError(f"Error loading camera data from {camera_file}: {e}")
        
        # 获取原始图像尺寸
        color_file = self.get_color_filepath(scan_id, frame_id)
        try:
            with pil.open(color_file) as img:
                w, h = img.size
        except Exception as e:
            raise ValueError(f"Error getting image size from {color_file}: {e}")
        
        # 创建内参矩阵
        K = torch.eye(4, dtype=torch.float32)
        K[0, 0] = float(fx)
        K[1, 1] = float(fy)
        K[0, 2] = float(cx)
        K[1, 2] = float(cy)
        
        # 全分辨率内参
        if self.include_full_depth_K:
            K_full = K.clone()
            K_full[0] *= self.depth_width / float(w)
            K_full[1] *= self.depth_height / float(h)
            output_dict["K_full_depth_b44"] = K_full
            output_dict["invK_full_depth_b44"] = torch.linalg.inv(K_full)
        
        # 匹配尺度内参
        K_matching = K.clone()
        K_matching[0] *= self.matching_width / float(w)
        K_matching[1] *= self.matching_height / float(h)
        output_dict["K_matching_b44"] = K_matching
        output_dict["invK_matching_b44"] = torch.linalg.inv(K_matching)
        
        # 基础内参（深度尺度）
        K_scaled_base = K.clone()
        K_scaled_base[0] *= self.depth_width / float(w)
        K_scaled_base[1] *= self.depth_height / float(h)
        
        # 多尺度内参
        for i in range(self.prediction_num_scales):
            K_scaled = K_scaled_base.clone()
            K_scaled[:2] /= 2**i
            invK_scaled = torch.linalg.inv(K_scaled)
            output_dict[f"K_s{i}_b44"] = K_scaled
            output_dict[f"invK_s{i}_b44"] = invK_scaled
        
        return output_dict, None

    def load_pose(self, scan_id, frame_id):
        """加载相机位姿（外参矩阵）"""
        # 根据scan_id确定正确的数据路径
        if scan_id and scan_id != "scene":
            dataset_path = self.parent_dataset_path / str(scan_id)
        else:
            dataset_path = self.parent_dataset_path
        
        camera_file = dataset_path / "camera" / f"{frame_id}.txt"
        
        try:
            # 从相机文件加载外参矩阵
            _, cam_T_world = self._load_camera_file(camera_file)
            
            if cam_T_world.shape != (4, 4):
                raise ValueError(f"Extrinsics matrix should be 4x4, got {cam_T_world.shape}")
            
            # 计算world_T_cam
            world_T_cam = np.linalg.inv(cam_T_world)
            
        except Exception as e:
            raise ValueError(f"Error loading pose from {camera_file}: {e}")
        
        return world_T_cam, cam_T_world

    def load_target_size_depth_and_mask(self, scan_id, frame_id, crop=None):
        """加载深度图（返回虚拟数据）"""
        depth = torch.zeros((1, self.depth_height, self.depth_width), dtype=torch.float32)
        mask_b = (depth > 0.0)
        mask = mask_b.float()
        depth[~mask_b] = torch.tensor(np.nan)
        
        return depth, mask, mask_b

    def load_full_res_depth_and_mask(self, scan_id, frame_id, crop=None):
        """加载全分辨率深度图"""
        return self.load_target_size_depth_and_mask(scan_id, frame_id, crop)

    def get_frame_id_string(self, frame_id):
        """返回帧ID字符串"""
        return frame_id

    def get_frame(self, scan_id, frame_id, load_depth, flip=False):
        """scan_id/frame_id元组"""
        output_dict = super().get_frame(scan_id, frame_id, load_depth, flip)
        
        if self.pass_frame_id:
            output_dict["frame_id_string"] = (scan_id, frame_id)
        
        return output_dict
