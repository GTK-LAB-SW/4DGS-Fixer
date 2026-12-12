"""
相机裁剪与插值工具模块。

包含以下功能：
- sample_novel_crop_views: 同视角裁剪生成新相机
- sample_interpolate_camera: SLERP 旋转插值 + 线性平移插值生成中间相机
- to_numpy: Tensor/数组转 NumPy
- project_to_rotation_matrix: SVD 投影到合法 SO(3) 旋转矩阵
- get_camera_center_from_RT: 从 R,T 计算相机中心
- get_translation_from_RC: 从 R,C 恢复 T
- check_same_camera_intrinsics: 校验两相机内参一致
"""

import math
import copy

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from typing import Optional, List

from thirdparty.gaussian_splatting.scene.cameras import Camera


def sample_novel_crop_views(camindex, diffusion_crop_width, diffusion_crop_height):
    """
    输入:
        camindex: List[Camera]
            从同一时间步随机选出的多个训练相机。
    输出:
        novel_views: List[Camera]
            使用同一个随机裁剪窗口生成的新相机列表。

    说明:
        1. 不改变相机外参 R、T；
        2. 不改变像素焦距 fx、fy；
        3. 修改输出宽高；
        4. 修改 FoVx、FoVy；
        5. 修改归一化主点 cxr、cyr；
        6. Camera 构造函数自动重新计算投影矩阵。
    """

    if len(camindex) == 0:
        return []

    crop_width = int(diffusion_crop_width)
    crop_height = int(diffusion_crop_height)

    # 假设同一批相机具有相同的原始图像尺寸
    orig_width = int(camindex[0].image_width)
    orig_height = int(camindex[0].image_height)

    if crop_width > orig_width or crop_height > orig_height:
        raise ValueError(
            f"Crop size ({crop_width}, {crop_height}) exceeds "
            f"original size ({orig_width}, {orig_height})."
        )

    # 整个 batch 共用同一个裁剪窗口，保证多视角之间一致
    new_x = np.random.randint(
        0,
        orig_width - crop_width + 1,
    )
    new_y = np.random.randint(
        0,
        orig_height - crop_height + 1,
    )

    print(f"[DEBUG] sample_novel_views: new_x={new_x}, new_y={new_y}, crop_width={crop_width}, crop_height={crop_height}")

    novel_views = []

    for cam in camindex:
        if (
            int(cam.image_width) != orig_width
            or int(cam.image_height) != orig_height
        ):
            raise ValueError(
                "All cameras in camindex must have the same image size."
            )

        # ---------------------------------------------------------
        # 1. 原归一化主点恢复为原图像素坐标
        # ---------------------------------------------------------
        old_cxr = float(getattr(cam, "cxr", 0.0))
        old_cyr = float(getattr(cam, "cyr", 0.0))

        old_cx = (old_cxr + 0.5) * orig_width
        old_cy = (old_cyr + 0.5) * orig_height

        print(f"[DEBUG] Original camera: old_cxr={old_cxr:.4f}, old_cyr={old_cyr:.4f}, old_cx={old_cx:.2f}, old_cy={old_cy:.2f}")

        # ---------------------------------------------------------
        # 2. 转换到新裁剪图像坐标系
        # ---------------------------------------------------------
        new_cx = old_cx - new_x
        new_cy = old_cy - new_y

        # 新主点重新归一化到 [0, 1]，然后减去 0.5
        new_cxr = new_cx / crop_width - 0.5
        new_cyr = new_cy / crop_height - 0.5

        print(f"[DEBUG] Cropped camera: new_cx={new_cx:.2f}, new_cy={new_cy:.2f}, new_cxr={new_cxr:.4f}, new_cyr={new_cyr:.4f}")

        # ---------------------------------------------------------
        # 3. 恢复原始像素焦距
        # ---------------------------------------------------------
        old_fovx = float(cam.FoVx)
        old_fovy = float(cam.FoVy)

        fx = orig_width / (
            2.0 * math.tan(old_fovx / 2.0)
        )
        fy = orig_height / (
            2.0 * math.tan(old_fovy / 2.0)
        )

        print(f"[DEBUG] Original camera: old_fovx={old_fovx:.6f} rad, old_fovy={old_fovy:.6f} rad, fx={fx:.2f}, fy={fy:.2f}")

        # ---------------------------------------------------------
        # 4. 在像素焦距不变的条件下，计算裁剪后的 FoV
        # ---------------------------------------------------------
        new_fovx = 2.0 * math.atan(
            crop_width / (2.0 * fx)
        )
        new_fovy = 2.0 * math.atan(
            crop_height / (2.0 * fy)
        )

        print(f"[DEBUG] Cropped camera: new_fovx={new_fovx:.6f} rad, new_fovy={new_fovy:.6f} rad")

        # 如果原相机需要射线，则让新 Camera 重新生成射线
        generate_rays = (
            True if cam.rayd is not None else None
        )

        new_cam = Camera(
            colmap_id=cam.colmap_id,
            R=copy.deepcopy(cam.R),
            T=copy.deepcopy(cam.T),
            FoVx=new_fovx,
            FoVy=new_fovy,

            # tuple 表示只提供输出尺寸，不提供 GT 图像
            image=(crop_width, crop_height),

            gt_alpha_mask=None,
            image_name=cam.image_name,
            uid=cam.uid,

            trans=copy.deepcopy(cam.trans),
            scale=copy.deepcopy(cam.scale),
            data_device=str(cam.data_device),

            timestamp=cam.timestamp,

            # Camera 中 rayd 只是是否生成射线的开关
            rayo=None,
            rayd=generate_rays,
            rays=None,

            cxr=new_cxr,
            cyr=new_cyr,
        )

        novel_views.append(new_cam)

    return novel_views


####################插值方式生成两个相机之间的新相机#####################

def to_numpy(data) -> np.ndarray:
    """
    将 Tensor 或其他数组转换为 NumPy。
    """
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()

    return np.asarray(data)


def project_to_rotation_matrix(R: np.ndarray) -> np.ndarray:
    """
    将可能存在数值误差的 3×3 矩阵投影到合法旋转矩阵 SO(3)。

    确保：
        R.T @ R = I
        det(R) = 1
    """
    R = np.asarray(R, dtype=np.float64)

    U, _, Vt = np.linalg.svd(R)
    R_valid = U @ Vt

    # 如果出现反射矩阵，修正为合法旋转矩阵
    if np.linalg.det(R_valid) < 0:
        U[:, -1] *= -1
        R_valid = U @ Vt

    return R_valid


def get_camera_center_from_RT(
    R: np.ndarray,
    T: np.ndarray,
) -> np.ndarray:
    """
    根据 Gaussian Splatting 常见的 R、T 定义计算相机中心。

    你的 getWorld2View2 通常构造：

        W2C[:3, :3] = R.T
        W2C[:3, 3]  = T

    因此：

        C = -R @ T

    其中 C 是相机在世界坐标系中的位置。
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T = np.asarray(T, dtype=np.float64).reshape(3)

    return -R @ T


def get_translation_from_RC(
    R: np.ndarray,
    camera_center: np.ndarray,
) -> np.ndarray:
    """
    已知旋转 R 和世界坐标系中的相机中心 C，恢复外参平移 T。

        C = -R @ T

    因此：

        T = -R.T @ C
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    camera_center = np.asarray(
        camera_center,
        dtype=np.float64,
    ).reshape(3)

    return -R.T @ camera_center


def check_same_camera_intrinsics(
    camera_start,
    camera_end,
    atol: float = 1e-6,
) -> None:
    """
    检查两个相机的内参是否相同。

    这里只检查当前 Camera 类中与内参相关的主要属性：
        FoVx
        FoVy
        image_width
        image_height
        cxr
        cyr

    如果两个相机内参不同，则不应该简单地进行纯外参插值。
    """

    if int(camera_start.image_width) != int(camera_end.image_width):
        raise ValueError(
            "两个相机的 image_width 不一致："
            f"{camera_start.image_width} 和 "
            f"{camera_end.image_width}"
        )

    if int(camera_start.image_height) != int(camera_end.image_height):
        raise ValueError(
            "两个相机的 image_height 不一致："
            f"{camera_start.image_height} 和 "
            f"{camera_end.image_height}"
        )

    if not np.isclose(
        float(camera_start.FoVx),
        float(camera_end.FoVx),
        atol=atol,
    ):
        raise ValueError(
            "两个相机的 FoVx 不一致："
            f"{camera_start.FoVx} 和 "
            f"{camera_end.FoVx}"
        )

    if not np.isclose(
        float(camera_start.FoVy),
        float(camera_end.FoVy),
        atol=atol,
    ):
        raise ValueError(
            "两个相机的 FoVy 不一致："
            f"{camera_start.FoVy} 和 "
            f"{camera_end.FoVy}"
        )

    start_cxr = float(getattr(camera_start, "cxr", 0.0))
    end_cxr = float(getattr(camera_end, "cxr", 0.0))

    start_cyr = float(getattr(camera_start, "cyr", 0.0))
    end_cyr = float(getattr(camera_end, "cyr", 0.0))

    if not np.isclose(start_cxr, end_cxr, atol=atol):
        raise ValueError(
            "两个相机的 cxr 不一致："
            f"{start_cxr} 和 {end_cxr}"
        )

    if not np.isclose(start_cyr, end_cyr, atol=atol):
        raise ValueError(
            "两个相机的 cyr 不一致："
            f"{start_cyr} 和 {end_cyr}"
        )


def sample_interpolate_camera(
    camera_start,
    camera_end,
    num_cameras: int = 47,
    include_endpoints: bool = False,
    generate_rays: bool = False,
    check_intrinsics: bool = True,
    uid_start: Optional[int] = None,
    name_prefix: str = "interpolated_camera",
) -> List:
    """
    在两个 Camera 对象之间插值相机外参。

    只改变：
        R
        T
        camera_center
        world_view_transform
        full_proj_transform
        rayo/rayd（可选重新计算）

    保持不变：
        FoVx
        FoVy
        image_width
        image_height
        cxr
        cyr
        trans
        scale
        timestamp
        data_device

    参数
    ----------
    camera_start:
        起始 Camera 对象。

    camera_end:
        终止 Camera 对象。

    num_cameras:
        返回的相机数量。

        include_endpoints=False：
            返回 num_cameras 个严格位于两个端点之间的相机。

            例如 num_cameras=47：
                [起始相机] + 47 个中间相机 + [终止相机]
            总共为 49 个相机。

        include_endpoints=True：
            返回的 num_cameras 个相机中包含起点和终点。

            例如 num_cameras=47：
                起点 + 45 个中间相机 + 终点
            总共为 47 个相机。

    include_endpoints:
        返回列表是否包含两个端点对应的插值位姿。

    generate_rays:
        是否根据插值后的相机位姿重新生成 rayo 和 rayd。

        如果后续代码只使用：
            world_view_transform
            full_proj_transform
            camera_center

        可以设置为 False。

        如果后续代码需要：
            camera.rayo
            camera.rayd

        则设置为 True。

    check_intrinsics:
        是否检查起始相机和终止相机内参完全相同。
        建议保持为 True。

    uid_start:
        插值相机的起始 uid。
        默认使用两个端点 uid 中最大值加 1。

    name_prefix:
        插值相机的名称前缀。

    返回
    ----------
    List[Camera]:
        插值生成的 Camera 对象列表。
    """

    if num_cameras <= 0:
        return []

    # ============================================================
    # 1. 检查两个相机是否属于同一 Camera 类
    # ============================================================
    if camera_start.__class__ is not camera_end.__class__:
        raise TypeError(
            "camera_start 和 camera_end 必须属于相同的 Camera 类。"
        )

    camera_class = camera_start.__class__

    # ============================================================
    # 2. 检查两个相机的内参是否一致
    # ============================================================
    if check_intrinsics:
        check_same_camera_intrinsics(
            camera_start,
            camera_end,
        )

    # ============================================================
    # 3. 获取两个相机原始外参
    # ============================================================
    R_start = to_numpy(camera_start.R).astype(np.float64)
    R_end = to_numpy(camera_end.R).astype(np.float64)

    T_start = to_numpy(camera_start.T).astype(
        np.float64
    ).reshape(3)

    T_end = to_numpy(camera_end.T).astype(
        np.float64
    ).reshape(3)

    if R_start.shape != (3, 3):
        raise ValueError(
            f"camera_start.R 的形状必须为 (3, 3)，"
            f"当前为 {R_start.shape}"
        )

    if R_end.shape != (3, 3):
        raise ValueError(
            f"camera_end.R 的形状必须为 (3, 3)，"
            f"当前为 {R_end.shape}"
        )

    # 修正可能存在的浮点误差
    R_start = project_to_rotation_matrix(R_start)
    R_end = project_to_rotation_matrix(R_end)

    # ============================================================
    # 4. 根据 R、T 计算两个端点的相机中心
    # ============================================================
    camera_center_start = get_camera_center_from_RT(
        R_start,
        T_start,
    )

    camera_center_end = get_camera_center_from_RT(
        R_end,
        T_end,
    )

    # ============================================================
    # 5. 设置插值位置 alpha
    # ============================================================
    if include_endpoints:
        if num_cameras == 1:
            alphas = np.array([0.0], dtype=np.float64)
        else:
            alphas = np.linspace(
                0.0,
                1.0,
                num_cameras,
                dtype=np.float64,
            )
    else:
        # 不包含端点
        #
        # num_cameras=47 时：
        # alpha = 1/48, 2/48, ..., 47/48
        alphas = np.linspace(
            0.0,
            1.0,
            num_cameras + 2,
            dtype=np.float64,
        )[1:-1]

    # ============================================================
    # 6. 使用 SLERP 插值旋转
    # ============================================================
    endpoint_rotations = Rotation.from_matrix(
        np.stack(
            [
                R_start,
                R_end,
            ],
            axis=0,
        )
    )

    rotation_slerp = Slerp(
        [0.0, 1.0],
        endpoint_rotations,
    )

    interpolated_rotations = rotation_slerp(
        alphas
    ).as_matrix()

    # ============================================================
    # 7. 获取固定不变的相机内参
    # ============================================================
    fixed_fov_x = float(camera_start.FoVx)
    fixed_fov_y = float(camera_start.FoVy)

    fixed_image_width = int(camera_start.image_width)
    fixed_image_height = int(camera_start.image_height)

    fixed_cxr = float(
        getattr(camera_start, "cxr", 0.0)
    )

    fixed_cyr = float(
        getattr(camera_start, "cyr", 0.0)
    )

    # ============================================================
    # 8. 获取固定不变的场景归一化参数
    # ============================================================
    fixed_trans = to_numpy(
        camera_start.trans
    ).astype(np.float32)

    end_trans = to_numpy(
        camera_end.trans
    ).astype(np.float32)

    if not np.allclose(
        fixed_trans,
        end_trans,
        atol=1e-6,
    ):
        raise ValueError(
            "两个相机的 trans 不一致。"
            "同一场景的相机应使用相同的 trans。"
        )

    # Camera 类中保存的是：
    #
    # self.scale = scale * metric_scale
    #
    # 因此创建新 Camera 时，需要恢复构造函数接收的原始 scale。

    raw_scale_start = (
        float(camera_start.scale)
    )

    raw_scale_end = (
        float(camera_end.scale)
    )

    if not np.isclose(
        raw_scale_start,
        raw_scale_end,
        atol=1e-6,
    ):
        raise ValueError(
            "两个相机的 scale 不一致。"
            "同一场景的相机应使用相同的 scale。"
        )

    fixed_scale = raw_scale_start

    # ============================================================
    # 9. 其他固定属性
    # ============================================================
    fixed_timestamp = float(
        getattr(camera_start, "timestamp", 0.0)
    )

    fixed_data_device = str(
        getattr(camera_start, "data_device", "cuda")
    )

    # ============================================================
    # 10. 生成插值相机 UID
    # ============================================================
    if uid_start is None:
        valid_uids = []

        start_uid = getattr(camera_start, "uid", None)
        end_uid = getattr(camera_end, "uid", None)

        if isinstance(start_uid, (int, np.integer)):
            valid_uids.append(int(start_uid))

        if isinstance(end_uid, (int, np.integer)):
            valid_uids.append(int(end_uid))

        if valid_uids:
            uid_start = max(valid_uids) + 1
        else:
            uid_start = 0

    interpolated_cameras = []

    # ============================================================
    # 11. 逐个生成插值相机
    # ============================================================
    for index, alpha in enumerate(alphas):
        alpha = float(alpha)

        # --------------------------------------------------------
        # 相机中心做线性插值
        # --------------------------------------------------------
        interpolated_center = (
            (1.0 - alpha) * camera_center_start
            + alpha * camera_center_end
        )

        # --------------------------------------------------------
        # 获取 SLERP 插值后的旋转矩阵
        # --------------------------------------------------------
        interpolated_R = interpolated_rotations[index]

        interpolated_R = project_to_rotation_matrix(
            interpolated_R
        )

        # --------------------------------------------------------
        # 根据插值后的 R 和相机中心 C 恢复 T
        # --------------------------------------------------------
        interpolated_T = get_translation_from_RC(
            interpolated_R,
            interpolated_center,
        )

        # 中间相机不对应 COLMAP 中的真实相机
        interpolated_colmap_id = -(index + 1)

        interpolated_uid = uid_start + index

        interpolated_image_name = (
            f"{name_prefix}_{index:03d}"
        )

        # 你的 Camera 类通过判断 rayd 是否为 None，
        # 决定是否重新生成射线。
        if generate_rays:
            rayd_flag = True
        else:
            rayd_flag = None

        # --------------------------------------------------------
        # 创建新的 Camera 对象
        # --------------------------------------------------------
        interpolated_camera = camera_class(
            colmap_id=interpolated_colmap_id,

            # 只有 R 和 T 发生变化
            R=interpolated_R.astype(np.float32),
            T=interpolated_T.astype(np.float32),

            # 内参完全固定
            FoVx=fixed_fov_x,
            FoVy=fixed_fov_y,

            # 中间相机没有真实 GT 图像
            # 传入 (width, height)，使 original_image=None
            image=(
                fixed_image_width,
                fixed_image_height,
            ),

            gt_alpha_mask=None,
            image_name=interpolated_image_name,
            uid=interpolated_uid,

            # 场景归一化参数保持固定
            trans=fixed_trans.copy(),
            scale=fixed_scale,

            data_device=fixed_data_device,

            # 时间戳也保持起始相机值，不进行插值
            timestamp=fixed_timestamp,

            rayo=None,
            rayd=rayd_flag,
            rays=None,

            # 主点参数保持固定
            cxr=fixed_cxr,
            cyr=fixed_cyr,
        )

        interpolated_cameras.append(
            interpolated_camera
        )

    return interpolated_cameras


def get_camera_positions(R, t):
        Rt = np.zeros((4, 4))
        Rt[:3, :3] = R.transpose()
        Rt[:3, 3] = t
        Rt[3, 3] = 1.0

        C2W = np.linalg.inv(Rt)
        cam_center = C2W[:3, 3]
        return cam_center
    

def fov_to_K(fov_x, fov_y, width, height):
    fx = width  / (2 * math.tan(fov_x * 0.5))
    fy = height / (2 * math.tan(fov_y * 0.5))
    cx = width * 0.5
    cy = height * 0.5
    return torch.tensor([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]
    ]).cuda()
    
    
def get_ordered_camera_pair(traincameralist, timestep, duration, camera_pair):
        """
        按 camera_pair 的指定顺序返回两个相机。

        不能简单写：
            [cam for cam in traincameralist if cam.image_name in camera_pair]

        因为那样返回顺序取决于 traincameralist 的原始顺序，
        不一定等于 ['0004', '0005'] 这种手动指定顺序。
        """
        cam_map = {
            cam.image_name: cam
            for cam in traincameralist
            if cam.timestamp == timestep / duration
        }

        missing_names = [
            name for name in camera_pair
            if name not in cam_map
        ]

        if len(missing_names) > 0:
            print(
                f"[WARN] timestep={timestep}, "
                f"camera_pair={camera_pair} 缺少相机: {missing_names}"
            )
            return []

        return [
            cam_map[camera_pair[0]],
            cam_map[camera_pair[1]],
        ]