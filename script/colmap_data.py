"""
Convert COLMAP scene folders (colmap_{n}/sparse/0 + images) into simple STG layout:

  {dst}/{n}/images/0000.png
  {dst}/{n}/camera/0000.txt   # K (1x9) + R (3x3) + t (1x3)
"""

import argparse
import os
import re
import shutil

import numpy as np

try:
    import pycolmap
except ImportError:
    raise SystemExit(
        "pycolmap is required. Install with: pip install pycolmap numpy"
    )


def convert_scene(src_dir: str, dst_dir: str) -> int:
    os.makedirs(os.path.join(dst_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, "camera"), exist_ok=True)

    colmap_path = os.path.join(src_dir, "sparse", "0")
    if not os.path.exists(colmap_path):
        print(f"警告：COLMAP路径 {colmap_path} 不存在，跳过。")
        return 0

    try:
        model = pycolmap.Reconstruction(colmap_path)
    except Exception as e:
        print(f"错误：加载模型失败 {colmap_path}：{e}，跳过。")
        return 0

    images_path = os.path.join(src_dir, "images")
    if not os.path.exists(images_path):
        print(f"警告：图像路径 {images_path} 不存在，跳过。")
        return 0

    image_files = [f for f in os.listdir(images_path) if f.endswith(".png")]
    if not image_files:
        print(f"警告：没有找到PNG图像在 {images_path}，跳过。")
        return 0

    image_files_sorted = sorted(
        image_files, key=lambda x: int(re.findall(r"\d+", x)[0])
    )
    converted = 0

    for i, image_file in enumerate(image_files_sorted):
        found_image = None
        for image in model.images.values():
            if os.path.basename(image.name) == image_file:
                found_image = image
                break

        if found_image is None:
            print(f"警告：图像 {image_file} 未在模型中找到，跳过。")
            continue

        camera_id = found_image.camera_id
        if camera_id not in model.cameras:
            print(f"警告：相机ID {camera_id} 未找到，跳过 {image_file}。")
            continue
        camera = model.cameras[camera_id]

        if camera.model_name not in ["SIMPLE_PINHOLE", "PINHOLE"]:
            print(f"警告：不支持的相机模型 {camera.model_name}，跳过 {image_file}。")
            continue

        if camera.model_name == "SIMPLE_PINHOLE":
            fx = camera.params[0]
            fy = fx
            cx = camera.params[1]
            cy = camera.params[2]
        else:
            fx = camera.params[0]
            fy = camera.params[1]
            cx = camera.params[2]
            cy = camera.params[3]

        try:
            if not found_image.has_pose:
                print(f"警告：图像 {image_file} 没有姿态信息，跳过。")
                continue
            rigid_transform = found_image.cam_from_world()
            T_4x4 = rigid_transform.matrix()
            if T_4x4.shape == (3, 4):
                T_full = np.eye(4)
                T_full[:3, :] = T_4x4
                T_4x4 = T_full
        except Exception as e:
            print(f"错误：提取外参失败 {image_file}：{e}，跳过。")
            continue

        idx_str = f"{i:04d}"
        shutil.copy2(
            os.path.join(images_path, image_file),
            os.path.join(dst_dir, "images", f"{idx_str}.png"),
        )

        camera_path = os.path.join(dst_dir, "camera", f"{idx_str}.txt")
        with open(camera_path, "w") as f:
            f.write(f"{fx:.6f} 0.0 {cx:.6f} 0.0 {fy:.6f} {cy:.6f} 0.0 0.0 1.0\n")
            for row in T_4x4[:3, :3]:
                f.write(" ".join([f"{x:.6f}" for x in row]) + "\n")
            f.write(" ".join([f"{x:.6f}" for x in T_4x4[:3, 3]]) + "\n")
        converted += 1

    return converted


def main():
    parser = argparse.ArgumentParser(
        description="Convert COLMAP folders to simple STG dataset layout"
    )
    parser.add_argument(
        "--src_root",
        required=True,
        help="Root containing colmap_{n}/ folders",
    )
    parser.add_argument(
        "--dst_root",
        required=True,
        help="Output root for simple layout {n}/images + {n}/camera",
    )
    parser.add_argument("--start", type=int, default=0, help="First scene index")
    parser.add_argument("--end", type=int, default=299, help="Last scene index (inclusive)")
    args = parser.parse_args()

    os.makedirs(args.dst_root, exist_ok=True)
    for n in range(args.start, args.end + 1):
        src_dir = os.path.join(args.src_root, f"colmap_{n}")
        if not os.path.exists(src_dir):
            print(f"警告：源目录 {src_dir} 不存在，跳过。")
            continue
        dst_dir = os.path.join(args.dst_root, str(n))
        count = convert_scene(src_dir, dst_dir)
        print(f"完成场景 {n}，共处理 {count} 张图像。")

    print("所有场景处理完成。")


if __name__ == "__main__":
    main()
