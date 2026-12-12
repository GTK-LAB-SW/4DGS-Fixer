# MIT License
#
# Copyright (c) 2023-2024 OPPO
#
# Unified N3D preprocessing (merged from pre_n3d.py, pre_n3d_metric.py, pre_no_prior.py).
#
# Modes:
#   default   – poses_bounds.npy priors + COLMAP triangulate (standard N3D)
#   metric    – same pipeline with optional motion masks + cvpr COLMAP helper
#   no_prior  – no poses_bounds; SfM on a ref frame, then propagate poses

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import tqdm

sys.path.append(".")
from script.utils_pre import write_colmap
from thirdparty.colmap.pre_colmap import *  # noqa: F401,F403
from thirdparty.gaussian_splatting.colmap_loader import (
    read_extrinsics_binary,
    read_intrinsics_binary,
)
from thirdparty.gaussian_splatting.utils.my_utils import posetow2c_matrcs, rotmat2qvec


def extractframes(
    videopath: Path,
    startframe=0,
    endframe=300,
    downscale=1,
    save_subdir="",
    ext="png",
    save_mask=False,
    q=0.95,
    blur_ksize=5,
    dilate_ksize=5,
):
    """Extract frames from a video. Optionally write dynamic/static masks (metric mode)."""
    output_dir = videopath.parent / save_subdir / videopath.stem
    mask_dir = output_dir / "masks"

    if (
        not save_mask
        and all((output_dir / f"{i}.{ext}").exists() for i in range(startframe, endframe))
    ):
        print(f"Already extracted all the frames in {output_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)

    cam = cv2.VideoCapture(str(videopath))
    cam.set(cv2.CAP_PROP_POS_FRAMES, startframe)
    prev_gray = None

    for i in range(startframe, endframe):
        success, frame = cam.read()
        if not success:
            print(f"Error reading frame {i}")
            break

        if downscale > 1:
            new_width = int(frame.shape[1] / downscale)
            new_height = int(frame.shape[0] / downscale)
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(output_dir / f"{i}.{ext}"), frame)

        if save_mask:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
            if prev_gray is None:
                mask_dyn = np.zeros(gray.shape, dtype=np.uint8)
            else:
                diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
                tau = np.quantile(diff, q)
                mask_dyn = (diff > tau).astype(np.uint8)
                kernel = np.ones((3, 3), np.uint8)
                mask_dyn = cv2.morphologyEx(mask_dyn, cv2.MORPH_OPEN, kernel)
                kernel = np.ones((dilate_ksize, dilate_ksize), np.uint8)
                mask_dyn = cv2.dilate(mask_dyn, kernel)
            mask_static = 1 - mask_dyn
            cv2.imwrite(str(mask_dir / f"mask_dyn_{i}.jpg"), mask_dyn * 255)
            cv2.imwrite(str(mask_dir / f"mask_static_{i}.jpg"), mask_static * 255)
            prev_gray = gray.copy()

    cam.release()


def preparecolmapdynerf(folder, offset=0):
    folderlist = sorted(folder.glob("cam??/"))
    savedir = folder / f"colmap_{offset}" / "input"
    savedir.mkdir(exist_ok=True, parents=True)

    for cam_folder in folderlist:
        imagepath = cam_folder / f"{offset}.png"
        imagesavepath = savedir / f"{cam_folder.name}.png"
        if imagesavepath.exists():
            continue
        assert imagepath.exists()
        imagesavepath.symlink_to(imagepath.resolve())


def convertdynerftocolmapdb(path, offset=0, downscale=1, metric_scale=False):
    """Write COLMAP manual cameras from poses_bounds.npy.

    metric_scale=True uses the C2W rescale path from the former pre_n3d_metric.py
    (scale currently fixed at 1.0, kept for compatibility).
    """
    originnumpy = path / "poses_bounds.npy"
    video_paths = sorted(path.glob("cam*.mp4"))

    with open(originnumpy, "rb") as numpy_file:
        poses_bounds = np.load(numpy_file)
        poses = poses_bounds[:, :15].reshape(-1, 3, 5)
        llffposes = poses.copy().transpose(1, 2, 0)
        w2c_matriclist = posetow2c_matrcs(llffposes)
        assert isinstance(w2c_matriclist, list)

        cameras = []
        for i in range(len(poses)):
            cameraname = video_paths[i].stem
            m = w2c_matriclist[i]
            H, W, focal = poses[i, :, -1] / downscale

            if metric_scale:
                scale = 1.0
                c2w = np.linalg.inv(m)
                c2w[:3, 3] = c2w[:3, 3] * scale
                rt_scaled = np.linalg.inv(c2w)
                colmap_r = rt_scaled[:3, :3]
                t = rt_scaled[:3, 3]
                colmap_q = rotmat2qvec(colmap_r)
                t_out = [float(x) for x in t.tolist()]
            else:
                colmap_r = m[:3, :3]
                t_out = m[:3, 3]
                colmap_q = rotmat2qvec(colmap_r)

            cameras.append(
                {
                    "id": i + 1,
                    "filename": f"{cameraname}.png",
                    "w": W,
                    "h": H,
                    "fx": focal,
                    "fy": focal,
                    "cx": W // 2,
                    "cy": H // 2,
                    "q": colmap_q,
                    "t": t_out,
                }
            )

    write_colmap(path, cameras, offset)


def prepare_colmap_no_prior(folder, offset, extension, point_root):
    folderlist = sorted(folder.iterdir())
    savedir = point_root / f"colmap_{offset}" / "input"
    savedir.mkdir(exist_ok=True, parents=True)

    for cam_folder in folderlist:
        imagepath = cam_folder / f"{offset}.{extension}"
        imagesavepath = savedir / f"{cam_folder.name}.{extension}"
        if imagesavepath.exists():
            continue
        imagesavepath.symlink_to(imagepath.resolve())


def convert_selected_cam_matrix_to_colmapdb(
    path, offset=0, ref_frame=0, image_ext="png"
):
    """Copy ref-frame COLMAP poses/intrinsics into another frame's input.db."""
    projectfolder = path / f"colmap_{offset}"
    refprojectfolder = path / f"colmap_{ref_frame}"
    manualfolder = projectfolder / "manual"

    cameras_extrinsic_file = (
        refprojectfolder / "distorted" / "sparse" / "0" / "images.bin"
    )
    cameras_intrinsic_file = (
        refprojectfolder / "distorted" / "sparse" / "0" / "cameras.bin"
    )
    cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
    cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)

    manualfolder.mkdir(exist_ok=True)
    savetxt = manualfolder / "images.txt"
    savecamera = manualfolder / "cameras.txt"
    savepoints = manualfolder / "points3D.txt"
    imagetxtlist = []
    cameratxtlist = []

    db_file = projectfolder / "input.db"
    if db_file.exists():
        db_file.unlink()

    db = COLMAPDatabase.connect(db_file)
    db.create_tables()

    cam_extrinsics_by_name = {extr.name: extr for extr in cam_extrinsics.values()}
    videopaths = sorted((refprojectfolder / "images").glob(f"*.{image_ext}"))

    for i, videopath in enumerate(videopaths):
        filename = videopath.name
        extr = cam_extrinsics_by_name[filename]
        intr = cam_intrinsics[extr.camera_id]
        w, h, params = intr.width, intr.height, intr.params
        colmap_q = extr.qvec
        t = extr.tvec
        cam_id = str(i + 1)

        imagetxtlist.append(
            f"{cam_id} "
            + " ".join(map(str, colmap_q))
            + " "
            + " ".join(map(str, t))
            + f" {cam_id} {filename}\n"
        )
        imagetxtlist.append("\n")

        camera_id = db.add_camera(4, w, h, params)
        cameratxtlist.append(
            f"{cam_id} OPENCV {w} {h} {' '.join(params.astype(str))} \n"
        )
        db.add_image(filename, camera_id, prior_q=colmap_q, prior_t=t, image_id=cam_id)
        db.commit()
    db.close()

    savetxt.write_text("".join(imagetxtlist))
    savecamera.write_text("".join(cameratxtlist))
    savepoints.write_text("")


def _get_colmap_runner(mode: str):
    if mode == "metric":
        from thirdparty.gaussian_splatting.helper3dg_cvpr import getcolmapsinglen3d
    else:
        from thirdparty.gaussian_splatting.helper3dg import getcolmapsinglen3d
    return getcolmapsinglen3d


def run_default_or_metric(args):
    videopath = Path(args.videopath)
    startframe = args.startframe
    endframe = args.endframe
    downscale = args.downscale
    metric = args.mode == "metric"

    print(
        f"mode={args.mode} startframe={startframe} endframe={endframe} "
        f"downscale={downscale} videopath={videopath}"
    )
    if startframe >= endframe:
        raise SystemExit("start frame must smaller than end frame")
    if startframe < 0 or endframe > 300:
        raise SystemExit("frame must in range 0-300")
    if not videopath.exists():
        raise SystemExit(f"path not exist: {videopath}")

    print("start extracting frames from videos")
    videoslist = sorted(videopath.glob("*.mp4"))
    for v in tqdm.tqdm(videoslist, desc="Extract frames from videos"):
        extractframes(
            v,
            startframe=startframe,
            endframe=endframe,
            downscale=downscale,
            save_mask=bool(args.save_mask) if metric else False,
        )

    print("start preparing colmap image input")
    for offset in range(startframe, endframe):
        preparecolmapdynerf(videopath, offset)

    print("start preparing colmap database input")
    for offset in tqdm.tqdm(range(startframe, endframe), desc="convertdynerftocolmapdb"):
        convertdynerftocolmapdb(
            videopath, offset, downscale, metric_scale=metric
        )

    getcolmapsinglen3d = _get_colmap_runner(args.mode)
    for offset in range(startframe, endframe):
        getcolmapsinglen3d(videopath, offset)


def run_no_prior(args):
    image_ext = args.imageext
    videos_dir = Path(args.videopath)
    start_frame_num = args.startframe
    end_frame_num = args.endframe
    pose_ref_frame_num = args.refframe

    if image_ext not in ["png", "jpeg", "jpg"]:
        raise SystemExit("wrong extension")
    if start_frame_num >= end_frame_num:
        raise SystemExit("start frame must smaller than end frame")
    if not videos_dir.exists():
        raise SystemExit(f"path not exist: {videos_dir}")

    duration = end_frame_num - start_frame_num
    print(f"mode=no_prior extracting {duration} frames from {videos_dir}")
    for video_path in tqdm.tqdm(sorted(videos_dir.glob("*.mp4"))):
        extractframes(
            video_path,
            start_frame_num,
            end_frame_num,
            save_subdir="frames",
            ext=image_ext,
        )

    decoded_frame_root = videos_dir / "frames"
    point_root = videos_dir / "point"
    print("start preparing colmap image input")
    for offset in range(start_frame_num, end_frame_num):
        prepare_colmap_no_prior(decoded_frame_root, offset, image_ext, point_root)

    pose_ref_frame_project = point_root / f"colmap_{pose_ref_frame_num}"
    cmd = f"python thirdparty/gaussian_splatting/convert.py -s {pose_ref_frame_project}"
    exit_code = os.system(cmd)
    if exit_code != 0:
        raise SystemExit(exit_code)

    getcolmapsinglen3d = _get_colmap_runner("default")
    for frame_num in range(start_frame_num, end_frame_num):
        if frame_num == pose_ref_frame_num:
            continue
        convert_selected_cam_matrix_to_colmapdb(
            point_root, frame_num, pose_ref_frame_num, image_ext
        )
        getcolmapsinglen3d(point_root, frame_num)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="N3D preprocessing: default | metric | no_prior"
    )
    parser.add_argument(
        "--mode",
        choices=["default", "metric", "no_prior"],
        default="default",
        help="default: poses_bounds priors; metric: +masks/cvpr colmap; "
        "no_prior: SfM without poses_bounds",
    )
    parser.add_argument(
        "--videopath",
        default="",
        type=str,
        help="Dataset root containing cam*.mp4 (and poses_bounds.npy for default/metric)",
    )
    parser.add_argument("--startframe", default=0, type=int)
    parser.add_argument("--endframe", default=50, type=int)
    parser.add_argument("--downscale", default=1, type=int)
    parser.add_argument(
        "--save_mask",
        action="store_true",
        help="(metric) also write dynamic/static masks while extracting frames",
    )
    parser.add_argument(
        "--refframe",
        default=0,
        type=int,
        help="(no_prior) reference frame index for SfM poses",
    )
    parser.add_argument(
        "--imageext",
        default="png",
        type=str,
        help="(no_prior) image extension",
    )

    args = parser.parse_args()
    if not args.videopath:
        raise SystemExit("--videopath is required")

    if args.mode == "no_prior":
        run_no_prior(args)
    else:
        run_default_or_metric(args)
