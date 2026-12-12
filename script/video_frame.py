"""Extract frames from mp4 videos with FFmpeg CUDA hwaccel."""

import argparse
import subprocess
from pathlib import Path

import tqdm


def extract_frames_ffmpeg_gpu(
    videopath: Path, startframe=0, endframe=300, save_subdir="", ext="png"
):
    output_dir = videopath.parent / save_subdir / videopath.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(videopath),
        "-vf",
        f"select='between(n,{startframe},{endframe-1})',setpts=PTS-STARTPTS",
        "-vsync",
        "0",
        "-frame_pts",
        "1",
        f"{output_dir}/%d.{ext}",
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description="Extract frames from mp4 videos")
    parser.add_argument(
        "--videopath",
        required=True,
        type=str,
        help="Directory containing *.mp4 files",
    )
    parser.add_argument("--startframe", default=0, type=int)
    parser.add_argument("--endframe", default=50, type=int)
    parser.add_argument("--downscale", default=1, type=int, help="Reserved (ignored)")
    args = parser.parse_args()

    videopath = Path(args.videopath)
    if args.startframe >= args.endframe:
        raise SystemExit("startframe must be smaller than endframe")
    if not videopath.exists():
        raise SystemExit(f"path not exist: {videopath}")

    print("start extracting frames using FFmpeg GPU acceleration")
    videoslist = sorted(videopath.glob("*.mp4"))
    for v in tqdm.tqdm(videoslist, desc="Extract frames"):
        extract_frames_ffmpeg_gpu(
            v, startframe=args.startframe, endframe=args.endframe
        )
    print("Done")


if __name__ == "__main__":
    main()
