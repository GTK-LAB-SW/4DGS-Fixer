"""Combine held-out renders, metrics and Lite PLYs for a segmented N3D run."""

import argparse
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData, PlyElement

SEGMENT_LENGTH = 50
OFFSETS = tuple(range(0, 300, SEGMENT_LENGTH))
DEFAULT_ITERATION = 30_000
REQUIRED = ("PSNR", "SSIM", "LPIPS")
OPTIONAL = ("LPIPSVGG", "SSIMGAMA", "PSNRGAMA", "LPIPSGAMA", "LPIPSVGGGAMA", "ssimsv2", "times")


def read_metrics(folder, iteration, mode):
    baseline = folder / f"{iteration}_runtimeresults.json"
    enhanced = folder / f"{iteration}_test_runtimeresults.json"
    overall = folder / f"{iteration}_train_test_average_metrics.json"
    if mode == "auto":
        if baseline.exists() and (enhanced.exists() or overall.exists()):
            raise ValueError(f"Ambiguous metrics in {folder}. Specify --mode.")
        mode = "baseline" if baseline.exists() else "enhanced"
    if mode == "enhanced" and not enhanced.exists() and overall.exists():
        metrics = json.loads(overall.read_text())["test"]
    else:
        path = baseline if mode == "baseline" else enhanced
        data = json.loads(path.read_text())
        if len(data) != 1:
            raise ValueError(f"Expected one model in {path}")
        metrics = next(iter(data.values()))[str(iteration)]
    if metrics.get("split", "test") != "test" or metrics.get("iteration", iteration) != iteration:
        raise ValueError(f"Unexpected split or iteration in {folder}")
    for key in REQUIRED:
        if not valid_number(metrics.get(key)):
            raise ValueError(f"Invalid {key} in {folder}")
    return mode, metrics


def valid_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def merge_points(paths, destination):
    """Keep each segment's foreground and a single background from the last.

    The original segmented viewer reads one-based slice IDs from the omega
    channels, with the final ID reserved for the common background.
    """
    def read(path):
        cloud = PlyData.read(str(path))
        vertices = cloud["vertex"].data
        if not len(vertices):
            raise ValueError(f"Empty point cloud in {path}")
        for comment in cloud.comments:
            if comment.startswith("short_sequence_length ") and int(comment.split()[-1]) != SEGMENT_LENGTH:
                raise ValueError(f"Unexpected segment length in {path}")
        return vertices

    last = read(paths[-1])
    omega = [k for k in last.dtype.names if k.startswith("omega_")]
    if not omega or not {"x", "y", "z", "trbf_center", "trbf_scale"}.issubset(last.dtype.names):
        raise ValueError(f"Expected a Lite Gaussian checkpoint in {paths[-1]}")
    bounds = {k: np.quantile(last[k], q) for k, q in
              (("x", (.01, .95)), ("y", (.05, .90)), ("z", (.05, .98)))}
    slices = []
    for index, path in enumerate(paths, 1):
        points = last if path == paths[-1] else read(path)
        if points.dtype != last.dtype:
            raise ValueError(f"Incompatible PLY fields in {path}")
        inside = np.ones(len(points), dtype=bool)
        for key, (low, high) in bounds.items():
            if not np.isfinite(points[key]).all():
                raise ValueError(f"Invalid coordinates in {path}")
            inside &= (points[key] > low) & (points[key] < high)
        if not inside.any():
            raise ValueError(f"No foreground points in {path}. Check scene alignment.")
        slices.append(points[inside])
        if index == len(paths):
            slices.append(points[~inside])
    for index, points in enumerate(slices, 1):
        for key in omega:
            points[key] = index
    element = PlyElement.describe(np.concatenate(slices), "vertex")
    PlyData([element], byte_order="<", comments=[
        f"n_short_sequence {len(paths)}",
        f"short_sequence_length {SEGMENT_LENGTH}",
        "window_distance 5.0",
    ]).write(str(destination))


def combine(root, iteration=DEFAULT_ITERATION, mode="auto"):
    root = Path(root)
    images = {}
    rows = []
    clouds = []
    relative = Path("test") / f"ours_{iteration}"
    for offset in OFFSETS:
        segment = root / str(offset)
        actual, metrics = read_metrics(segment, iteration, mode)
        if rows and actual != rows[0][0]:
            raise ValueError(f"Mixed training modes at {segment}")
        folder = segment / relative
        names = {p.name for p in (folder / "renders").glob("*.png")}
        if not names or names != {p.name for p in (folder / "gt").glob("*.png")}:
            raise ValueError(f"Missing or unmatched test pairs in {folder}")
        if metrics.get("num_views", len(names)) != len(names):
            raise ValueError(f"View count mismatch in {folder}")
        rows.append((actual, metrics, len(names)))
        for name in names:
            images[f"{offset:03d}_{name}"] = (folder, name)
        clouds.append(segment / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply")

    summary = {"split": "test", "num_views": len(images), "iteration": iteration}
    for key in REQUIRED + OPTIONAL:
        if all(valid_number(m.get(key)) for _, m, _ in rows):
            summary[key] = sum(m[key] * count for _, m, count in rows) / len(images)

    # Validate all inputs before publishing any output. Never silently mix runs.
    for kind in ("renders", "gt"):
        stale = {p.name for p in (root / relative / kind).glob("*.png")} - images.keys()
        if stale:
            raise ValueError(f"Move stale PNGs out of {root / relative / kind} before merging")
    with TemporaryDirectory(dir=root) as scratch:
        staging = Path(scratch)
        merge_points(clouds, staging / "point_cloud90.ply")
        for kind in ("renders", "gt"):
            dest = staging / relative / kind
            dest.mkdir(parents=True)
            for target, (folder, name) in images.items():
                shutil.copyfile(folder / kind / name, dest / target)
        output = staging / f"{iteration}_runtimeresults.json"
        output.write_text(json.dumps({str(root): {str(iteration): summary}},
                                     indent=2, allow_nan=False) + "\n")
        for item in staging.rglob("*"):
            if item.is_file() and item != output:
                target = root / item.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                item.replace(target)
        output.replace(root / output.name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--iteration", type=int, default=DEFAULT_ITERATION)
    parser.add_argument("--mode", choices=("auto", "baseline", "enhanced"), default="auto")
    args = parser.parse_args()
    print(json.dumps(combine(args.model_path, args.iteration, args.mode), indent=2))
