import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

import post_super


class Segments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def create_segments(self, enhanced=False, iteration=30000):
        for index, offset in enumerate(post_super.OFFSETS):
            folder = self.root / str(offset)
            n = index + 1
            for kind in ("gt", "renders"):
                images = folder / "test" / f"ours_{iteration}" / kind
                images.mkdir(parents=True)
                for i in range(n):
                    Image.new("RGB", (2, 2), (offset, i, 0)).save(images / f"{i}.png")
            fields = ["x", "y", "z", "trbf_center", "trbf_scale", "omega_0", "omega_1", "opacity"]
            points = np.zeros(100, dtype=[(key, "f4") for key in fields])
            for axis in "xyz":
                points[axis] = np.arange(100)
            points["opacity"] = offset
            directory = folder / "point_cloud" / f"iteration_{iteration}"
            directory.mkdir(parents=True)
            PlyData([PlyElement.describe(points, "vertex")]).write(str(directory / "point_cloud.ply"))
            metrics = dict(SSIM=.8, PSNR=float(n), LPIPS=.1, times=None, ssimsv2=float("nan"))
            suffix = "runtimeresults"
            if enhanced:
                metrics.update(split="test", iteration=iteration, num_views=n)
                suffix = "test_runtimeresults"
                (folder / f"{iteration}_train_test_average_metrics.json").write_text(
                    json.dumps({"test": metrics, "train": {"PSNR": 999}}))
                if index == 0:
                    continue
            (folder / f"{iteration}_{suffix}.json").write_text(
                json.dumps({"old/model/location": {str(iteration): metrics}}))

    def test_baseline_and_point_metadata(self):
        self.create_segments()
        summary = post_super.combine(self.root)
        self.assertAlmostEqual(summary["PSNR"], 91 / 21)
        self.assertEqual(summary["num_views"], 21)
        self.assertNotIn("ssimsv2", summary)
        self.assertNotIn("times", summary)
        cloud = PlyData.read(str(self.root / "point_cloud90.ply"))
        self.assertIn("n_short_sequence 6", cloud.comments)
        self.assertEqual(set(cloud["vertex"]["omega_0"]), set(range(1, 8)))
        self.assertEqual(set(cloud["vertex"]["opacity"][cloud["vertex"]["omega_1"] == 7]), {250})
        for kind in ("renders", "gt"):
            images = self.root / "test/ours_30000" / kind
            self.assertEqual(len(list(images.glob("*.png"))), 21)
            with Image.open(images / "250_0.png") as im:
                self.assertEqual(im.getpixel((0, 0)), (250, 0, 0))

    def test_enhanced_fallback_and_custom_iteration(self):
        self.create_segments(True, 12345)
        result = post_super.combine(self.root, 12345, "enhanced")
        self.assertAlmostEqual(result["PSNR"], 91 / 21)
        self.assertEqual(result, post_super.combine(self.root, 12345))

    def test_missing_segment_no_partial_results(self):
        self.create_segments()
        (self.root / "250/point_cloud/iteration_30000/point_cloud.ply").unlink()
        with self.assertRaises(FileNotFoundError):
            post_super.combine(self.root)
        self.assertFalse((self.root / "test").exists())
        self.assertFalse((self.root / "30000_runtimeresults.json").exists())

    def test_unmatched_pairs(self):
        self.create_segments()
        (self.root / "50/test/ours_30000/gt/0.png").unlink()
        with self.assertRaisesRegex(ValueError, "unmatched"):
            post_super.combine(self.root)

    def test_worker_error_never_runs_merge(self):
        result = self.launch("import sys\nsys.exit(3)")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("All jobs done", result.stdout)

    def launch(self, code):
        gpu = self.root / "nvidia-smi"
        gpu.write_text("#!/bin/sh\necho 0\n")
        gpu.chmod(0o755)
        script = self.root / "train.py"
        script.write_text(code)
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        return subprocess.run([sys.executable, "parallel_train.py", str(self.root), "data",
                               "--layout", "simple", "--train_script", str(script),
                               "--iterations", "12345"], env=env, timeout=45,
                              capture_output=True, text=True)

    def test_launcher_passes_config_and_iteration(self):
        self.create_segments(True, 12345)
        result = self.launch("""
import sys
assert sys.argv[sys.argv.index('--iterations') + 1] == '12345'
assert sys.argv[sys.argv.index('--configpath') + 1].endswith('n3d.json')
""")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertTrue((self.root / "12345_runtimeresults.json").is_file())


if __name__ == "__main__":
    unittest.main()
