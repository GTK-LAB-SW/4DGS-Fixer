"""
Multi-GPU launcher for segmented STG training.

Layouts:
  colmap  -> {dataset_path}/colmap_{offset}
  simple  -> {dataset_path}/{offset}

After all offsets finish successfully, runs post_super.py on model_path.
"""

import argparse
import os
import sys
import time
import signal
import subprocess
import multiprocessing as mp
from datetime import datetime
from pathlib import Path
from queue import Empty

from post_super import DEFAULT_ITERATION, OFFSETS, SEGMENT_LENGTH

# Strict free-GPU thresholds (override via CLI)
DEFAULT_UTIL_FREE_THRESHOLD = 5
DEFAULT_MEM_FREE_THRESHOLD_MB = 200
POLL_SEC = 3

DEFAULT_CONFIG = {
    "colmap": "configs/n3d_lite/n3d_colmap.json",
    "simple": "configs/n3d_lite/n3d.json",
}


def sh(cmd: str) -> str:
    return subprocess.getoutput(cmd).strip()


def list_visible_gpus():
    out = sh("nvidia-smi --query-gpu=index --format=csv,noheader")
    if not out:
        return []
    parts = out.replace("\n", " ").split()
    return [int(x) for x in parts]


def gpu_is_free(gpu_id: int, util_threshold: int, mem_threshold_mb: int) -> bool:
    util = sh(
        f"nvidia-smi -i {gpu_id} --query-gpu=utilization.gpu --format=csv,noheader,nounits"
    )
    mem = sh(
        f"nvidia-smi -i {gpu_id} --query-gpu=memory.used --format=csv,noheader,nounits"
    )
    try:
        util_v = int(util)
        mem_v = int(mem)
    except ValueError:
        return False
    return (util_v < util_threshold) and (mem_v < mem_threshold_mb)


def wait_for_gpu_free(
    gpu_id: int,
    stop_event: mp.Event,
    util_threshold: int,
    mem_threshold_mb: int,
):
    while not stop_event.is_set():
        if gpu_is_free(gpu_id, util_threshold, mem_threshold_mb):
            return True
        time.sleep(POLL_SEC)
    return False


def dataset_for_offset(dataset_path: str, offset: int, layout: str) -> str:
    if layout == "colmap":
        return f"{dataset_path}/colmap_{offset}"
    if layout == "simple":
        return f"{dataset_path}/{offset}"
    raise ValueError(f"Unknown layout: {layout}")


def run_one_offset(
    offset: int,
    gpu_id: int,
    model_path: str,
    dataset_path: str,
    configpath: str,
    log_dir: str,
    layout: str,
    train_script: str,
    iterations: int,
):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MKL_THREADING_LAYER"] = "GNU"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["CUDA_LAUNCH_BLOCKING"] = "1"

    dataset = dataset_for_offset(dataset_path, offset, layout)
    model = f"{model_path}/{offset}"

    cmd = [
        sys.executable,
        train_script,
        "--eval",
        "--quiet",
        "--iterations",
        str(iterations),
        "--desicnt",
        "6",
        "--freeze",
        "1",
        "--usemvaw",
        "6",
        "--gtisint8",
        "0",
        "--densify_until_iter",
        "15000",
        "--trbfslinit",
        "0.1",
        "--duration",
        str(SEGMENT_LENGTH),
        "--scaling_lr",
        "0.003",
        "--configpath",
        configpath,
        "--model_path",
        model,
        "--source_path",
        dataset,
    ]

    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"offset_{offset}_gpu{gpu_id}.log")

    start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"[{start}] START offset={offset} gpu={gpu_id} layout={layout}\n")
        f.flush()
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)

    end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{end}] FINISH offset={offset} gpu={gpu_id}\n")


def worker_loop(
    gpu_id: int,
    task_q: mp.Queue,
    result_q: mp.Queue,
    stop_event: mp.Event,
    model_path: str,
    dataset_path: str,
    configpath: str,
    log_dir: str,
    layout: str,
    train_script: str,
    iterations: int,
    util_threshold: int,
    mem_threshold_mb: int,
):
    while not stop_event.is_set():
        try:
            offset = task_q.get(timeout=1)
        except Empty:
            continue

        if offset is None:
            return

        ok = wait_for_gpu_free(gpu_id, stop_event, util_threshold, mem_threshold_mb)
        if not ok:
            return

        print(f"[GPU {gpu_id}] Starting offset={offset}", flush=True)
        try:
            run_one_offset(
                offset,
                gpu_id,
                model_path,
                dataset_path,
                configpath,
                log_dir,
                layout,
                train_script,
                iterations,
            )
            print(f"[GPU {gpu_id}] Finished offset={offset}", flush=True)
            result_q.put(("ok", offset, gpu_id, None))
        except Exception as e:
            result_q.put(("fail", offset, gpu_id, repr(e)))
            return


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-GPU segmented STG training launcher"
    )
    parser.add_argument("model_path", type=str, help="Output model root")
    parser.add_argument("dataset_path", type=str, help="Dataset root")
    parser.add_argument(
        "configpath",
        nargs="?",
        default=None,
        help="Optional config path (defaults depend on --layout)",
    )
    parser.add_argument(
        "--layout",
        choices=["colmap", "simple"],
        required=True,
        help="Dataset folder layout",
    )
    parser.add_argument(
        "--train_script",
        type=str,
        default="train_baseline.py",
        help="Training entry script (default: train_baseline.py)",
    )
    parser.add_argument(
        "--util_threshold",
        type=int,
        default=DEFAULT_UTIL_FREE_THRESHOLD,
        help="GPU util %% below this is treated as free",
    )
    parser.add_argument(
        "--mem_threshold_mb",
        type=int,
        default=DEFAULT_MEM_FREE_THRESHOLD_MB,
        help="GPU memory used (MB) below this is treated as free",
    )
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATION)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    return args


def main():
    args = parse_args()
    model_path = args.model_path
    dataset_path = args.dataset_path
    layout = args.layout
    configpath = args.configpath or DEFAULT_CONFIG[layout]
    log_dir = os.path.join(model_path, "_logs_multi_gpu")

    mp.set_start_method("spawn", force=True)

    gpus = list_visible_gpus()
    if not gpus:
        print("No GPUs found by nvidia-smi.")
        sys.exit(1)

    free_gpus = [
        g
        for g in gpus
        if gpu_is_free(g, args.util_threshold, args.mem_threshold_mb)
    ]
    if not free_gpus:
        print("No free GPU at start! (util/mem not under threshold)")
        print("Visible GPUs:", gpus)
        sys.exit(1)

    print(
        f"Using GPUs: {free_gpus} | layout={layout} | config={configpath} | train={args.train_script}",
        flush=True,
    )

    task_q = mp.Queue()
    result_q = mp.Queue()
    stop_event = mp.Event()

    for off in OFFSETS:
        task_q.put(off)
    for _ in free_gpus:
        task_q.put(None)

    procs = []
    for gpu_id in free_gpus:
        p = mp.Process(
            target=worker_loop,
            args=(
                gpu_id,
                task_q,
                result_q,
                stop_event,
                model_path,
                dataset_path,
                configpath,
                log_dir,
                layout,
                args.train_script,
                args.iterations,
                args.util_threshold,
                args.mem_threshold_mb,
            ),
            daemon=False,
        )
        p.start()
        procs.append(p)

    def handle_sigint(sig, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    total = len(OFFSETS)
    done = 0
    failed = []

    while done < total and not stop_event.is_set():
        try:
            status, offset, gpu_id, err = result_q.get(timeout=1)
        except Empty:
            if any(p.exitcode not in (None, 0) for p in procs) or not any(p.is_alive() for p in procs):
                failed.append(("unknown", "unknown", "Worker exited without reporting all results"))
                break
            continue

        if status == "ok":
            done += 1
        else:
            failed.append((offset, gpu_id, err))
            stop_event.set()
            break

        print(f"Progress: {done}/{total}", flush=True)

    stop_event.set()
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()

    if done != total and not failed:
        sys.exit("Interrupted before all segments finished. Skipping merge.")

    if failed:
        print("\nFAILED jobs:")
        for off, gid, err in failed:
            print(f"  offset={off} gpu={gid} err={err}")
        print(f"\nLogs are in: {log_dir}")
        sys.exit(1)

    print("All jobs done! Running post_super.py ...", flush=True)
    mode = {"train.py": "enhanced", "train_baseline.py": "baseline"}.get(
        Path(args.train_script).name, "auto")
    ret = subprocess.run([sys.executable, str(Path(__file__).with_name("post_super.py")),
                          model_path, "--iteration", str(args.iterations), "--mode", mode]).returncode
    sys.exit(ret)


if __name__ == "__main__":
    main()
