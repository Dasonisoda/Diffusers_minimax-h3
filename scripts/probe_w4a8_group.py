"""Opt-in, offline base W4A8 streaming benchmark; no model downloads/deletions.

Install the optional kernel without replacing the existing environment:
venv/bin/python -m pip install --no-deps --target experiments/w4a8_deps comfy-kitchen==0.2.37
PYTHONPATH=experiments/w4a8_deps CUDA_VISIBLE_DEVICES=0 venv/bin/python scripts/probe_w4a8_group.py --limit-gb 5.5
Defaults deliberately disable leanblock: its AdaLN implementation is not pruned-aware.
All size measurements use decimal GB. The CUDA allocator cap is not a physical GPU cap.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-gb", type=float, default=5.5)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--vae-path", type=Path, help="Optional compact video VAE directory")
    parser.add_argument("--host", choices=("pinned", "file"), default="pinned",
                        help="where the transformer blocks live: pinned host RAM (default) or streamed from the "
                             "safetensors cache (H3_GROUP_STREAM_HOST=file; converts the .pt cache once)")
    parser.add_argument("--ring", type=int, default=3, help="staging buffers for --host file (H3_GROUP_STREAM_RING)")
    parser.add_argument("--mode", choices=("t2va", "ref2va"), default="t2va",
                        help="t2va (base transformer) or ref2va (transformer_ref: image + audio reference, lip-sync)")
    parser.add_argument("--ref-image", type=Path, default=Path("outputs/w4a8_ref_inputs/person.png"))
    parser.add_argument("--ref-audio", type=Path, default=Path("outputs/w4a8_ref_inputs/vocal_5s.wav"))
    parser.add_argument("--profile", default=None,
                        help="H3_PROFILE の級だけで走らせる(例 lite)。指定すると、この試験の個別設定は入れない(級が正しいかの確認用)")
    parser.add_argument("--prequant-dir", type=Path, default=None,
                        help="H3_TRANSFORMER_PREQUANT_DIR (W4A8 caches to test, e.g. ones converted from Kijai's files). "
                             "vae_decoder_fp16 is symlinked from models/prequant when missing there.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    settings = {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "H3_PROFILE": "off",
        "H3_W4A8_GROUP_EXPERIMENT": "1", "H3_PRUNED": "1",
        "H3_PRUNED_QUANT": "ck-w4a8", "H3_TRANSFORMER_QUANT": "ck-w4a8",
        "H3_LOWVRAM": "group", "H3_GROUP_STREAM": "own",
        "H3_GROUP_STREAM_HOST": args.host, "H3_GROUP_STREAM_RING": str(args.ring), "H3_GROUP_STREAM_UNITS": "block",
        "H3_GROUP_STREAM_REFINER": "1", "H3_LEAN_BLOCK": "0", "H3_FF_CHUNK": "1024",
        "H3_ATTN_BACKEND": "default", "H3_CACHE": "none", "H3_TURBO_LORA": "1",
        # base は従来どおり fl2v 4step(runner の既定と同じ)、ref2va は ref2v 4step(run.sh の既定は 8step 版)
        "H3_TURBO_LORA_FILE_BASE": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
        "H3_TURBO_LORA_FILE": "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
        "H3_TE_PROJ": "NicoLab28/ClipProj-MiniMax-H3",
        "H3_TE_STREAM": "1", "H3_TE_DIET": "1", "H3_VIDEO_VAE_FP16": "1",
        "H3_GROUP_STREAM_VAE": "1", "H3_VAE_DECODER_RESIDENT": "0",
        "H3_VRAM_LIMIT_GB": str(args.limit_gb), "H3_TE_DEVICE": "", "H3_DECODE_DEVICE": "",
        "H3_KEEP_TRANSFORMER": "0", "H3_KEEP_REF2VA": "0",
    }
    if args.profile:
        settings = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "H3_PROFILE": args.profile,
                    "H3_ATTN_BACKEND": "default", "H3_CACHE": "none", "H3_VRAM_LIMIT_GB": str(args.limit_gb),
                    "H3_KEEP_TRANSFORMER": "0", "H3_KEEP_REF2VA": "0"}
    if args.vae_path:
        settings["H3_VIDEO_VAE_DIR"] = str(args.vae_path.resolve(strict=True))      # fp16 の写しなら fp16 のまま読まれる
    if args.prequant_dir:
        pq = args.prequant_dir.resolve()
        default_vae = root / "models" / "prequant" / "vae_decoder_fp16"
        if not (pq / "vae_decoder_fp16").exists() and default_vae.is_dir():
            (pq / "vae_decoder_fp16").symlink_to(default_vae)
        settings["H3_TRANSFORMER_PREQUANT_DIR"] = str(pq)
    for key in list(os.environ):
        if key.startswith("H3_"):
            del os.environ[key]
    os.environ.update(settings)
    out = root / "outputs" / (("w4a8_group_" if args.mode == "t2va" else "w4a8_ref_") + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")])
    report = {"settings": settings, "arguments": vars(args), "pid": os.getpid(), "output_dir": str(out)}
    print("PROBE_OUTPUT=" + str(out), flush=True)
    stop = threading.Event()

    def monitor():
        import psutil
        proc = psutil.Process()
        with (out / "memory.jsonl").open("w") as f:
            while not stop.is_set():
                sample = {"time": time.time(), "rss_gb": proc.memory_info().rss / 1e9}
                report["peak_rss_gb"] = max(report.get("peak_rss_gb", 0), sample["rss_gb"])
                try:
                    # RSS はファイルの mmap(ページキャッシュ、回収できる)も数える。匿名メモリ(回収できない分)を別に見る
                    with open("/proc/self/status") as st:
                        anon = next(int(line.split()[1]) * 1024 / 1e9 for line in st if line.startswith("RssAnon:"))
                    sample["anon_gb"] = anon
                    report["peak_anon_gb"] = max(report.get("peak_anon_gb", 0), anon)
                except (OSError, StopIteration):
                    pass
                try:
                    rows = subprocess.check_output([
                        "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"
                    ], text=True, timeout=5).splitlines()
                    sample["process_gpu_gb"] = sum(float(row.split(",")[1]) * 2**20 / 1e9
                        for row in rows if row.split(",")[0].strip() == str(os.getpid()))
                    report["peak_process_gpu_gb"] = max(report.get("peak_process_gpu_gb", 0), sample["process_gpu_gb"])
                except Exception as exc:
                    sample["monitor_error"] = str(exc)
                f.write(json.dumps(sample) + "\n")
                f.flush()
                stop.wait(0.5)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    start = time.monotonic()
    try:
        import torch
        from importlib.metadata import version
        report["versions"] = {name: version(name) for name in
            ("torch", "diffusers", "transformers", "comfy-kitchen", "bitsandbytes")}
        reset_peak = torch.cuda.reset_peak_memory_stats

        def capture_peak(device=None):
            # runner resets per-phase counters; preserve the full-process maximum.
            for label, fn in (("allocated", torch.cuda.max_memory_allocated),
                              ("reserved", torch.cuda.max_memory_reserved)):
                key = "peak_torch_" + label + "_gb"
                report[key] = max(report.get(key, 0), fn(device) / 1e9)

        def reset_preserving_peak(device=None):
            capture_peak(device)
            reset_peak(device)

        torch.cuda.reset_peak_memory_stats = reset_preserving_peak
        from huggingface_hub import hf_hub_download
        from core import runner as engine
        # Some diffusers shard loaders still request Hub metadata in offline mode
        # unless passed a local directory. Resolve the already-cached snapshot only.
        engine.MODEL_ID = str(Path(hf_hub_download(
            engine.MODEL_ID, "modular_model_index.json", local_files_only=True)).parent)
        report["gpu"] = torch.cuda.get_device_name()
        runner = engine.MiniMaxH3Runner(out)
        runner._ensure_pipe_shell()
        for spec in runner._pipe._component_specs.values():
            if spec.pretrained_model_name_or_path == "MiniMaxAI/MiniMax-H3":
                spec.pretrained_model_name_or_path = engine.MODEL_ID
        with torch.inference_mode():
            if args.mode == "ref2va":
                from diffusers.modular_pipelines.minimax_h3.references import (
                    MiniMaxH3AudioReference, MiniMaxH3ImageReference)
                from PIL import Image

                refs = [MiniMaxH3ImageReference(image=Image.open(root / args.ref_image).convert("RGB")),
                        MiniMaxH3AudioReference.from_file(root / args.ref_audio)]
                report["result"] = runner.generate_ref2va(
                    prompt="The person from <Picture 1> stands in a bright studio facing the camera and sings along to the "
                           "audio, mouth movements matching the vocal, natural head motion, steady medium shot.",
                    references=refs, height=args.size, width=args.size, seconds=5.0,
                    num_inference_steps=args.steps, seed=42, turbo=True, cache="none", attn="default")
            else:
                report["result"] = runner.generate(
                    prompt="A red fox walks slowly through a snowy pine forest at dawn. Soft golden sunlight, cinematic natural motion. Birds chirping and footsteps in snow.",
                    height=args.size, width=args.size, seconds=5, num_inference_steps=args.steps,
                    seed=42, turbo=True, cache="none", attn="default")
        report["success"] = True
    except Exception:
        report["success"] = False
        report["error"] = traceback.format_exc()
        logging.exception("W4A8 streaming probe failed")
    finally:
        report["elapsed_seconds"] = time.monotonic() - start
        if "torch" in locals() and torch.cuda.is_initialized():
            capture_peak()
        stop.set()
        worker.join(timeout=6)
        (out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
