"""ContentMaxx Wan 2.1. Run the same inference code locally or in a notebook."""
import json
import sys
from pathlib import Path

MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
SIZES = {"16:9": (832, 480), "9:16": (480, 832), "1:1": (624, 624), "4:5": (560, 704)}


def validate(job):
    if not isinstance(job.get("prompt"), str) or not 1 <= len(job["prompt"].strip()) <= 1200:
        raise ValueError("Enter a prompt of up to 1200 characters.")
    if job["ratio"] not in SIZES or job["frames"] not in (33, 49, 81):
        raise ValueError("Invalid dimensions or frame count.")
    if job["steps"] not in (20, 30, 50) or not 0 <= job["seed"] <= 2147483647:
        raise ValueError("Invalid quality or seed.")
    if not isinstance(job["negative"], str) or len(job["negative"]) > 500:
        raise ValueError("Invalid negative prompt.")


def generate(job, output):
    validate(job)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select an NVIDIA GPU runtime, then run again.")
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.utils import export_to_video
    width, height = SIZES[job["ratio"]]
    print("Loading Wan weights", flush=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32, use_safetensors=True)
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = WanPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=precision, use_safetensors=True)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    print("Generating frames", flush=True)
    with torch.inference_mode():
        frames = pipe(
            prompt=job["prompt"], negative_prompt=job["negative"],
            width=width, height=height, num_frames=job["frames"],
            num_inference_steps=job["steps"], guidance_scale=5.0,
            generator=torch.Generator(device="cpu").manual_seed(job["seed"]),
        ).frames[0]
    print("Encoding MP4", flush=True)
    export_to_video(frames, str(output), fps=16)
    if not Path(output).is_file() or Path(output).stat().st_size < 1024:
        raise RuntimeError("Video export failed.")


# Desktop entry
if __name__ == "__main__":
    generate(json.loads(sys.stdin.buffer.read().decode("utf-8")), sys.argv[1])
