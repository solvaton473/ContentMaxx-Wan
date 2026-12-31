"""ContentMaxx Wan 2.1. Run the same inference code locally or in a notebook."""
import json
import sys
from pathlib import Path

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


import gc, torch
from diffusers import WanPipeline, AutoencoderKLWan
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, UMT5EncoderModel
MODEL = 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers'

def release():
    gc.collect()
    torch.cuda.empty_cache()

@torch.inference_mode()
def encode(texts):
    print('Stage 1: encoding the prompts on GPU', flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, subfolder='tokenizer')
    enc = UMT5EncoderModel.from_pretrained(MODEL, subfolder='text_encoder', torch_dtype=torch.float16, device_map={'': 'cuda:0'}, use_safetensors=True).eval()
    batch = tok(texts, padding='max_length', max_length=226, truncation=True, return_tensors='pt').to('cuda')
    hidden = enc(**batch).last_hidden_state
    hidden = hidden.masked_fill(batch.attention_mask.unsqueeze(-1)==0, 0)
    assert torch.isfinite(hidden).all(), 'Invalid text embeddings'
    return hidden.cpu()

def attach_vision(net, weights=None):
    # Rank 4 residual on the last self-attention value projection.
    layer = net.blocks[-1].attn1.to_v
    a = torch.nn.Parameter(torch.randn(4,layer.in_features,device='cuda')*0.02)
    b = torch.nn.Parameter(torch.zeros(layer.out_features,4,device='cuda'))
    if weights is not None:
        assert set(weights)=={'a','b'}
        for key, param in [('a',a),('b',b)]:
            if weights[key].shape != param.shape or not torch.isfinite(weights[key]).all():
                raise ValueError('Invalid Vision adapter')
            with torch.no_grad(): param.copy_(weights[key])
    def residual(module, args, out):
        delta = (args[0].float() @ a.T) @ b.T
        return out + delta.to(out.dtype)
    return a,b,layer.register_forward_hook(residual)

@torch.inference_mode()
def generate(job, output, adapter=None):
    validate(job)
    width, height = SIZES[job['ratio']]
    if job.get('adapter') and adapter is None:
        raise ValueError("Select a Vision 1.0 adapter in Colab first.")
    release()
    hidden = encode([job['prompt'], job['negative']])
    release()
    print('Stage 2: loading the video model', flush=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder='vae', torch_dtype=torch.float32, use_safetensors=True)
    vae.enable_tiling()
    pipe = WanPipeline.from_pretrained(MODEL, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.float16, use_safetensors=True)
    pipe.to('cuda')
    if adapter is not None:
        attach_vision(pipe.transformer, adapter)
        print('Solvaton Vision 1.0 • private adapter active')
    else:
        print('Wan 2.1 • base weights')
    print('Generating frames', flush=True)
    frames = pipe(prompt_embeds=hidden[:1].cuda(), negative_prompt_embeds=hidden[1:].cuda(), height=height, width=width, num_frames=job['frames'], num_inference_steps=job['steps'], guidance_scale=5.0, generator=torch.Generator(device='cpu').manual_seed(job['seed'])).frames[0]
    print('Encoding MP4', flush=True)
    export_to_video(frames[:job['frames']-1], output, fps=16)
    import imageio.v2 as iio
    with iio.get_reader(str(output)) as reader:
        if reader.count_frames()!=job['frames']-1 or reader.get_meta_data()['fps']!=16:
            raise RuntimeError("Unexpected MP4 duration")
    print("Verified", (job['frames']-1)/16, "seconds")


# Desktop entry
if __name__ == "__main__":
    generate(json.loads(sys.stdin.buffer.read().decode("utf-8")), sys.argv[1])
