# Solvaton Vision 1.0 · ContentMaxx

[Open the public notebook builder](https://solvaton473.github.io/ContentMaxx-Wan/)

Vision is a Wan-based workflow with optional rank-4 adapter support. The default uses the original Wan weights. Camera presets append text to the prompt.

[Open the training lab](https://colab.research.google.com/github/solvaton473/ContentMaxx-Wan/blob/main/Vision-Lab.ipynb) to test a single licensed MP4 on a GPU. Run all, choose the file, describe it and save the resulting safetensors locally. Select the adapter option in the builder and upload the weights when prompted in Colab. Avoid posting executed notebooks, video or weights to public repositories.

The lab freezes Wan and fits a residual on the final self-attention value projection at a fixed noise level for six steps. It samples nine frames at 256 × 144. A changed prediction after reloading verifies the adapter path. This cannot demonstrate scene accuracy, model quality or generalization. The adapter format is specific to this runner.

Describe a shot, choose its aspect ratio and length, then download a notebook. The builder runs in your browser. No ContentMaxx account, API token, OpenAI credits or Runway credits are required.

1. Upload the notebook to [Google Colab](https://colab.research.google.com/) or a compatible Jupyter environment with CUDA PyTorch.
2. Choose a free NVIDIA GPU runtime if available and run all cells. The first run downloads several GB from Hugging Face. Google or another notebook host receives the notebook contents, including the prompt. Free resources are limited. Avoid selecting paid runtimes if you want zero charges.
3. Save the resulting silent MP4 and import it into your editor. The framing illustration is a guide, not a generated sample.

[Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) is an Apache-2.0 model. This repository supplies the interface and inference code. It does not redistribute weights. Quality depends on the prompt, seed and inference steps. Expect occasional motion artifacts.

To run the builder locally, serve this directory with `python -m http.server 8000 --bind 127.0.0.1` and open http://127.0.0.1:8000. GitHub Pages hosts the public interface. Model computation takes place on the GPU you select.
