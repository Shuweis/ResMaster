<!-- # ResMaster -->

<div align="center">
  <img src="assets/ResMaster_logo.png"  width=600>
</div>

### <div align="center">🚀 ResMaster: Mastering High-Resolution Image Generation via Structural and Fine-Grained Guidance</div> 


<p align="center">
  <a href="https://scholar.google.com/citations?user=2ZAstoQAAAAJ&hl=en">Shuwei Shi</a><sup>1</sup>,
  <a href="https://fenglinglwb.github.io/">Wenbo Li</a><sup>2</sup>, 
  <a href="https://julianjuaner.github.io/">Yuechen Zhang</a><sup>2</sup>, 
  <a href="https://github.com/hejingwenhejingwen">Jingwen He</a><sup>2</sup>, 
  <a href="https://scholar.google.com/citations?user=BwdpTiQAAAAJ&hl=zh-CN&oi=ao" target="_blank">Biao Gong</a><sup>3</sup>, 
  <a href="https://scholar.google.com/citations?user=JD-5DKcAAAAJ&hl=zh-CN&oi=ao">Yinqiang Zheng‡</a><sup>1</sup>
  <br><br>
  <sup>1</sup>The University of Tokyo<br>
  <sup>2</sup>The Chinese University of Hong Kong<br>
  <sup>3</sup>Ant Group<br>
  <sup>‡</sup><a href="mailto:yqzheng@ai.u-tokyo.ac.jp">Corresponding author</a></span>
</p>



<br>

<div align="center">
  <a href="https://shuweis.github.io/ResMaster/"><img src="https://img.shields.io/static/v1?label=Project%20Page&message=Github&color=blue&logo=github-pages"></a> &ensp;
  <a href="https://arxiv.org/abs/2406.16476"><img src="https://img.shields.io/static/v1?label=Paper&message=Arxiv&color=red&logo=arxiv"></a> &ensp;

</div>

<div align="center">
  <img src="assets/teaser_v5_small.png" width="900" ></img>
  <br>
</div>
<br>


## 🎏 Abstract
Diffusion models excel at producing high-quality images; however, scaling to higher resolutions, such as 4K, often results in over-smoothed content, structural distortions, and repetitive patterns. To this end, we introduce ResMaster, a novel, training-free method that empowers resolution-limited diffusion models to generate high-quality images beyond resolution restrictions. Specifically, ResMaster leverages a low-resolution reference image created by a pre-trained diffusion model to provide structural and fine-grained guidance for crafting high-resolution images on a patch-by-patch basis. To ensure a coherent global structure,ResMaster meticulously aligns the low-frequency components of high-resolution patches with the low-resolution reference at each denoising step. For fine-grained guidance, tailored image prompts based on the low-resolution reference and enriched textual prompts produced by a vision-language model are incorporated. This approach could significantly mitigate local pattern distortions and improve detail refinement. Extensive experiments validate that ResMaster sets a new benchmark for high-resolution image generation and demonstrates promising efficiency.
## 💻 Overview
<div align="center">
  <img src="assets/resmaster_framework.png" width="800" alt="ResMaster framework with structural and fine-grained guidance">
  <br>
  <sub>Figure 3 from the <a href="https://ojs.aaai.org/index.php/AAAI/article/download/32739/34894#page=3">AAAI 2025 publication</a>.</sub>
  <br>
</div>
<br>

ResMaster employs Structural and Fine-Grained Guidance to ensure structural integrity and enhance detail generation. Specifically, ResMaster implements low-frequency component swapping using the low-resolution image generated at each sampling step to maintain global structural coherence in higher-resolution outputs. Additionally, to mitigate repetitive patterns and increase detail accuracy, we employ localized fine-grained guidance using condensed image prompts and enriched textual descriptions. The image prompts, derived from the generated low-resolution counterparts, contain critical semantic and structural information. Simultaneously, the detailed textual prompts produced by a pre-trained visionlanguage model (VLM) contribute to image generation on more complex and accurate patterns.

## Installation

Use Python 3.10 and a CUDA GPU. Install the dependencies from the repository root. PyTorch and torchvision need matching CUDA builds.

```bash
python -m pip install -r requirements.txt
```

## Inference

```bash
python inference_resmaster.py \
  --prompt "A quiet library with tall bookshelves and a reader by the window" \
  --seed 17 --output-dir results/library
```

This generates a 4096 × 4096 image. The run saves `reference.png`, `resmaster.png`, and `run.json` under `results/library/seed-17/`. Set `--height 2048 --width 2048` for 2K. For a quick reference-only check, use `--height 512 --width 512 --steps 4`.

Run `python inference_resmaster.py --help` for the full list of settings, including `--ip-scale` for image guidance and `--fft-cutoff` for the initial structural-guidance cutoff.

The first run downloads the weights and model code it needs. Use `--local-files-only` after the files are cached. ShareCaptioner also uses `eva_vit_g.pth` in the Torch Hub checkpoint cache. [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) · [IP-Adapter Plus SDXL ViT-H](https://huggingface.co/h94/IP-Adapter/tree/main/sdxl_models) · [ShareCaptioner](https://huggingface.co/Lin-Chen/ShareCaptioner)

## 🌰 More Examples
<div align="center">
  <img src="assets/appendix_qual.png" width="800" ></img>
  <br>
</div>
<br>

## 🔥 Update

- 2024.6.25 - 🛳️ This repo is released.

## 🎓 Citation

```
@misc{shi2024resmaster,
  title={ResMaster: Mastering High-Resolution Image Generation via Structural and Fine-Grained Guidance},
  author={Shuwei Shi, Wenbo Li, Yuechen Zhang, Jingwen He, Biao Gong, Yinqiang Zheng},
  year={2024},
  eprint={2406.16476},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```
