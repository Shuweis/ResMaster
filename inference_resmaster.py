"""Generate an SDXL reference and a high-resolution ResMaster image."""
import argparse
import json
import math
from pathlib import Path
import time

SDXL_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
CAPTIONER_MODEL = "Lin-Chen/ShareCaptioner"
IP_ADAPTER_MODEL = "h94/IP-Adapter"
NEGATIVE_PROMPT = (
    "out of frame, lowres, text, error, cropped, worst quality, low quality, jpeg artifacts, ugly, "
    "duplicate, morbid, mutilated, extra fingers, mutated hands, poorly drawn hands, poorly drawn face, "
    "mutation, deformed, blurry, bad anatomy, bad proportions, extra limbs, cloned face, disfigured, "
    "malformed limbs, missing arms, missing legs, fused fingers, too many fingers, watermark, signature"
)


def guidance_variant_dir(ip_scale, fft_cutoff):
    ip = str(float(ip_scale or 0)).removesuffix(".0")
    cutoff = str(float(fft_cutoff or 0)).removesuffix(".0")
    return f"ip-{ip}_fft-{cutoff}"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    parser.add_argument("--line", type=int, default=1, help="1-based line in --prompt-file")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=0)
    seeds.add_argument("--seed-file", type=Path)
    parser.add_argument("--height", "--h", type=int, default=4096)
    parser.add_argument("--width", "--w", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--sampler", choices=("ddpm", "euler"), default="ddpm", help="High-resolution sampler")
    parser.add_argument("--stride", type=int, help="Patch stride in latent pixels (DDPM: 64, Euler: 96)")
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--patch-cfg-start", type=float, default=10.0)
    parser.add_argument("--patch-cfg-end", type=float, default=5.0)
    parser.add_argument("--fft-cutoff", type=float, help="Initial cutoff (DDPM: 1.0, Euler: 0.8)")
    parser.add_argument("--fft-filter", choices=("hard", "gaussian"), default="gaussian")
    parser.add_argument("--reference-latents", choices=("interpolate", "vae", "patch-vae"))
    parser.add_argument("--fft-steps", type=int, help="Euler only: apply FFT guidance for this many steps")
    parser.add_argument("--ip-scale", type=float, help="Image guidance weight (DDPM: 0.8, Euler: 0.4)")
    parser.add_argument("--ip-steps", type=int, help="Euler only: apply image guidance for this many steps")
    parser.add_argument("--ip-decay", action="store_true", help="Euler only: decay image weight with the FFT schedule")
    parser.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    parser.add_argument("--model", default=SDXL_MODEL)
    parser.add_argument("--variant", help="Optional SDXL weight variant, e.g. fp16")
    parser.add_argument("--captioner", default=CAPTIONER_MODEL)
    parser.add_argument("--no-captioner", action="store_true", help="Reuse the global prompt for every patch")
    parser.add_argument("--caption-batch-size", type=int, default=2)
    parser.add_argument("--caption-max-tokens", type=int, default=128)
    parser.add_argument("--adapter-weight", type=Path, help="Local IP-Adapter Plus SDXL ViT-H checkpoint")
    parser.add_argument("--image-encoder", help="Local directory for the matching CLIP ViT-H image encoder")
    parser.add_argument("--view-batch-size", type=int, default=4, help="DDPM patch batch size")
    parser.add_argument(
        "--guidance-variant", dest="guidance_variants", action="append", nargs=2, type=float,
        metavar=("IP_WEIGHT", "CUTOFF"), help="DDPM only: compare settings with shared conditioning and noise",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/resmaster"))
    args = parser.parse_args()

    try:
        if args.prompt_file:
            lines = args.prompt_file.read_text(encoding="utf-8").splitlines()
            if not 1 <= args.line <= len(lines):
                parser.error("--line is outside --prompt-file")
            args.prompt = lines[args.line - 1]
        args.seeds = [args.seed] if args.seed_file is None else [
            int(line) for line in args.seed_file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.prompt = args.prompt.strip()
    if not args.prompt or not args.seeds:
        parser.error("Specify a non-empty prompt and at least one seed")
    if min(args.height, args.width) <= 0 or args.height % 8 or args.width % 8:
        parser.error("Height and width must be positive multiples of 8")
    ddpm = args.sampler == "ddpm"
    if args.stride is None:
        args.stride = 64 if ddpm else 96
    if args.steps < 1 or not 1 <= args.stride <= 128:
        parser.error("Expected --steps >= 1 and 1 <= --stride <= 128")
    cfg_scales = (args.guidance_scale, args.patch_cfg_start, args.patch_cfg_end)
    if any(not math.isfinite(scale) or scale < 1 for scale in cfg_scales):
        parser.error("CFG scales must be at least 1")
    if args.guidance_scale == 1 and (args.patch_cfg_start != 1 or args.patch_cfg_end != 1):
        parser.error("With --guidance-scale 1, set both patch CFG scales to 1")
    if args.fft_cutoff is None:
        args.fft_cutoff = 1.0 if ddpm else 0.8
    if args.ip_scale is None:
        args.ip_scale = 0.8 if ddpm else 0.4
    if not 0 <= args.fft_cutoff <= 1 or not math.isfinite(args.ip_scale) or args.ip_scale < 0:
        parser.error("Expected --fft-cutoff in [0, 1] and a non-negative --ip-scale")
    if args.guidance_variants:
        if not ddpm or max(args.height, args.width) <= 1024:
            parser.error("--guidance-variant requires DDPM upsampling above 1024 pixels")
        for ip, cutoff in args.guidance_variants:
            if not math.isfinite(ip) or ip < 0 or not 0 <= cutoff <= 1:
                parser.error("Expected non-negative IP_WEIGHT and CUTOFF in [0, 1]")
        if len({tuple(variant) for variant in args.guidance_variants}) != len(args.guidance_variants):
            parser.error("Guidance variants must be distinct")
    if args.reference_latents is None:
        args.reference_latents = "patch-vae" if ddpm else "vae"
    if ddpm:
        if args.fft_filter != "gaussian" or args.reference_latents != "patch-vae":
            parser.error("DDPM uses a Gaussian FFT filter and per-patch VAE encoding")
        if args.fft_steps is not None or args.ip_steps is not None or args.ip_decay:
            parser.error("--fft-steps, --ip-steps, and --ip-decay require --sampler euler")
        if max(args.height, args.width) > 1024 and args.guidance_scale == 1:
            parser.error("DDPM upsampling requires --guidance-scale above 1")
    elif args.reference_latents == "patch-vae":
        parser.error("Per-patch reference encoding requires --sampler ddpm")
    if args.view_batch_size < 1:
        parser.error("--view-batch-size must be positive")
    if args.fft_steps is None:
        args.fft_steps = args.steps if ddpm or args.fft_cutoff else 0
    if args.ip_steps is None:
        args.ip_steps = args.steps if args.ip_scale else 0
    if not 0 <= args.fft_steps <= args.steps or not 0 <= args.ip_steps <= args.steps:
        parser.error("--fft-steps and --ip-steps must be between 0 and --steps")
    if min(args.caption_batch_size, args.caption_max_tokens) < 1:
        parser.error("Caption batch size and token limit must be positive")
    return args


def main():
    args = parse_args()
    import torch

    from pipeline_resmaster import ResMasterSDXLPipeline

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("ResMaster inference requires an accessible CUDA device.")
    device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_device(device)
    model_options = {"local_files_only": args.local_files_only}
    if args.variant:
        model_options["variant"] = args.variant
    pipe = ResMasterSDXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, use_safetensors=True, **model_options
    ).to(device)

    upscale = max(args.height, args.width) > pipe.default_sample_size * pipe.vae_scale_factor
    image_guidance = (
        any(ip_scale > 0 for ip_scale, _ in args.guidance_variants)
        if args.guidance_variants else args.ip_steps > 0 and args.ip_scale > 0
    )
    load_ip_adapter = upscale and image_guidance
    if load_ip_adapter:
        from huggingface_hub import hf_hub_download
        from ip_adapter.ip_adapter import IPAdapterPlusXL

        weight = args.adapter_weight or hf_hub_download(
            IP_ADAPTER_MODEL, "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
            local_files_only=args.local_files_only,
        )
        encoder = args.image_encoder or Path(hf_hub_download(
            IP_ADAPTER_MODEL, "models/image_encoder/config.json",
            local_files_only=args.local_files_only,
        )).parent
        if args.image_encoder is None:
            hf_hub_download(
                IP_ADAPTER_MODEL, "models/image_encoder/model.safetensors",
                local_files_only=args.local_files_only,
            )
        original_processors = dict(pipe.unet.attn_processors)
        adapter = IPAdapterPlusXL(
            pipe, str(encoder), str(weight), device=device, num_tokens=16, local_files_only=args.local_files_only,
        )
        pipe.original_attn_processors = original_processors
        pipe.ip_attn_processors = dict(pipe.unet.attn_processors)
        pipe.unet.set_attn_processor(original_processors.copy())
        pipe.adapter_clip_image_processor = adapter.clip_image_processor
        pipe.adapter_image_encoder = adapter.image_encoder.eval()
        pipe.adapter_image_proj_model = adapter.image_proj_model.eval()

    def save_run(output_dir, images, metadata, elapsed):
        output_dir.mkdir(parents=True, exist_ok=True)
        images[0].save(output_dir / "reference.png")
        if len(images) > 1:
            images[-1].save(output_dir / "resmaster.png")
        metadata = metadata | {
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": str(torch.__version__),
            "run_seconds": round(elapsed, 2),
            "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 2),
            "ip_adapter_loaded": load_ip_adapter,
            "sizes": [image.size for image in images],
        }
        (output_dir / "run.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"Saved {output_dir} ({elapsed:.1f}s, peak CUDA allocated {metadata['peak_cuda_allocated_gib']:.2f} GiB)")

    for seed in args.seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()

        def save_guidance_variant(reference, image, ip_scale, cutoff):
            nonlocal start
            torch.cuda.synchronize(device)
            metadata = vars(args) | {
                "seed": seed, "ip_scale": ip_scale, "fft_cutoff": cutoff,
                "ip_steps": args.steps if ip_scale else 0, "ip_adapter_used": ip_scale > 0,
            }
            output_dir = args.output_dir / guidance_variant_dir(ip_scale, cutoff) / f"seed-{seed}"
            save_run(output_dir, [reference, image], metadata, time.perf_counter() - start)
            start = time.perf_counter()

        images = pipe(
            args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            guidance_scale_start=args.patch_cfg_start,
            guidance_scale_end=args.patch_cfg_end,
            stride=args.stride,
            generator=generator,
            seed=seed,
            model_path=None if args.no_captioner or not upscale else args.captioner,
            caption_batch_size=args.caption_batch_size,
            caption_max_tokens=args.caption_max_tokens,
            local_files_only=args.local_files_only,
            global_r=args.fft_cutoff,
            fft_filter=args.fft_filter,
            reference_latents=args.reference_latents,
            multi_thres=args.fft_steps,
            ip_thres=args.ip_steps if load_ip_adapter else 0,
            scale=args.ip_scale,
            ip_decay=args.ip_decay,
            upsampling_sampler=args.sampler,
            guidance_variants=args.guidance_variants,
            guidance_image_callback=save_guidance_variant if args.guidance_variants else None,
            view_batch_size=args.view_batch_size,
            multi_decoder=True,
        )
        if not args.guidance_variants:
            torch.cuda.synchronize(device)
            metadata = vars(args) | {"seed": seed, "ip_adapter_used": load_ip_adapter}
            save_run(args.output_dir / f"seed-{seed}", images, metadata, time.perf_counter() - start)


if __name__ == "__main__":
    main()
