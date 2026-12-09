"""Patch-wise DDPM sampling with frequency-domain structural guidance."""
from collections import defaultdict
import math

import torch
from diffusers import DDPMScheduler
from diffusers.utils.torch_utils import randn_tensor


def encode_reference_patches(pipe, patches, device):
    print(f"### VAE encoding {len(patches)} reference patches independently ###", flush=True)
    dtype = pipe.vae.dtype
    pipe.vae.to(device=device, dtype=torch.float32)
    try:
        spectra = []
        for patch in patches:
            pixels = pipe.image_processor.preprocess(patch).to(device=device, dtype=torch.float32)
            latent = pipe.vae.encode(pixels).latent_dist.mode() * pipe.vae.config.scaling_factor
            spectra.append(torch.fft.fft2(latent))
        return torch.cat(spectra)
    finally:
        pipe.vae.to(dtype=dtype)


def coefficients(scheduler, device):
    times = scheduler.timesteps.tolist()
    alphas = scheduler.alphas_cumprod.tolist()
    result = []
    for i, timestep in enumerate(times):
        alpha = alphas[timestep]
        previous = alphas[times[i + 1]] if i + 1 < len(times) else 1.0
        beta = 1 - alpha / previous
        x0_weight = math.sqrt(previous) * beta / (1 - alpha)
        xt_weight = math.sqrt(alpha / previous) * (1 - previous) / (1 - alpha)
        noise_weight = math.sqrt(beta * (1 - previous) / (1 - alpha))
        result.append((math.sqrt(alpha), math.sqrt(1 - alpha), x0_weight, xt_weight, noise_weight))
    return torch.tensor(result, device=device, dtype=torch.float32)


def denoise_patches(
    pipe, latent_shape, views, reference_spectra, conditioning, text_prompts, time_ids,
    steps, cutoff, image_weight, cfg_start, cfg_end, generator, view_batch_size,
):
    """Apply equations 3–7 on fixed windows and average the overlapping updates."""
    device = time_ids.device
    dtype = time_ids.dtype
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", clip_sample=False)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("DDPM upsampling requires an epsilon-prediction SDXL checkpoint.")
    scheduler.set_timesteps(steps, device=device)
    posterior = coefficients(scheduler, device)

    latents = randn_tensor(latent_shape, generator=generator, device=device, dtype=dtype)
    slices = [(slice(None), slice(None), slice(h0, h1), slice(w0, w1)) for h0, h1, w0, w1 in views]
    count = torch.zeros_like(latents, dtype=torch.float32)
    lengths = defaultdict(list)
    for index, (embeds, patch_slice) in enumerate(zip(conditioning, slices)):
        count[patch_slice] += 1
        lengths[embeds.shape[1]].append(index)
    if count.min().item() == 0:
        raise ValueError("Patch windows leave gaps in the latent.")

    batches = []
    for indices in lengths.values():
        for offset in range(0, len(indices), view_batch_size):
            indices_batch = indices[offset:offset + view_batch_size]
            batch_slices = [slices[j] for j in indices_batch]
            ids = []
            for j in indices_batch:
                patch_ids = time_ids.clone()
                patch_ids[:, 2] = views[j][0] * pipe.vae_scale_factor
                patch_ids[:, 3] = views[j][2] * pipe.vae_scale_factor
                ids.append(patch_ids)
            batches.append((
                batch_slices, reference_spectra[indices_batch],
                torch.cat([conditioning[j] for j in indices_batch]),
                torch.cat([text_prompts[j][1] for j in indices_batch]),
                torch.cat(ids),
            ))

    h, w = reference_spectra.shape[-2:]
    row = torch.fft.fftfreq(h, device=device) * 2
    col = torch.fft.fftfreq(w, device=device) * 2
    distance_squared = row[:, None].square() + col[None, :].square()
    alphas_count = scheduler.config.num_train_timesteps
    if image_weight is not None:
        pipe.set_scale(image_weight)

    print(f"### Gaussian structural guidance and DDPM sampling ({len(views)} patches) ###", flush=True)
    with pipe.progress_bar(total=steps) as progress_bar:
        for i, t in enumerate(scheduler.timesteps):
            sigma = cutoff * (1 + torch.cos(torch.pi * (1 - t / alphas_count))) / 2
            mask = torch.exp(-distance_squared / (2 * sigma.clamp_min(1e-6).square()))
            alpha_root, beta_root, x0_weight, xt_weight, noise_weight = posterior[i]
            guidance = cfg_start + (cfg_end - cfg_start) * i / max(steps - 1, 1)
            value = torch.zeros_like(latents, dtype=torch.float32)
            for batch_slices, spectra, embeds, pooled, ids in batches:
                samples = torch.cat([latents[s] for s in batch_slices])
                predicted = pipe.unet(
                    samples.repeat_interleave(2, dim=0), t, encoder_hidden_states=embeds,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}, return_dict=False,
                )[0]
                negative, positive = predicted[::2].float(), predicted[1::2].float()
                noise = negative + guidance * (positive - negative)
                sample = samples.float()
                x0 = (sample - beta_root * noise) / alpha_root
                guided_spectrum = spectra * mask + torch.fft.fft2(x0) * (1 - mask)
                guided = torch.fft.ifft2(guided_spectrum).real
                mean = x0_weight * guided + xt_weight * sample
                for patch_slice, update in zip(batch_slices, mean):
                    value[patch_slice] += update
            latents = value / count
            if i + 1 < steps:
                # A shared noise field gives overlapping patches the same posterior sample at each pixel.
                latents = latents + noise_weight * randn_tensor(
                    latent_shape, generator=generator, device=device, dtype=torch.float32
                )
            latents = latents.to(dtype)
            progress_bar.update()
    return latents
