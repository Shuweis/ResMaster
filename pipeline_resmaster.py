"""SDXL pipeline for high-resolution generation with ResMaster."""
# Adapted from Hugging Face Diffusers and the patch-based pipeline by Ruoyi Du et al.
# See NOTICE for third-party attributions.
import types
import inspect
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import torch
import torch.nn.functional as F
import random
import warnings
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from PIL import Image
from diffusers.image_processor import VaeImageProcessor
from diffusers.loaders import (
    FromSingleFileMixin,
    LoraLoaderMixin,
    TextualInversionLoaderMixin,
)
from diffusers.models import AutoencoderKL, UNet2DConditionModel
from diffusers.models.attention_processor import (
    AttnProcessor2_0,
    LoRAAttnProcessor2_0,
    LoRAXFormersAttnProcessor,
    XFormersAttnProcessor,
)
from diffusers.models.lora import adjust_lora_scale_text_encoder
from diffusers.schedulers import KarrasDiffusionSchedulers
from diffusers.utils import (
    is_accelerate_available,
    is_accelerate_version,
    is_invisible_watermark_available,
    BaseOutput,
    logging,
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from ip_adapter.attention_processor import IPAttnProcessor2_0
if is_invisible_watermark_available():
    from diffusers.pipelines.stable_diffusion_xl.watermark import StableDiffusionXLWatermarker


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

class EulerDiscreteSchedulerOutput(BaseOutput):

    prev_sample: torch.FloatTensor
    pred_original_sample: Optional[torch.FloatTensor] = None


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.rescale_noise_cfg
def rescale_noise_cfg(noise_cfg, noise_pred_text, guidance_rescale=0.0):
    """
    Rescale `noise_cfg` according to `guidance_rescale`. Based on findings of [Common Diffusion Noise Schedules and
    Sample Steps are Flawed](https://arxiv.org/pdf/2305.08891.pdf). See Section 3.4
    """
    std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
    std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
    # rescale the results from guidance (fixes overexposure)
    noise_pred_rescaled = noise_cfg * (std_text / std_cfg)
    # mix with the original results from guidance by factor guidance_rescale to avoid "plain looking" images
    noise_cfg = guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * noise_cfg
    return noise_cfg

def low_fre_guided_fft(
        self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
        small_target,
        cosine_factor,
        merge = 0,
        high_factor = 0.8,
        global_r = 0.4,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
        fft_filter: str = "hard",
    ) -> Union[EulerDiscreteSchedulerOutput, Tuple]:
        if (
            isinstance(timestep, int)
            or isinstance(timestep, torch.IntTensor)
            or isinstance(timestep, torch.LongTensor)
        ):
            raise ValueError(
                (
                    "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to"
                    " `EulerDiscreteScheduler.step()` is not supported. Make sure to pass"
                    " one of the `scheduler.timesteps` as a timestep."
                ),
            )

        if not self.is_scale_input_called:
            logger.warning(
                "The `scale_model_input` function should be called before `step` to ensure correct denoising. "
                "See `StableDiffusionPipeline` for a usage example."
            )

        if self.step_index is None:
            self._init_step_index(timestep)

        sigma = self.sigmas[self.step_index]

        gamma = min(s_churn / (len(self.sigmas) - 1), 2**0.5 - 1) if s_tmin <= sigma <= s_tmax else 0.0

        sample = sample.float()
        sigma_hat = sigma * (gamma + 1)
        if gamma > 0:
            noise = randn_tensor(model_output.shape, dtype=model_output.dtype, device=model_output.device, generator=generator)
            sample = sample + noise * s_noise * (sigma_hat**2 - sigma**2) ** 0.5

        # 1. compute predicted original sample (x_0) from sigma-scaled predicted noise
        # NOTE: "original_sample" should not be an expected prediction_type but is left in for
        # backwards compatibility
        if self.config.prediction_type == "original_sample" or self.config.prediction_type == "sample":
            pred_original_sample = model_output
        elif self.config.prediction_type == "epsilon":
            pred_original_sample = sample - sigma_hat * model_output
        elif self.config.prediction_type == "v_prediction":
            # * c_out + input * c_skip
            pred_original_sample = model_output * (-sigma / (sigma**2 + 1) ** 0.5) + (sample / (sigma**2 + 1))
        else:
            raise ValueError(
                f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, or `v_prediction`"
            )
        pred_original_fft = torch.fft.fft2(pred_original_sample.to(torch.float32), dim=(-2, -1))
        small_target_fft = torch.fft.fft2(small_target.to(torch.float32), dim=(-2, -1))
        pred_original_fft_shift = torch.fft.fftshift(pred_original_fft, dim=(-2, -1))
        small_target_fft_shift = torch.fft.fftshift(small_target_fft, dim=(-2, -1))
        _, _, rows, cols = pred_original_fft.shape
        crow, ccol = rows // 2, cols // 2
        row = torch.arange(rows, device=sample.device, dtype=torch.float32) - crow
        col = torch.arange(cols, device=sample.device, dtype=torch.float32) - ccol
        distance_squared = row[:, None].square() + col[None, :].square()
        radius = int(min(rows, cols) * global_r) * cosine_factor
        if fft_filter == "gaussian":
            sigma_squared = max(radius, 1e-6) ** 2
            mask = torch.exp(-distance_squared / (2 * sigma_squared))
        else:
            mask = (distance_squared.sqrt() <= radius).float()

        low_freq_ref = small_target_fft_shift * mask
        high_freq_dist = pred_original_fft_shift  * (1 - mask)
        if merge:
            high_freq_ref = small_target_fft_shift * (1 - mask)
            result_fft_shift = low_freq_ref + high_factor * high_freq_dist + (1 - high_factor) * high_freq_ref
        else:
            result_fft_shift = low_freq_ref + high_freq_dist
        result_fft = torch.fft.ifftshift(result_fft_shift, dim=(-2, -1))
        pred_original_sample = torch.fft.ifft2(result_fft, dim=(-2, -1)).real
        #pred_original_sample = encode_latents(pred_original_sample)
        # 2. Convert to an ODE derivative
        derivative = (sample - pred_original_sample) / sigma_hat

        dt = self.sigmas[self.step_index + 1] - sigma_hat

        prev_sample = (sample + derivative * dt).to(model_output.dtype)

        # upon completion increase step index by one
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)

        return EulerDiscreteSchedulerOutput(prev_sample=prev_sample, pred_original_sample=pred_original_sample)

def sdxl_modify_scheduler(model):
    model.step_fft_method = types.MethodType(low_fre_guided_fft, model)

class ResMasterSDXLPipeline(DiffusionPipeline, FromSingleFileMixin, LoraLoaderMixin, TextualInversionLoaderMixin):
    model_cpu_offload_seq = "text_encoder->text_encoder_2->unet->vae"

    def __init__(
        self,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        text_encoder_2: CLIPTextModelWithProjection,
        tokenizer: CLIPTokenizer,
        tokenizer_2: CLIPTokenizer,
        unet: UNet2DConditionModel,
        scheduler: KarrasDiffusionSchedulers,
        force_zeros_for_empty_prompt: bool = True,
        add_watermarker: Optional[bool] = None,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            unet=unet,
            scheduler=scheduler,
        )
        self.register_to_config(force_zeros_for_empty_prompt=force_zeros_for_empty_prompt)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.default_sample_size = self.unet.config.sample_size
        sdxl_modify_scheduler(self.scheduler)
        add_watermarker = add_watermarker if add_watermarker is not None else is_invisible_watermark_available()

        if add_watermarker:
            self.watermark = StableDiffusionXLWatermarker()
        else:
            self.watermark = None

        self.original_attn_processors = None
        self.ip_attn_processors = None
        for model in (self.unet, self.vae, self.text_encoder, self.text_encoder_2):
            if model is not None:
                model.requires_grad_(False).eval()

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.enable_vae_slicing
    def enable_vae_slicing(self):
        r"""
        Enable sliced VAE decoding. When this option is enabled, the VAE will split the input tensor in slices to
        compute decoding in several steps. This is useful to save some memory and allow larger batch sizes.
        """
        self.vae.enable_slicing()

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.disable_vae_slicing
    def disable_vae_slicing(self):
        r"""
        Disable sliced VAE decoding. If `enable_vae_slicing` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        self.vae.disable_slicing()

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.enable_vae_tiling
    def enable_vae_tiling(self):
        r"""
        Enable tiled VAE decoding. When this option is enabled, the VAE will split the input tensor into tiles to
        compute decoding and encoding in several steps. This is useful for saving a large amount of memory and to allow
        processing larger images.
        """
        self.vae.enable_tiling()

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.disable_vae_tiling
    def disable_vae_tiling(self):
        r"""
        Disable tiled VAE decoding. If `enable_vae_tiling` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        self.vae.disable_tiling()


    def encode_prompt_long_text(
        self,
        prompt: str,
        prompt_2: Optional[str] = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = True,
        negative_prompt: Optional[str] = None,
        negative_prompt_2: Optional[str] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        lora_scale: Optional[float] = None,
    ):
        device = device or self._execution_device

        # set lora scale so that monkey patched LoRA
        # function of text encoder can correctly access it
        if lora_scale is not None and isinstance(self, LoraLoaderMixin):
            self._lora_scale = lora_scale

            # dynamically adjust the LoRA scale
            adjust_lora_scale_text_encoder(self.text_encoder, lora_scale)
            adjust_lora_scale_text_encoder(self.text_encoder_2, lora_scale)

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        # Define tokenizers and text encoders
        tokenizers = [self.tokenizer, self.tokenizer_2] if self.tokenizer is not None else [self.tokenizer_2]
        text_encoders = (
            [self.text_encoder, self.text_encoder_2] if self.text_encoder is not None else [self.text_encoder_2]
        )

        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            # textual inversion: procecss multi-vector tokens if necessary
            prompt_embeds_list = []
            prompts = [prompt, prompt_2]
            for idx,(prompt, tokenizer, text_encoder) in enumerate(zip(prompts, tokenizers, text_encoders)):
                if isinstance(self, TextualInversionLoaderMixin):
                    prompt = self.maybe_convert_prompt(prompt, tokenizer)

                text_input_ids = tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

                core_input_ids = text_input_ids[0,1:-1]
                all_embeddings = []
                if len(core_input_ids) % 75 !=0:
                    num_full_chunks = len(core_input_ids) // 75 + 1
                else:
                    num_full_chunks = len(core_input_ids) // 75

                for i in range(num_full_chunks):
                    start_idx = i * 75
                    end_idx = start_idx + 75

                    current_chunk = core_input_ids[start_idx:end_idx]
                    current_chunk = torch.cat([torch.tensor([49406]), current_chunk, torch.tensor([49407])])
                    if i == num_full_chunks - 1 and len(current_chunk) < 77:
                        padding_length = 77 - len(current_chunk)
                        if idx == 0:
                            padding = torch.full((padding_length,), 49407, dtype=torch.long)
                        else:
                            padding = torch.full((padding_length,), 0, dtype=torch.long)
                        current_chunk = torch.cat([current_chunk, padding])
                    current_chunk = current_chunk.unsqueeze(0)

                    prompt_embeds = text_encoder(
                    current_chunk.to(device),
                    output_hidden_states=True,
                    )
                    pooled_prompt_embeds = prompt_embeds[0]
                    prompt_embeds = prompt_embeds.hidden_states[-2]
                    if i == 0:
                        all_embeddings.append(prompt_embeds[:, 0:-1, :])
                    elif i == num_full_chunks - 1:
                        all_embeddings.append(prompt_embeds[:, 1:, :])
                    else:
                        all_embeddings.append(prompt_embeds[:, 1:-1, :])

                all_embeddings = torch.cat(all_embeddings, dim=1)
                prompt_embeds_list.append(all_embeddings)

            prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)

        zero_out_negative_prompt = negative_prompt is None and self.config.force_zeros_for_empty_prompt
        if do_classifier_free_guidance and negative_prompt_embeds is None and zero_out_negative_prompt:
            negative_prompt_embeds = torch.zeros_like(prompt_embeds)
            negative_pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)
        elif do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt_2 = negative_prompt_2 or negative_prompt

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif isinstance(negative_prompt, str):
                uncond_tokens = [negative_prompt, negative_prompt_2]
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )
            else:
                uncond_tokens = [negative_prompt, negative_prompt_2]

            negative_prompt_embeds_list = []
            for idx,(negative_prompt, tokenizer, text_encoder) in enumerate(zip(uncond_tokens, tokenizers, text_encoders)):
                if isinstance(self, TextualInversionLoaderMixin):
                    negative_prompt = self.maybe_convert_prompt(negative_prompt, tokenizer)

                all_embeddings = []
                negative_input_ids = tokenizer(negative_prompt, padding="longest", return_tensors="pt").input_ids
                negative_core_input_ids = negative_input_ids[0,1:-1]
                for i in range(num_full_chunks):
                    start_idx = i * 75
                    end_idx = start_idx + 75

                    current_chunk = negative_core_input_ids[start_idx:end_idx]
                    if len(current_chunk) != 0:
                        current_chunk = torch.cat([torch.tensor([49406]), current_chunk, torch.tensor([49407])])
                        if len(current_chunk) < 77:
                            padding_length = 77 - len(current_chunk)
                            if idx == 0:
                                padding = torch.full((padding_length,), 49407, dtype=torch.long)
                            else:
                                padding = torch.full((padding_length,), 0, dtype=torch.long)
                            current_chunk = torch.cat([current_chunk, padding])
                    else:
                        current_chunk = torch.cat([torch.tensor([49406]), current_chunk, torch.tensor([49407])])
                        if idx == 0:
                            padding = torch.full((75,), 49407, dtype=torch.long)
                            current_chunk = torch.cat([current_chunk, padding])
                        else:
                            padding = torch.full((75,), 0, dtype=torch.long)
                            current_chunk = torch.cat([current_chunk, padding])
                    current_chunk = current_chunk.unsqueeze(0)

                    negative_prompt_embeds = text_encoder(
                        current_chunk.to(device),
                        output_hidden_states=True,
                    )
                    negative_pooled_prompt_embeds = negative_prompt_embeds[0]
                    negative_prompt_embeds = negative_prompt_embeds.hidden_states[-2]

                    if i == 0:
                        all_embeddings.append(negative_prompt_embeds[:, 0:-1, :])
                    elif i == num_full_chunks - 1:
                        all_embeddings.append(negative_prompt_embeds[:, 1:, :])
                    else:
                        all_embeddings.append(negative_prompt_embeds[:, 1:-1, :])

                all_embeddings = torch.cat(all_embeddings, dim=1)
                negative_prompt_embeds_list.append(all_embeddings)

            negative_prompt_embeds = torch.concat(negative_prompt_embeds_list, dim=-1)

        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
        bs_embed, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(bs_embed * num_images_per_prompt, seq_len, -1)

        if do_classifier_free_guidance:
            seq_len = negative_prompt_embeds.shape[1]
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
            negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
            negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
            bs_embed * num_images_per_prompt, -1
        )
        if do_classifier_free_guidance:
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
                bs_embed * num_images_per_prompt, -1
            )
        return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds

    def encode_prompt(
        self,
        prompt: str,
        prompt_2: Optional[str] = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = True,
        negative_prompt: Optional[str] = None,
        negative_prompt_2: Optional[str] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        lora_scale: Optional[float] = None,
    ):
        device = device or self._execution_device

        # set lora scale so that monkey patched LoRA
        # function of text encoder can correctly access it
        if lora_scale is not None and isinstance(self, LoraLoaderMixin):
            self._lora_scale = lora_scale

            # dynamically adjust the LoRA scale
            adjust_lora_scale_text_encoder(self.text_encoder, lora_scale)
            adjust_lora_scale_text_encoder(self.text_encoder_2, lora_scale)

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        # Define tokenizers and text encoders
        tokenizers = [self.tokenizer, self.tokenizer_2] if self.tokenizer is not None else [self.tokenizer_2]
        text_encoders = (
            [self.text_encoder, self.text_encoder_2] if self.text_encoder is not None else [self.text_encoder_2]
        )

        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            # textual inversion: procecss multi-vector tokens if necessary
            prompt_embeds_list = []
            prompts = [prompt, prompt_2]
            for prompt, tokenizer, text_encoder in zip(prompts, tokenizers, text_encoders):
                if isinstance(self, TextualInversionLoaderMixin):
                    prompt = self.maybe_convert_prompt(prompt, tokenizer)

                text_inputs = tokenizer(
                    prompt,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )

                text_input_ids = text_inputs.input_ids
                untruncated_ids = tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

                if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
                    text_input_ids, untruncated_ids
                ):
                    removed_text = tokenizer.batch_decode(untruncated_ids[:, tokenizer.model_max_length - 1 : -1])
                    logger.warning(
                        "The following part of your input was truncated because CLIP can only handle sequences up to"
                        f" {tokenizer.model_max_length} tokens: {removed_text}"
                    )

                prompt_embeds = text_encoder(
                    text_input_ids.to(device),
                    output_hidden_states=True,
                )

                pooled_prompt_embeds = prompt_embeds[0]
                prompt_embeds = prompt_embeds.hidden_states[-2]
                prompt_embeds_list.append(prompt_embeds)

            prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)

        zero_out_negative_prompt = negative_prompt is None and self.config.force_zeros_for_empty_prompt
        if do_classifier_free_guidance and negative_prompt_embeds is None and zero_out_negative_prompt:
            negative_prompt_embeds = torch.zeros_like(prompt_embeds)
            negative_pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)
        elif do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt_2 = negative_prompt_2 or negative_prompt

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif isinstance(negative_prompt, str):
                uncond_tokens = [negative_prompt, negative_prompt_2]
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )
            else:
                uncond_tokens = [negative_prompt, negative_prompt_2]

            negative_prompt_embeds_list = []
            for negative_prompt, tokenizer, text_encoder in zip(uncond_tokens, tokenizers, text_encoders):
                if isinstance(self, TextualInversionLoaderMixin):
                    negative_prompt = self.maybe_convert_prompt(negative_prompt, tokenizer)

                max_length = prompt_embeds.shape[1]
                uncond_input = tokenizer(
                    negative_prompt,
                    padding="max_length",
                    max_length=max_length,
                    truncation=True,
                    return_tensors="pt",
                )

                negative_prompt_embeds = text_encoder(
                    uncond_input.input_ids.to(device),
                    output_hidden_states=True,
                )

                negative_pooled_prompt_embeds = negative_prompt_embeds[0]
                negative_prompt_embeds = negative_prompt_embeds.hidden_states[-2]
                negative_prompt_embeds_list.append(negative_prompt_embeds)

            negative_prompt_embeds = torch.concat(negative_prompt_embeds_list, dim=-1)

        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
        bs_embed, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(bs_embed * num_images_per_prompt, seq_len, -1)

        if do_classifier_free_guidance:
            seq_len = negative_prompt_embeds.shape[1]
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
            negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
            negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
            bs_embed * num_images_per_prompt, -1
        )
        if do_classifier_free_guidance:
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
                bs_embed * num_images_per_prompt, -1
            )

        return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds


    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_extra_step_kwargs
    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta is the DDIM stochasticity parameter.
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(
        self,
        prompt,
        prompt_2,
        height,
        width,
        callback_steps,
        negative_prompt=None,
        negative_prompt_2=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        pooled_prompt_embeds=None,
        negative_pooled_prompt_embeds=None,
        num_images_per_prompt=None,
    ):
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if (callback_steps is None) or (
            callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt_2 is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt_2`: {prompt_2} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        elif prompt_2 is not None and (not isinstance(prompt_2, str) and not isinstance(prompt_2, list)):
            raise ValueError(f"`prompt_2` has to be of type `str` or `list` but is {type(prompt_2)}")

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )
        elif negative_prompt_2 is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt_2`: {negative_prompt_2} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and negative_prompt_embeds is not None:
            if prompt_embeds.shape != negative_prompt_embeds.shape:
                raise ValueError(
                    "`prompt_embeds` and `negative_prompt_embeds` must have the same shape when passed directly, but"
                    f" got: `prompt_embeds` {prompt_embeds.shape} != `negative_prompt_embeds`"
                    f" {negative_prompt_embeds.shape}."
                )

        if prompt_embeds is not None and pooled_prompt_embeds is None:
            raise ValueError(
                "If `prompt_embeds` are provided, `pooled_prompt_embeds` also have to be passed. Make sure to generate `pooled_prompt_embeds` from the same text encoder that was used to generate `prompt_embeds`."
            )

        if negative_prompt_embeds is not None and negative_pooled_prompt_embeds is None:
            raise ValueError(
                "If `negative_prompt_embeds` are provided, `negative_pooled_prompt_embeds` also have to be passed. Make sure to generate `negative_pooled_prompt_embeds` from the same text encoder that was used to generate `negative_prompt_embeds`."
            )

        # ResMaster input validation
        if num_images_per_prompt != 1:
            warnings.warn("num_images_per_prompt != 1 is not supported by ResMaster and will be ignored.")
            num_images_per_prompt = 1

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_latents
    def prepare_latents(self, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        shape = (batch_size, num_channels_latents, height // self.vae_scale_factor, width // self.vae_scale_factor)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def _get_add_time_ids(self, original_size, crops_coords_top_left, target_size, dtype):
        add_time_ids = list(original_size + crops_coords_top_left + target_size)

        passed_add_embed_dim = (
            self.unet.config.addition_time_embed_dim * len(add_time_ids) + self.text_encoder_2.config.projection_dim
        )
        expected_add_embed_dim = self.unet.add_embedding.linear_1.in_features

        if expected_add_embed_dim != passed_add_embed_dim:
            raise ValueError(
                f"Model expects an added time embedding vector of length {expected_add_embed_dim}, but a vector of {passed_add_embed_dim} was created. The model has an incorrect config. Please check `unet.config.time_embedding_type` and `text_encoder_2.config.projection_dim`."
            )

        add_time_ids = torch.tensor([add_time_ids], dtype=dtype)
        return add_time_ids


    def set_scale(self, scale):
        for attn_processor in self.unet.attn_processors.values():
            if isinstance(attn_processor, IPAttnProcessor2_0):
                attn_processor.scale = scale

    @torch.inference_mode()
    def get_patch_prompt(self, condition_image_for_view):
        clip_image = self.adapter_clip_image_processor(images=condition_image_for_view, return_tensors="pt").pixel_values
        clip_image = clip_image.to(self.device, dtype=self.adapter_image_encoder.dtype)
        clip_image_embeds = self.adapter_image_encoder(clip_image, output_hidden_states=True).hidden_states[-2]
        image_prompt_embeds = self.adapter_image_proj_model(clip_image_embeds)
        uncond_clip_image_embeds = self.adapter_image_encoder(
            torch.zeros_like(clip_image), output_hidden_states=True
        ).hidden_states[-2]
        uncond_image_prompt_embeds = self.adapter_image_proj_model(uncond_clip_image_embeds)
        return image_prompt_embeds, uncond_image_prompt_embeds


    def get_views(self, height, width, window_size=128, stride=64, random_jitter=False, rng=None):
        rng = rng or random
        # Slide fixed-size windows and align the last window to each image edge.
        # if panorama's height/width < window_size, num_blocks of height/width should return 1
        height //= self.vae_scale_factor
        width //= self.vae_scale_factor
        num_blocks_height = int((height - window_size) / stride - 1e-6) + 2 if height > window_size else 1
        num_blocks_width = int((width - window_size) / stride - 1e-6) + 2 if width > window_size else 1
        total_num_blocks = int(num_blocks_height * num_blocks_width)
        views = []
        for i in range(total_num_blocks):
            h_start = int((i // num_blocks_width) * stride)
            h_end = h_start + min(window_size, height)
            w_start = int((i % num_blocks_width) * stride)
            w_end = w_start + min(window_size, width)

            if h_end > height:
                h_start = int(h_start + height - h_end)
                h_end = int(height)
            if w_end > width:
                w_start = int(w_start + width - w_end)
                w_end = int(width)
            if h_start < 0:
                h_end = int(h_end - h_start)
                h_start = 0
            if w_start < 0:
                w_end = int(w_end - w_start)
                w_start = 0

            if random_jitter:
                jitter_range = (window_size - stride) // 4
                w_jitter = 0
                h_jitter = 0
                if (w_start != 0) and (w_end != width):
                    w_jitter = rng.randint(-jitter_range, jitter_range)
                elif (w_start == 0) and (w_end != width):
                    w_jitter = rng.randint(-jitter_range, 0)
                elif (w_start != 0) and (w_end == width):
                    w_jitter = rng.randint(0, jitter_range)
                if (h_start != 0) and (h_end != height):
                    h_jitter = rng.randint(-jitter_range, jitter_range)
                elif (h_start == 0) and (h_end != height):
                    h_jitter = rng.randint(-jitter_range, 0)
                elif (h_start != 0) and (h_end == height):
                    h_jitter = rng.randint(0, jitter_range)
                h_start += (h_jitter + jitter_range)
                h_end += (h_jitter + jitter_range)
                w_start += (w_jitter + jitter_range)
                w_end += (w_jitter + jitter_range)

            views.append((h_start, h_end, w_start, w_end))
        return views

    def tiled_decode(self, latents, current_height, current_width):
        core_size = self.unet.config.sample_size // 4
        core_stride = core_size
        pad_size = self.unet.config.sample_size // 8 * 3
        decoder_view_batch_size = 1

        if self.lowvram:
            core_stride = core_size // 2
            pad_size = core_size

        views = self.get_views(current_height, current_width, stride=core_stride, window_size=core_size)
        views_batch = [views[i : i + decoder_view_batch_size] for i in range(0, len(views), decoder_view_batch_size)]
        latents_ = F.pad(latents, (pad_size, pad_size, pad_size, pad_size), 'constant', 0)
        image = torch.zeros(latents.size(0), 3, current_height, current_width).to(latents.device)
        count = torch.zeros_like(image).to(latents.device)
        # get the latents corresponding to the current view coordinates
        with self.progress_bar(total=len(views_batch)) as progress_bar:
            for j, batch_view in enumerate(views_batch):
                latents_for_view = torch.cat(
                    [
                        latents_[:, :, h_start:h_end+pad_size*2, w_start:w_end+pad_size*2]
                        for h_start, h_end, w_start, w_end in batch_view
                    ]
                ).to(self.vae.device)
                image_patch = self.vae.decode(latents_for_view / self.vae.config.scaling_factor, return_dict=False)[0]
                h_start, h_end, w_start, w_end = views[j]
                h_start, h_end, w_start, w_end = h_start * self.vae_scale_factor, h_end * self.vae_scale_factor, w_start * self.vae_scale_factor, w_end * self.vae_scale_factor
                p_h_start, p_h_end, p_w_start, p_w_end = pad_size * self.vae_scale_factor, image_patch.size(2) - pad_size * self.vae_scale_factor, pad_size * self.vae_scale_factor, image_patch.size(3) - pad_size * self.vae_scale_factor
                image[:, :, h_start:h_end, w_start:w_end] += image_patch[:, :, p_h_start:p_h_end, p_w_start:p_w_end].to(latents.device)
                count[:, :, h_start:h_end, w_start:w_end] += 1
                progress_bar.update()
        image = image / count

        return image

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_upscale.StableDiffusionUpscalePipeline.upcast_vae
    def decode_latents(self, latents):
        needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

        if self.lowvram:
            needs_upcasting = False # use madebyollin/sdxl-vae-fp16-fix in lowvram mode!
            self.unet.cpu()
            self.vae.to(self._execution_device)

        if needs_upcasting:
            self.upcast_vae()
            latents = latents.to(next(iter(self.vae.post_quant_conv.parameters())).dtype)
        if self.lowvram and self.multi_decoder:
            current_width_height = self.unet.config.sample_size * self.vae_scale_factor
            image = self.tiled_decode(latents, current_width_height, current_width_height)
        else:
            image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
        # cast back to fp16 if needed
        if needs_upcasting:
            self.vae.to(dtype=torch.float16)

        #image = (image / 2 + 0.5).clamp(0, 1)
        image = self.image_processor.postprocess(image, output_type='pt')
        return image

    def upcast_vae(self):
        dtype = self.vae.dtype
        self.vae.to(dtype=torch.float32)
        use_torch_2_0_or_xformers = isinstance(
            self.vae.decoder.mid_block.attentions[0].processor,
            (
                AttnProcessor2_0,
                XFormersAttnProcessor,
                LoRAXFormersAttnProcessor,
                LoRAAttnProcessor2_0,
            ),
        )
        # if xformers or torch_2_0 is used attention block does not need
        # to be in float32 which can save lots of memory
        if use_torch_2_0_or_xformers:
            self.vae.post_quant_conv.to(dtype)
            self.vae.decoder.conv_in.to(dtype)
            self.vae.decoder.mid_block.to(dtype)

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        prompt_2: Optional[Union[str, List[str]]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        denoising_end: Optional[float] = None,
        guidance_scale: float = 5.0,
        guidance_scale_start: float = 10.0,
        guidance_scale_end: float = 5.0,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt_2: Optional[Union[str, List[str]]] = None,
        num_images_per_prompt: Optional[int] = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = False,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: int = 1,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guidance_rescale: float = 0.0,
        original_size: Optional[Tuple[int, int]] = None,
        crops_coords_top_left: Tuple[int, int] = (0, 0),
        target_size: Optional[Tuple[int, int]] = None,
        negative_original_size: Optional[Tuple[int, int]] = None,
        negative_crops_coords_top_left: Tuple[int, int] = (0, 0),
        negative_target_size: Optional[Tuple[int, int]] = None,
        # ResMaster parameters
        image_lr: Optional[torch.FloatTensor] = None,
        view_batch_size: int = 16,
        multi_decoder: bool = True,
        stride: Optional[int] = 64,
        cosine_scale_fft: Optional[float] = 1.,
        merge = 0,
        high_factor = 0.8,
        global_r = 0.4,
        fft_filter: str = "hard",
        reference_latents: str = "interpolate",
        show_image: bool = False,
        lowvram: bool = False,
        ip_thres = 25,
        multi_thres = 25,
        scale = 1.0,
        seed = 0,
        model_path = None,
        caption_query = None,
        ip_decay = False,
        upsampling_sampler: str = "euler",
        guidance_variants = None,
        guidance_image_callback = None,
        caption_batch_size: int = 2,
        caption_max_tokens: int = 192,
        local_files_only: bool = False,
    ):

        if upsampling_sampler not in ("ddpm", "euler"):
            raise ValueError("Expected DDPM or Euler upsampling.")
        if self.original_attn_processors is not None:
            self.unet.set_attn_processor(self.original_attn_processors.copy())
        jitter_rng = random.Random(seed)
        # 0. Default height and width to unet
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        x1_size = self.default_sample_size * self.vae_scale_factor

        height_scale = height / x1_size
        width_scale = width / x1_size
        scale_num = max(1.0, height_scale, width_scale)
        reference_height = max(64, round(height / scale_num / 64) * 64) if scale_num > 1 else height
        reference_width = max(64, round(width / scale_num / 64) * 64) if scale_num > 1 else width
        if (scale_num > 1 or image_lr is not None) and (output_type != "pil" or num_images_per_prompt != 1 or isinstance(prompt, list)):
            raise ValueError("High-resolution inference currently supports one PIL image per prompt.")

        original_size = original_size or (height, width)
        target_size = target_size or (height, width)

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            prompt_2,
            height,
            width,
            callback_steps,
            negative_prompt,
            negative_prompt_2,
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
            num_images_per_prompt,
        )
        self.prompt = prompt
        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        self.output_type = output_type
        self.multi_decoder = multi_decoder
        self.lowvram = lowvram
        if self.lowvram:
            self.vae.cpu()
            self.unet.cpu()
            self.text_encoder.to(device)
            self.text_encoder_2.to(device)

        do_classifier_free_guidance = guidance_scale > 1.0
        use_ddpm = upsampling_sampler == "ddpm" and (scale_num > 1 or image_lr is not None)
        if use_ddpm and not do_classifier_free_guidance:
            raise ValueError("DDPM upsampling requires classifier-free guidance.")

        # 3. Encode input prompt
        text_encoder_lora_scale = (
            cross_attention_kwargs.get("scale", None) if cross_attention_kwargs is not None else None
        )

        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt_2,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
            lora_scale=text_encoder_lora_scale,
        )

        # 4. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)

        timesteps = self.scheduler.timesteps

        # 5. Prepare latent variables
        num_channels_latents = self.unet.config.in_channels
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            reference_height,
            reference_width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        # Pass scheduler-specific keyword arguments to the reference sampler.
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # 7. Prepare added time ids & embeddings
        add_text_embeds = pooled_prompt_embeds
        add_time_ids = self._get_add_time_ids(
            original_size, crops_coords_top_left, target_size, dtype=prompt_embeds.dtype
        )
        if negative_original_size is not None and negative_target_size is not None:
            negative_add_time_ids = self._get_add_time_ids(
                negative_original_size,
                negative_crops_coords_top_left,
                negative_target_size,
                dtype=prompt_embeds.dtype,
            )
        else:
            negative_add_time_ids = add_time_ids

        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
            add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)
        del negative_prompt_embeds, negative_pooled_prompt_embeds, negative_add_time_ids

        prompt_embeds = prompt_embeds.to(device)
        add_text_embeds = add_text_embeds.to(device)
        add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)

        # 8. Denoising loop
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

        # 7.1 Apply denoising_end
        if denoising_end is not None and isinstance(denoising_end, float) and denoising_end > 0 and denoising_end < 1:
            discrete_timestep_cutoff = int(
                round(
                    self.scheduler.config.num_train_timesteps
                    - (denoising_end * self.scheduler.config.num_train_timesteps)
                )
            )
            num_inference_steps = len(list(filter(lambda ts: ts >= discrete_timestep_cutoff, timesteps)))
            timesteps = timesteps[:num_inference_steps]


        output_images = []

        if self.lowvram:
            self.text_encoder.cpu()
            self.text_encoder_2.cpu()
        with torch.no_grad():
            if image_lr is None:
                print("Generating the reference image")
                with self.progress_bar(total=num_inference_steps) as progress_bar:
                    for i, t in enumerate(timesteps):

                        if self.lowvram:
                            self.vae.cpu()
                            self.unet.to(device)

                        # expand the latents if we are doing classifier free guidance
                        latent_model_input = (
                            latents.repeat_interleave(2, dim=0)
                            if do_classifier_free_guidance
                            else latents
                        )
                        latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                        # predict the noise residual
                        added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
                        noise_pred = self.unet(
                            latent_model_input,
                            t,
                            encoder_hidden_states=prompt_embeds,
                            cross_attention_kwargs=cross_attention_kwargs,
                            added_cond_kwargs=added_cond_kwargs,
                            return_dict=False,
                        )[0]

                        # perform guidance
                        if do_classifier_free_guidance:
                            noise_pred_uncond, noise_pred_text = noise_pred[::2], noise_pred[1::2]
                            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

                        if do_classifier_free_guidance and guidance_rescale > 0.0:
                            # Based on 3.4. in https://arxiv.org/pdf/2305.08891.pdf
                            noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=guidance_rescale)

                        # compute the previous noisy sample x_t -> x_t-1
                        latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

                        # call the callback, if provided
                        if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                            progress_bar.update()
                            if callback is not None and i % callback_steps == 0:
                                step_idx = i // getattr(self.scheduler, "order", 1)
                                callback(step_idx, t, latents)
            else:
                print("Encoding the input image")
                latents = self.vae.encode(image_lr)
                latents = latents.latent_dist.sample(generator=generator) * self.vae.config.scaling_factor

        anchor_mean = latents.mean()
        anchor_std = latents.std()
        with torch.no_grad():
            if self.lowvram:
                latents = latents.cpu()
                torch.cuda.empty_cache()
            if not output_type == "latent":
                # make sure the VAE is in float32 mode, as it overflows in float16
                needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

                if self.lowvram:
                    self.unet.cpu()
                    self.vae.to(device)

                if needs_upcasting:
                    self.upcast_vae()
                    latents = latents.to(next(iter(self.vae.post_quant_conv.parameters())).dtype)
                if self.lowvram and multi_decoder:
                    ref_height, ref_width = (size * self.vae_scale_factor for size in latents.shape[-2:])
                    image = self.tiled_decode(latents, ref_height, ref_width)
                else:
                    image = self.vae.decode(latents.to(self.vae.device) / self.vae.config.scaling_factor, return_dict=False)[0]
                # cast back to fp16 if needed
                if needs_upcasting:
                    self.vae.to(dtype=torch.float16)

            image = latents if output_type == "latent" else self.image_processor.postprocess(image, output_type=output_type)
            if show_image:
                import matplotlib.pyplot as plt

                plt.figure(figsize=(10, 10))
                plt.imshow(image[0])
                plt.axis('off')  # Turn off axis numbers and ticks
                plt.show()
            output_images.append(image[0])

        if scale_num <= 1 and image_lr is None:
            self.maybe_free_model_hooks()
            return output_images

        current_height, current_width = height, width
        if self.lowvram:
            self.text_encoder.to(device)
            self.text_encoder_2.to(device)
            self.unet.to(device)
        latents_target = F.interpolate(
            latents.to(device), size=(height // self.vae_scale_factor, width // self.vae_scale_factor), mode="bicubic"
        )
        reference = output_images[0]
        # Use the same view order and coordinates for denoising and local conditioning.
        views = self.get_views(height, width, stride=stride, window_size=self.default_sample_size)
        reference_upscaled = reference.resize((width, height), Image.Resampling.BICUBIC)
        if reference_latents == "vae":
            print("### Encoding the upscaled reference with the tiled VAE ###", flush=True)
            reference_pixels = self.image_processor.preprocess(reference_upscaled).to(device=device, dtype=torch.float32)
            vae_dtype = self.vae.dtype
            self.vae.to(device=device, dtype=torch.float32)
            try:
                posterior = self.vae.tiled_encode(reference_pixels).latent_dist
                latents_target = (posterior.mode() * self.vae.config.scaling_factor).to(latents_target.dtype)
            finally:
                self.vae.to(dtype=vae_dtype)
        patches = [
            reference_upscaled.crop(tuple(coord * self.vae_scale_factor for coord in (w0, h0, w1, h1)))
            for h0, h1, w0, w1 in views
        ]

        patch_embeddings = [(prompt_embeds, add_text_embeds)] * len(views)
        if model_path:
            from resmaster_captioner import caption_patches

            print(f"### Captioning {len(patches)} patches ###", flush=True)
            captions = caption_patches(
                patches, model_path, device, caption_batch_size, caption_max_tokens, local_files_only, caption_query
            )
            patch_embeddings = []
            for caption in captions:
                embeds, negative_embeds, pooled, negative_pooled = self.encode_prompt_long_text(
                    prompt=caption or self.prompt,
                    device=device,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    negative_prompt=negative_prompt,
                    negative_prompt_2=negative_prompt_2,
                    lora_scale=text_encoder_lora_scale,
                )
                if do_classifier_free_guidance:
                    embeds = torch.cat((negative_embeds, embeds))
                    pooled = torch.cat((negative_pooled, pooled))
                patch_embeddings.append((embeds, pooled))

        use_ip = self.ip_attn_processors is not None and (use_ddpm or (ip_thres > 0 and scale > 0))
        if use_ip:
            print(f"### Encoding {len(patches)} image prompts ###", flush=True)
            ip_embeddings = []
            for patch, (embeds, _) in zip(patches, patch_embeddings):
                positive_image, negative_image = self.get_patch_prompt(patch)
                image_embeds = torch.cat((negative_image, positive_image)) if do_classifier_free_guidance else positive_image
                ip_embeddings.append(torch.cat((embeds, image_embeds), dim=1))
            self.unet.set_attn_processor(self.ip_attn_processors.copy())

        if use_ddpm:
            from patch_sampling import denoise_patches, encode_reference_patches

            try:
                reference_spectra = encode_reference_patches(self, patches, device)
                conditioning = ip_embeddings if use_ip else [embeds for embeds, _ in patch_embeddings]
                variants = guidance_variants or [(scale, global_r)]
                initial_noise_state = generator.get_state() if guidance_variants else None
                vae_dtype = self.vae.dtype
                needs_upcasting = vae_dtype == torch.float16 and self.vae.config.force_upcast
                for ip_weight, cutoff in variants:
                    if initial_noise_state is not None:
                        generator.set_state(initial_noise_state)
                        print(f"Image guidance {ip_weight:g}, FFT cutoff {cutoff:g}", flush=True)
                    latents = denoise_patches(
                        self, latents_target.shape, views, reference_spectra, conditioning, patch_embeddings,
                        add_time_ids, num_inference_steps, cutoff, ip_weight if use_ip else None, guidance_scale_start,
                        guidance_scale_end, generator, view_batch_size,
                    )
                    if needs_upcasting:
                        self.upcast_vae()
                        latents = latents.to(next(self.vae.post_quant_conv.parameters()).dtype)
                    try:
                        print("### High-resolution tiled VAE decoding ###", flush=True)
                        image = self.vae.tiled_decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
                        image = self.image_processor.postprocess(image, output_type=output_type)[0]
                    finally:
                        if needs_upcasting:
                            self.vae.to(dtype=vae_dtype)
                    if guidance_image_callback is None:
                        output_images.append(image)
                    else:
                        guidance_image_callback(reference, image, ip_weight, cutoff)
            finally:
                if use_ip:
                    self.unet.set_attn_processor(self.original_attn_processors.copy())

            self.maybe_free_model_hooks()
            return output_images

        # The reference pass consumed an entire Euler schedule. Start the upscaling pass at its first sigma.
        self.scheduler.set_timesteps(len(self.scheduler.timesteps), device=device)
        timesteps = self.scheduler.timesteps[:num_inference_steps]
        noise = randn_tensor(latents_target.shape, generator=generator, device=device, dtype=latents_target.dtype)
        latents = self.scheduler.add_noise(latents_target, noise, timesteps[:1])
        jitter_range = (self.default_sample_size - stride) // 4
        padding = (jitter_range,) * 4
        padded_target = F.pad(latents_target, padding)
        latent_height, latent_width = latents.shape[-2:]

        print(f"### High-resolution denoising ({width}x{height}, {len(views)} patches) ###", flush=True)
        try:
            with self.progress_bar(total=len(timesteps)) as progress_bar:
                for i, t in enumerate(timesteps):
                    c_fft = (0.5 * (1 + torch.cos(torch.pi * (1 - t / self.scheduler.config.num_train_timesteps)))).item()
                    c_fft **= cosine_scale_fft
                    fraction = i / max(len(timesteps) - 1, 1)
                    guidance = guidance_scale_start + fraction * (guidance_scale_end - guidance_scale_start)
                    ip_active = use_ip and i < ip_thres
                    if use_ip and i == ip_thres:
                        self.unet.set_attn_processor(self.original_attn_processors.copy())
                    if ip_active:
                        self.set_scale(scale * c_fft if ip_decay else scale)

                    padded = F.pad(latents, padding)
                    value = torch.zeros_like(padded)
                    count = torch.zeros_like(padded)
                    jittered_views = self.get_views(
                        height, width, stride=stride, window_size=self.default_sample_size,
                        random_jitter=True, rng=jitter_rng,
                    )
                    for j, (h0, h1, w0, w1) in enumerate(jittered_views):
                        patch_slice = (slice(None), slice(None), slice(h0, h1), slice(w0, w1))
                        patch_latents = padded[patch_slice]
                        model_input = torch.cat((patch_latents, patch_latents)) if do_classifier_free_guidance else patch_latents
                        # Every patch at this timestep must use the same sigma before and after the UNet.
                        self.scheduler._step_index = i
                        model_input = self.scheduler.scale_model_input(model_input, t)
                        embeds, pooled = patch_embeddings[j]
                        time_ids = add_time_ids.clone()
                        time_ids[:, 2] = max(0, h0 - jitter_range) * self.vae_scale_factor
                        time_ids[:, 3] = max(0, w0 - jitter_range) * self.vae_scale_factor
                        noise_pred = self.unet(
                            model_input,
                            t,
                            encoder_hidden_states=ip_embeddings[j] if ip_active else embeds,
                            cross_attention_kwargs=cross_attention_kwargs,
                            added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                            return_dict=False,
                        )[0]
                        if do_classifier_free_guidance:
                            negative_noise, positive_noise = noise_pred.chunk(2)
                            noise_pred = negative_noise + guidance * (positive_noise - negative_noise)
                            if guidance_rescale > 0:
                                noise_pred = rescale_noise_cfg(noise_pred, positive_noise, guidance_rescale)
                        if i < multi_thres:
                            previous = self.scheduler.step_fft_method(
                                noise_pred, t, patch_latents, padded_target[patch_slice],
                                c_fft, merge, high_factor, global_r, **extra_step_kwargs,
                                return_dict=False, fft_filter=fft_filter,
                            )[0]
                        else:
                            previous = self.scheduler.step(
                                noise_pred, t, patch_latents, **extra_step_kwargs, return_dict=False
                            )[0]
                        value[patch_slice] += previous
                        count[patch_slice] += 1
                    crop = (
                        slice(None), slice(None),
                        slice(jitter_range, jitter_range + latent_height),
                        slice(jitter_range, jitter_range + latent_width),
                    )
                    latents = (value[crop] / count[crop].clamp_min(1)).to(latents_target.dtype)
                    progress_bar.update()
                    if callback is not None and i % callback_steps == 0:
                        callback(i, t, latents)
        finally:
            if use_ip:
                self.unet.set_attn_processor(self.original_attn_processors.copy())

        latents = (latents - latents.mean()) / latents.std().clamp_min(1e-6) * anchor_std + anchor_mean
        needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast
        if self.lowvram:
            self.unet.cpu()
            self.vae.to(device)
        if needs_upcasting:
            self.upcast_vae()
            latents = latents.to(next(self.vae.post_quant_conv.parameters()).dtype)

        print("### High-resolution decoding ###", flush=True)
        if multi_decoder:
            image = self.tiled_decode(latents, current_height, current_width)
        else:
            image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
        if needs_upcasting:
            self.vae.to(dtype=torch.float16)
        output_images.append(self.image_processor.postprocess(image, output_type=output_type)[0])

        # Offload all models
        self.maybe_free_model_hooks()

        return output_images

    # Override to properly handle the loading and unloading of the additional text encoder.
    def load_lora_weights(self, pretrained_model_name_or_path_or_dict: Union[str, Dict[str, torch.Tensor]], **kwargs):
        # We could have accessed the unet config from `lora_state_dict()` too. We pass
        # it here explicitly to be able to tell that it's coming from an SDXL
        # pipeline.

        # Remove any existing hooks.
        if is_accelerate_available() and is_accelerate_version(">=", "0.17.0.dev0"):
            from accelerate.hooks import AlignDevicesHook, CpuOffload, remove_hook_from_module
        else:
            raise ImportError("Offloading requires `accelerate v0.17.0` or higher.")

        is_model_cpu_offload = False
        is_sequential_cpu_offload = False
        recursive = False
        for _, component in self.components.items():
            if isinstance(component, torch.nn.Module):
                if hasattr(component, "_hf_hook"):
                    is_model_cpu_offload = isinstance(getattr(component, "_hf_hook"), CpuOffload)
                    is_sequential_cpu_offload = isinstance(getattr(component, "_hf_hook"), AlignDevicesHook)
                    logger.info(
                        "Accelerate hooks detected. Since you have called `load_lora_weights()`, the previous hooks will be first removed. Then the LoRA parameters will be loaded and the hooks will be applied again."
                    )
                    recursive = is_sequential_cpu_offload
                    remove_hook_from_module(component, recurse=recursive)
        state_dict, network_alphas = self.lora_state_dict(
            pretrained_model_name_or_path_or_dict,
            unet_config=self.unet.config,
            **kwargs,
        )
        self.load_lora_into_unet(state_dict, network_alphas=network_alphas, unet=self.unet)

        text_encoder_state_dict = {k: v for k, v in state_dict.items() if "text_encoder." in k}
        if len(text_encoder_state_dict) > 0:
            self.load_lora_into_text_encoder(
                text_encoder_state_dict,
                network_alphas=network_alphas,
                text_encoder=self.text_encoder,
                prefix="text_encoder",
                lora_scale=self.lora_scale,
            )

        text_encoder_2_state_dict = {k: v for k, v in state_dict.items() if "text_encoder_2." in k}
        if len(text_encoder_2_state_dict) > 0:
            self.load_lora_into_text_encoder(
                text_encoder_2_state_dict,
                network_alphas=network_alphas,
                text_encoder=self.text_encoder_2,
                prefix="text_encoder_2",
                lora_scale=self.lora_scale,
            )

        # Offload back.
        if is_model_cpu_offload:
            self.enable_model_cpu_offload()
        elif is_sequential_cpu_offload:
            self.enable_sequential_cpu_offload()

    @classmethod
    def save_lora_weights(
        self,
        save_directory: Union[str, os.PathLike],
        unet_lora_layers: Dict[str, Union[torch.nn.Module, torch.Tensor]] = None,
        text_encoder_lora_layers: Dict[str, Union[torch.nn.Module, torch.Tensor]] = None,
        text_encoder_2_lora_layers: Dict[str, Union[torch.nn.Module, torch.Tensor]] = None,
        is_main_process: bool = True,
        weight_name: str = None,
        save_function: Callable = None,
        safe_serialization: bool = True,
    ):
        state_dict = {}

        def pack_weights(layers, prefix):
            layers_weights = layers.state_dict() if isinstance(layers, torch.nn.Module) else layers
            layers_state_dict = {f"{prefix}.{module_name}": param for module_name, param in layers_weights.items()}
            return layers_state_dict

        if not (unet_lora_layers or text_encoder_lora_layers or text_encoder_2_lora_layers):
            raise ValueError(
                "You must pass at least one of `unet_lora_layers`, `text_encoder_lora_layers` or `text_encoder_2_lora_layers`."
            )

        if unet_lora_layers:
            state_dict.update(pack_weights(unet_lora_layers, "unet"))

        if text_encoder_lora_layers and text_encoder_2_lora_layers:
            state_dict.update(pack_weights(text_encoder_lora_layers, "text_encoder"))
            state_dict.update(pack_weights(text_encoder_2_lora_layers, "text_encoder_2"))

        self.write_lora_layers(
            state_dict=state_dict,
            save_directory=save_directory,
            is_main_process=is_main_process,
            weight_name=weight_name,
            save_function=save_function,
            safe_serialization=safe_serialization,
        )

    def _remove_text_encoder_monkey_patch(self):
        self._remove_text_encoder_monkey_patch_classmethod(self.text_encoder)
        self._remove_text_encoder_monkey_patch_classmethod(self.text_encoder_2)
