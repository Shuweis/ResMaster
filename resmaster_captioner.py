"""Generate local prompts using ShareCaptioner's image and text encoders."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def caption_patches(images, model_path, device, batch_size=2, max_tokens=192, local_files_only=False, query=None):
    options = {"trust_remote_code": True, "local_files_only": local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **options)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map={"": str(device)}, **options
    ).eval()
    model.tokenizer = tokenizer

    query = (query or "Describe the following image patch in detail").rstrip(".")
    before_image = model.encode_text("<|User|>:", add_special_tokens=True)
    after_image = model.encode_text(f"{query}.{model.eoh}\n<|Bot|>:", add_special_tokens=False)

    captions = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        pixels = torch.stack([model.vis_processor(image) for image in batch]).to(device, dtype=torch.float16)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            image_embeddings = model.encode_img(pixels)
        embeddings = torch.cat(
            [before_image.expand(len(batch), -1, -1), image_embeddings, after_image.expand(len(batch), -1, -1)],
            dim=1,
        ).to(before_image.dtype)
        outputs = model.internlm_model.generate(
            inputs_embeds=embeddings,
            max_new_tokens=max_tokens,
            num_beams=3,
            do_sample=False,
            repetition_penalty=1.5,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        for output in outputs:
            output = torch.where(output == -1, tokenizer.eos_token_id, output)
            captions.append(model.decode_text([output]).strip())
        print(f"Captioned {len(captions)}/{len(images)} patches", flush=True)
    return captions
