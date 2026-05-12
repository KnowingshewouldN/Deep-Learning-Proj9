"""模型加载与通用工具函数"""
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler


MODEL_PATH = r"D:\DeepLearning\Proj9\stable-diffusion-v1-5"


def load_sd_pipeline(device="cuda", dtype=torch.float16):
    """加载 Stable Diffusion pipeline，使用 DDIM scheduler"""
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    return pipe


def encode_image(pipe, image):
    """用 VAE 将 PIL Image 编码为 latent"""
    import numpy as np
    from PIL import Image

    if isinstance(image, Image.Image):
        image = image.resize((512, 512))
        image = np.array(image).astype(np.float32) / 255.0
        image = (image - 0.5) * 2  # normalize to [-1, 1]
        image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

    image = image.to(device=pipe.device, dtype=pipe.vae.dtype)
    with torch.no_grad():
        latent = pipe.vae.encode(image).latent_dist.mean
    latent = latent * 0.18215  # SD v1.5 的 VAE scale factor
    return latent


def decode_latent(pipe, latent):
    """用 VAE 将 latent 解码为 PIL Image"""
    latent = latent.to(device=pipe.device, dtype=pipe.vae.dtype)
    latent = latent / 0.18215
    with torch.no_grad():
        image = pipe.vae.decode(latent).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).float().numpy()
    from PIL import Image
    images = [(img * 255).round().astype("uint8") for img in image]
    return [Image.fromarray(img) for img in images]


def encode_prompt(pipe, prompt, device=None):
    """编码文本 prompt 为 embedding"""
    if device is None:
        device = pipe.device
    text_inputs = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids.to(device)
    with torch.no_grad():
        text_embeddings = pipe.text_encoder(text_input_ids)[0]
    return text_embeddings


def encode_null_embedding(pipe, device=None):
    """编码空文本（null-text）embedding"""
    return encode_prompt(pipe, "", device=device)
