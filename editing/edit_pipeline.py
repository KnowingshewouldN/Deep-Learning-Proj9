"""编辑 Pipeline：基于反演结果进行文本驱动编辑"""
import torch
from inversion.utils import (
    load_sd_pipeline, encode_image, decode_latent,
    encode_prompt, encode_null_embedding,
)


class EditPipeline:
    def __init__(self, pipe=None, device="cuda"):
        if pipe is None:
            pipe = load_sd_pipeline(device=device)
        self.pipe = pipe
        self.device = pipe.device

    def edit_with_ddim_inversion(
        self,
        x_T,
        source_prompt,
        target_prompt,
        num_inference_steps=50,
        guidance_scale=7.5,
    ):
        """
        基于 DDIM Inversion 结果进行编辑

        Args:
            x_T: DDIM inversion 得到的噪声
            source_prompt: 原始 prompt
            target_prompt: 目标编辑 prompt
            num_inference_steps: 推理步数
            guidance_scale: CFG 强度

        Returns:
            编辑后的 PIL Image
        """
        target_embeddings = encode_prompt(self.pipe, target_prompt)
        uncond_embeddings = encode_null_embedding(self.pipe)

        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        latent = x_T.clone()

        for t in self.pipe.scheduler.timesteps:
            with torch.no_grad():
                # 分开调用避免双批次 OOM
                noise_pred_cond = self.pipe.unet(
                    latent, t, encoder_hidden_states=target_embeddings
                ).sample
                noise_pred_uncond = self.pipe.unet(
                    latent, t, encoder_hidden_states=uncond_embeddings
                ).sample
                noise_pred = (
                    noise_pred_uncond
                    + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                )

            latent = self.pipe.scheduler.step(noise_pred, t, latent).prev_sample

        images = decode_latent(self.pipe, latent)
        return images[0]

    def edit_with_null_text_inversion(
        self,
        x_T,
        source_prompt,
        target_prompt,
        optimized_null_embeddings,
        num_inference_steps=50,
        guidance_scale=7.5,
    ):
        """
        基于 Null-text Inversion 结果进行编辑

        Args:
            x_T: inversion 得到的噪声
            source_prompt: 原始 prompt
            target_prompt: 目标编辑 prompt
            optimized_null_embeddings: 优化后的 null-text embeddings
            num_inference_steps: 推理步数
            guidance_scale: CFG 强度

        Returns:
            编辑后的 PIL Image
        """
        target_embeddings = encode_prompt(self.pipe, target_prompt)
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)

        latent = x_T.clone()
        timesteps = self.pipe.scheduler.timesteps

        for i, t in enumerate(timesteps):
            null_embed = optimized_null_embeddings[i].to(self.pipe.unet.dtype)

            with torch.no_grad():
                noise_pred_cond = self.pipe.unet(
                    latent, t, encoder_hidden_states=target_embeddings
                ).sample
                noise_pred_uncond = self.pipe.unet(
                    latent, t, encoder_hidden_states=null_embed
                ).sample
            noise_pred = (
                noise_pred_uncond
                + guidance_scale * (noise_pred_cond - noise_pred_uncond)
            )

            latent = self.pipe.scheduler.step(noise_pred, t, latent).prev_sample

        images = decode_latent(self.pipe, latent)
        return images[0]
