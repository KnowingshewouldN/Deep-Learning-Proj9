"""DDIM Inversion 实现"""
import torch
from inversion.utils import (
    load_sd_pipeline, encode_image, decode_latent,
    encode_prompt, encode_null_embedding,
)


class DDIMInversion:
    def __init__(self, pipe=None, device="cuda"):
        if pipe is None:
            pipe = load_sd_pipeline(device=device)
        self.pipe = pipe
        self.device = pipe.device

    def invert(self, image, prompt, num_inversion_steps=50):
        """
        DDIM Inversion: 将图像反转为噪声 latent

        Args:
            image: PIL Image 或 tensor
            prompt: 源图像的文本描述
            num_inversion_steps: 反演步数

        Returns:
            latents: 反转后的噪声 latent (x_T)
            noise_trajectory: 每一步的 latent 列表 [x_0, x_1, ..., x_T]
        """
        # 1. 编码图像为 latent
        x_0 = encode_image(self.pipe, image)

        # 2. 编码 prompt
        text_embeddings = encode_prompt(self.pipe, prompt)

        # 3. 设置 scheduler
        self.pipe.scheduler.set_timesteps(num_inversion_steps, device=self.device)
        timesteps = reversed(self.pipe.scheduler.timesteps)

        # 4. 反向 DDIM 过程 (从 x_0 到 x_T)
        #    纯反演不需要 CFG，只用条件预测
        noise_trajectory = [x_0.clone()]
        latent = x_0.clone()

        for i, t in enumerate(timesteps):
            with torch.no_grad():
                noise_pred = self.pipe.unet(
                    latent, t, encoder_hidden_states=text_embeddings
                ).sample

            # DDIM 反向步进
            alpha_prod_t = self.pipe.scheduler.alphas_cumprod[t]
            beta_prod_t = 1 - alpha_prod_t

            # 预测 x_0
            pred_x0 = (latent - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5

            # 计算指向 x_t 的方向
            next_t = timesteps[i + 1] if i + 1 < len(timesteps) else timesteps[-1]
            alpha_prod_t_next = self.pipe.scheduler.alphas_cumprod[next_t]
            beta_prod_t_next = 1 - alpha_prod_t_next

            # DDIM 反向公式
            latent = (
                alpha_prod_t_next ** 0.5 * pred_x0
                + beta_prod_t_next ** 0.5 * noise_pred
            )
            noise_trajectory.append(latent.clone())

        return latent, noise_trajectory

    def reconstruct(self, latent, prompt, num_inference_steps=50, guidance_scale=1.0):
        """
        从反转的 latent 重建图像

        Args:
            latent: 反转得到的 x_T
            prompt: 重建用的 prompt
            num_inference_steps: 推理步数
            guidance_scale: CFG 引导强度

        Returns:
            重建的 PIL Image
        """
        text_embeddings = encode_prompt(self.pipe, prompt)

        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)

        latent = latent.clone()
        for t in self.pipe.scheduler.timesteps:
            with torch.no_grad():
                if guidance_scale > 1.0:
                    uncond_embeddings = encode_null_embedding(self.pipe)
                    combined_embeddings = torch.cat([uncond_embeddings, text_embeddings])
                    latent_input = torch.cat([latent] * 2)
                    noise_pred = self.pipe.unet(
                        latent_input, t, encoder_hidden_states=combined_embeddings
                    ).sample
                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                    noise_pred = (
                        noise_pred_uncond
                        + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                    )
                else:
                    noise_pred = self.pipe.unet(
                        latent, t, encoder_hidden_states=text_embeddings
                    ).sample

            latent = self.pipe.scheduler.step(noise_pred, t, latent).prev_sample

        images = decode_latent(self.pipe, latent)
        return images[0]
