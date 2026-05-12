"""Null-text Inversion 实现（混合精度版）"""
import torch
from inversion.utils import (
    load_sd_pipeline, encode_image, decode_latent,
    encode_prompt, encode_null_embedding,
)


class NullTextInversion:
    def __init__(self, pipe=None, device="cuda"):
        if pipe is None:
            pipe = load_sd_pipeline(device=device, dtype=torch.float16)
        self.pipe = pipe
        self.device = pipe.device

    def invert(
        self,
        image,
        prompt,
        num_inversion_steps=50,
        guidance_scale=7.5,
        optimization_steps=10,
        learning_rate=0.001,
        debug=False,
    ):
        """Null-text Inversion: DDIM inversion + 逐帧优化 null-text embedding"""
        # 1. DDIM Inversion
        x_0 = encode_image(self.pipe, image)
        text_embeddings = encode_prompt(self.pipe, prompt)

        self.pipe.scheduler.set_timesteps(num_inversion_steps, device=self.device)
        timesteps = reversed(self.pipe.scheduler.timesteps)
        total_inversion_steps = len(self.pipe.scheduler.timesteps)

        noise_trajectory = [x_0.clone().float()]  # trajectory 用 float32 存储
        latent = x_0.clone()

        with torch.no_grad():
            for i, t in enumerate(timesteps):
                noise_pred = self.pipe.unet(
                    latent, t, encoder_hidden_states=text_embeddings
                ).sample

                alpha_t = self.pipe.scheduler.alphas_cumprod[t]
                beta_t = 1 - alpha_t
                pred_x0 = (latent - beta_t ** 0.5 * noise_pred) / alpha_t ** 0.5

                next_t = timesteps[i + 1] if i + 1 < len(timesteps) else timesteps[-1]
                alpha_next = self.pipe.scheduler.alphas_cumprod[next_t]
                beta_next = 1 - alpha_next

                latent = alpha_next ** 0.5 * pred_x0 + beta_next ** 0.5 * noise_pred
                noise_trajectory.append(latent.clone().float())

                if debug:
                    latent_f = latent.float()
                    print(
                        f"  [DDIM Inversion] step {i + 1}/{total_inversion_steps}, "
                        f"t={int(t)}, mean={latent_f.mean().item():.6f}, std={latent_f.std().item():.6f}"
                    )

        x_T = latent.clone()
        del latent
        torch.cuda.empty_cache()

        # 2. 逐帧优化 null-text embeddings（混合精度）
        fwd_timesteps = self.pipe.scheduler.timesteps
        optimized_null_embeddings = []
        null_embedding = encode_null_embedding(self.pipe).clone().detach().float()
        alpha_all = self.pipe.scheduler.alphas_cumprod
        x_0_float = noise_trajectory[0].clone().detach().float()
        total_null_steps = len(fwd_timesteps)

        for i, t in enumerate(fwd_timesteps):
            traj_idx = len(noise_trajectory) - 1 - i
            latent_current = noise_trajectory[traj_idx].clone().detach()

            alpha_t = alpha_all[t]
            beta_t = 1 - alpha_t

            # 预计算 cond 噪声（传入 UNet 时用 float16）
            with torch.no_grad():
                cond_out = self.pipe.unet(
                    latent_current.to(self.pipe.unet.dtype), t,
                    encoder_hidden_states=text_embeddings
                ).sample.float()
            noise_pred_cond = cond_out

            # 优化 null-text embedding（float32 计算）
            null_embed = null_embedding.clone().detach().requires_grad_(True)
            optimizer = torch.optim.Adam([null_embed], lr=learning_rate)

            latent_curr_f = latent_current.float()

            for opt_step in range(optimization_steps):
                # UNet forward（输入 float32，UNet 内部 autocast 为 float16）
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    uncond_out = self.pipe.unet(
                        latent_curr_f, t,
                        encoder_hidden_states=null_embed
                    ).sample
                noise_pred_uncond = uncond_out.float()

                noise_pred = (
                    noise_pred_uncond
                    + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                )
                pred_x0 = (latent_curr_f - beta_t ** 0.5 * noise_pred) / alpha_t ** 0.5
                loss = torch.nn.functional.mse_loss(pred_x0, x_0_float)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(null_embed, max_norm=1.0)
                optimizer.step()

                if debug:
                    print(
                        f"  [Null-text Opt] step {i + 1}/{total_null_steps}, "
                        f"iter {opt_step + 1}/{optimization_steps}, loss={loss.item():.6f}"
                    )

            optimized_null_embeddings.append(null_embed.detach().clone())

            if (i + 1) % 10 == 0:
                print(f"  Null-text opt: step {i+1}/{len(fwd_timesteps)}, loss={loss.item():.6f}")

            del null_embed, optimizer
            torch.cuda.empty_cache()

        return x_T, optimized_null_embeddings, noise_trajectory

    def reconstruct(
        self,
        x_T,
        prompt,
        optimized_null_embeddings,
        num_inference_steps=50,
        guidance_scale=7.5,
    ):
        """使用优化后的 null-text embeddings 重建图像"""
        text_embeddings = encode_prompt(self.pipe, prompt)
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)

        latent = x_T.clone()
        timesteps = self.pipe.scheduler.timesteps

        for i, t in enumerate(timesteps):
            null_embed = optimized_null_embeddings[i].to(latent.dtype)

            with torch.no_grad():
                noise_pred_cond = self.pipe.unet(
                    latent, t, encoder_hidden_states=text_embeddings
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
