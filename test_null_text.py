"""阶段4验证：Null-text Inversion + Reconstruction 测试"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image
from inversion.null_text_inversion import NullTextInversion
from editing.evaluator import compute_psnr, compute_ssim

IMAGE_PATH = r"D:\DeepLearning\Proj9\test_output_0.png"
PROMPT = "a cute cat"
NUM_STEPS = 20
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results", "reconstructions")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("加载模型 (float32)...")
null_inv = NullTextInversion()

image = Image.open(IMAGE_PATH).resize((512, 512))
print(f"图像加载完成: {IMAGE_PATH}")

# Null-text Inversion
print(f"开始 Null-text Inversion ({NUM_STEPS}步, 每步优化5次, lr=0.002)...")
x_T, null_embeds, traj = null_inv.invert(
    image, PROMPT,
    num_inversion_steps=NUM_STEPS,
    guidance_scale=7.5,
    optimization_steps=5,
    learning_rate=0.002,
    debug=True,
)
print(f"Inversion 完成, null embeddings 数量: {len(null_embeds)}")

# Reconstruction
print("开始重建...")
recon = null_inv.reconstruct(
    x_T,
    PROMPT,
    null_embeds,
    num_inference_steps=NUM_STEPS,
    guidance_scale=7.5,
)
recon_path = os.path.join(RESULTS_DIR, "test_cat_null_recon.png")
recon.save(recon_path)
print(f"重建图像已保存: {recon_path}")

# 评估
psnr = compute_psnr(image, recon)
ssim = compute_ssim(image, recon)
print(f"\n===== Null-text Inversion 重建指标 =====")
print(f"PSNR: {psnr:.2f} dB")
print(f"SSIM: {ssim:.4f}")
print(f"========================================")
