"""阶段3验证：DDIM Inversion + Reconstruction 快速测试"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image
from inversion.ddim_inversion import DDIMInversion
from editing.evaluator import compute_psnr, compute_ssim

# 测试图像和 prompt
IMAGE_PATH = r"D:\DeepLearning\Proj9\test_output_0.png"
PROMPT = "a cute cat"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results", "reconstructions")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("加载模型...")
ddim = DDIMInversion()

image = Image.open(IMAGE_PATH).resize((512, 512))
print(f"图像加载完成: {IMAGE_PATH}")

# DDIM Inversion
print("开始 DDIM Inversion (50步)...")
x_T, trajectory = ddim.invert(image, PROMPT, num_inversion_steps=50)
print(f"Inversion 完成, x_T shape: {x_T.shape}")

# Reconstruction
print("开始重建...")
recon = ddim.reconstruct(x_T, PROMPT, num_inference_steps=50, guidance_scale=1.0)
recon_path = os.path.join(RESULTS_DIR, "test_cat_ddim_recon.png")
recon.save(recon_path)
print(f"重建图像已保存: {recon_path}")

# 评估
psnr = compute_psnr(image, recon)
ssim = compute_ssim(image, recon)
print(f"\n===== DDIM Inversion 重建指标 =====")
print(f"PSNR: {psnr:.2f} dB")
print(f"SSIM: {ssim:.4f}")
print(f"==================================")

if psnr > 15:
    print("基本功能验证通过！")
else:
    print("PSNR 偏低，需要检查实现。")
