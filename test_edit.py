"""阶段5验证：编辑 Pipeline 测试"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image
from inversion.ddim_inversion import DDIMInversion
from inversion.null_text_inversion import NullTextInversion
from editing.edit_pipeline import EditPipeline
from editing.evaluator import compute_clip_score

IMAGE_PATH = r"D:\DeepLearning\Proj9\test_output_0.png"
SOURCE_PROMPT = "a cute cat"
TARGET_PROMPT = "a cute cat wearing a hat"
GUIDANCE_SCALE = 7.5
NUM_STEPS = 50

EDIT_DIR = os.path.join(os.path.dirname(__file__), "results", "edits")
os.makedirs(EDIT_DIR, exist_ok=True)

image = Image.open(IMAGE_PATH).resize((512, 512))

# ===== 1. DDIM Inversion 编辑 =====
print("=" * 50)
print("1. DDIM Inversion 编辑")
print("=" * 50)
ddim_inv = DDIMInversion()
print("Inversion...")
x_T_ddim, _ = ddim_inv.invert(image, SOURCE_PROMPT, num_inversion_steps=NUM_STEPS)
print("Editing...")
editor_ddim = EditPipeline(pipe=ddim_inv.pipe)
edit_ddim = editor_ddim.edit_with_ddim_inversion(
    x_T_ddim, SOURCE_PROMPT, TARGET_PROMPT,
    num_inference_steps=NUM_STEPS, guidance_scale=GUIDANCE_SCALE,
)
edit_ddim.save(os.path.join(EDIT_DIR, "test_cat_ddim_edit.png"))
print("DDIM 编辑完成")

# 释放 ddim 的显存
del ddim_inv, x_T_ddim, editor_ddim
torch.cuda.empty_cache()

# ===== 2. Null-text Inversion 编辑 =====
print("\n" + "=" * 50)
print("2. Null-text Inversion 编辑")
print("=" * 50)
null_inv = NullTextInversion()
print("Inversion + 优化 null-text...")
x_T_null, null_embeds, _ = null_inv.invert(
    image, SOURCE_PROMPT,
    num_inversion_steps=20,
    guidance_scale=GUIDANCE_SCALE,
    optimization_steps=5,
    learning_rate=0.002,
)
print("Editing...")
editor_null = EditPipeline(pipe=null_inv.pipe)
edit_null = editor_null.edit_with_null_text_inversion(
    x_T_null, SOURCE_PROMPT, TARGET_PROMPT,
    null_embeds,
    num_inference_steps=20,
    guidance_scale=GUIDANCE_SCALE,
)
edit_null.save(os.path.join(EDIT_DIR, "test_cat_null_edit.png"))
print("Null-text 编辑完成")

# ===== 3. CLIP Score 评估 =====
print("\n" + "=" * 50)
print("3. 编辑结果评估")
print("=" * 50)
clip_ddim = compute_clip_score(edit_ddim, TARGET_PROMPT)
clip_null = compute_clip_score(edit_null, TARGET_PROMPT)
print(f"DDIM 编辑      CLIP Score: {clip_ddim:.2f}")
print(f"Null-text 编辑  CLIP Score: {clip_null:.2f}")
print(f"\n结果保存在: {EDIT_DIR}")
