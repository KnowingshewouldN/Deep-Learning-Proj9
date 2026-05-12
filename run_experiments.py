"""实验运行主脚本"""
import os
import sys

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image
from inversion.ddim_inversion import DDIMInversion
from inversion.null_text_inversion import NullTextInversion
from editing.edit_pipeline import EditPipeline
from editing.evaluator import evaluate_reconstruction, evaluate_editing
import csv


# ============ 配置 ============
TEST_IMAGES = [
    # (图像路径, source_prompt, target_prompt)
    # TODO: 填入你的测试图像路径和 prompt
]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RECON_DIR = os.path.join(RESULTS_DIR, "reconstructions")
EDIT_DIR = os.path.join(RESULTS_DIR, "edits")


def ensure_dirs():
    os.makedirs(RECON_DIR, exist_ok=True)
    os.makedirs(EDIT_DIR, exist_ok=True)


def run_reconstruction_experiment():
    """实验1: 方法对比 - 重建质量"""
    print("=" * 60)
    print("实验1: DDIM vs Null-text 重建对比")
    print("=" * 60)

    ddim_inv = DDIMInversion()
    null_inv = NullTextInversion()
    results = []

    for img_path, src_prompt, tgt_prompt in TEST_IMAGES:
        image = Image.open(img_path).resize((512, 512))
        name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n处理: {name}")

        # --- DDIM Inversion + 重建 ---
        print("  DDIM Inversion...")
        x_T_ddim, traj_ddim = ddim_inv.invert(image, src_prompt)
        recon_ddim = ddim_inv.reconstruct(x_T_ddim, src_prompt)
        recon_ddim.save(os.path.join(RECON_DIR, f"{name}_ddim_recon.png"))

        ddim_metrics = evaluate_reconstruction(image, recon_ddim)
        print(f"  DDIM 重建指标: {ddim_metrics}")

        # --- Null-text Inversion + 重建 ---
        print("  Null-text Inversion (需要较长时间)...")
        x_T_null, null_embeds, traj_null = null_inv.invert(image, src_prompt)
        recon_null = null_inv.reconstruct(x_T_null, src_prompt, null_embeds)
        recon_null.save(os.path.join(RECON_DIR, f"{name}_null_recon.png"))

        null_metrics = evaluate_reconstruction(image, recon_null)
        print(f"  Null-text 重建指标: {null_metrics}")

        results.append({
            "image": name,
            "method": "DDIM",
            "PSNR": ddim_metrics["PSNR"],
            "SSIM": ddim_metrics["SSIM"],
            "LPIPS": ddim_metrics["LPIPS"],
        })
        results.append({
            "image": name,
            "method": "Null-text",
            "PSNR": null_metrics["PSNR"],
            "SSIM": null_metrics["SSIM"],
            "LPIPS": null_metrics["LPIPS"],
        })

    return results


def run_editing_experiment():
    """实验2: 方法对比 - 编辑质量"""
    print("\n" + "=" * 60)
    print("实验2: DDIM vs Null-text 编辑对比")
    print("=" * 60)

    ddim_inv = DDIMInversion()
    null_inv = NullTextInversion()
    editor = EditPipeline()
    results = []

    for img_path, src_prompt, tgt_prompt in TEST_IMAGES:
        image = Image.open(img_path).resize((512, 512))
        name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"\n处理: {name}")

        # DDIM 编辑
        x_T_ddim, _ = ddim_inv.invert(image, src_prompt)
        edit_ddim = editor.edit_with_ddim_inversion(
            x_T_ddim, src_prompt, tgt_prompt
        )
        edit_ddim.save(os.path.join(EDIT_DIR, f"{name}_ddim_edit.png"))

        clip_ddim = evaluate_editing(edit_ddim, tgt_prompt)
        print(f"  DDIM 编辑 CLIP Score: {clip_ddim}")

        # Null-text 编辑
        x_T_null, null_embeds, _ = null_inv.invert(image, src_prompt)
        edit_null = editor.edit_with_null_text_inversion(
            x_T_null, src_prompt, tgt_prompt, null_embeds
        )
        edit_null.save(os.path.join(EDIT_DIR, f"{name}_null_edit.png"))

        clip_null = evaluate_editing(edit_null, tgt_prompt)
        print(f"  Null-text 编辑 CLIP Score: {clip_null}")

        results.append({
            "image": name,
            "method": "DDIM",
            "CLIP_Score": clip_ddim["CLIP_Score"],
        })
        results.append({
            "image": name,
            "method": "Null-text",
            "CLIP_Score": clip_null["CLIP_Score"],
        })

    return results


def save_metrics_csv(all_results, filename="metrics.csv"):
    """保存指标到 CSV"""
    filepath = os.path.join(RESULTS_DIR, filename)
    if not all_results:
        return
    fieldnames = list(all_results[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n指标已保存到 {filepath}")


if __name__ == "__main__":
    ensure_dirs()

    if not TEST_IMAGES:
        print("请先在 TEST_IMAGES 中配置测试图像路径和 prompt")
        print("格式: [(图像路径, source_prompt, target_prompt), ...]")
        sys.exit(1)

    recon_results = run_reconstruction_experiment()
    edit_results = run_editing_experiment()
    save_metrics_csv(recon_results + edit_results)
    print("\n全部实验完成！")
