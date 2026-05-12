"""评估模块：PSNR / SSIM / LPIPS / CLIP Score"""
import torch
import numpy as np
from PIL import Image


def _to_tensor(image):
    """PIL Image 转 [0,1] tensor"""
    if isinstance(image, Image.Image):
        image = np.array(image).astype(np.float32) / 255.0
        return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    return image


def compute_psnr(img1, img2):
    """计算 PSNR (dB)"""
    img1_t = _to_tensor(img1)
    img2_t = _to_tensor(img2)
    mse = torch.mean((img1_t - img2_t) ** 2).item()
    if mse == 0:
        return float("inf")
    return 10 * np.log10(1.0 / mse)


def compute_ssim(img1, img2, window_size=11):
    """计算 SSIM"""
    img1_t = _to_tensor(img1)
    img2_t = _to_tensor(img2)

    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2

    # 均值
    mu1 = _avg_pool(img1_t, window_size)
    mu2 = _avg_pool(img2_t, window_size)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _avg_pool(img1_t ** 2, window_size) - mu1_sq
    sigma2_sq = _avg_pool(img2_t ** 2, window_size) - mu2_sq
    sigma12 = _avg_pool(img1_t * img2_t, window_size) - mu1_mu2

    ssim_map = (
        (2 * mu1_mu2 + C1)
        * (2 * sigma12 + C2)
        / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    )
    return ssim_map.mean().item()


def _avg_pool(img, window_size):
    """简单均值池化"""
    import torch.nn.functional as F

    channels = img.shape[1]
    kernel = torch.ones(channels, 1, window_size, window_size) / (window_size ** 2)
    kernel = kernel.to(img.device, img.dtype)
    pad = window_size // 2
    return F.conv2d(img, kernel, padding=pad, groups=channels)


def compute_lpips(img1, img2):
    """计算 LPIPS（感知相似度，越低越相似）"""
    import lpips

    loss_fn = lpips.LPIPS(net="vgg").eval()

    def _to_lpips_tensor(image):
        if isinstance(image, Image.Image):
            image = np.array(image).astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        return image * 2 - 1  # normalize to [-1, 1]

    img1_t = _to_lpips_tensor(img1)
    img2_t = _to_lpips_tensor(img2)
    return loss_fn(img1_t, img2_t).item()


def compute_clip_score(image, text):
    """计算 CLIP Score（文本-图像一致性，越高越好）"""
    import clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)

    image_input = preprocess(image).unsqueeze(0).to(device)
    text_input = clip.tokenize([text]).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_input)

    # 余弦相似度
    similarity = torch.nn.functional.cosine_similarity(
        image_features, text_features
    ).item()
    return similarity * 100  # 缩放到 0-100 范围


def evaluate_reconstruction(original, reconstructed):
    """汇总重建指标"""
    return {
        "PSNR": compute_psnr(original, reconstructed),
        "SSIM": compute_ssim(original, reconstructed),
        "LPIPS": compute_lpips(original, reconstructed),
    }


def evaluate_editing(edited_image, target_prompt):
    """汇总编辑指标"""
    return {
        "CLIP_Score": compute_clip_score(edited_image, target_prompt),
    }
