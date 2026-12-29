"""Unchanged frozen input normalization and engineering quality checks."""
import hashlib
import io
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def prepare_image(data: bytes) -> tuple[Image.Image, bytes, dict]:
    if len(data) > 15 * 1024 * 1024:
        raise ValueError('图片超过15 MB，请在本地压缩后重试。')
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError('图片像素过大，请缩小至2500万像素以内。')
            source.verify()
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('文件无法解码为图片，请选择有效的JPG或PNG。') from exc
    gray = np.asarray(image.convert('L'))
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / gray.size
    quality = {'width': image.width, 'height': image.height, 'short_side': min(image.size),
               'pixel_count': image.width * image.height, 'grayscale_std': float(gray.std()),
               'entropy_bits': float(-(p * np.log2(p)).sum()),
               'blank_fraction': float(((gray <= 5) | (gray >= 250)).mean())}
    reasons = []
    if quality['short_side'] < 56 or quality['pixel_count'] < 6000:
        reasons.append('分辨率低于冻结的工程输入门限')
    if quality['grayscale_std'] < 5 or quality['entropy_bits'] < 2.5 or quality['blank_fraction'] > .92:
        reasons.append('图片接近纯色或有效信息不足')
    quality.update(passed=not reasons, reasons=reasons)
    out = io.BytesIO()
    image.save(out, format='PNG')
    return image, out.getvalue(), quality
