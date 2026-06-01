from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Directory where generated product images live
IMAGE_DIR = Path("data") / "images"

IMAGE_SIMILARITY_THRESHOLD = 0.55


def image_histogram(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((128, 128))
    data = np.array(image, dtype=np.float32) / 255.0
    hist = []
    for channel in range(3):
        channel_data = data[..., channel]
        hist_channel, _ = np.histogram(channel_data, bins=32, range=(0, 1), density=True)
        hist.append(hist_channel)
    return np.concatenate(hist)


def average_hash(image: Image.Image, size: int = 8) -> np.ndarray:
    img = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.uint8)
    mean = arr.mean()
    return (arr > mean).astype(np.uint8)


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a.flatten() != b.flatten()))


def find_similar_product(
    upload: Image.Image,
    products: list[dict[str, Any]],
    mode: str = "combined",
    hist_weight: float = 0.55,
    threshold: float = IMAGE_SIMILARITY_THRESHOLD,
) -> dict[str, Any] | None:
    upload_hist = image_histogram(upload)
    upload_ahash = average_hash(upload)

    best = None
    best_score = -1.0
    for product in products:
        product_image_path = IMAGE_DIR / product["image"]
        if not product_image_path.exists():
            continue
        try:
            with Image.open(product_image_path) as prod_img:
                prod_hist = image_histogram(prod_img)
                prod_ahash = average_hash(prod_img)

                hist_dist = np.linalg.norm(upload_hist - prod_hist)
                hist_sim = 1.0 / (1.0 + hist_dist)

                num_bits = prod_ahash.size
                ham = hamming_distance(upload_ahash, prod_ahash)
                hash_sim = 1.0 - (ham / float(num_bits))

                if mode == "hist_only":
                    score = hist_sim
                elif mode == "hash_only":
                    score = hash_sim
                else:
                    hw = float(hist_weight)
                    hw = max(0.0, min(1.0, hw))
                    score = hw * hist_sim + (1.0 - hw) * hash_sim
        except Exception:
            continue

        if score > best_score:
            best_score = score
            best = product

    if best_score < threshold:
        return None
    return best
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

IMAGE_DIR = Path("data") / "images"


def image_histogram(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((128, 128))
    data = np.array(image, dtype=np.float32) / 255.0
    hist = []
    for channel in range(3):
        channel_data = data[..., channel]
        hist_channel, _ = np.histogram(channel_data, bins=32, range=(0, 1), density=True)
        hist.append(hist_channel)
    return np.concatenate(hist)


def average_hash(image: Image.Image, size: int = 8) -> np.ndarray:
    img = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.uint8)
    mean = arr.mean()
    return (arr > mean).astype(np.uint8)


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a.flatten() != b.flatten()))


def find_similar_product(
    upload: Image.Image,
    products: list[dict[str, Any]],
    mode: str = "combined",
    hist_weight: float = 0.55,
    threshold: float = 0.55,
) -> dict[str, Any] | None:
    upload_hist = image_histogram(upload)
    upload_ahash = average_hash(upload)

    best = None
    best_score = -1.0
    for product in products:
        product_image_path = IMAGE_DIR / product["image"]
        if not product_image_path.exists():
            continue
        try:
            with Image.open(product_image_path) as prod_img:
                prod_hist = image_histogram(prod_img)
                prod_ahash = average_hash(prod_img)

                hist_dist = np.linalg.norm(upload_hist - prod_hist)
                hist_sim = 1.0 / (1.0 + hist_dist)

                num_bits = prod_ahash.size
                ham = hamming_distance(upload_ahash, prod_ahash)
                hash_sim = 1.0 - (ham / float(num_bits))

                if mode == "hist_only":
                    score = hist_sim
                elif mode == "hash_only":
                    score = hash_sim
                else:
                    hw = float(hist_weight)
                    hw = max(0.0, min(1.0, hw))
                    score = hw * hist_sim + (1.0 - hw) * hash_sim
        except Exception:
            continue

        if score > best_score:
            best_score = score
            best = product

    if best_score < threshold:
        return None
    return best


__all__ = [
    "IMAGE_DIR",
    "image_histogram",
    "average_hash",
    "hamming_distance",
    "find_similar_product",
]
