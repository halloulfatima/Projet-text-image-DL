"""Clearly marked synthetic placeholders for CPU-only interface checks."""

from __future__ import annotations

import hashlib
import random

from PIL import Image, ImageDraw


def create_mock_image(prompt: str, seed: int = 0, size: int = 512) -> Image.Image:
    """Create a deterministic geometric placeholder, not a model result."""
    digest = hashlib.sha256(f"{prompt}|{seed}".encode("utf-8")).digest()
    randomizer = random.Random(int.from_bytes(digest[:8], "big"))
    background = tuple(205 + value % 45 for value in digest[:3])
    image = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(image)
    for _ in range(10):
        x1 = randomizer.randrange(size)
        y1 = randomizer.randrange(size)
        extent = randomizer.randrange(max(8, size // 12), max(16, size // 3))
        color = tuple(randomizer.randrange(35, 210) for _ in range(3))
        draw.ellipse((x1, y1, min(size, x1 + extent), min(size, y1 + extent)), fill=color)
    draw.rectangle((8, 8, size - 8, 44), fill=(20, 20, 20))
    draw.text((18, 19), "MOCK — NOT AN EXPERIMENTAL IMAGE", fill=(255, 255, 255))
    return image
