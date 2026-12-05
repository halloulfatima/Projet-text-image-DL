"""Lazy-loading text-to-image pipeline for one-model-at-a-time inference."""

from __future__ import annotations

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)


class DiffusionEngine:
    """Load, run, and release one configured Diffusers pipeline."""

    def __init__(self) -> None:
        self.pipeline: Any | None = None
        self.model_config: dict[str, Any] | None = None
        self.torch: Any | None = None

    def load(self, model_config: dict[str, Any]) -> None:
        """Load a model in half precision and move it to the available device."""
        self.release()
        try:
            import torch
            import diffusers
            from diffusers import AutoPipelineForText2Image
        except ImportError as error:
            raise RuntimeError(
                "GPU generation requires torch and diffusers; install the Colab dependencies."
            ) from error
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for real image generation.")
        dtype = getattr(torch, model_config["torch_dtype"])
        LOGGER.info("Loading %s on CUDA in %s", model_config["repository"], dtype)
        pipeline = AutoPipelineForText2Image.from_pretrained(
            model_config["repository"],
            torch_dtype=dtype,
            variant="fp16",
            use_safetensors=True,
        )
        scheduler_type = getattr(diffusers, model_config["scheduler"], None)
        if scheduler_type is None or not hasattr(scheduler_type, "from_config"):
            raise ValueError(f"Unsupported Diffusers scheduler: {model_config['scheduler']}")
        pipeline.scheduler = scheduler_type.from_config(pipeline.scheduler.config)
        pipeline.to("cuda")
        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing()
        self.pipeline = pipeline
        self.model_config = model_config
        self.torch = torch

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        width: int,
        height: int,
        steps: int,
        guidance_scale: float,
        prompt_label: str = "interactive prompt",
    ) -> Any:
        """Generate one PIL image with a deterministic CUDA random generator."""
        if self.pipeline is None or self.torch is None:
            raise RuntimeError("Load a diffusion model before generating an image.")
        self._warn_if_prompt_truncated(prompt, prompt_label)
        generator = self.torch.Generator(device="cuda").manual_seed(int(seed))
        result = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
        )
        if not result.images:
            raise RuntimeError("The diffusion pipeline returned no image.")
        return result.images[0]

    def _warn_if_prompt_truncated(self, prompt: str, prompt_label: str) -> None:
        """Report prompts exceeding any active CLIP tokenizer's input limit."""
        assert self.pipeline is not None
        tokenizers = [
            getattr(self.pipeline, name, None)
            for name in ("tokenizer", "tokenizer_2")
        ]
        for tokenizer in (item for item in tokenizers if item is not None):
            encoded = tokenizer(
                prompt,
                truncation=False,
                add_special_tokens=True,
                return_tensors="pt",
            )
            token_count = int(encoded["input_ids"].shape[-1])
            maximum = int(tokenizer.model_max_length)
            if token_count > maximum:
                LOGGER.warning(
                    "Prompt %s exceeds CLIP token limit: %d tokens, limit %d.",
                    prompt_label,
                    token_count,
                    maximum,
                )

    def release(self) -> None:
        """Release model memory before another model is loaded."""
        self.pipeline = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        self.torch = None
        self.model_config = None
