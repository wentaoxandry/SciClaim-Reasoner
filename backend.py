"""
VLM backend via vLLM OpenAI-compatible API.

Supports any multimodal model served by vLLM, including:
  Qwen/Qwen3.6-35B-A3B               (Alibaba,        Apache 2.0)
  microsoft/Phi-3.5-vision-instruct   (Microsoft,      MIT)
  OpenGVLab/InternVL2_5-8B            (Shanghai AI Lab, MIT)
  llava-hf/llava-v1.6-mistral-7b-hf  (Academic,       Apache 2.0)
  deepseek-ai/deepseek-vl2-small      (DeepSeek,       MIT)

All models are served through the same OpenAI-compatible endpoint, so
a single backend class handles all of them.  Output and log files are
placed under a per-model subdirectory derived from `model_to_slug()`.
"""
from __future__ import annotations

import base64
import io
import re
from typing import Any, Dict, List

from openai import OpenAI

from config import ModelConfig

# Maximum dimension caps.  Images exceeding either limit are proportionally
# downscaled so the longer constrained axis hits the cap.
_MAX_WIDTH  = 2048
_MAX_HEIGHT = 2048


# ── Slug utility ────────────────────────────────────────────────────────────

def model_to_slug(model: str) -> str:
    """Convert a HuggingFace model name to a filesystem-safe slug.

    Examples
    --------
    "Qwen/Qwen3.6-35B-A3B"               → "qwen3.6-35b-a3b"
    "microsoft/Phi-3.5-vision-instruct"   → "phi-3.5-vision-instruct"
    "OpenGVLab/InternVL2_5-8B"            → "internvl2_5-8b"
    "llava-hf/llava-v1.6-mistral-7b-hf"  → "llava-v1.6-mistral-7b"
    "deepseek-ai/deepseek-vl2-small"      → "deepseek-vl2-small"
    """
    slug = model.lower()
    slug = slug.split("/")[-1]          # drop org prefix
    slug = slug.rstrip("-hf")           # strip trailing "-hf" (HF hub suffix)
    slug = re.sub(r"-instruct$", "", slug)  # optional: keep slug short
    slug = re.sub(r"[^a-z0-9._-]", "-", slug)  # replace any odd chars
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug


# ── Image encoding ───────────────────────────────────────────────────────────

def _encode_image(image_path: str) -> str:
    """Read an image file, downscale if oversized, return a base64 data URL."""
    from PIL import Image  # lazy import -- only needed at inference time

    img = Image.open(image_path)
    w, h = img.size

    scale = min(_MAX_WIDTH / w, _MAX_HEIGHT / h)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{data}"


# ── Backend ──────────────────────────────────────────────────────────────────

class VLMBackend:
    """Thin wrapper around the vLLM OpenAI-compatible API.

    Works with any vision-language model served by vLLM, regardless of
    the underlying architecture (Qwen-VL, Phi-Vision, InternVL, LLaVA,
    DeepSeek-VL2, …).
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 64,
        n: int = 1,
        enable_thinking: bool | None = None,
    ) -> List[str]:
        """Send a chat request and return n response strings."""
        extra_body = None
        if enable_thinking is not None:
            extra_body = {
                "chat_template_kwargs": {
                    "enable_thinking": enable_thinking,
                }
            }

        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            n=n,
            extra_body=extra_body,
        )
        outputs: List[str] = []
        for choice in response.choices:
            content = choice.message.content or ""
            if not content:
                # Qwen thinking models served through vLLM may place all generated
                # text in reasoning_content when max_tokens is too small to reach
                # the final answer. Returning it is better than silently dropping
                # the whole evidence parser output.
                content = getattr(choice.message, "reasoning_content", "") or ""
            outputs.append(content)
        return outputs

    def build_messages(
        self,
        text_prompt: str,
        image_paths: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Build OpenAI-compatible multimodal messages.

        Images are appended after the text in the order given.
        For Task 1: one image (the evidence).
        For Task 2: two images (evidence_id_1 first, evidence_id_2 second).
        """
        content: List[Dict[str, Any]] = [{"type": "text", "text": text_prompt}]
        for img_path in image_paths:
            content.append({
                "type": "image_url",
                "image_url": {"url": _encode_image(img_path)},
            })
        return [{"role": "user", "content": content}]
