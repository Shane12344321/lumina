"""
VLM Verification Service — uses Moondream2 to verify whether a queried
object is actually present in a CLIP-matched frame.

The model is lazy-loaded on first call so it doesn't slow down backend startup.
"""

import io
import logging
from PIL import Image

logger = logging.getLogger(__name__)

# Lazy-loaded globals
_model = None
_tokenizer = None
_loading = False


def _load_model():
    """Download and load Moondream2 on first use (~3.6 GB, cached after first run)."""
    global _model, _tokenizer, _loading

    if _model is not None:
        return

    if _loading:
        return

    _loading = True
    logger.info("Loading Moondream2 VLM (first call — this may take a minute)...")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        model_id = "vikhyatk/moondream2"
        revision = "2025-01-09"

        dtype = torch.float32  # CPU-safe default

        _tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        _model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            revision=revision,
            torch_dtype=dtype,
        )
        _model.eval()

        logger.info("Moondream2 VLM loaded successfully.")
    except Exception as exc:
        logger.error("Failed to load Moondream2: %s", exc)
        _model = None
        _tokenizer = None
    finally:
        _loading = False


def verify_object(image_bytes: bytes, object_name: str) -> bool:
    """
    Ask Moondream2: "Is there a {object_name} clearly visible in this image?"
    Returns True if the model confirms the object is present, False otherwise.
    """
    _load_model()
    if _model is None or _tokenizer is None:
        logger.warning("VLM not available — skipping verification (allowing frame).")
        return True  # Fail-open: if VLM can't load, don't block results

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        enc_image = _model.encode_image(image)

        prompt = (
            f"Is there a {object_name} clearly visible in this image? "
            f"Answer only 'yes' or 'no'."
        )
        answer = _model.answer_question(enc_image, prompt, _tokenizer)
        answer_clean = answer.strip().lower().rstrip(".")

        logger.info("VLM verification for '%s': answer='%s'", object_name, answer_clean)

        return answer_clean.startswith("yes")

    except Exception as exc:
        logger.error("VLM verification failed: %s", exc)
        return True  # Fail-open on errors


def describe_image(image_bytes: bytes) -> str:
    """Ask Moondream2 to describe what it sees in the image."""
    _load_model()
    if _model is None or _tokenizer is None:
        return "VLM not available."

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        enc_image = _model.encode_image(image)
        answer = _model.answer_question(
            enc_image, "Describe what you see in this image.", _tokenizer
        )
        return answer.strip()
    except Exception as exc:
        logger.error("VLM describe failed: %s", exc)
        return "Could not describe the image."
