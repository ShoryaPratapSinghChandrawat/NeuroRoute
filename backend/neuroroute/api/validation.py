"""API boundary input validation for text, images, and audio (Section 6, 10, 11)."""

from __future__ import annotations

import base64
import binascii
import io

from PIL import Image

from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import ErrorCode, NeuroRouteError, QueryRequest

_ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "GIF", "BMP"}


def validate_query_request(req: QueryRequest, config: AppConfig) -> None:
    """Validate text length, image bytes/format/dimensions, and audio limits."""
    limits = config.policy.input_limits

    if not req.query or not req.query.strip():
        raise NeuroRouteError(ErrorCode.EMPTY_QUERY, "Query must not be empty.", status_code=400)

    if len(req.query) > limits.max_input_chars:
        raise NeuroRouteError(
            ErrorCode.OVERSIZE,
            f"Query exceeds maximum length of {limits.max_input_chars} characters.",
            status_code=413,
        )

    if req.audio_b64 is not None:
        if not config.policy.features.asr:
            raise NeuroRouteError(
                ErrorCode.UNSUPPORTED_MODALITY,
                "Audio modality (ASR) is disabled.",
                status_code=400,
            )
        try:
            raw_audio = base64.b64decode(req.audio_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise NeuroRouteError(
                ErrorCode.INVALID_MEDIA,
                "Malformed base64 audio payload.",
                status_code=400,
            ) from exc
        if len(raw_audio) > limits.max_audio_bytes:
            raise NeuroRouteError(
                ErrorCode.AUDIO_TOO_LARGE,
                f"Audio exceeds maximum size of {limits.max_audio_bytes} bytes.",
                status_code=413,
            )

    if req.image_b64 is not None:
        if not config.policy.features.vision:
            raise NeuroRouteError(
                ErrorCode.UNSUPPORTED_MODALITY,
                "Vision modality is disabled.",
                status_code=400,
            )
        b64_payload = req.image_b64
        if "," in b64_payload and b64_payload.strip().lower().startswith("data:"):
            b64_payload = b64_payload.split(",", 1)[1]
        try:
            raw_img = base64.b64decode(b64_payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise NeuroRouteError(
                ErrorCode.INVALID_MEDIA,
                "Malformed base64 image payload.",
                status_code=400,
            ) from exc

        if len(raw_img) > limits.max_image_bytes:
            raise NeuroRouteError(
                ErrorCode.IMAGE_TOO_LARGE,
                f"Image exceeds maximum size of {limits.max_image_bytes} bytes.",
                status_code=413,
            )

        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = limits.max_image_pixels
        try:
            with Image.open(io.BytesIO(raw_img)) as img:
                fmt = (img.format or "").upper()
                if fmt not in _ALLOWED_IMAGE_FORMATS:
                    raise NeuroRouteError(
                        ErrorCode.INVALID_MEDIA,
                        f"Unsupported or spoofed image format: {fmt or 'unknown'}.",
                        status_code=400,
                    )
                w, h = img.size
                if w * h > limits.max_image_pixels:
                    raise NeuroRouteError(
                        ErrorCode.INVALID_MEDIA,
                        f"Image pixel count ({w * h}) exceeds limit ({limits.max_image_pixels}).",
                        status_code=400,
                    )
                if max(w, h) > limits.max_image_side_px:
                    raise NeuroRouteError(
                        ErrorCode.INVALID_MEDIA,
                        f"Image side ({max(w, h)} px) exceeds limit ({limits.max_image_side_px}).",
                        status_code=400,
                    )
                img.verify()
        except NeuroRouteError:
            raise
        except Image.DecompressionBombError as exc:
            raise NeuroRouteError(
                ErrorCode.INVALID_MEDIA,
                "Image rejected as potential decompression bomb.",
                status_code=400,
            ) from exc
        except Exception as exc:
            raise NeuroRouteError(
                ErrorCode.INVALID_MEDIA,
                "Invalid or corrupted image file.",
                status_code=400,
            ) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max
