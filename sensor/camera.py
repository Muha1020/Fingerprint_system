import io
import base64
import numpy as np
from PIL import Image
from .base import BaseSensor


class CameraSensor(BaseSensor):
    """Accepts fingerprint images from a browser camera or file upload.

    The browser POSTs a base64-encoded data URL; this class decodes it
    into a grayscale numpy array that the processing pipeline can consume.
    """

    name = "Camera / Upload"

    def capture(self):
        raise NotImplementedError(
            "CameraSensor receives images from the browser. "
            "Call decode_base64() with the data URL from the frontend."
        )

    def decode_base64(self, b64_string: str) -> np.ndarray:
        """Decode a base64 data URL or raw base64 string to a grayscale numpy array."""
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_string)
        img = Image.open(io.BytesIO(img_bytes)).convert("L")
        return np.array(img)
