import io
import base64
import numpy as np
from PIL import Image


def load_from_base64(b64_string):
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    img = Image.open(io.BytesIO(img_bytes)).convert("L")
    return np.array(img)


def normalize_size(img, target=200):
    pil = Image.fromarray(img)
    pil = pil.resize((target, target), Image.LANCZOS)
    return np.array(pil)


def clahe_enhance(img):
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)
    except ImportError:
        # Fallback: global histogram equalization via numpy
        hist, _ = np.histogram(img.flatten(), 256, [0, 256])
        cdf = hist.cumsum()
        cdf_min = cdf[cdf > 0].min()
        lut = np.round(
            (cdf - cdf_min) / max(1, img.size - cdf_min) * 255
        ).astype(np.uint8)
        return lut[img]


def gabor_enhance(img):
    try:
        import cv2
        responses = []
        for theta in np.arange(0, np.pi, np.pi / 8):
            kernel = cv2.getGaborKernel(
                (15, 15), sigma=3.0, theta=theta,
                lambd=8.0, gamma=0.5, psi=0, ktype=cv2.CV_32F,
            )
            resp = cv2.filter2D(img.astype(np.float32), cv2.CV_32F, kernel)
            responses.append(resp)
        result = np.max(responses, axis=0)
        mn, mx = result.min(), result.max()
        if mx > mn:
            return ((result - mn) / (mx - mn) * 255).astype(np.uint8)
        return np.zeros_like(img)
    except ImportError:
        return img


def adaptive_binarize(img):
    try:
        import cv2
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    except ImportError:
        # Otsu via numpy
        hist, _ = np.histogram(img, 256, [0, 256])
        total = img.size
        best_thresh, best_var = 127, 0.0
        cumsum = cummean = 0
        img_sum = img.sum()
        for t in range(256):
            cumsum += hist[t]
            cummean += t * hist[t]
            if cumsum == 0 or cumsum == total:
                continue
            w0 = cumsum / total
            w1 = 1 - w0
            m0 = cummean / cumsum
            m1 = (img_sum - cummean) / max(1, total - cumsum)
            var = w0 * w1 * (m0 - m1) ** 2
            if var > best_var:
                best_var = var
                best_thresh = t
        return (img > best_thresh).astype(np.uint8) * 255


def preprocess_real(img_array):
    """Full pipeline for a real fingerprint image array (grayscale uint8).
    Returns (raw_gray, enhanced, binary) all at 200x200."""
    gray = normalize_size(img_array, 200)
    enhanced = clahe_enhance(gray)
    enhanced = gabor_enhance(enhanced)
    binary = adaptive_binarize(enhanced)
    return gray, enhanced, binary
