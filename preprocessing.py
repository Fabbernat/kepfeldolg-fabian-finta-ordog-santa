import cv2
import numpy as np


def sharpen_and_mask(image_bgr):
    """Prepare dark text on a light background, as in the original GUI."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kernel = np.array([[0, -0.25, 0], [-0.25, 2, -0.25], [0, -0.25, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(gray, ddepth=-1, kernel=kernel)
    if np.median(gray) < 128:
        sharpened = cv2.bitwise_not(sharpened)
    return cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 9)
