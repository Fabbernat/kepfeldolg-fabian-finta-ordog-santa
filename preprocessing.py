import cv2
import numpy as np


def estimate_deskew_angle(image_bgr):
    """Estimate a small correction from horizontal projections of text-like components."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 900 / max(gray.shape))
    if scale < 1:
        height, width = gray.shape
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    threshold_type = cv2.THRESH_BINARY if np.median(gray) < 128 else cv2.THRESH_BINARY_INV
    _, mask = cv2.threshold(gray, 0, 255, threshold_type | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    _, _, widths, heights, areas = stats.T
    candidates = ((widths >= 2) & (widths <= 100) & (heights >= 3)
                  & (heights <= 100) & (areas >= 5))
    candidates[0] = False
    if np.count_nonzero(candidates) < 6:
        return 0.0
    y, x = np.nonzero(candidates[labels])
    if len(x) < 50:
        return 0.0

    def score(angle):
        radians = np.deg2rad(angle)
        rows = np.rint(y * np.cos(radians) - x * np.sin(radians)).astype(np.intp)
        projection = np.bincount(rows - rows.min()).astype(np.float64)
        return np.dot(projection, projection)

    coarse_angle = max(range(-24, 25, 2), key=score)
    angle = max(np.arange(coarse_angle - 2, coarse_angle + 2.25, 0.25), key=score)
    if not 1 <= abs(angle) <= 25 or score(angle) < 1.15 * score(0):
        return 0.0
    return float(angle)


def rotate_image(image_bgr, angle):
    """Rotate on an expanded canvas with an estimated background color."""
    height, width = image_bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cosine, sine = np.abs(matrix[0, :2])
    rotated_width = int(np.ceil(width * cosine + height * sine))
    rotated_height = int(np.ceil(height * cosine + width * sine))
    matrix[:, 2] += ((rotated_width - width) / 2, (rotated_height - height) / 2)
    edges = np.concatenate((image_bgr[0], image_bgr[-1], image_bgr[:, 0], image_bgr[:, -1]))
    background = tuple(np.median(edges, axis=0).tolist())
    return cv2.warpAffine(image_bgr, matrix, (rotated_width, rotated_height),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=background)


def sharpen_and_mask(image_bgr):
    """Prepare dark text on a light background, as in the original GUI."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kernel = np.array([[0, -0.25, 0], [-0.25, 2, -0.25], [0, -0.25, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(gray, ddepth=-1, kernel=kernel)
    if np.median(gray) < 128:
        sharpened = cv2.bitwise_not(sharpened)
    return cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 9)
