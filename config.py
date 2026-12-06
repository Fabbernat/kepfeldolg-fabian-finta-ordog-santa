from pathlib import Path

BASE_FOLDER = Path(__file__).resolve().parent

IMAGE_FOLDER = BASE_FOLDER / "sample_images"
RESULTS_FOLDER = BASE_FOLDER / "results"

SAMPLE_CATEGORY_ORDER = ("no_text", "easy", "hard")
SAMPLE_IMAGE_ORDER = ()  # Az itt felsorolt fájlnevek kerülnek előre, a megadott sorrendben.

SELECTION_MODE = "range"
START_INDEX = 1
IMAGE_COUNT = 20

DISPLAY_SCALE = 1.2
MAX_WINDOW_WIDTH = 1500
MAX_WINDOW_HEIGHT = 850

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}
