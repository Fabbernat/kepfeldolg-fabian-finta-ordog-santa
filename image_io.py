import cv2
import numpy as np

from algorithm import detect_text
from config import (
    IMAGE_EXTENSIONS, IMAGE_FOLDER, RESULTS_FOLDER,
    SAMPLE_CATEGORY_ORDER, SAMPLE_IMAGE_ORDER,
)


def list_images(folder, *, include_categories=False):
    folders = [folder]
    if include_categories:
        folders.extend(folder / category for category in SAMPLE_CATEGORY_ORDER
                       if (folder / category).is_dir())
    files = [
        path
        for directory in folders
        for path in sorted(directory.iterdir(), key=lambda p: (p.name.casefold(), p.name))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if include_categories and SAMPLE_IMAGE_ORDER:
        priority = {name.casefold(): index for index, name in enumerate(SAMPLE_IMAGE_ORDER)}
        files.sort(key=lambda path: priority.get(path.name.casefold(), len(priority)))
    return files


def select_images(folder, mode, start, count):
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Nem található a képmappa: {folder}"
        )

    if count < 1 or start < 1:
        raise ValueError(
            "A darabszám és a kezdősorszám legalább 1 legyen!"
        )

    files = list_images(folder, include_categories=folder.resolve() == IMAGE_FOLDER.resolve())

    if mode == "range":
        return files[start - 1:start - 1 + count]

    if mode == "last":
        return files[-count:]

    if mode == "recent":
        return sorted(
            files,
            key=lambda p: (
                -p.stat().st_mtime_ns,
                p.name.casefold(),
                p.name
            )
        )[:count]

    raise ValueError("Ismeretlen kiválasztási mód.")


def load_image(path):
    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("A kép nem olvasható.")

    return image


def write_if_missing(output, data):
    try:
        file = output.open("xb")
    except FileExistsError:
        return

    try:
        with file:
            file.write(data)
    except OSError:
        output.unlink(missing_ok=True)
        raise

    print(f"Mentve: {output.name}")


def save_results(files):
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    for index, path in enumerate(files[:20], start=1):
        prefix = f"{index:02d}_{path.stem}"

        original_output = (
            RESULTS_FOLDER / f"{prefix}_eredeti{path.suffix}"
        )

        result_output = (
            RESULTS_FOLDER / f"{prefix}_detektalt.png"
        )

        try:
            if not original_output.exists():
                write_if_missing(
                    original_output, path.read_bytes()
                )

            if result_output.exists():
                continue

            image = load_image(path)
            result, _, _ = detect_text(image)

            ok, png = cv2.imencode(".png", result)

            if not ok:
                raise ValueError("A PNG-kódolás sikertelen.")

            write_if_missing(
                result_output, png.tobytes()
            )

        except (OSError, ValueError, cv2.error) as error:
            print(f"Mentési hiba ({path.name}): {error}")
