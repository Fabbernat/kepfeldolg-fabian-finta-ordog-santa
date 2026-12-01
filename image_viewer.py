import cv2
import numpy as np

from algorithm import detect_text
from image_io import select_images, load_image, save_results
from config import (
    IMAGE_FOLDER,
    SELECTION_MODE,
    START_INDEX,
    IMAGE_COUNT,
    DISPLAY_SCALE,
    MAX_WINDOW_WIDTH,
    MAX_WINDOW_HEIGHT
)


def get_display_size():
    width = MAX_WINDOW_WIDTH
    height = MAX_WINDOW_HEIGHT

    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()

        try:
            width = min(
                width, root.winfo_screenwidth() - 100
            )

            height = min(
                height, root.winfo_screenheight() - 150
            )
        finally:
            root.destroy()

    except Exception:
        pass

    return max(320, width), max(200, height)


def build_preview(
    image, result, index, total,
    components, lines, window_size
):
    max_w, max_h = window_size
    h, w = image.shape[:2]

    scale = min(
        DISPLAY_SCALE,
        (max_w - 12) / (2 * w),
        (max_h - 90) / h
    )

    new_width = max(1, int(w * scale))
    new_height = max(1, int(h * scale))

    canvas = np.full(
        (new_height + 90, max(2 * new_width + 12, 320), 3),
        35,
        dtype=np.uint8
    )

    panels = (
        (image, 0, "Eredeti"),
        (result, new_width + 12, "Detektalt")
    )

    for panel, x, title in panels:
        canvas[
            40:40 + new_height,
            x:x + new_width
        ] = cv2.resize(panel, (new_width, new_height))

        cv2.putText(
            canvas, title, (x + 5, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (240, 240, 240), 1
        )

    cv2.putText(
        canvas,
        f"{index + 1}/{total} | "
        f"Karakterjeloltek: {components} | Sorok: {lines}",
        (5, new_height + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (240, 240, 240), 1
    )

    cv2.putText(
        canvas,
        "Jobbra / N / Space: kovetkezo | "
        "Balra / P: elozo | R: forgatas | Q / Esc: kilepes",
        (5, new_height + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4, (240, 240, 240), 1
    )

    return canvas


def main():
    if DISPLAY_SCALE <= 0:
        raise ValueError("A méret legyen pozitív!")

    files = select_images(
        IMAGE_FOLDER,
        SELECTION_MODE,
        START_INDEX,
        IMAGE_COUNT
    )

    if not files:
        print("Nincs kép a kiválasztott tartományban.")
        return

    save_results(files)

    print(f"Kiválasztott képek ({len(files)}):")

    for i, path in enumerate(files, 1):
        print(f"  {i}. {path.name}")

    window = "Szovegdetektalas - kepnezegeto"
    window_size = get_display_size()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    rotations = {}
    index = 0
    refresh = True

    try:
        while True:
            if refresh:
                path = files[index]

                print(f"\n[{index + 1}/{len(files)}] {path.name}")

                try:
                    image = load_image(path)

                except (OSError, ValueError, cv2.error) as error:
                    print(f"Beolvasási hiba: {error}")

                    canvas = np.full(
                        (180, 700, 3), 35, dtype=np.uint8
                    )

                    cv2.putText(
                        canvas,
                        "Nem olvashato a kep.",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (240, 240, 240), 1
                    )

                else:
                    image = np.ascontiguousarray(
                        np.rot90(image, -rotations.get(path, 0))
                    )

                    result, components, lines = detect_text(image)

                    print(
                        f"Karakterjelöltek: {components}; "
                        f"Szövegsorjelöltek: {lines}"
                    )

                    canvas = build_preview(
                        image, result, index, len(files),
                        components, lines, window_size
                    )

                cv2.imshow(window, canvas)

                cv2.setWindowTitle(
                    window,
                    f"{index + 1}/{len(files)} - {path.name}"
                )

                refresh = False

            key = cv2.waitKeyEx(50)

            if key in (27, ord("q"), ord("Q")):
                break

            if cv2.getWindowProperty(
                window, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

            if key in (
                32, ord("n"), ord("N"),
                2555904, 65363, 16777236
            ):
                index = (index + 1) % len(files)
                refresh = True

            elif key in (ord("r"), ord("R")):
                path = files[index]
                rotations[path] = (
                    rotations.get(path, 0) + 1
                ) % 4
                refresh = True

            elif key in (
                ord("p"), ord("P"),
                2424832, 65361, 16777234
            ):
                index = (index - 1) % len(files)
                refresh = True

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()