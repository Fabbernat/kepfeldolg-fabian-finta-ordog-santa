from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

from algorithm import detect_text


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
RESULTS_FOLDER = Path(__file__).resolve().parent / "results"


def sharpen_and_mask(image_bgr):
    """A detektáláshoz 0 és 255 értékű, egycsatornás maszkot készít."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kernel = np.array(
        [[0, -0.25, 0], [-0.25, 2, -0.25], [0, -0.25, 0]],
        dtype=np.float32,
    )
    sharpened = cv2.filter2D(gray, ddepth=-1, kernel=kernel)

    # A világos szöveget is sötét előtérként adjuk át a detektornak.
    if np.median(gray) < 128:
        sharpened = cv2.bitwise_not(sharpened)

    return cv2.adaptiveThreshold(
        sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 9
    )


class TextDetectorApp:
    def __init__(self, root):
        self.root = root
        self.files = []
        self.index = 0
        self.rotations = {}
        self.original = None
        self.result = None

        root.title("Szövegdetektálás")
        width = min(1400, root.winfo_screenwidth() - 80)
        height = min(850, root.winfo_screenheight() - 100)
        root.geometry(f"{width}x{height}")

        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill="x")

        actions = [
            ("Kép megnyitása", self.open_image),
            ("Mappa megnyitása", self.open_folder),
            ("Előző", lambda: self.navigate(-1)),
            ("Következő", lambda: self.navigate(1)),
            ("Forgatás", self.rotate),
            ("Mentés", self.save),
        ]

        for text, command in actions:
            ttk.Button(toolbar, text=text, command=command).pack(side="left", padx=3)

        self.auto_deskew = tk.BooleanVar(master=root, value=False)
        ttk.Checkbutton(
            toolbar,
            text="Automatikus kiegyenesítés",
            variable=self.auto_deskew,
            command=self.refresh_processing,
        ).pack(side="left", padx=3)

        self.preprocessing = tk.BooleanVar(master=root, value=True)
        ttk.Checkbutton(
            toolbar,
            text="Élesítés és bináris maszk",
            variable=self.preprocessing,
            command=self.refresh_processing,
        ).pack(side="left", padx=3)

        panels = ttk.Frame(root)
        panels.pack(fill="both", expand=True)
        panels.columnconfigure(0, weight=1, uniform="pictures")
        panels.columnconfigure(1, weight=1, uniform="pictures")
        panels.rowconfigure(1, weight=1)

        self.labels = []
        for column, title in enumerate(("Eredeti", "Detektált")):
            ttk.Label(panels, text=title).grid(row=0, column=column)
            label = tk.Label(panels, bg="#252525")
            label.grid(row=1, column=column, sticky="nsew", padx=4, pady=4)
            label.bind("<Configure>", self.redraw)
            self.labels.append(label)

        self.status = tk.StringVar(value="Nyiss meg egy képet vagy egy mappát.")
        ttk.Label(root, textvariable=self.status, padding=8).pack(fill="x")
        ttk.Label(
            root,
            text="Bal / jobb nyíl: lapozás | R: forgatás | Ctrl+S: mentés | Esc: kilépés",
            padding=8,
        ).pack(fill="x")

        root.bind("<Left>", lambda event: self.navigate(-1))
        root.bind("<Right>", lambda event: self.navigate(1))
        root.bind("<r>", lambda event: self.rotate())
        root.bind("<R>", lambda event: self.rotate())
        root.bind("<Control-s>", lambda event: self.save())
        root.bind("<Escape>", lambda event: root.destroy())

    def open_image(self):
        filename = filedialog.askopenfilename(
            parent=self.root,
            title="Kép kiválasztása",
            filetypes=[
                ("Képek", tuple("*" + ext for ext in sorted(IMAGE_EXTENSIONS))),
                ("Minden fájl", "*.*"),
            ],
        )
        if filename:
            self.files = [Path(filename)]
            self.index = 0
            self.process()

    def open_folder(self):
        folder = filedialog.askdirectory(parent=self.root)
        if not folder:
            return

        try:
            files = sorted(
                (
                    path for path in Path(folder).iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=lambda path: (path.name.casefold(), path.name),
            )
        except OSError as error:
            messagebox.showerror("Mappamegnyitási hiba", str(error))
            return

        if not files:
            messagebox.showinfo("Üres mappa", "Nincs támogatott kép a mappában.")
            return

        self.files = files
        self.index = 0
        self.process()

    def navigate(self, step):
        if self.files:
            self.index = (self.index + step) % len(self.files)
            self.process()

    def rotate(self):
        if self.files:
            path = self.files[self.index]
            self.rotations[path] = (self.rotations.get(path, 0) + 1) % 4
            self.process()

    def refresh_processing(self):
        if self.files:
            self.process()

    def process(self):
        path = self.files[self.index]
        self.original = None
        self.result = None
        for label in self.labels:
            label.configure(image="")
            label.image = None

        self.status.set(f"Betöltés… {path.name}")
        self.root.update_idletasks()

        try:
            with Image.open(path) as image:
                loaded = ImageOps.exif_transpose(image).convert("RGBA")
                background = Image.new("RGBA", loaded.size, "white")
                original = Image.alpha_composite(background, loaded).convert("RGB")

            angle = -90 * self.rotations.get(path, 0)
            self.original = original.rotate(angle, expand=True)
        except Exception as error:
            self.status.set("A képet nem sikerült megnyitni.")
            messagebox.showerror(
                "Képbetöltési hiba", f"{path}\n\n{error}"
            )
            return

        self.redraw()
        self.status.set(f"Feldolgozás… {path.name}")
        self.root.update_idletasks()

        try:
            image_bgr = cv2.cvtColor(
                np.array(self.original), cv2.COLOR_RGB2BGR
            )
            if self.auto_deskew.get():
                # Csak bekapcsolt állapotban töltjük be a kiegészítő modult.
                from deskew_module import kiegyenesites
                self.status.set(f"Kiegyenesítés… {path.name}")
                self.root.update_idletasks()
                image_bgr = kiegyenesites(image_bgr)

            if self.preprocessing.get():
                mask = sharpen_and_mask(image_bgr)
                image_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            result_bgr, characters, lines = detect_text(image_bgr)
            self.result = Image.fromarray(
                cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
            )
        except Exception as error:
            self.status.set("A kép megnyílt, de a detektálás sikertelen.")
            messagebox.showerror("Detektálási hiba", str(error))
            return

        self.redraw()
        self.status.set(
            f"{self.index + 1}/{len(self.files)} — {path.name} | "
            f"Karakterjelöltek: {characters} | Sorjelöltek: {lines}"
        )

    def redraw(self, event=None):
        for label, image in zip(
                self.labels,
                (self.original, self.result)
        ):
            if image is None:
                continue

            # Másolatot készítünk, így az eredeti
            # kép felbontása változatlan marad.
            preview = image.copy()

            preview.thumbnail(
                (
                    max(1, label.winfo_width()),
                    max(1, label.winfo_height())
                ),
                Image.Resampling.LANCZOS
            )

            photo = ImageTk.PhotoImage(
                preview,
                master=self.root
            )

            label.configure(image=photo)
            label.image = photo

    def save(self):
        if self.result is None:
            messagebox.showinfo("Mentés", "Előbb dolgozz fel egy képet.")
            return

        source = self.files[self.index]
        output = RESULTS_FOLDER / f"{source.name}_detektalt.png"

        try:
            RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as file:
                try:
                    self.result.save(file, format="PNG")
                except Exception:
                    file.close()
                    output.unlink(missing_ok=True)
                    raise
        except FileExistsError:
            messagebox.showinfo(
                "Már elmentve", f"A fájl már létezik:\n{output}"
            )
        except Exception as error:
            messagebox.showerror("Mentési hiba", str(error))
        else:
            self.status.set(f"Elmentve — {output.name}")


if __name__ == "__main__":
    root = tk.Tk()
    TextDetectorApp(root)
    root.mainloop()
