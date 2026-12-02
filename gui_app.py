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

            if self.preprocessing.get():
                mask = sharpen_and_mask(image_bgr)
                image_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            result_bgr, characters, lines = detect_text(image_bgr)
            self.result = Image.fromarray(
                cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
            )

            # NEW STUFF
            origrgb = np.array(self.original);

            gray = cv2.cvtColor(np.array(self.original), cv2.COLOR_RGB2GRAY)
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 9)
            cont, hier = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            rgbth = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)

            for cnt in cont:
                approx = cv2.approxPolyDP(cnt,0.02*cv2.arcLength(cnt,True),True)
                if len(approx) == 4:
                    cv2.drawContours(rgbth, [cnt], -1, (255, 0, 0), 3, lineType = -1)

            bilat = cv2.bilateralFilter(gray, 5, 175, 175)

            kernel = np.ones((5,5),np.uint8)
            dilate = cv2.dilate(origrgb, kernel, iterations = 6)
            thresh = cv2.adaptiveThreshold(cv2.cvtColor(dilate, cv2.COLOR_RGB2GRAY), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 9)
            rgbth = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)

            canny = cv2.Canny(gray, 75, 200)
            cont, hier = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            col = cv2.cvtColor(canny, cv2.COLOR_GRAY2RGB)
            cont = sorted(cont, key=cv2.contourArea, reverse=True)

            for cnt in [cont[0]]:
                approx = cv2.approxPolyDP(cnt,0.01*cv2.arcLength(cnt,True),True)
                if len(approx) == 4:
                    cv2.drawContours(rgbth, [cnt], -1, (255, 0, 0), 3)


            # WORKING
            gray = cv2.cvtColor(origrgb, cv2.COLOR_RGB2GRAY)
            med = cv2.medianBlur(gray, 5)

            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharp = cv2.filter2D(med, -1, kernel)
            #adapt = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 9)
            ret, adapt = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            kernel = np.ones((3,3),np.uint8)
            morph = cv2.dilate(adapt, kernel)
            morph = cv2.erode(adapt, kernel)
            morph = cv2.erode(adapt, kernel)
            morph = cv2.dilate(adapt, kernel)

            # canny = cv2.Canny(gray, 75, 200)
            morphcol = cv2.cvtColor(morph, cv2.COLOR_GRAY2RGB)

            cont, hier = cv2.findContours(morph, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cont = sorted(cont, key=cv2.contourArea, reverse=True)
            contnew = [cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True) for cnt in cont if len(cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)) == 4]

            if len(contnew) > 0:
                maxcont = contnew[0];

                cv2.drawContours(morphcol, [ maxcont ], -1, (255, 0, 0), 3)
                for i in range(int(len(maxcont.ravel()) / 2)):
                    cv2.circle(morphcol, (maxcont.ravel()[i * 2], maxcont.ravel()[i * 2 + 1]), 6, (0, 255, 0), thickness = -1)

                x, y, w, h = minRect = cv2.boundingRect(maxcont)
                cv2.rectangle(morphcol, (x, y), (x + w, y + h), (0, 0, 255), 3)

                dstPoints = np.float32([(x, y), (x + w, y), (x, y + h), (x + w, y + h)])
                srcPoints = np.float32([maxcont[0][0], maxcont[3][0], maxcont[1][0], maxcont[2][0]])

                pmat = cv2.getPerspectiveTransform(srcPoints, dstPoints)
                corrected = cv2.warpPerspective(origrgb, pmat, morphcol.shape[:2], flags = cv2.INTER_LINEAR)
                # morphcol = corrected

            # WORKING

            self.result = Image.fromarray(morphcol)

            # NEW STUFF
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
        for label, image in zip(self.labels, (self.original, self.result)):
            if image is None:
                continue

            preview = image
            preview.thumbnail(
                (
                    max(1, label.winfo_width()),
                    max(1, label.winfo_height()),
                ),
                Image.Resampling.LANCZOS,
            )
            photo = ImageTk.PhotoImage(preview, master=self.root)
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
