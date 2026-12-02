from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps

from algorithm import detect_text_debug
from zoom_canvas import ZoomCanvas
from debug_panel import DebugPanel
from preprocessing import estimate_deskew_angle, rotate_image, sharpen_and_mask

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
BASE_FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = BASE_FOLDER / 'results'
SAMPLE_FOLDER = BASE_FOLDER / 'sample-images'
if not SAMPLE_FOLDER.is_dir() and (BASE_FOLDER / 'sample_images').is_dir():
    SAMPLE_FOLDER = BASE_FOLDER / 'sample_images'


class TextDetectorApp:
    def __init__(self, root):
        self.root = root
        self.files = []
        self.index = 0
        self.rotations = {}
        self.fine_rotations = {}
        self.applied_angle = 0.0
        self.original = None
        self.result = None
        self.trace = None
        self.selected = None
        self.zoom = 1.0
        self.center = (0.5, 0.5)

        root.title('Szövegdetektálás')
        root.geometry(f'{min(1400,root.winfo_screenwidth()-80)}x{min(850,root.winfo_screenheight()-100)}')
        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill='x')
        for title, action in [('Kép megnyitása', self.open_image), ('Mappa megnyitása', self.open_folder),
                              ('Előző', lambda: self.navigate(-1)), ('Következő', lambda: self.navigate(1)),
                              ('Forgatás', self.rotate), ('Mentés', self.save)]:
            ttk.Button(toolbar, text=title, command=action).pack(side='left', padx=3)
        self.show_help = tk.BooleanVar(master=root, value=False)
        ttk.Checkbutton(toolbar, text='Súgó', variable=self.show_help,
                        command=self.update_help_visibility).pack(side='left', padx=3)
        self.auto_deskew = tk.BooleanVar(master=root, value=True)
        ttk.Checkbutton(toolbar, text='Automatikus kiegyenesítés', variable=self.auto_deskew,
                        command=self.refresh_processing).pack(side='left', padx=3)
        controls = ttk.Frame(root, padding=(8,0,8,6))
        controls.pack(fill='x')
        self.preprocessing = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text='Élesítés és bináris maszk', variable=self.preprocessing,
                        command=self.refresh_processing).pack(side='left', padx=3)
        self.rejected = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text='Elutasított jelöltek', variable=self.rejected,
                        command=self.redraw).pack(side='left', padx=3)
        self.stage = tk.StringVar(value='Detektált')
        stage = ttk.Combobox(controls, textvariable=self.stage, state='readonly', width=17,
                             values=('Detektált','Bináris maszk','Dilatáció'))
        stage.pack(side='left', padx=3)
        stage.bind('<<ComboboxSelected>>', self.redraw)
        ttk.Button(controls, text='−', width=3, command=lambda: self.set_view(self.zoom/1.25,self.center)).pack(side='left')
        self.zoom_text = tk.StringVar(value='100%')
        ttk.Label(controls,textvariable=self.zoom_text,width=6,anchor='center').pack(side='left')
        ttk.Button(controls, text='+', width=3, command=lambda: self.set_view(self.zoom*1.25,self.center)).pack(side='left')
        ttk.Button(controls, text='Illesztés', command=lambda: self.set_view(1.0,(0.5,0.5))).pack(side='left', padx=3)
        ttk.Label(controls, text='Finomforgatás').pack(side='left', padx=(10, 3))
        ttk.Button(controls, text='−1°', width=4,
                   command=lambda: self.adjust_rotation(-1)).pack(side='left')
        ttk.Button(controls, text='+1°', width=4,
                   command=lambda: self.adjust_rotation(1)).pack(side='left')
        ttk.Button(controls, text='Visszaállítás',
                   command=lambda: self.adjust_rotation(None)).pack(side='left', padx=3)

        panels = ttk.Frame(root)
        panels.pack(fill='both', expand=True)
        panels.columnconfigure(0, weight=1, uniform='pictures')
        panels.columnconfigure(1, weight=1, uniform='pictures')
        panels.rowconfigure(1, weight=1)
        self.canvases = []
        for column, title in enumerate(('Eredeti','Detektált / feldolgozási lépés')):
            ttk.Label(panels, text=title).grid(row=0,column=column)
            canvas = ZoomCanvas(panels, on_view=self.set_view,
                                on_select=self.select_component if column else None)
            canvas.grid(row=1,column=column,sticky='nsew',padx=4,pady=4)
            self.canvases.append(canvas)
        self.debug_panel = DebugPanel(root)
        self.debug_panel.pack(fill='x')
        self.status = tk.StringVar(value='Nyiss meg egy képet vagy egy mappát.')
        ttk.Label(root, textvariable=self.status, padding=6).pack(fill='x')
        self.help_label = ttk.Label(
            root, text='Görgő: nagyítás | Húzás: mozgatás | Kattintás: komponens | '
                       'Nyilak: lapozás | R: forgatás | Ctrl+S: mentés')
        root.bind('<Left>',lambda e:self.navigate(-1))
        root.bind('<Right>',lambda e:self.navigate(1))
        root.bind('<r>',lambda e:self.rotate())
        root.bind('<R>',lambda e:self.rotate())
        root.bind('<Control-s>',lambda e:self.save())
        root.bind('<Escape>',lambda e:root.destroy())
        root.after_idle(lambda: self.load_folder(SAMPLE_FOLDER))

    def update_help_visibility(self):
        if self.show_help.get():
            self.help_label.pack(fill='x')
        else:
            self.help_label.pack_forget()

    def set_view(self, zoom, center):
        self.zoom = max(0.25,min(8.0,zoom))
        self.center = center
        self.zoom_text.set(f'{self.zoom:.0%}')
        for canvas in self.canvases:
            canvas.set_view(self.zoom,center)

    def select_component(self, ident):
        self.selected = ident
        self.debug_panel.show(ident)
        for canvas in self.canvases:
            canvas.selected = ident
            canvas.redraw()

    def open_image(self):
        filename = filedialog.askopenfilename(parent=self.root,title='Kép kiválasztása',
            filetypes=[('Képek',tuple('*'+ext for ext in sorted(IMAGE_EXTENSIONS))),('Minden fájl','*.*')])
        if filename:
            self.files = [Path(filename)]
            self.index = 0
            self.process()

    def open_folder(self):
        folder = filedialog.askdirectory(
            parent=self.root,
            title='Mappa kiválasztása',
            initialdir=str(SAMPLE_FOLDER if SAMPLE_FOLDER.is_dir() else BASE_FOLDER),
            mustexist=True,
        )
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder):
        try:
            folder = Path(folder).expanduser().resolve()
            files = sorted(
                (p for p in folder.iterdir()
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                key=lambda p: (p.name.casefold(), p.name),
            )
        except (OSError, RuntimeError) as error:
            messagebox.showerror('Mappamegnyitási hiba', f'{folder}\n\n{error}', parent=self.root)
            return
        if not files:
            messagebox.showinfo('Üres mappa', f'Nincs támogatott kép ebben a mappában:\n{folder}', parent=self.root)
            return
        self.files = files
        self.index = 0
        self.process()

    def navigate(self,step):
        if self.files:
            self.index = (self.index+step)%len(self.files)
            self.process()

    def rotate(self):
        if self.files:
            path = self.files[self.index]
            self.rotations[path] = (self.rotations.get(path,0)+1)%4
            self.process()

    def adjust_rotation(self, step):
        if self.original is None:
            return
        path = self.files[self.index]
        key = (path, self.rotations.get(path, 0))
        if step is None:
            self.fine_rotations.pop(key, None)
        else:
            self.fine_rotations[key] = max(-45.0, min(45.0, self.applied_angle + step))
        self.process()

    def refresh_processing(self):
        if self.files:
            self.process()

    def detect(self, image_bgr):
        if self.preprocessing.get():
            image_bgr = cv2.cvtColor(sharpen_and_mask(image_bgr), cv2.COLOR_GRAY2BGR)
        return detect_text_debug(image_bgr)

    def process(self):
        path = self.files[self.index]
        self.original = self.result = self.trace = self.selected = None
        self.applied_angle = 0.0
        self.debug_panel.set_trace(None)
        self.redraw()
        self.set_view(1.0,(0.5,0.5))
        self.status.set(f'Betöltés… {path.name}')
        self.root.update_idletasks()
        try:
            with Image.open(path) as image:
                loaded = ImageOps.exif_transpose(image).convert('RGBA')
                background = Image.new('RGBA',loaded.size,'white')
                original = Image.alpha_composite(background,loaded).convert('RGB')
            self.original = original.rotate(-90*self.rotations.get(path,0),expand=True)
        except Exception as error:
            self.status.set('A képet nem sikerült megnyitni.')
            messagebox.showerror('Képbetöltési hiba',f'{path}\n\n{error}')
            return
        self.redraw()
        self.status.set(f'Feldolgozás… {path.name}')
        self.root.update_idletasks()
        try:
            image_bgr = cv2.cvtColor(np.array(self.original),cv2.COLOR_RGB2BGR)
            key = (path, self.rotations.get(path, 0))
            manual_angle = self.fine_rotations.get(key)
            if manual_angle is not None:
                if manual_angle:
                    image_bgr = rotate_image(image_bgr, manual_angle)
                detection = self.detect(image_bgr)
                self.applied_angle = manual_angle
            else:
                detection = self.detect(image_bgr)
                angle = estimate_deskew_angle(image_bgr) if self.auto_deskew.get() else 0.0
                if angle:
                    corrected = self.detect(rotate_image(image_bgr, angle))
                    if corrected[2] and corrected[1] >= detection[1]:
                        detection = corrected
                        self.applied_angle = angle
            result_bgr, characters, lines, self.trace = detection
            self.trace['deskew_angle'] = self.applied_angle
            self.result = Image.fromarray(cv2.cvtColor(result_bgr,cv2.COLOR_BGR2RGB))
        except Exception as error:
            self.trace = None
            self.status.set('A kép megnyílt, de a detektálás sikertelen.')
            messagebox.showerror('Detektálási hiba',str(error))
            return
        self.debug_panel.set_trace(self.trace)
        self.redraw()
        angle_text = f' | Korrekció: {self.applied_angle:+.2f}°' if self.applied_angle else ''
        self.status.set(f'{self.index+1}/{len(self.files)} — {path.name} | Karakterjelöltek: '
                        f'{characters} | Sorjelöltek: {lines}{angle_text}')

    def redraw(self,event=None):
        self.canvases[0].set_image(self.original)
        trace = self.trace
        if trace is None:
            self.canvases[1].set_image(None)
            return
        stage = self.stage.get()
        key = {'Detektált':'base','Bináris maszk':'mask','Dilatáció':'joined'}[stage]
        pixels = trace[key]
        # If fewer than three components passed filtering, dilation was not performed.
        if pixels is None:
            pixels = np.zeros_like(trace['base'])
        picture = Image.fromarray(pixels).convert('RGB')
        overlays = [(b,'#ffA500',2,(),None) for b in trace['line_boxes']]
        if self.rejected.get():
            for i,record in trace['components'].items():
                if record['status'] == 'rejected':
                    overlays.append((record['box'],'#ef4444',1,(3,2),i))
                elif record['status'] == 'mark':
                    overlays.append((record['box'],'#c084fc',1,(3,2),i))
        overlays.extend((b,'#00ff00',1,(),i) for i,b in trace['character_boxes'])
        for canvas in self.canvases:
            canvas.selected = self.selected
        self.canvases[1].set_image(picture,overlays)

    def save(self):
        if self.result is None:
            messagebox.showinfo('Mentés','Előbb dolgozz fel egy képet.')
            return
        source = self.files[self.index]
        output = RESULTS_FOLDER / f'{source.name}_detektalt.png'
        try:
            RESULTS_FOLDER.mkdir(parents=True,exist_ok=True)
            with output.open('xb') as file:
                try:
                    self.result.save(file,format='PNG')
                except Exception:
                    file.close()
                    output.unlink(missing_ok=True)
                    raise
        except FileExistsError:
            messagebox.showinfo('Már elmentve',f'A fájl már létezik:\n{output}')
        except Exception as error:
            messagebox.showerror('Mentési hiba',str(error))
        else:
            self.status.set(f'Elmentve — {output.name}')


if __name__ == '__main__':
    root = tk.Tk()
    TextDetectorApp(root)
    root.mainloop()
