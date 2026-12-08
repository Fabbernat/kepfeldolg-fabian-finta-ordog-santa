from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps

from evaluation import show_evaluation_window
from algorithm import detect_text_debug
from annotations import AnnotationSession, BOX_COLORS
from zoom_canvas import ZoomCanvas
from debug_panel import DebugPanel
from config import IMAGE_EXTENSIONS
from image_io import list_images
from preprocessing import estimate_deskew_angle, rotate_image, sharpen_and_mask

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
        self.annotation_sessions = {}
        self.annotation_session = None
        self.edit_tool = None
        self.zoom = 1.0
        self.center = (0.5, 0.5)

        root.title('Szövegdetektálás')
        root.geometry(f'{min(1400,root.winfo_screenwidth()-80)}x{min(850,root.winfo_screenheight()-100)}')
        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(fill='x')
        for title, action in [('Kép megnyitása', self.open_image), ('Mappa megnyitása', self.open_folder),
                              ('Előző', lambda: self.navigate(-1)), ('Következő', lambda: self.navigate(1)),
                              ('Forgatás', self.rotate)]:
            ttk.Button(toolbar, text=title, command=action).pack(side='left', padx=3)
        self.save_button = ttk.Button(toolbar, text='Mentés', command=self.save)
        self.save_button.pack(side='left', padx=3)
        self.show_help = tk.BooleanVar(master=root, value=False)
        ttk.Checkbutton(toolbar, text='Súgó', variable=self.show_help,
                        command=self.update_help_visibility).pack(side='left', padx=3)
        self.auto_deskew = tk.BooleanVar(master=root, value=True)
        ttk.Checkbutton(toolbar, text='Automatikus kiegyenesítés', variable=self.auto_deskew,
                        command=self.refresh_processing).pack(side='left', padx=3)
        ttk.Button(toolbar, text='Kiértékelés',
                   command=lambda: show_evaluation_window(self.root)).pack(side='left', padx=3)
        samples = ttk.Frame(root, padding=(8, 0, 8, 6))
        samples.pack(fill='x')
        ttk.Label(samples, text='Mintaképek').pack(side='left', padx=3)
        for title, category in [('Macskás', 'no_text'), ('Easy', 'easy'), ('Hard', 'hard')]:
            ttk.Button(samples, text=title,
                       command=lambda category=category: self.load_folder(
                           SAMPLE_FOLDER, start_category=category)).pack(side='left', padx=3)

        controls = ttk.Frame(root, padding=(8,0,8,6))
        controls.pack(fill='x')
        self.preprocessing = tk.BooleanVar(value=True)
        ttk.Checkbutton(controls, text='Élesítés és bináris maszk', variable=self.preprocessing,
                        command=self.refresh_processing).pack(side='left', padx=3)
        self.rejected = tk.BooleanVar(master=root, value=False)
        ttk.Checkbutton(controls, text='Elutasított jelöltek', variable=self.rejected,
                        command=self.redraw).pack(side='left', padx=3)
        self.stage = tk.StringVar(value='Detektált')
        stage = ttk.Combobox(controls, textvariable=self.stage, state='readonly', width=17,
                             values=('Detektált','Bináris maszk','Dilatáció'))
        stage.pack(side='left', padx=3)
        stage.bind('<<ComboboxSelected>>', self.redraw)
        ttk.Button(controls, text='−', width=3, command=lambda: self.set_view(self.zoom/1.25,self.center)).pack(side='left')
        self.zoom_text = tk.StringVar(master=root, value='100%')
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

        self.help_label = ttk.Label(
            root, padding=(8, 4),
            text='Görgő: nagyítás | Húzás: mozgatás | Kattintás: komponens | '
                 'Nyilak: lapozás | R: forgatás | Ctrl+S: mentés | '
                 '✎: keret rajzolása | Radír: kattintással töröl | Ctrl+Z / Ctrl+Y: vissza / újra | '
                 'H: súgó')
        self.help_label.bind('<Configure>', lambda event: self.help_label.configure(
            wraplength=max(1, event.width - 16)))
        self.panels = panels = ttk.Frame(root)
        panels.pack(fill='both', expand=True)
        panels.columnconfigure(0, weight=1, uniform='pictures')
        panels.columnconfigure(1, weight=1, uniform='pictures')
        panels.rowconfigure(1, weight=1)
        self.canvases = []
        ttk.Label(panels, text='Eredeti').grid(row=0, column=0)
        result_header = ttk.Frame(panels, padding=(4, 0))
        result_header.grid(row=0, column=1, sticky='ew')
        ttk.Label(result_header, text='Detektált / feldolgozási lépés').pack(side='left')
        drawing_tools = ttk.Frame(result_header)
        drawing_tools.pack(side='right')
        self.tool_buttons = {}
        for tool, title, width in [('pencil', '✎', 3), ('eraser', 'Radír', 5)]:
            button = ttk.Checkbutton(drawing_tools, text=title, width=width, style='Toolbutton',
                                     command=lambda tool=tool: self.select_tool(tool))
            button.pack(side='left')
            self.tool_buttons[tool] = button
        self.undo_button = ttk.Button(drawing_tools, text='↶', width=3, command=self.undo_annotation)
        self.undo_button.pack(side='left')
        self.redo_button = ttk.Button(drawing_tools, text='↷', width=3, command=self.redo_annotation)
        self.redo_button.pack(side='left')
        for column in range(2):
            canvas = ZoomCanvas(panels, on_view=self.set_view,
                                on_select=self.select_overlay if column else None,
                                on_draw=self.add_annotation if column else None)
            canvas.grid(row=1,column=column,sticky='nsew',padx=4,pady=4)
            self.canvases.append(canvas)
        self.debug_panel = DebugPanel(root)
        self.debug_panel.pack(fill='x')
        self.status = tk.StringVar(value='Nyiss meg egy képet vagy egy mappát.')
        ttk.Label(root, textvariable=self.status, padding=6).pack(fill='x')
        root.bind('<Left>',lambda e:self.navigate(-1))
        root.bind('<Right>',lambda e:self.navigate(1))
        root.bind('<r>',lambda e:self.rotate())
        root.bind('<R>',lambda e:self.rotate())
        root.bind('<h>', self.toggle_help)
        root.bind('<H>', self.toggle_help)
        root.bind('<Control-s>',lambda e:self.save())
        root.bind('<Control-z>', self.undo_annotation)
        root.bind('<Control-Z>', self.undo_annotation)
        root.bind('<Control-y>', self.redo_annotation)
        root.bind('<Control-Y>', self.redo_annotation)
        root.bind('<Control-Shift-Z>', self.redo_annotation)
        root.bind('<Delete>', self.delete_annotation)
        root.bind('<Escape>',lambda e:root.destroy())
        root.after_idle(lambda: self.load_folder(SAMPLE_FOLDER))

    def toggle_help(self, event):
        self.show_help.set(not self.show_help.get())
        self.update_help_visibility()
        return 'break'

    def update_help_visibility(self):
        if self.show_help.get():
            self.help_label.pack(fill='x', before=self.panels)
        else:
            self.help_label.pack_forget()

    def set_view(self, zoom, center):
        self.zoom = max(0.25,min(8.0,zoom))
        self.center = center
        self.zoom_text.set(f'{self.zoom:.0%}')
        for canvas in self.canvases:
            canvas.set_view(self.zoom,center)

    def start_annotation_session(self):
        path = self.files[self.index]
        # Boxes stay in the coordinate system of the view where they were drawn.
        key = (path.resolve(), self.rotations.get(path, 0), self.applied_angle, self.result.size)
        if key not in self.annotation_sessions:
            self.annotation_sessions[key] = AnnotationSession(self.trace)
        self.annotation_session = self.annotation_sessions[key]

    def select_tool(self, tool):
        self.edit_tool = None if self.edit_tool == tool else tool
        self.update_canvas_tool()
        self.update_drawing_buttons()

    def update_canvas_tool(self):
        color = BOX_COLORS['character'] if self.edit_tool == 'pencil' else None
        self.canvases[1].set_edit_tool(color=color, erasing=self.edit_tool == 'eraser')

    def update_drawing_buttons(self):
        session = self.annotation_session
        for tool, button in self.tool_buttons.items():
            button.state(['!alternate', 'selected' if tool == self.edit_tool else '!selected',
                          '!disabled' if session else 'disabled'])
        self.undo_button.configure(state='normal' if session and session.history else 'disabled')
        self.redo_button.configure(state='normal' if session and session.redo_history else 'disabled')

    def select_overlay(self, hits):
        if self.edit_tool == 'eraser':
            self.selected = next((hit for hit in hits if hit[0] == 'box'), None)
            if self.delete_annotation():
                return
        else:
            self.selected = hits[0] if hits else None
        component_id = None
        if self.selected is not None:
            category, ident = self.selected
            component_id = self.annotation_session.component_ids.get(ident) if category == 'box' else ident
        self.debug_panel.show(component_id)
        canvas = self.canvases[1]
        canvas.selected = self.selected
        canvas.redraw()

    def add_annotation(self, box):
        x1, y1, x2, y2 = box
        if self.annotation_session and x1 < x2 and y1 < y2:
            self.annotation_session.add('character', box)
            self.finish_box_edit()

    def delete_annotation(self, event=None):
        session = self.annotation_session
        if session and self.selected and self.selected[0] == 'box':
            session.remove(self.selected[1])
            self.finish_box_edit()
            return 'break'

    def undo_annotation(self, event=None):
        session = self.annotation_session
        if session and session.history:
            session.undo()
            self.finish_box_edit()
            return 'break'

    def redo_annotation(self, event=None):
        session = self.annotation_session
        if session and session.redo_history:
            session.redo()
            self.finish_box_edit()
            return 'break'

    def finish_box_edit(self):
        self.selected = None
        self.debug_panel.show(None)
        self.redraw()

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

    def load_folder(self, folder, *, start_category=None):
        try:
            folder = Path(folder).expanduser().resolve()
            files = list_images(folder, include_categories=folder == SAMPLE_FOLDER.resolve())
        except (OSError, RuntimeError) as error:
            messagebox.showerror('Mappamegnyitási hiba', f'{folder}\n\n{error}', parent=self.root)
            return
        if not files:
            messagebox.showinfo('Üres mappa', f'Nincs támogatott kép ebben a mappában:\n{folder}', parent=self.root)
            return
        start_index = 0
        if start_category is not None:
            category_folder = folder / start_category
            start_index = next((index for index, path in enumerate(files)
                                if path.parent == category_folder), None)
            if start_index is None:
                messagebox.showinfo('Üres mintacsoport',
                                    f'Nincs támogatott kép ebben a mappában:\n{category_folder}',
                                    parent=self.root)
                return
        self.files = files
        self.index = start_index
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
        self.annotation_session = None
        self.update_canvas_tool()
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
        self.start_annotation_session()
        self.redraw()
        angle_text = f' | Korrekció: {self.applied_angle:+.2f}°' if self.applied_angle else ''
        self.status.set(f'{self.index+1}/{len(self.files)} — {path.name} | Karakterjelöltek: '
                        f'{characters} | Sorjelöltek: {lines}{angle_text}')

    def redraw(self,event=None):
        self.canvases[0].set_image(self.original)
        self.update_drawing_buttons()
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
        overlays = []
        if self.rejected.get():
            for i,record in trace['components'].items():
                if record['status'] == 'rejected':
                    overlays.append((record['box'],'#ef4444',1,(3,2),('component', i)))
                elif record['status'] == 'mark':
                    overlays.append((record['box'],'#c084fc',1,(3,2),('component', i)))
        overlays.extend((box, BOX_COLORS[kind], 2 if kind == 'line' else 1, (), ('box', ident))
                        for ident, (kind, box) in self.annotation_session.boxes.items())
        canvas = self.canvases[1]
        canvas.selected = self.selected
        canvas.set_image(picture, overlays)

    def save(self):
        if self.result is None:
            messagebox.showinfo('Mentés','Előbb dolgozz fel egy képet.')
            return
        source = self.files[self.index]
        if self.annotation_session is not None and self.annotation_session.history:
            try:
                output = self.annotation_session.save(
                    RESULTS_FOLDER, source.name, Image.fromarray(self.trace['base']).convert('RGB'),
                    self.rotations.get(source, 0), self.applied_angle)
            except Exception as error:
                messagebox.showerror('Mentési hiba', str(error), parent=self.root)
            else:
                self.status.set(f'Elmentve — {output.name} és {output.with_suffix(".json").name}')
            return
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
