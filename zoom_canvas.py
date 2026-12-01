import tkinter as tk
from PIL import Image, ImageTk


class ZoomCanvas(tk.Canvas):
    """Image viewport with fixed screen-pixel overlays."""
    def __init__(self, parent, on_view=None, on_select=None):
        super().__init__(parent, bg='#252525', highlightthickness=0, width=320, height=240)
        self.on_view = on_view
        self.on_select = on_select
        self.picture = None
        self.photo = None
        self.overlays = []
        self.zoom = 1.0
        self.center = (0.5, 0.5)
        self.selected = None
        self.drag = None
        self.bind('<Configure>', lambda event: self.redraw())
        self.bind('<MouseWheel>', lambda e: self.wheel(e, 1 if e.delta > 0 else -1))
        self.bind('<Button-4>', lambda e: self.wheel(e, 1))
        self.bind('<Button-5>', lambda e: self.wheel(e, -1))
        self.bind('<ButtonPress-1>', self.press)
        self.bind('<B1-Motion>', self.move)
        self.bind('<ButtonRelease-1>', self.release)

    def set_image(self, image, overlays=()):
        self.picture = image
        self.overlays = list(overlays)
        self.redraw()

    def set_view(self, zoom, center):
        self.zoom, self.center = zoom, center
        self.redraw()

    def geometry_for_image(self):
        w, h = self.picture.size
        cw, ch = max(1, self.winfo_width()), max(1, self.winfo_height())
        scale = min(cw/w, ch/h) * self.zoom
        ox = cw/2 - self.center[0]*w*scale
        oy = ch/2 - self.center[1]*h*scale
        return scale, ox, oy

    def redraw(self):
        self.delete('all')
        self.photo = None
        if self.picture is None:
            return
        scale, ox, oy = self.geometry_for_image()
        cw, ch = max(1,self.winfo_width()), max(1,self.winfo_height())
        w,h = self.picture.size
        # Render only the visible viewport, not a huge zoomed bitmap.
        left, top = max(0, int(ox)), max(0, int(oy))
        right, bottom = min(cw, int(ox+w*scale+1)), min(ch, int(oy+h*scale+1))
        if right > left and bottom > top:
            viewport = self.picture.transform((right-left,bottom-top), Image.Transform.AFFINE,
                (1/scale,0,(left-ox)/scale,0,1/scale,(top-oy)/scale),
                resample=Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.BICUBIC)
            self.photo = ImageTk.PhotoImage(viewport, master=self)
            self.create_image(left, top, anchor='nw', image=self.photo)
        for box, color, width, dash, ident in self.overlays:
            x1,y1,x2,y2 = box
            coords = (ox+x1*scale,oy+y1*scale,ox+x2*scale,oy+y2*scale)
            if coords[2]<0 or coords[3]<0 or coords[0]>cw or coords[1]>ch:
                continue
            chosen = ident is not None and ident == self.selected
            self.create_rectangle(*coords, outline='#38bdf8' if chosen else color,
                                  width=2 if chosen else width, dash=dash if not chosen else ())

    def change_view(self, zoom, center):
        center = tuple(max(0.0,min(1.0,c)) for c in center)
        zoom = max(0.25,min(8.0,zoom))
        if self.on_view:
            self.on_view(zoom, center)
        else:
            self.set_view(zoom, center)

    def wheel(self, event, direction):
        if self.picture is None:
            return
        scale, ox, oy = self.geometry_for_image()
        w,h = self.picture.size
        zoom = max(0.25,min(8.0,self.zoom*1.25**direction))
        new_scale = scale*zoom/self.zoom
        px,py = (event.x-ox)/scale,(event.y-oy)/scale
        center = ((px-(event.x-self.winfo_width()/2)/new_scale)/w,
                  (py-(event.y-self.winfo_height()/2)/new_scale)/h)
        self.change_view(zoom,center)

    def press(self, event):
        self.drag = (event.x,event.y,self.center)

    def move(self, event):
        if self.picture is None or self.drag is None:
            return
        x,y,center = self.drag
        if abs(event.x-x)+abs(event.y-y)<4:
            return
        scale,_,_ = self.geometry_for_image()
        w,h = self.picture.size
        self.change_view(self.zoom,(center[0]-(event.x-x)/(w*scale),center[1]-(event.y-y)/(h*scale)))

    def release(self, event):
        drag,self.drag = self.drag,None
        if self.picture is None or drag is None or not self.on_select:
            return
        if abs(event.x-drag[0])+abs(event.y-drag[1])>=4:
            return
        scale,ox,oy = self.geometry_for_image()
        x,y = (event.x-ox)/scale,(event.y-oy)/scale
        hits = []
        for box,_,_,_,ident in self.overlays:
            if ident is None:
                continue
            x1,y1,x2,y2 = box
            if x1<=x<=x2 and y1<=y<=y2:
                hits.append(((x2-x1)*(y2-y1),ident))
        self.on_select(min(hits)[1] if hits else None)
