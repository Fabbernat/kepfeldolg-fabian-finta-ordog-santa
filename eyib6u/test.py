import tkinter as tk
import PIL.ImageTk as tkp
import os

app = tk.Tk()
app.title("Teszt")
app.minsize(320, 240)

img = tkp.PhotoImage(file = '../otsuThresh/0aa2df67-8ac8-4d2f-92b2-9736bed97168.jpg')
# img.pack(side = "top", fill = "x")

menu = tk.Menu(app)
app.config(menu = menu)

def markSelected(menuRef, idx, n):
    for i in range(1, n + 1):
        menuRef.entryconfigure(i, state = "normal")
    menuRef.entryconfigure(idx, state = "disabled")

nItems = 0
currentRoot = None
fileDir = "../sample-images" # Hardcoded for now

def openPicker():
    global currentRoot
    if currentRoot is not None: currentRoot.destroy();
    markSelected(menu, 1, nItems)

    def selectFile(event):
        selection = event.widget.curselection()
        if selection:
            index = selection[0]
            data = event.widget.get(index)
            print(data)

    list = tk.Listbox(app)
    scroll = tk.Scrollbar(list)
    list.configure(yscrollcommand = scroll.set)
    scroll.config(command = list.yview)
    list.bind("<<ListboxSelect>>", selectFile)

    for path in os.listdir(fileDir):
        list.insert("end", path)

    list.pack(fill = "both", expand = True)
    scroll.pack(side = "right", fill = "y")

    currentRoot = list

def openPreview():
    if currentRoot is not None: currentRoot.destroy();

    markSelected(menu, 2, nItems)
    print("Hi")

menu.add('command', label = "Image Picker", command = openPicker)
menu.add('command', label = "Preview", command = openPreview)
nItems = 2
# menu.pack(side = "left", fill = "y")

# label = tk.Label(image = img)
# label.pack(side = "top", fill = "x")

openPicker()
app.mainloop()
