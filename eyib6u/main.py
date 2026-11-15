import os
import shutil

import cv2 as cv

clearImages = {
    "99290d6e-ef00-48ee-978a-0d3804201f28.jpg",
    "6691779f-a033-4045-a9f6-e422f91d77a3.jpg",
    "a19f8d11-eb31-42aa-b87b-cab8dffa3ac1.jpg",
    "a33a104c-5cf0-4654-855a-f692cf47f3b2.jpg",
    "e0eea641-b858-4981-b051-374fa34ff9fd.jpg",
    "07daedf7-49d9-479c-ac4a-c0a375c998ec.jpg",
    "9d4b05e5-c67f-4b6f-b046-0015a4668f2b.jpg",
}

def appendName(path: str, toAppend: str):
    dot = path.rfind(".")
    if dot == -1:
        return path + toAppend

    return path[:dot] + toAppend + path[dot:]

fileDir = "../sample-images"
otsuThreshDir = "otsuThresh"
adaptiveThreshDir = "adaptiveThresh"
clearDir = "clearDir"

os.makedirs(otsuThreshDir, exist_ok=True)
os.makedirs(adaptiveThreshDir, exist_ok=True)
os.makedirs(clearDir, exist_ok=True)

threshMin, threshMax = 127, 255

# Notes:
# Adaptive produces readable but noisy results for most images
# Otsu produces very clear results, but only if the lighting across the image is consistent (has no dark areas, for example)
# We'll probably have to use a combination of techniques

medianKernel = 3 # Kernel size for median blur
doMedian = False # Important!!: Median seems to hurt adaptive

# These appear to be good, median only seems to worsen it
# adaptiveConstC = 13
# adaptiveBlockSize = 31

adaptiveConstC = 13 # Subtracted from mean/weighted sum
adaptiveBlockSize = 31 # Kernel size for the adaptive method used

for a in os.listdir(fileDir):
    img = cv.imread(f"{fileDir}/{a}", cv.IMREAD_GRAYSCALE)
    if img is None: continue;

    # Not the best on some images, especially those with small text
    # Look into mitigating JPG compression noise
    if doMedian: cv.medianBlur(img, medianKernel, img)

    isClear = a in clearImages

    otsu, res = cv.threshold(img, threshMin, threshMax, cv.THRESH_BINARY + cv.THRESH_OTSU)
    cv.imwrite(f"{otsuThreshDir}/{a}", res)

    adapt = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, adaptiveBlockSize, adaptiveConstC)
    cv.imwrite(f"{adaptiveThreshDir}/{a}", adapt)

    if isClear:
        shutil.copyfile(f"{fileDir}/{a}", f"{clearDir}/{a}")
        cv.imwrite(f"{clearDir}/{appendName(a, ".otsu")}", res)
        cv.imwrite(f"{clearDir}/{appendName(a, ".adaptive")}", adapt)

