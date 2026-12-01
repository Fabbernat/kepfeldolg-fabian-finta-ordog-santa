import cv2

img = cv2.imread('image.png')
if img is None:
    print("Error: Could not find or open 'image.png'.")
else:
    cv2.imshow('My Image', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
