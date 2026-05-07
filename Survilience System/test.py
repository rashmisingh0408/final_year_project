import cv2
img = cv2.imread('p1.jpg')
if img is not None:
    # Check the number of channels/depth and convert if necessary
    # Forcing conversion to BGR (standard for OpenCV)
    if len(img.shape) < 3 or img.shape[2] != 3 or img.dtype != 'uint8':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGR) # or whatever conversion is needed
    # ... rest of your code