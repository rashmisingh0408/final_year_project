import cv2
import os

# REPLACE THIS with the ACTUAL full path to your image
# Example: 'F:/Survilience System/p1.jpg'
absolute_path = r"C:\Users\dell\Desktop\Survilience System\known_faces\p1.jpg" 

image = cv2.imread(absolute_path)

if image is None:
    print("Error: Image not found or corrupted!")
else:
    print("Image loaded successfully.")
    # Proceed with processing...