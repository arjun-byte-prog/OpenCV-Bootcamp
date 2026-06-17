import os
import cv2
import matplotlib
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread(r"C:\Users\arjun\Downloads\test.jpg",cv2.IMREAD_COLOR)
imgrgb = img[:, :, ::-1]

plt.imshow(imgrgb)
cropped= imgrgb[200:400, 300:600]
plt.imshow(cropped)

imgh= cv2.flip(imgrgb, 1)
imgv= cv2.flip(imgrgb, 0)
imgb= cv2.flip(imgrgb, -1)

plt.figure(figsize=(18, 5))
plt.subplot(141);plt.imshow(imgh);plt.title("Horizontal Flip");
plt.subplot(142);plt.imshow(imgv);plt.title("Vertical Flip");
plt.subplot(143);plt.imshow(imgb);plt.title("Both Flipped");
plt.subplot(144);plt.imshow(imgrgb);plt.title("Original");
plt.show()
