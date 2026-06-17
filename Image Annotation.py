import os
import cv2
import matplotlib
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread(r"C:\Users\arjun\Downloads\test.jpg")
img1=img.copy()
cv2.circle(img1, (900,500), 100, (0, 0, 255), thickness=5, lineType=cv2.LINE_AA);
cv2.rectangle(img1, (500, 100), (700, 600), (255, 0, 255), thickness=-2, lineType=cv2.LINE_8)

plt.imshow(img1[:,:,::-1])
plt.show()
