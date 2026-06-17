import os
import cv2
import math
import glob
import numpy as np
import matplotlib.pyplot as plt
from zipfile import ZipFile
from urllib.request import urlretrieve

def download_and_unzip(url, save_path):
    urlretrieve(url, save_path)
    try:
        with ZipFile(save_path) as z:
            z.extractall(os.path.split(save_path)[0])
    except Exception:
        pass

URL = r"https://www.dropbox.com/s/0o5yqql1ynx31bi/opencv_bootcamp_assets_NB9.zip?dl=1"
asset_zip_path = os.path.join(os.getcwd(), "opencv_bootcamp_assets_NB9.zip")

if not os.path.exists(asset_zip_path):
    download_and_unzip(URL, asset_zip_path)   

imagefiles = glob.glob(f"boat{os.sep}*")
imagefiles.sort()
images = []

for filename in imagefiles:
    img = cv2.imread(filename)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)

num_images = len(images)

if num_images > 0:
    stitcher = cv2.Stitcher_create()
    status, result = stitcher.stitch(images)

    if status == 0:
        gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            
            sub_mask = thresh[y:y+h, x:x+w]
            black_pixels_per_row = np.sum(sub_mask == 0, axis=1)
            black_pixels_per_col = np.sum(sub_mask == 0, axis=0)
            
            valid_rows = np.where(black_pixels_per_row == 0)[0]
            valid_cols = np.where(black_pixels_per_col == 0)[0]
            
            if len(valid_rows) > 0 and len(valid_cols) > 0:
                y1, y2 = y + valid_rows[0], y + valid_rows[-1]
                x1, x2 = x + valid_cols[0], x + valid_cols[-1]
                cropped = result[y1:y2, x1:x2]
            else:
                cropped = result[y+30:y+h-30, x+30:x+w-30]
            
            plt.figure(figsize=[30, 10])
            plt.imshow(cropped)
            plt.axis("off")
            plt.show()
