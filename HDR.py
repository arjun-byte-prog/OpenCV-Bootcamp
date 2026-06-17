import os
import cv2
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

URL = r"https://www.dropbox.com/s/qa1hsyxt66pvj02/opencv_bootcamp_assets_NB10.zip?dl=1"
asset_zip_path = os.path.join(os.getcwd(), "opencv_bootcamp_assets_NB10.zip")

if not os.path.exists(asset_zip_path):
    download_and_unzip(URL, asset_zip_path)

filenames = ["img_0.033.jpg", "img_0.25.jpg", "img_2.5.jpg", "img_15.jpg"]
times = np.array([1 / 30.0, 0.25, 2.5, 15.0], dtype=np.float32)

images = []
for filename in filenames:
    im = cv2.imread(filename)
    if im is not None:
        images.append(im)

if len(images) > 0:
    alignMTB = cv2.createAlignMTB()
    alignMTB.process(images, images)

    calibrateDebevec = cv2.createCalibrateDebevec()
    responseDebevec = calibrateDebevec.process(images, times)

    mergeDebevec = cv2.createMergeDebevec()
    hdrDebevec = mergeDebevec.process(images, times, responseDebevec)

    tonemapDrago = cv2.createTonemapDrago(1.0, 0.7)
    ldrDrago = tonemapDrago.process(hdrDebevec)
    ldrDrago = 3 * ldrDrago

    tonemapReinhard = cv2.createTonemapReinhard(1.5, 0, 0, 0)
    ldrReinhard = tonemapReinhard.process(hdrDebevec)

    tonemapMantiuk = cv2.createTonemapMantiuk(2.2, 0.85, 1.2)
    ldrMantiuk = tonemapMantiuk.process(hdrDebevec)
    ldrMantiuk = 3 * ldrMantiuk

    plt.figure(figsize=(20, 10))
    
    plt.subplot(131)
    plt.title("Drago")
    plt.imshow(np.clip(ldrDrago, 0, 1)[:, :, ::-1])
    plt.axis("off")

    plt.subplot(132)
    plt.title("Reinhard")
    plt.imshow(np.clip(ldrReinhard, 0, 1)[:, :, ::-1])
    plt.axis("off")

    plt.subplot(133)
    plt.title("Mantiuk")
    plt.imshow(np.clip(ldrMantiuk, 0, 1)[:, :, ::-1])
    plt.axis("off")

    plt.tight_layout()
    plt.show()
