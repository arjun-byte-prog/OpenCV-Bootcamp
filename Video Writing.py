import os
import cv2
import matplotlib.pyplot as plt
from zipfile import ZipFile
from urllib.request import urlretrieve
from IPython.display import YouTubeVideo, display, HTML
from base64 import b64encode

def download_and_unzip(url, save_path):
    urlretrieve(url, save_path)
    try:
        with ZipFile(save_path) as z:
            z.extractall(os.path.split(save_path)[0])
    except Exception:
        pass

URL = r"https://www.dropbox.com/s/p8h7ckeo2dn1jtz/opencv_bootcamp_assets_NB6.zip?dl=1"
asset_zip_path = os.path.join(os.getcwd(), f"opencv_bootcamp_assets_NB6.zip")

if not os.path.exists(asset_zip_path):
    download_and_unzip(URL, asset_zip_path)   

source = 'race_car.mp4'
cap = cv2.VideoCapture(source)

if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        plt.imshow(frame[..., ::-1])
        plt.show()
        
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))

    out_avi = cv2.VideoWriter("race_car_out.avi", cv2.VideoWriter_fourcc("M", "J", "P", "G"), 10, (frame_width, frame_height))
    out_mp4 = cv2.VideoWriter("race_car_out.mp4", cv2.VideoWriter_fourcc(*"XVID"), 10, (frame_width, frame_height))

    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            out_avi.write(frame)
            out_mp4.write(frame)
        else:
            break

    cap.release()
    out_avi.release()
    out_mp4.release()

os.system('ffmpeg -y -i "race_car_out.mp4" -c:v libx264 "race_car_out_x264.mp4" -hide_banner -loglevel error')

try:
    mp4 = open("race_car_out_x264.mp4", "rb").read()
    data_url = "data:video/mp4;base64," + b64encode(mp4).decode()
    display(HTML(f"""<video width=700 controls><source src="{data_url}" type="video/mp4"></video>"""))
except FileNotFoundError:
    pass
