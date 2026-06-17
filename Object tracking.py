import os
import cv2
import sys
from zipfile import ZipFile
from urllib.request import urlretrieve

def download_and_unzip(url, save_path):
    urlretrieve(url, save_path)
    try:
        with ZipFile(save_path) as z:
            z.extractall(os.path.split(save_path)[0])
    except Exception:
        pass

URL = r"https://www.dropbox.com/s/ld535c8e0vueq6x/opencv_bootcamp_assets_NB11.zip?dl=1"
asset_zip_path = os.path.join(os.getcwd(), "opencv_bootcamp_assets_NB11.zip")

if not os.path.exists(asset_zip_path):
    download_and_unzip(URL, asset_zip_path)   

video_input_file_name = "race_car.mp4"
tracker = cv2.TrackerCSRT_create()

video = cv2.VideoCapture(video_input_file_name)

if not video.isOpened():
    sys.exit()

ok, frame = video.read()
if not ok:
    sys.exit()

bbox = (1300, 405, 160, 120)
tracker.init(frame, bbox)

while True:
    ok, frame = video.read()
    if not ok:
        break

    ok, bbox = tracker.update(frame)

    if ok:
        p1 = (int(bbox[0]), int(bbox[1]))
        p2 = (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3]))
        cv2.rectangle(frame, p1, p2, (255, 0, 0), 2, 1)
    else:
        cv2.putText(frame, "Tracking failure detected", (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Tracking", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in [27, ord('q'), ord('Q')]:
        break

video.release()
cv2.destroyAllWindows()
