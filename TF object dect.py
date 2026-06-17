import os
import cv2
import tarfile
from zipfile import ZipFile
from urllib.request import urlretrieve

def download_and_extract_zip(url, save_path):
    urlretrieve(url, save_path)
    try:
        with ZipFile(save_path) as z:
            z.extractall(os.path.split(save_path)[0])
    except Exception:
        pass

def setup_model():
    os.makedirs("models", exist_ok=True)
    model_url = 'http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz'
    tar_path = os.path.join('models', 'ssd_mobilenet_v2_coco_2018_03_29.tar.gz')
    model_dir = os.path.join('models', 'ssd_mobilenet_v2_coco_2018_03_29')
    
    if not os.path.exists(model_dir):
        urlretrieve(model_url, tar_path)
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path="models")
        os.remove(tar_path)

URL = r"https://www.dropbox.com/s/xoomeq2ids9551y/opencv_bootcamp_assets_NB13.zip?dl=1"
asset_zip_path = os.path.join(os.getcwd(), "opencv_bootcamp_assets_NB13.zip")

if not os.path.exists(asset_zip_path):
    download_and_extract_zip(URL, asset_zip_path)

setup_model()

classFile = "coco_class_labels.txt"
with open(classFile) as fp:
    labels = fp.read().split("\n")

modelFile = os.path.join("models", "ssd_mobilenet_v2_coco_2018_03_29", "frozen_inference_graph.pb")
configFile = os.path.join("models", "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")

net = cv2.dnn.readNetFromTensorflow(modelFile, configFile)

def detect_and_display(image_path, threshold=0.25):
    im = cv2.imread(image_path)
    if im is None:
        return

    blob = cv2.dnn.blobFromImage(im, 1.0, size=(300, 300), mean=(0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    objects = net.forward()

    rows = im.shape[0]
    cols = im.shape[1]

    for i in range(objects.shape[2]):
        classId = int(objects[0, 0, i, 1])
        score = float(objects[0, 0, i, 2])

        if score > threshold:
            x = int(objects[0, 0, i, 3] * cols)
            y = int(objects[0, 0, i, 4] * rows)
            w = int(objects[0, 0, i, 5] * cols - x)
            h = int(objects[0, 0, i, 6] * rows - y)

            label_text = str(labels[classId])
            
            cv2.rectangle(im, (x, y), (x + w, y + h), (255, 255, 255), 2)
            
            textSize = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
            dim = textSize[0]
            baseline = textSize[1]
            
            cv2.rectangle(im, (x, y - dim[1] - baseline), (x + dim[0], y + baseline), (0, 0, 0), cv2.FILLED)
            cv2.putText(im, label_text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow("Detections", im)
    cv2.waitKey(0)

images_to_test = ["street.jpg", "baseball.jpg", "soccer.jpg"]
for img_name in images_to_test:
    img_path = os.path.join("images", img_name)
    detect_and_display(img_path)

cv2.destroyAllWindows()
