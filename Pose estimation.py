import os
import cv2
import numpy as np
from zipfile import ZipFile
from urllib.request import urlretrieve

URL = "https://www.dropbox.com/s/089r2yg6aao858l/opencv_bootcamp_assets_NB14.zip?dl=1"
asset_zip_path = "opencv_bootcamp_assets_NB14.zip"

if not os.path.exists(asset_zip_path):
    urlretrieve(URL, asset_zip_path)
    with ZipFile(asset_zip_path) as z:
        z.extractall()

def find_file(filename, search_path="."):
    for root, dirs, files in os.walk(search_path):
        if filename in files:
            return os.path.join(root, filename)
    return None

protoFile = find_file("pose_deploy_linevec_faster_4_stages.prototxt")
weightsFile = find_file("pose_iter_160000.caffemodel")
imageFile = find_file("Tiger_Woods_crop.png")

if not protoFile or not weightsFile or not imageFile:
    print("Files not found. Check your internet connection or folder permissions.")
    exit()

nPoints = 15
POSE_PAIRS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [1, 5], [5, 6], [6, 7],
    [1, 14], [14, 8], [8, 9], [9, 10], [14, 11], [11, 12], [12, 13]
]

net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)

im = cv2.imread(imageFile)
inHeight, inWidth = im.shape[:2]

netInputSize = (368, 368)
inpBlob = cv2.dnn.blobFromImage(im, 1.0 / 255, netInputSize, (0, 0, 0), swapRB=False, crop=False)
net.setInput(inpBlob)

output = net.forward()

scaleX = inWidth / output.shape[3]
scaleY = inHeight / output.shape[2]
points = []
threshold = 0.1

for i in range(nPoints):
    probMap = output[0, i, :, :]
    minVal, prob, minLoc, point = cv2.minMaxLoc(probMap)
    
    x = scaleX * point[0]
    y = scaleY * point[1]

    if prob > threshold:
        points.append((int(x), int(y)))
    else:
        points.append(None)

imSkeleton = im.copy()

for pair in POSE_PAIRS:
    partA = pair[0]
    partB = pair[1]

    if points[partA] and points[partB]:
        cv2.line(imSkeleton, points[partA], points[partB], (0, 255, 255), 2)
        cv2.circle(imSkeleton, points[partA], 8, (0, 0, 255), thickness=-1, lineType=cv2.FILLED)

for i, p in enumerate(points):
    if p:
        cv2.circle(imSkeleton, p, 8, (0, 255, 255), thickness=-1, lineType=cv2.FILLED)
        cv2.putText(imSkeleton, str(i), p, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, lineType=cv2.LINE_AA)

cv2.imshow("Pose Estimation", imSkeleton)
cv2.waitKey(0)
cv2.destroyAllWindows()
