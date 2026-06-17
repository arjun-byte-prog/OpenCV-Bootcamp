import sys
import cv2
import numpy as np

PREVIEW = 0
BLUR = 1
FEATURES = 2
CANNY = 3

feature_params = dict(maxCorners=500, qualityLevel=0.2, minDistance=15, blockSize=9)

source = sys.argv[1] if len(sys.argv) > 1 else 0

mode = PREVIEW
running = True
window_name = "Camera Filters"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cap = cv2.VideoCapture(source)

while running:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    result = frame

    if mode == CANNY:
        result = cv2.Canny(frame, 80, 150)
    elif mode == BLUR:
        result = cv2.blur(frame, (13, 13))
    elif mode == FEATURES:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, **feature_params)
        if corners is not None:
            for x, y in np.float32(corners).reshape(-1, 2):
                cv2.circle(result, (int(x), int(y)), 10, (0, 255, 0), 1)

    cv2.imshow(window_name, result)

    key = cv2.waitKey(1) & 0xFF
    if key in [ord("q"), ord("Q"), 27]:
        running = False
    elif key in [ord("c"), ord("C")]:
        mode = CANNY
    elif key in [ord("b"), ord("B")]:
        mode = BLUR
    elif key in [ord("f"), ord("F")]:
        mode = FEATURES
    elif key in [ord("p"), ord("P")]:
        mode = PREVIEW

cap.release()
cv2.destroyAllWindows()
