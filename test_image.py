import cv2
from inference import detect_frame

img = cv2.imread("test.jpg")

output, alerts = detect_frame(img)

print("Alerts:", alerts)

cv2.imshow("Result", output)
cv2.waitKey(0)
cv2.destroyAllWindows()