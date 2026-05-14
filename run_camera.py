import cv2
from inference import detect_frame

cap = cv2.VideoCapture(0)  # webcam OR replace with video path

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 IMPORTANT FIX
    frame = cv2.resize(frame, (640, 480))

    output, alerts = detect_frame(frame)

    # show alerts clearly
    for i, msg in enumerate(alerts):
        cv2.putText(output, msg, (10, 40 + i*40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,0,255), 3)

    cv2.imshow("PPE + Fire Detection", output)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()