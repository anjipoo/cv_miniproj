import cv2
from ultralytics import YOLO
import winsound

# ---------------- MODELS ----------------
ppe_model = YOLO("runs/detect/ppe_fire_better/weights/best.pt") 
vest_model = YOLO("ppe_model.pt") 


def detect_frame(frame):
    results = ppe_model(frame, conf=0.25)

    alerts = []
    persons = []
    helmets = []
    vests = []

    annotated = frame.copy()

    # ---------------- YOLO MODEL ----------------
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            label = ppe_model.names[cls]
            conf = float(box.conf)

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "person":
                persons.append((x1, y1, x2, y2))
                cv2.rectangle(annotated, (x1,y1), (x2,y2), (255,0,0), 2)
                cv2.putText(annotated, "Person", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

            elif label == "helmet":
                helmets.append((x1, y1, x2, y2))
                cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(annotated, "Helmet", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # ---------------- PRETRAINED MODEL (VEST) ----------------
    vest_results = vest_model(frame, conf=0.3)

    for r in vest_results:
        for box in r.boxes:
            cls = int(box.cls)
            label = vest_model.names[cls]

            if "vest" in label.lower():

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                vests.append((x1, y1, x2, y2))

                cv2.rectangle(annotated, (x1,y1), (x2,y2), (255,255,0), 2)
                cv2.putText(annotated, "Vest", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    # ---------------- PPE LOGIC ----------------
    for (px1, py1, px2, py2) in persons:
        has_helmet = False
        has_vest = False

        for (hx1, hy1, hx2, hy2) in helmets:
            if not (hx2 < px1 or hx1 > px2 or hy2 < py1 or hy1 > py2):
                has_helmet = True

        for (vx1, vy1, vx2, vy2) in vests:
            if not (vx2 < px1 or vx1 > px2 or vy2 < py1 or vy1 > py2):
                has_vest = True

        if not has_helmet:
            alerts.append("🚨 NO HELMET")

        if not has_vest:
            alerts.append("⚠️ NO VEST")

    # ---------------- FIRE DETECTION ----------------
    if len(persons) == 0:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower = (0, 120, 180)
        upper = (20, 255, 255)

        mask = cv2.inRange(hsv, lower, upper)
        fire_pixels = cv2.countNonZero(mask)

        if fire_pixels > 4000:
            alerts.append("🔥 FIRE DETECTED")
            cv2.putText(annotated, "FIRE DETECTED", (20,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    # ---------------- SOUND ----------------
    if alerts:
        winsound.Beep(1000, 300)

    return annotated, list(set(alerts))