from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# model.train(
#     data="dataset_small/dataset.yaml",
#     epochs=10,          # reduced
#     imgsz=416,          # smaller image
#     batch=8,            # lighter load
#     workers=2,          # reduce CPU threads
#     name="ppe_fire_fast",
#     device="cpu"
# )

model.train(
    data="dataset_small/dataset.yaml",
    epochs=15,
    imgsz=416,
    batch=8,
    name="ppe_fire_better",
)