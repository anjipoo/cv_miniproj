import os
import xml.etree.ElementTree as ET

# Paths
BASE_DIR = "raw_data/fire_smoke"
ANNOTATIONS_DIR = os.path.join(BASE_DIR, "annotations")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
LABELS_DIR = os.path.join(BASE_DIR, "labels")

# Create labels folder if not exists
os.makedirs(LABELS_DIR, exist_ok=True)

# Class mapping
CLASS_MAP = {
    "fire": 3,
    "smoke": 4
}

def convert_xml_to_yolo(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # Get image size
    size = root.find("size")
    img_w = float(size.find("width").text)
    img_h = float(size.find("height").text)

    yolo_lines = []

    for obj in root.findall("object"):
        class_name = obj.find("name").text.lower().strip()

        if class_name not in CLASS_MAP:
            continue

        class_id = CLASS_MAP[class_name]

        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Convert to YOLO format
        x_center = ((xmin + xmax) / 2) / img_w
        y_center = ((ymin + ymax) / 2) / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        yolo_lines.append(f"{class_id} {x_center} {y_center} {width} {height}")

    return yolo_lines


def main():
    xml_files = [f for f in os.listdir(ANNOTATIONS_DIR) if f.endswith(".xml")]

    for xml_file in xml_files:
        xml_path = os.path.join(ANNOTATIONS_DIR, xml_file)
        yolo_data = convert_xml_to_yolo(xml_path)

        txt_filename = xml_file.replace(".xml", ".txt")
        txt_path = os.path.join(LABELS_DIR, txt_filename)

        with open(txt_path, "w") as f:
            for line in yolo_data:
                f.write(line + "\n")

    print(f"✅ Conversion complete! Labels saved in: {LABELS_DIR}")


if __name__ == "__main__":
    main()