import os
import cv2
import json
import numpy as np

IMG_DIR = r"D:\project\cv\bjtu_dataset\object_detection\data"
OUTPUT_DIR = "detection_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CATEGORIES = ["fhy", "jx", "kx", "mh", "nm", "sjz", "sy", "tsg", "ty", "yf", "yk", "zx"]
SAMPLES_PER_CATEGORY = 2

print(f"检查数据路径：{IMG_DIR}")
if not os.path.exists(IMG_DIR):
    print(f"错误：路径不存在！")
    exit()

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return intersection / (area1 + area2 - intersection)

def get_category(filename):
    for cat in CATEGORIES:
        if filename.startswith(cat):
            return cat
    return None

def load_annotations(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    anns = []
    for shape in data['shapes']:
        pts = shape['points']
        x1, y1 = pts[0]
        x2, y2 = pts[1]
        anns.append({
            'label': shape['label'],
            'box': [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        })
    return anns

def color_based_detection(img):
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color_ranges = [
        (np.array([0, 100, 100]), np.array([10, 255, 255])),
        (np.array([170, 100, 100]), np.array([180, 255, 255])),
        (np.array([100, 100, 100]), np.array([130, 255, 255])),
        (np.array([40, 100, 100]), np.array([80, 255, 255])),
    ]
    detections = []
    for lower, upper in color_ranges:
        mask = cv2.inRange(img_hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((10, 10), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:
                x, y, w, h = cv2.boundingRect(contour)
                detections.append([x, y, x+w, y+h])
    return detections

def edge_based_detection(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if 500 < area < 50000:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            if 0.2 < aspect_ratio < 5:
                detections.append([x, y, x+w, y+h])
    return detections

def draw_detections(img, gt_boxes, pred_boxes):
    img_show = img.copy()
    for gt in gt_boxes:
        x1, y1, x2, y2 = [int(v) for v in gt['box']]
        cv2.rectangle(img_show, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(img_show, f"GT: {gt['label']}", (x1, y1-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    for pred in pred_boxes:
        x1, y1, x2, y2 = [int(v) for v in pred]
        cv2.rectangle(img_show, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_show, "Pred", (x1, y2+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img_show

print("\n开始筛选图片...")
category_files = {cat: [] for cat in CATEGORIES}
for filename in os.listdir(IMG_DIR):
    if filename.lower().endswith('.json'):
        cat = get_category(filename)
        if cat is not None:
            category_files[cat].append(filename)

selected_files = []
for cat in CATEGORIES:
    files = category_files[cat]
    if files:
        selected = files[:min(SAMPLES_PER_CATEGORY, len(files))]
        selected_files.extend([(cat, f) for f in selected])
        print(f"{cat}: 选 {len(selected)} 张")

print(f"\n共选择 {len(selected_files)} 张图片进行可视化\n")

for cat, json_name in selected_files:
    json_path = os.path.join(IMG_DIR, json_name)
    base_name = os.path.splitext(json_name)[0]
    img_path = None
    for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
        p = os.path.join(IMG_DIR, base_name + ext)
        if os.path.exists(p):
            img_path = p
            break
    if img_path is None:
        print(f"跳过：找不到图片 {json_name}")
        continue
    img = cv2.imread(img_path)
    if img is None:
        print(f"跳过：读取失败 {img_path}")
        continue
    gt_boxes = load_annotations(json_path)
    pred_boxes1 = color_based_detection(img)
    pred_boxes2 = edge_based_detection(img)
    pred_boxes = pred_boxes1 + pred_boxes2
    unique_preds = []
    for pred in pred_boxes:
        duplicate = False
        for u in unique_preds:
            iou = calculate_iou(pred, u)
            if iou > 0.5:
                duplicate = True
                break
        if not duplicate:
            unique_preds.append(pred)
    img_show = draw_detections(img, gt_boxes, unique_preds)
    output_path = os.path.join(OUTPUT_DIR, f"det_{base_name}.png")
    cv2.imwrite(output_path, img_show)
    print(f"已保存：det_{base_name}.png")

print("\n" + "="*60)
print(f"文字检测可视化完成！")
print(f"共生成 {len(selected_files)} 张结果图片")
print(f"结果保存在：{OUTPUT_DIR}/")
print("="*60)
