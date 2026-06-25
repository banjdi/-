import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = r"D:\project\cv\bjtu_dataset\image_retrieval\base\BJTU"
QUERY_DIR = r"D:\project\cv\bjtu_dataset\image_retrieval\query"
OUTPUT_DIR = "retrieval_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CATEGORIES = ["fhy", "jx", "kx", "mh", "nm", "sjz", "sy", "tsg", "ty", "yf", "yk", "zx"]
K_VALUES = [20, 40, 60]

print(f"检查图库路径：{BASE_DIR}")
if not os.path.exists(BASE_DIR):
    print(f"错误：图库路径不存在！请检查：{BASE_DIR}")
    exit()
print(f"检查查询集路径：{QUERY_DIR}")
if not os.path.exists(QUERY_DIR):
    print(f"错误：查询集路径不存在！请检查：{QUERY_DIR}")
    exit()

def get_category(filename):
    for cat in CATEGORIES:
        if filename.startswith(cat):
            return cat
    return None

def get_feature(img_path):
    try:
        if not os.path.exists(img_path):
            print(f"警告：文件不存在 {img_path}")
            return None
        with open(img_path, 'rb') as f:
            img_bytes = np.frombuffer(f.read(), np.uint8)
        if img_bytes.size == 0:
            print(f"警告：文件为空 {img_path}")
            return None
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            print(f"警告：无法解码图片 {img_path}")
            return None
        img = cv2.resize(img, (128, 128))
        hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
        hist = cv2.normalize(hist, None).flatten()
        return hist
    except Exception as e:
        print(f"警告：读取 {img_path} 时出错：{e}")
        return None

print("正在加载图库特征，请稍等...")
base_paths = []
base_features = []
for name in os.listdir(BASE_DIR):
    if name.lower().endswith((".jpg", ".png", ".jpeg")):
        path = os.path.join(BASE_DIR, name)
        feat = get_feature(path)
        if feat is not None:
            base_paths.append(path)
            base_features.append(feat)

if len(base_features) == 0:
    print("错误：BJTU文件夹里没有找到有效图片！")
    exit()

base_features = np.array(base_features)
print(f"图库加载完成，共 {len(base_paths)} 张图片！")

print("\n开始处理查询图片...")
per_category_pk = {cat: {k: [] for k in K_VALUES} for cat in CATEGORIES}
all_pk = {k: [] for k in K_VALUES}

for q_name in os.listdir(QUERY_DIR):
    if not q_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    q_path = os.path.join(QUERY_DIR, q_name)
    q_feat = get_feature(q_path)
    if q_feat is None:
        print(f"跳过无效图片：{q_name}")
        continue
    
    q_cat = get_category(q_name)
    if q_cat is None:
        print(f"跳过无法识别类别的图片：{q_name}")
        continue
    
    print(f"正在检索：{q_name} (类别: {q_cat})")
    sim = cosine_similarity(q_feat.reshape(1, -1), base_features)[0]
    top_idx = np.argsort(-sim)[:max(K_VALUES)]
    top_cats = [get_category(os.path.basename(base_paths[i])) for i in top_idx]
    
    for k in K_VALUES:
        relevant = sum(1 for c in top_cats[:k] if c == q_cat)
        pk = relevant / k
        all_pk[k].append(pk)
        per_category_pk[q_cat][k].append(pk)

print("\n" + "="*60)
print("图像检索结果统计 (P@K)")
print("="*60)
for k in K_VALUES:
    avg_pk = np.mean(all_pk[k]) if all_pk[k] else 0
    print(f"P@{k:2d}: {avg_pk*100:.2f}%")

print("\n各类别详细统计：")
for cat in CATEGORIES:
    stats = []
    for k in K_VALUES:
        if per_category_pk[cat][k]:
            avg = np.mean(per_category_pk[cat][k])
            stats.append(f"P@{k}={avg*100:.2f}%")
        else:
            stats.append(f"P@{k}=-")
    print(f"{cat:4s}: {'  '.join(stats)}")
print("="*60)

print("\n正在生成各类别P@K曲线图...")
for cat in CATEGORIES:
    p_values = []
    valid = True
    for k in K_VALUES:
        if per_category_pk[cat][k]:
            p_values.append(np.mean(per_category_pk[cat][k]))
        else:
            valid = False
            break
    
    if valid:
        plt.figure(figsize=(8, 6))
        plt.plot(K_VALUES, p_values, 'o-', linewidth=2, markersize=8)
        plt.xlabel('K', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'P@K Curve - {cat}', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.xticks(K_VALUES)
        plt.ylim([0, 1])
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'pk_curve_{cat}.png'), dpi=150)
        plt.close()
        print(f"已生成：pk_curve_{cat}.png")

print("\n所有检索任务完成！结果保存在 retrieval_results/ 文件夹")
