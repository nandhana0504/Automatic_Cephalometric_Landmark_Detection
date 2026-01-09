import cv2
import torch
import numpy as np

IMG_SIZE = 224
SIGMA = 4

def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)

    return img, (w, h)

def gaussian_heatmap(x, y, size=224, sigma=4):
    xx, yy = np.meshgrid(np.arange(size), np.arange(size))
    heatmap = np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * sigma**2))
    return heatmap

def load_landmarks_heatmap(label_path, original_size):
    w, h = original_size
    heatmaps = []

    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if "," not in line:
                continue

            x, y = map(float, line.split(","))

            x = int(x * IMG_SIZE / w)
            y = int(y * IMG_SIZE / h)

            heatmaps.append(gaussian_heatmap(x, y))

    return torch.tensor(np.array(heatmaps), dtype=torch.float32)
