import os
import torch
import numpy as np
from model import CephNet
from utils import load_image, load_landmarks_heatmap

PIXEL_TO_MM = 0.1
THRESH_MM = 2.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate(split):
    IMAGE_DIR = f"data/images/{split}"
    LABEL_DIR = "data/annotations/senior"

    model = CephNet().to(DEVICE)
    model.load_state_dict(torch.load("checkpoints/model.pth", map_location=DEVICE))
    model.eval()

    correct = np.zeros(19)
    total = 0

    with torch.no_grad():
        for img, lbl in zip(sorted(os.listdir(IMAGE_DIR)), sorted(os.listdir(LABEL_DIR))):
            image, size = load_image(os.path.join(IMAGE_DIR, img))
            gt = load_landmarks_heatmap(os.path.join(LABEL_DIR, lbl), size)

            pred = model(image.unsqueeze(0).to(DEVICE))[0].cpu()

            for i in range(19):
                py, px = np.unravel_index(pred[i].argmax(), pred[i].shape)
                gy, gx = np.unravel_index(gt[i].argmax(), gt[i].shape)

                dist = np.sqrt((px-gx)**2 + (py-gy)**2) * PIXEL_TO_MM
                if dist <= THRESH_MM:
                    correct[i] += 1

            total += 1

    print(f"\n📌 Evaluating {split}")
    for i, c in enumerate(correct):
        print(f"L{i+1}: {(c/total)*100:.2f}%")

if __name__ == "__main__":
    evaluate("test1")
    evaluate("test2")
