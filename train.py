import os
import torch
import torch.nn as nn
from model import CephNet
from utils import load_image, load_landmarks_heatmap

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_DIR = "data/images/train"
LABEL_DIR = "data/annotations/junior"

EPOCHS = 120
LR = 1e-4

def train():
    model = CephNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    images = sorted(os.listdir(IMAGE_DIR))
    labels = sorted(os.listdir(LABEL_DIR))

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        for img, lbl in zip(images, labels):
            image, size = load_image(os.path.join(IMAGE_DIR, img))
            target = load_landmarks_heatmap(os.path.join(LABEL_DIR, lbl), size)

            image = image.unsqueeze(0).to(DEVICE)
            target = target.unsqueeze(0).to(DEVICE)

            pred = model(image)
            loss = criterion(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(images):.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/model.pth")

if __name__ == "__main__":
    train()
