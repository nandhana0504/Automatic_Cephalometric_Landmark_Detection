import os
import torch
from model import CephNet
from utils import load_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_LANDMARKS = 19

def test():
    model = CephNet(NUM_LANDMARKS).to(DEVICE)
    model.load_state_dict(torch.load("checkpoints/model.pth", map_location=DEVICE))
    model.eval()

    TEST_DIR = "data/images/test1"

    for img in os.listdir(TEST_DIR):
        img_path = os.path.join(TEST_DIR, img)
        image, _ = load_image(img_path)
        image = image.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            _ = model(image)

    print("✅ Test inference completed")

if __name__ == "__main__":
    test()
