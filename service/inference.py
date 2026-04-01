import torch
from PIL import Image
from torchvision import transforms

from unet import UNet  # unet.py лежит в корне репо

class InferenceEngine:
    def __init__(self, weights_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = UNet(in_channels=1, out_channels=1, features=16, depth=3).to(self.device)

        state = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

        self.tf = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])

    @torch.no_grad()
    def predict_mask(self, pil_image: Image.Image, threshold: float = 0.5) -> Image.Image:
        img = pil_image.convert("L")                 # как в dataset.py
        x = self.tf(img).unsqueeze(0).to(self.device)  # [1,1,512,512]

        pred = self.model(x)[0, 0]                   # [512,512], уже sigmoid
        mask = (pred > float(threshold)).to(torch.uint8).cpu().numpy() * 255

        return Image.fromarray(mask, mode="L")