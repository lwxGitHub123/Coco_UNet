import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import glob
import traceback
import warnings

warnings.filterwarnings('ignore')





# UNet模型定义
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)



class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits



def get_val_transform():
    return A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


# 预测函数
def predict(model_path, image_path, device='cuda'):
    """使用训练好的模型进行预测"""
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']

    model = UNet(
        n_channels=3,
        n_classes=config['num_classes']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 加载图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Cannot load image {image_path}")
        return None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_shape = image_rgb.shape[:2]

    # 预处理
    transform = get_val_transform()
    augmented = transform(image=image_rgb, mask=np.zeros(original_shape))
    input_tensor = augmented['image'].unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.sigmoid(output)
        pred_mask = (pred[:, 1, :, :] > 0.5).float().cpu().numpy()[0]

    # 将掩码调整回原始大小
    pred_mask_resized = cv2.resize(pred_mask, (original_shape[1], original_shape[0]))

    return pred_mask_resized


# 可视化函数
def visualize_prediction(image_path, mask):
    """可视化预测结果"""
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 原始图像
    axes[0].imshow(image_rgb)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # 预测掩码
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Predicted Mask')
    axes[1].axis('off')

    # 覆盖显示
    overlay = image_rgb.copy()
    overlay[mask > 0.5] = [255, 0, 0]  # 红色覆盖
    alpha = 0.5
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, overlay, alpha, 0)
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay (Red = Prediction)')
    axes[2].axis('off')

    plt.tight_layout()
    # plt.show()

    overlay1 = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    cv2.imwrite("./overlay1.png", overlay1)





if __name__ == "__main__":
    # 运行主训练
    print("\n" + "=" * 50)
    print("Starting UNet training on COCO dataset")
    print("=" * 50)



    # 训练完成后，你可以使用以下代码进行预测：
    model_path = './unet_coco_seg1/unet_coco_seg1.pth'
    test_image = './test_image/2023080201-100L-6.tif'
    pred_mask = predict(model_path, test_image)
    if pred_mask is not None:
        visualize_prediction(test_image, pred_mask)

    print("\nDone!")
