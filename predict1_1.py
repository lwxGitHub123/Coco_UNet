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
from scipy import ndimage
from skimage import measure
import random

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


# 辅助函数：检测和分离实例
def detect_instances(mask, min_area=50):
    """
    检测二值掩码中的每个实例
    返回每个实例的边界框和掩码
    """
    # 确保掩码是二值的
    binary_mask = (mask > 0.5).astype(np.uint8)

    # 使用连通组件分析
    labeled_mask, num_instances = ndimage.label(binary_mask)

    instances = []
    for i in range(1, num_instances + 1):
        # 获取当前实例的掩码
        instance_mask = (labeled_mask == i).astype(np.uint8)

        # 计算面积
        area = np.sum(instance_mask)
        if area < min_area:
            continue  # 跳过太小的区域

        # 计算边界框
        coords = np.where(instance_mask > 0)
        if len(coords[0]) == 0 or len(coords[1]) == 0:
            continue

        y_min, y_max = np.min(coords[0]), np.max(coords[0])
        x_min, x_max = np.min(coords[1]), np.max(coords[1])

        # 获取轮廓
        contours, _ = cv2.findContours(instance_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        instances.append({
            'id': i,
            'bbox': (x_min, y_min, x_max, y_max),
            'area': area,
            'mask': instance_mask,
            'contour': contours[0] if contours else None,
            'center': ((x_min + x_max) // 2, (y_min + y_max) // 2)
        })

    # 按面积从大到小排序
    instances.sort(key=lambda x: x['area'], reverse=True)

    return instances


# 预测函数
def predict_with_instances(model_path, image_path, device='cuda', min_area=50):
    """使用训练好的模型进行预测并分离实例"""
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
        return None, None, None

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

    # 检测实例
    instances = detect_instances(pred_mask_resized, min_area=min_area)

    return pred_mask_resized, instances, image_rgb


# 可视化函数 - 为每个实例画框和标注
def visualize_instances(image_rgb, pred_mask, instances, save_path=None):
    """可视化预测结果，为每个实例画框和标注"""

    # 创建三个可视化图像
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # 1. 原始图像
    axes[0].imshow(image_rgb)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # 2. 预测掩码
    axes[1].imshow(pred_mask, cmap='gray')
    axes[1].set_title('Predicted Mask')
    axes[1].axis('off')

    # 3. 带有实例标注的图像
    overlay_img = image_rgb.copy()

    # 为每个实例生成随机颜色（确保可区分）
    colors = []
    for _ in range(len(instances)):
        colors.append((random.randint(50, 255), random.randint(50, 255), random.randint(50, 255)))

    # 绘制每个实例
    for idx, instance in enumerate(instances):
        color = colors[idx]

        # 获取边界框坐标
        x_min, y_min, x_max, y_max = instance['bbox']

        # 在原始图像上绘制边界框
        cv2.rectangle(overlay_img, (x_min, y_min), (x_max, y_max), color, 3)

        # 在边界框左上角标注实例ID和面积
        label = f"ID:{instance['id']} A:{instance['area']}"
        # 计算文本背景框
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        # 绘制文本背景
        cv2.rectangle(overlay_img,
                      (x_min, y_min - text_height - 10),
                      (x_min + text_width, y_min),
                      color, -1)

        # 绘制文本
        cv2.putText(overlay_img, label,
                    (x_min, y_min - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 可选：绘制实例轮廓
        if instance['contour'] is not None:
            cv2.drawContours(overlay_img, [instance['contour']], -1, color, 2)

    # 添加实例数量信息
    cv2.putText(overlay_img, f"Total Instances: {len(instances)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    axes[2].imshow(overlay_img)
    axes[2].set_title(f'Instance Detection ({len(instances)} instances)')
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        # 保存单独的实例标注图像
        cv2.imwrite(save_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
        print(f"Instance visualization saved to {save_path}")

    plt.show()

    return overlay_img


# 生成详细的实例报告
def generate_instance_report(instances, image_shape, save_path='instance_report.json'):
    """生成包含所有实例详细信息的报告"""
    report = {
        'image_shape': image_shape,
        'total_instances': len(instances),
        'instances': []
    }

    for instance in instances:
        x_min, y_min, x_max, y_max = instance['bbox']
        width = x_max - x_min
        height = y_max - y_min

        instance_info = {
            'id': int(instance['id']),
            'bbox': {
                'x_min': int(x_min),
                'y_min': int(y_min),
                'x_max': int(x_max),
                'y_max': int(y_max),
                'width': int(width),
                'height': int(height)
            },
            'area': int(instance['area']),
            'center': {
                'x': int(instance['center'][0]),
                'y': int(instance['center'][1])
            },
            'aspect_ratio': float(width / height) if height > 0 else 0.0
        }
        report['instances'].append(instance_info)

    # 保存报告
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Instance report saved to {save_path}")
    return report


# 保存每个实例的单独图像
def save_individual_instances(image_rgb, instances, output_dir='./individual_instances'):
    """保存每个实例的单独图像和掩码"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for idx, instance in enumerate(instances):
        x_min, y_min, x_max, y_max = instance['bbox']

        # 裁剪实例区域
        instance_crop = image_rgb[y_min:y_max, x_min:x_max]
        instance_mask = instance['mask'][y_min:y_max, x_min:x_max]

        # 创建带透明度的覆盖图像
        instance_overlay = instance_crop.copy()
        instance_overlay[instance_mask > 0] = [255, 0, 0]  # 红色覆盖

        # 保存图像
        cv2.imwrite(os.path.join(output_dir, f'instance_{instance["id"]:03d}_crop.png'),
                    cv2.cvtColor(instance_crop, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, f'instance_{instance["id"]:03d}_mask.png'),
                    instance_mask * 255)

        # 创建带边界框的图像
        instance_bbox = instance_crop.copy()
        cv2.rectangle(instance_bbox, (0, 0),
                      (instance_bbox.shape[1] - 1, instance_bbox.shape[0] - 1),
                      (0, 255, 0), 3)
        cv2.putText(instance_bbox, f'ID:{instance["id"]}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(output_dir, f'instance_{instance["id"]:03d}_bbox.png'),
                    cv2.cvtColor(instance_bbox, cv2.COLOR_RGB2BGR))

    print(f"Individual instances saved to {output_dir}")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("Instance Segmentation and Visualization")
    print("=" * 50)

    # 模型路径和测试图像
    model_path = './unet_coco_seg1/unet_coco_seg1.pth'
    test_image = './test_image/2023080201-100L-6.tif'

    # 进行预测并检测实例
    print("Predicting and detecting instances...")
    pred_mask, instances, image_rgb = predict_with_instances(
        model_path, test_image,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        min_area=100  # 最小实例面积阈值
    )

    if pred_mask is not None and instances is not None:
        print(f"Detected {len(instances)} instances")

        # 可视化所有实例
        print("Visualizing instances...")
        overlay_img = visualize_instances(
            image_rgb, pred_mask, instances,
            save_path="./instance_detection.png"
        )

        # 生成详细报告
        print("Generating instance report...")
        report = generate_instance_report(
            instances, image_rgb.shape[:2],
            save_path='instance_report.json'
        )

        # 打印报告摘要
        print(f"\nInstance Report Summary:")
        print(f"  Total instances: {report['total_instances']}")
        print(f"  Image shape: {report['image_shape']}")

        if report['total_instances'] > 0:
            areas = [inst['area'] for inst in report['instances']]
            print(f"  Min area: {min(areas)}")
            print(f"  Max area: {max(areas)}")
            print(f"  Avg area: {np.mean(areas):.0f}")

            # 打印前5个实例的详细信息
            print(f"\nTop 5 largest instances:")
            for i, inst in enumerate(report['instances'][:5]):
                bbox = inst['bbox']
                print(f"  Instance {inst['id']}: "
                      f"Area={inst['area']}, "
                      f"BBOX=[({bbox['x_min']},{bbox['y_min']})-({bbox['x_max']},{bbox['y_max']})], "
                      f"Size={bbox['width']}x{bbox['height']}")

        # 可选：保存每个实例的单独图像
        print("\nSaving individual instances...")
        save_individual_instances(image_rgb, instances, './individual_instances')

        # 保存原始掩码
        cv2.imwrite("./predicted_mask.png", pred_mask * 255)
        print("Predicted mask saved to ./predicted_mask.png")

    print("\nDone!")

