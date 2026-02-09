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


# 数据增强
def get_train_transform():
    return A.Compose([
        A.Resize(256, 256),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_transform():
    return A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


# COCO数据集加载类
class COCOSegmentationDataset(Dataset):
    def __init__(self, images_dir, annotations_path, transform=None, num_classes=2):
        self.images_dir = images_dir
        self.transform = transform
        self.num_classes = num_classes

        # 加载COCO格式的标注
        with open(annotations_path, 'r') as f:
            self.coco_data = json.load(f)

        # 创建图像ID到文件名的映射
        self.image_info = {img['id']: img for img in self.coco_data['images']}
        self.annotations = {img_id: [] for img_id in self.image_info.keys()}

        # 组织标注数据
        for ann in self.coco_data['annotations']:
            if ann['image_id'] in self.annotations:
                self.annotations[ann['image_id']].append(ann)

        self.image_ids = list(self.image_info.keys())

    def __len__(self):
        return len(self.image_ids)

    def decode_coco_segmentation(self, segmentation, height, width):
        """将COCO多边形分割转换为二值掩码"""
        mask = np.zeros((height, width), dtype=np.uint8)

        for seg in segmentation:
            if isinstance(seg, list):
                # 多边形坐标 [x1, y1, x2, y2, ...]
                polygon = np.array(seg).reshape(-1, 2).round().astype(np.int32)
                cv2.fillPoly(mask, [polygon], 1)
            elif isinstance(seg, dict):
                # RLE格式
                from pycocotools import mask as mask_utils
                if 'counts' in seg:
                    rle = mask_utils.frPyObjects(seg, height, width)
                    mask += mask_utils.decode(rle)

        return mask

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.image_info[image_id]

        # 加载图像
        image_path = os.path.join(self.images_dir, image_info['file_name'])
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 创建掩码
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)

        annotations = self.annotations[image_id]
        for ann in annotations:
            if 'segmentation' in ann and ann['segmentation']:
                seg_mask = self.decode_coco_segmentation(
                    ann['segmentation'],
                    height,
                    width
                )
                mask = np.maximum(mask, seg_mask)

        # 应用数据增强
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

            # 转换为one-hot编码（如果多类别）
            if self.num_classes > 2:
                mask_onehot = torch.zeros(self.num_classes, mask.shape[0], mask.shape[1])
                for c in range(self.num_classes):
                    mask_onehot[c] = (mask == c).float()
                mask = mask_onehot
            else:
                mask = mask.float().unsqueeze(0)  # 添加通道维度

        return image, mask


# Dice损失函数
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        # 展平预测和目标
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)

        intersection = (pred_flat * target_flat).sum()
        dice = (2. * intersection + self.smooth) / (
                pred_flat.sum() + target_flat.sum() + self.smooth
        )

        return 1 - dice


# 训练函数
def train_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    model.train()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        if isinstance(criterion, DiceLoss):
            loss = criterion(outputs, masks)
        else:
            loss = criterion(outputs, masks.squeeze(1).long())

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})

    if scheduler:
        scheduler.step()

    return running_loss / len(dataloader)


# 验证函数
def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    iou_scores = []

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Validation'):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            if isinstance(criterion, DiceLoss):
                loss = criterion(outputs, masks)
            else:
                loss = criterion(outputs, masks.squeeze(1).long())

            running_loss += loss.item()

            # 计算IoU
            preds = torch.sigmoid(outputs) > 0.5
            masks_bool = masks > 0.5

            intersection = (preds & masks_bool).float().sum((1, 2, 3))
            union = (preds | masks_bool).float().sum((1, 2, 3))
            iou = (intersection + 1e-6) / (union + 1e-6)
            iou_scores.extend(iou.cpu().numpy())

    avg_iou = np.mean(iou_scores) if iou_scores else 0
    return running_loss / len(dataloader), avg_iou


# 主训练函数
def main():
    # 配置参数
    config = {
        'data_dir': './mask1_output_no_overlap_method1',  # 修改为你的数据路径
        'images_dir': './mask1_output_no_overlap_method1/images/train2017',
        'annotations_path': './mask1_output_no_overlap_method1/annotations/instances_train2017.json',
        'num_classes': 2,  # 背景 + 前景
        'batch_size': 8,
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': 'unet_coco_seg.pth'
    }

    # 创建数据集
    print("Loading dataset...")
    full_dataset = COCOSegmentationDataset(
        images_dir=config['images_dir'],
        annotations_path=config['annotations_path'],
        transform=None,  # 暂时不应用变换
        num_classes=config['num_classes']
    )

    # 分割训练集和验证集
    train_ids, val_ids = train_test_split(
        list(range(len(full_dataset))),
        test_size=0.2,
        random_state=42
    )

    class SubsetDataset(Dataset):
        def __init__(self, dataset, indices, transform=None):
            self.dataset = dataset
            self.indices = indices
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            image, mask = self.dataset[self.indices[idx]]

            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']

                if config['num_classes'] > 2:
                    mask_onehot = torch.zeros(config['num_classes'], mask.shape[0], mask.shape[1])
                    for c in range(config['num_classes']):
                        mask_onehot[c] = (mask == c).float()
                    mask = mask_onehot
                else:
                    mask = mask.float().unsqueeze(0)

            return image, mask

    train_dataset = SubsetDataset(full_dataset, train_ids, transform=get_train_transform())
    val_dataset = SubsetDataset(full_dataset, val_ids, transform=get_val_transform())

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4
    )

    # 初始化模型
    print("Initializing model...")
    model = UNet(
        n_channels=3,
        n_classes=config['num_classes']
    ).to(config['device'])

    # 损失函数和优化器
    criterion = DiceLoss()
    # 如果多类别，使用CrossEntropyLoss
    # criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

    # 训练循环
    print("Starting training...")
    best_iou = 0.0
    train_losses = []
    val_losses = []
    val_ious = []

    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")

        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer,
            config['device'], scheduler
        )
        train_losses.append(train_loss)

        # 验证
        val_loss, val_iou = validate_epoch(
            model, val_loader, criterion, config['device']
        )
        val_losses.append(val_loss)
        val_ious.append(val_iou)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        # 保存最佳模型
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
                'iou': val_iou,
            }, config['model_save_path'])
            print(f"Saved best model with IoU: {val_iou:.4f}")

    # 绘制训练曲线
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(val_losses, label='Val Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(val_ious, label='Val IoU', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.show()

    print(f"Training completed! Best IoU: {best_iou:.4f}")


# 预测和可视化函数
def predict_and_visualize(model_path, test_image_path, device='cuda'):
    """加载模型并进行预测可视化"""
    # 加载模型
    model = UNet(n_channels=3, n_classes=2)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # 加载和预处理图像
    image = cv2.imread(test_image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_shape = image_rgb.shape[:2]

    # 预处理
    transform = get_val_transform()
    augmented = transform(image=image_rgb, mask=np.zeros(original_shape))
    input_tensor = augmented['image'].unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.sigmoid(output) > 0.5
        pred_mask = pred_mask.squeeze().cpu().numpy()

    # 将掩码调整回原始大小
    pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8),
                                   (original_shape[1], original_shape[0]))

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_rgb)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(pred_mask_resized, cmap='gray')
    axes[1].set_title('Predicted Mask')
    axes[1].axis('off')

    # 覆盖显示
    overlay = image_rgb.copy()
    overlay[pred_mask_resized == 1] = [255, 0, 0]  # 红色覆盖
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

    return pred_mask_resized


if __name__ == "__main__":
    # 训练模型
    main()

    # 使用示例（训练完成后取消注释）
    # predict_and_visualize(
    #     model_path='unet_coco_seg.pth',
    #     test_image_path='path/to/test/image.jpg',
    #     device='cuda' if torch.cuda.is_available() else 'cpu'
    # )


