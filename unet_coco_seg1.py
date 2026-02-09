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


# 辅助函数：将numpy类型转换为Python原生类型
def convert_to_python_types(obj):
    """递归地将numpy类型转换为Python原生类型"""
    if isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_python_types(v) for v in obj]
    elif isinstance(obj, np.generic):
        return obj.item()  # 将numpy标量转换为Python标量
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # 将numpy数组转换为列表
    else:
        return obj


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

        print(f"Images directory: {images_dir}")
        print(f"Annotations path: {annotations_path}")

        # 检查目录是否存在
        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"Images directory does not exist: {images_dir}")
        if not os.path.exists(annotations_path):
            raise FileNotFoundError(f"Annotations file does not exist: {annotations_path}")

        # 加载COCO格式的标注
        try:
            with open(annotations_path, 'r') as f:
                self.coco_data = json.load(f)
        except Exception as e:
            print(f"Error loading annotations: {e}")
            raise

        # 创建图像ID到文件名的映射
        self.image_info = {}
        valid_images = []

        for img in self.coco_data['images']:
            # 检查文件扩展名
            file_name = img['file_name']
            if not os.path.splitext(file_name)[1]:  # 如果没有扩展名
                # 尝试添加.png扩展名
                possible_extensions = ['.png', '.jpg', '.jpeg']
                found = False
                for ext in possible_extensions:
                    possible_path = os.path.join(images_dir, file_name + ext)
                    if os.path.exists(possible_path):
                        img['file_name'] = file_name + ext
                        found = True
                        break
                if not found:
                    print(f"Warning: Image file not found: {file_name} (with any extension)")
                    continue

            img_path = os.path.join(images_dir, img['file_name'])

            # 检查文件是否存在
            if os.path.exists(img_path):
                self.image_info[img['id']] = img
                valid_images.append(img['id'])
            else:
                print(f"Warning: Image file not found: {img_path}")

        if not valid_images:
            raise ValueError(f"No valid images found in {images_dir}")

        print(f"Found {len(valid_images)} valid images out of {len(self.coco_data['images'])}")

        self.annotations = {img_id: [] for img_id in valid_images}

        # 组织标注数据
        for ann in self.coco_data['annotations']:
            if ann['image_id'] in self.annotations:
                self.annotations[ann['image_id']].append(ann)

        self.image_ids = valid_images

    def __len__(self):
        return len(self.image_ids)

    def decode_coco_segmentation(self, segmentation, height, width):
        """将COCO多边形分割转换为二值掩码"""
        mask = np.zeros((height, width), dtype=np.uint8)

        for seg in segmentation:
            if isinstance(seg, list):
                # 多边形坐标 [x1, y1, x2, y2, ...]
                try:
                    polygon = np.array(seg).reshape(-1, 2).round().astype(np.int32)
                    cv2.fillPoly(mask, [polygon], 1)
                except Exception as e:
                    print(f"Warning: Error processing polygon: {e}")
            elif isinstance(seg, dict):
                # RLE格式
                try:
                    from pycocotools import mask as mask_utils
                    if 'counts' in seg:
                        rle = mask_utils.frPyObjects(seg, height, width)
                        mask += mask_utils.decode(rle)
                except ImportError:
                    print("Warning: pycocotools not installed, skipping RLE masks")
                except Exception as e:
                    print(f"Warning: Error processing RLE: {e}")

        return mask

    def __getitem__(self, idx):
        try:
            image_id = self.image_ids[idx]
            image_info = self.image_info[image_id]

            # 加载图像
            image_path = os.path.join(self.images_dir, image_info['file_name'])

            # 检查文件是否存在
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")

            # 尝试用OpenCV读取
            image = cv2.imread(image_path)
            if image is None:
                # 如果OpenCV失败，尝试用PIL
                try:
                    pil_image = Image.open(image_path).convert('RGB')
                    image = np.array(pil_image)
                except Exception as e:
                    print(f"Error loading image {image_path}: {e}")
                    # 返回空白图像和掩码
                    image = np.zeros((256, 256, 3), dtype=np.uint8)
                    mask = np.zeros((256, 256), dtype=np.uint8)
                    if self.transform:
                        augmented = self.transform(image=image, mask=mask)
                        return augmented['image'], augmented['mask']
                    else:
                        return torch.from_numpy(image.transpose(2, 0, 1)).float(), torch.from_numpy(mask).float()

            # 转换颜色空间
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 创建掩码
            height, width = image.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)

            annotations = self.annotations.get(image_id, [])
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
                try:
                    augmented = self.transform(image=image, mask=mask)
                    image = augmented['image']
                    mask = augmented['mask']

                    # 对于二分类，我们只需要一个通道的掩码
                    if self.num_classes == 2:
                        mask = mask.float().unsqueeze(0)  # 形状: (1, H, W)
                    else:
                        # 多类别需要one-hot编码
                        mask_onehot = torch.zeros(self.num_classes, mask.shape[0], mask.shape[1])
                        for c in range(self.num_classes):
                            mask_onehot[c] = (mask == c).float()
                        mask = mask_onehot

                except Exception as e:
                    print(f"Error in transform for image {image_path}: {e}")
                    # 使用原始图像和掩码
                    image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
                    mask = torch.from_numpy(mask).float().unsqueeze(0)

            return image, mask

        except Exception as e:
            print(f"Error in __getitem__ at index {idx}: {e}")
            # 返回空白数据
            dummy_image = torch.zeros((3, 256, 256), dtype=torch.float32)
            dummy_mask = torch.zeros((1, 256, 256), dtype=torch.float32)
            return dummy_image, dummy_mask


# 修正的Dice损失函数
class DiceLoss(nn.Module):
    def __init__(self, num_classes=2, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: 形状为 (batch_size, num_classes, H, W)
        target:
          对于二分类: 形状为 (batch_size, 1, H, W)
        """
        # 对pred应用sigmoid激活
        pred = torch.sigmoid(pred)

        if self.num_classes == 2:
            # 二分类情况
            # 只使用前景通道（通道1），背景通道是1-前景
            pred_foreground = pred[:, 1, :, :]  # 形状: (batch_size, H, W)
            target_foreground = target.squeeze(1)  # 形状: (batch_size, H, W)

            # 展平
            pred_flat = pred_foreground.contiguous().view(-1)
            target_flat = target_foreground.contiguous().view(-1)

            intersection = (pred_flat * target_flat).sum()
            dice = (2. * intersection + self.smooth) / (
                    pred_flat.sum() + target_flat.sum() + self.smooth
            )

            return 1 - dice
        else:
            # 多分类情况
            total_dice = 0
            for c in range(self.num_classes):
                pred_c = pred[:, c, :, :].contiguous().view(-1)

                if target.dim() == 4:  # one-hot格式
                    target_c = target[:, c, :, :].contiguous().view(-1)
                else:  # 单通道格式
                    target_c = (target == c).float().contiguous().view(-1)

                intersection = (pred_c * target_c).sum()
                dice = (2. * intersection + self.smooth) / (
                        pred_c.sum() + target_c.sum() + self.smooth
                )
                total_dice += dice

            return 1 - (total_dice / self.num_classes)


# 组合损失函数（Dice + BCE）
class CombinedLoss(nn.Module):
    def __init__(self, num_classes=2, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss(num_classes=num_classes)
        self.bce_loss = nn.BCEWithLogitsLoss() if num_classes == 2 else nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.num_classes = num_classes

    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)

        if self.num_classes == 2:
            # 二分类：使用BCEWithLogitsLoss
            # 目标需要从 (batch, 1, H, W) 转换为 (batch, H, W) 用于BCE
            target_bce = target.squeeze(1) if target.dim() == 4 else target
            bce = self.bce_loss(pred[:, 1, :, :], target_bce)
        else:
            # 多分类：使用CrossEntropyLoss
            if target.dim() == 4:  # one-hot格式
                target_ce = torch.argmax(target, dim=1)
            else:  # 单通道格式
                target_ce = target.long()
            bce = self.bce_loss(pred, target_ce)

        return self.dice_weight * dice + self.bce_weight * bce


# 训练函数
def train_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    model.train()
    running_loss = 0.0

    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, (images, masks) in enumerate(pbar):
        try:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            # 打印形状用于调试（只在第一个epoch的第一个批次）
            if batch_idx == 0 and pbar.n == 0:
                print(f"\nDebug - Batch shapes:")
                print(f"  Images: {images.shape}")
                print(f"  Masks: {masks.shape}")
                print(f"  Outputs: {outputs.shape}")

            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        except Exception as e:
            print(f"\nError in batch {batch_idx}: {e}")
            traceback.print_exc()
            continue

    return running_loss / (batch_idx + 1) if batch_idx > 0 else 0.0


# 验证函数
def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    iou_scores = []
    batch_count = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for batch_idx, (images, masks) in enumerate(pbar):
            try:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)
                loss = criterion(outputs, masks)

                running_loss += loss.item()
                batch_count += 1

                # 计算IoU（只对二分类）
                preds = torch.sigmoid(outputs)
                preds_binary = (preds[:, 1, :, :] > 0.5).float()  # 使用前景通道
                masks_binary = masks.squeeze(1) if masks.dim() == 4 else masks

                intersection = (preds_binary * masks_binary).sum((1, 2))
                union = (preds_binary + masks_binary).clip(0, 1).sum((1, 2))
                iou = (intersection + 1e-6) / (union + 1e-6)
                iou_scores.extend(iou.cpu().numpy())

                pbar.set_postfix({'iou': f'{np.mean(iou_scores[-len(iou):]):.4f}'})

            except Exception as e:
                print(f"\nError in validation batch {batch_idx}: {e}")
                continue

    avg_iou = np.mean(iou_scores) if iou_scores else 0
    avg_loss = running_loss / batch_count if batch_count > 0 else float('inf')
    return avg_loss, avg_iou


# 主训练函数
def main():
    # 配置参数 - 使用Python原生类型
    config = {
        # 修改为你的实际路径
        'images_dir': './mask1_output_no_overlap_method1/images/train2017',
        'annotations_path': './mask1_output_no_overlap_method1/annotations/instances_train2017.json',

        'num_classes': 2,  # 背景 + 前景
        'batch_size': 4,  # 减少batch_size以节省内存
        'num_epochs': 50,
        'learning_rate': 1e-4,  # Python float
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': './unet_coco_seg1/unet_coco_seg1.pth',
        'num_workers': 2,
        'pin_memory': False,
        'use_combined_loss': True,  # 使用组合损失
        'save_interval': 5,  # 每5个epoch保存一次
    }

    print(f"Using device: {config['device']}")

    try:
        # 创建数据集
        print("\nLoading dataset...")
        full_dataset = COCOSegmentationDataset(
            images_dir=config['images_dir'],
            annotations_path=config['annotations_path'],
            transform=None,
            num_classes=config['num_classes']
        )

        print(f"Dataset loaded successfully with {len(full_dataset)} images")

        if len(full_dataset) == 0:
            print("Error: No images loaded!")
            return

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
                try:
                    image, mask = self.dataset[self.indices[idx]]

                    if self.transform:
                        augmented = self.transform(image=image, mask=mask)
                        image = augmented['image']
                        mask = augmented['mask']

                        # 确保掩码格式正确
                        if config['num_classes'] == 2:
                            mask = mask.float().unsqueeze(0) if mask.dim() == 2 else mask

                    return image, mask
                except Exception as e:
                    print(f"Error in SubsetDataset __getitem__: {e}")
                    # 返回空白数据
                    dummy_image = torch.zeros((3, 256, 256), dtype=torch.float32)
                    dummy_mask = torch.zeros((1, 256, 256), dtype=torch.float32)
                    return dummy_image, dummy_mask

        train_dataset = SubsetDataset(full_dataset, train_ids, transform=get_train_transform())
        val_dataset = SubsetDataset(full_dataset, val_ids, transform=get_val_transform())

        print(f"Train dataset: {len(train_dataset)} images")
        print(f"Val dataset: {len(val_dataset)} images")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
            pin_memory=config['pin_memory'],
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=config['pin_memory']
        )

        # 测试一个批次
        print("\nTesting a batch...")
        for images, masks in train_loader:
            print(f"Batch shapes - Images: {images.shape}, Masks: {masks.shape}")
            print(f"Masks range: [{masks.min():.3f}, {masks.max():.3f}]")
            break

        # 初始化模型
        print("\nInitializing model...")
        model = UNet(
            n_channels=3,
            n_classes=config['num_classes']
        ).to(config['device'])

        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # 损失函数和优化器
        if config['use_combined_loss']:
            criterion = CombinedLoss(num_classes=config['num_classes'], dice_weight=0.7, bce_weight=0.3)
            print("Using Combined Loss (Dice + BCE)")
        else:
            criterion = DiceLoss(num_classes=config['num_classes'])
            print("Using Dice Loss only")

        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
        # 修复：移除verbose参数或使用正确的参数名
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=5, factor=0.5
        )

        # 训练循环
        print(f"\nStarting training for {config['num_epochs']} epochs...")
        print(f"Batch size: {config['batch_size']}, Learning rate: {config['learning_rate']}")

        best_iou = 0.0
        train_losses = []
        val_losses = []
        val_ious = []

        for epoch in range(config['num_epochs']):
            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch + 1}/{config['num_epochs']}")

            # 训练
            train_loss = train_epoch(
                model, train_loader, criterion, optimizer,
                config['device']
            )
            train_losses.append(train_loss)

            # 验证
            val_loss, val_iou = validate_epoch(
                model, val_loader, criterion, config['device']
            )
            val_losses.append(val_loss)
            val_ious.append(val_iou)

            # 更新学习率
            scheduler.step(val_iou)

            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val IoU: {val_iou:.4f}")
            print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")

            # 保存最佳模型 - 使用可序列化的配置
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': float(val_loss),  # 转换为Python float
                    'iou': float(val_iou),  # 转换为Python float
                    'config': convert_to_python_types(config)  # 转换配置为可序列化格式
                }, config['model_save_path'])
                print(f"  ✓ Saved best model with IoU: {val_iou:.4f}")

            # 定期保存检查点
            if (epoch + 1) % config['save_interval'] == 0:
                checkpoint_path = f'./unet_coco_seg1/unet_checkpoint_epoch{epoch + 1}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': float(train_loss),  # 转换为Python float
                    'val_loss': float(val_loss),  # 转换为Python float
                    'val_iou': float(val_iou),  # 转换为Python float
                    'config': convert_to_python_types(config)  # 转换配置为可序列化格式
                }, checkpoint_path)
                print(f"  ✓ Saved checkpoint: {checkpoint_path}")

        # 绘制训练曲线
        plt.figure(figsize=(15, 5))

        # 损失曲线
        plt.subplot(1, 3, 1)
        plt.plot(train_losses, label='Train Loss', marker='o', linewidth=2)
        plt.plot(val_losses, label='Val Loss', marker='s', color='orange', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # IoU曲线
        plt.subplot(1, 3, 2)
        plt.plot(val_ious, label='Val IoU', marker='^', color='green', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('IoU')
        plt.title('Validation IoU')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 损失和IoU组合图
        plt.subplot(1, 3, 3)
        ax1 = plt.gca()
        ax1.plot(train_losses, label='Train Loss', color='blue', linewidth=2)
        ax1.plot(val_losses, label='Val Loss', color='orange', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color='black')
        ax1.tick_params(axis='y', labelcolor='black')
        ax1.legend(loc='upper left')

        ax2 = ax1.twinx()
        ax2.plot(val_ious, label='Val IoU', color='green', linewidth=2, linestyle='--')
        ax2.set_ylabel('IoU', color='green')
        ax2.tick_params(axis='y', labelcolor='green')
        ax2.legend(loc='upper right')

        plt.title('Loss and IoU')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
        print("\nSaved training curves to 'training_curves.png'")
        plt.show()

        print(f"\n{'=' * 50}")
        print("Training completed!")
        print(f"Best Validation IoU: {best_iou:.4f}")
        print(f"Final Training Loss: {train_losses[-1]:.4f}")
        print(f"Final Validation Loss: {val_losses[-1]:.4f}")
        print(f"Model saved to: {config['model_save_path']}")
        print('=' * 50)

        # 保存训练记录 - 确保所有数据类型都可序列化
        training_log = {
            'train_losses': [float(loss) for loss in train_losses],  # 转换为Python float
            'val_losses': [float(loss) for loss in val_losses],  # 转换为Python float
            'val_ious': [float(iou) for iou in val_ious],  # 转换为Python float
            'best_iou': float(best_iou),  # 转换为Python float
            'config': convert_to_python_types(config),  # 转换配置
            'num_epochs': len(train_losses)
        }

        with open('training_log.json', 'w') as f:
            json.dump(training_log, f, indent=2)
        print("Training log saved to 'training_log.json'")

    except Exception as e:
        print(f"\nError in main: {e}")
        traceback.print_exc()


# 预测函数
def predict(model_path, image_path, device='cuda'):
    """使用训练好的模型进行预测"""
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']

    # 确保配置是Python原生类型
    if isinstance(config, dict):
        config = convert_to_python_types(config)

    # 从配置中获取num_classes，默认为2
    num_classes = config.get('num_classes', 2)

    model = UNet(
        n_channels=3,
        n_classes=num_classes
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
    plt.show()


if __name__ == "__main__":
    # 运行主训练
    print("\n" + "=" * 50)
    print("Starting UNet training on COCO dataset")
    print("=" * 50)

    main()

    # 训练完成后，你可以使用以下代码进行预测：
    # model_path = 'unet_coco_seg.pth'
    # test_image = './test_image/2023080201-100L-6.tif'
    # pred_mask = predict(model_path, test_image)
    # if pred_mask is not None:
    #     visualize_prediction(test_image, pred_mask)
    #
    # print("\nDone!")

