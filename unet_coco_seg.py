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


# UNet模型定义（保持不变）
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


# COCO数据集加载类 - 修复版本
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

                    # 转换为one-hot编码（如果多类别）
                    if self.num_classes > 2:
                        mask_onehot = torch.zeros(self.num_classes, mask.shape[0], mask.shape[1])
                        for c in range(self.num_classes):
                            mask_onehot[c] = (mask == c).float()
                        mask = mask_onehot
                    else:
                        mask = mask.float().unsqueeze(0)  # 添加通道维度
                except Exception as e:
                    print(f"Error in transform for image {image_path}: {e}")
                    # 使用原始图像和掩码
                    image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
                    mask = torch.from_numpy(mask).float().unsqueeze(0)

            return image, mask

        except Exception as e:
            print(f"Error in __getitem__ at index {idx}: {e}")
            traceback.print_exc()
            # 返回空白数据
            dummy_image = torch.zeros((3, 256, 256), dtype=torch.float32)
            dummy_mask = torch.zeros((1, 256, 256), dtype=torch.float32)
            return dummy_image, dummy_mask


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
    for batch_idx, (images, masks) in enumerate(pbar):
        try:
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

        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue

    if scheduler:
        scheduler.step()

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

                if isinstance(criterion, DiceLoss):
                    loss = criterion(outputs, masks)
                else:
                    loss = criterion(outputs, masks.squeeze(1).long())

                running_loss += loss.item()
                batch_count += 1

                # 计算IoU
                preds = torch.sigmoid(outputs) > 0.5
                masks_bool = masks > 0.5

                intersection = (preds & masks_bool).float().sum((1, 2, 3))
                union = (preds | masks_bool).float().sum((1, 2, 3))
                iou = (intersection + 1e-6) / (union + 1e-6)
                iou_scores.extend(iou.cpu().numpy())

            except Exception as e:
                print(f"Error in validation batch {batch_idx}: {e}")
                continue

    avg_iou = np.mean(iou_scores) if iou_scores else 0
    avg_loss = running_loss / batch_count if batch_count > 0 else float('inf')
    return avg_loss, avg_iou


# 主训练函数
def main():
    # 配置参数 - 根据你的实际路径修改
    config = {
        # 修改为你的实际路径
        'images_dir': './mask1_output_no_overlap_method1/images/train2017',  # 或者尝试去掉train2017
        'annotations_path': './mask1_output_no_overlap_method1/annotations/instances_train2017.json',

        'num_classes': 2,  # 背景 + 前景
        'batch_size': 4,  # 减少batch_size以节省内存
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_path': 'unet_coco_seg.pth',
        'num_workers': 2,  # 减少worker数量
        'pin_memory': False  # 如果内存不足，设置为False
    }

    print(f"Using device: {config['device']}")

    # 检查图像目录
    print(f"\nChecking image directory: {config['images_dir']}")
    if os.path.exists(config['images_dir']):
        image_files = glob.glob(os.path.join(config['images_dir'], "*.png")) + \
                      glob.glob(os.path.join(config['images_dir'], "*.jpg")) + \
                      glob.glob(os.path.join(config['images_dir'], "*.jpeg"))
        print(f"Found {len(image_files)} image files")
        if image_files:
            print(f"Sample files: {image_files[:5]}")
    else:
        print(f"Directory does not exist!")
        # 尝试查找正确的路径
        possible_dirs = [
            './mask1_output_no_overlap_method1/images',
            './mask1_output_no_overlap_method1',
            './images',
            './train2017'
        ]
        for dir_path in possible_dirs:
            if os.path.exists(dir_path):
                print(f"Found directory: {dir_path}")
                image_files = glob.glob(os.path.join(dir_path, "*.png")) + \
                              glob.glob(os.path.join(dir_path, "*.jpg")) + \
                              glob.glob(os.path.join(dir_path, "*.jpeg"))
                print(f"  Contains {len(image_files)} images")
                if image_files:
                    config['images_dir'] = dir_path
                    break

    # 创建数据集
    print("\nLoading dataset...")
    try:
        full_dataset = COCOSegmentationDataset(
            images_dir=config['images_dir'],
            annotations_path=config['annotations_path'],
            transform=None,  # 暂时不应用变换
            num_classes=config['num_classes']
        )

        print(f"Dataset loaded successfully with {len(full_dataset)} images")

        # 分割训练集和验证集
        if len(full_dataset) < 10:
            print(f"Warning: Dataset very small ({len(full_dataset)} images)")
            train_ids = list(range(len(full_dataset)))
            val_ids = []
        else:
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

                        if config['num_classes'] > 2:
                            mask_onehot = torch.zeros(config['num_classes'], mask.shape[0], mask.shape[1])
                            for c in range(config['num_classes']):
                                mask_onehot[c] = (mask == c).float()
                            mask = mask_onehot
                        else:
                            mask = mask.float().unsqueeze(0)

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
            drop_last=True  # 丢弃最后一个不完整的批次
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=config['pin_memory']
        )

        # 测试数据加载器
        print("\nTesting data loader...")
        test_batch = next(iter(train_loader))
        print(f"Batch shape - images: {test_batch[0].shape}, masks: {test_batch[1].shape}")

        # 初始化模型
        print("\nInitializing model...")
        model = UNet(
            n_channels=3,
            n_classes=config['num_classes']
        ).to(config['device'])

        # 损失函数和优化器
        criterion = DiceLoss()
        optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5, verbose=True)

        # 训练循环
        print(f"\nStarting training for {config['num_epochs']} epochs...")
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
            if val_dataset:
                val_loss, val_iou = validate_epoch(
                    model, val_loader, criterion, config['device']
                )
                val_losses.append(val_loss)
                val_ious.append(val_iou)

                # 更新学习率
                scheduler.step(val_iou)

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
                        'config': config
                    }, config['model_save_path'])
                    print(f"Saved best model with IoU: {val_iou:.4f}")
            else:
                print(f"Train Loss: {train_loss:.4f}")

        # 绘制训练曲线
        if train_losses:
            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.plot(train_losses, label='Train Loss', marker='o')
            if val_losses:
                plt.plot(val_losses, label='Val Loss', marker='s', color='orange')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)

            if val_ious:
                plt.subplot(1, 2, 2)
                plt.plot(val_ious, label='Val IoU', marker='^', color='green')
                plt.xlabel('Epoch')
                plt.ylabel('IoU')
                plt.legend()
                plt.grid(True)

            plt.tight_layout()
            plt.savefig('training_curves.png')
            plt.show()

        if val_ious:
            print(f"\nTraining completed! Best IoU: {best_iou:.4f}")
        else:
            print(f"\nTraining completed! Final Train Loss: {train_losses[-1]:.4f}")

    except Exception as e:
        print(f"Error in main: {e}")
        traceback.print_exc()


# 简化版本 - 仅测试数据加载
def test_data_loading():
    """测试数据加载功能"""
    print("Testing data loading...")

    # 检查当前目录结构
    print("\nCurrent directory structure:")
    for root, dirs, files in os.walk('.', topdown=True):
        level = root.replace('.', '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # 只显示前5个文件
            print(f"{subindent}{file}")
        if len(files) > 5:
            print(f"{subindent}... and {len(files) - 5} more files")

    # 查找可能的图像文件
    print("\nLooking for image files...")
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files = glob.glob(f'**/{ext}', recursive=True)
        if image_files:
            print(f"Found {len(image_files)} {ext} files")
            print(f"Sample: {image_files[:3]}")
            break

    # 查找可能的标注文件
    print("\nLooking for annotation files...")
    for ann_file in ['instances_train2017.json', 'annotations.json', '*.json']:
        ann_files = glob.glob(f'**/{ann_file}', recursive=True)
        if ann_files:
            print(f"Found annotation files: {ann_files}")
            break


if __name__ == "__main__":
    # 先测试数据加载
    test_data_loading()

    # 然后运行主训练
    print("\n" + "=" * 50)
    print("Starting main training...")
    print("=" * 50)

    main()

    print("\nDone!")

