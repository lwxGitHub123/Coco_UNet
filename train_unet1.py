import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torchvision import transforms
from PIL import Image
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# 1. 配置文件
class Config:
    # 数据集路径
    data_dir = "mask1_output_no_overlap_method1"  # 假设数据集在coco128-seg目录下
    images_dir = os.path.join(data_dir, "images/train2017")
    labels_dir = os.path.join(data_dir, "labels/train2017")

    # 模型参数
    input_channels = 3
    num_classes = 1  # 二值分割 + 置信度
    bilinear = True

    # 训练参数
    batch_size = 8
    learning_rate = 0.001
    num_epochs = 50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 输出设置
    output_dir = "output1"
    model_save_path = os.path.join(output_dir, "unet_model.pth")

    # 其他
    image_size = (640, 640)  # 调整图像大小
    max_instances = 2000  # 每张图片最大实例数


# 2. UNet模型定义
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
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
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 处理尺寸不匹配的情况
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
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

        # 两个输出头：mask和置信度
        self.out_mask = OutConv(64, n_classes)
        self.out_conf = OutConv(64, 1)  # 置信度输出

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

        mask = self.out_mask(x)
        confidence = self.out_conf(x)

        # 对mask应用sigmoid，对confidence应用sigmoid
        mask = torch.sigmoid(mask)
        confidence = torch.sigmoid(confidence)

        return mask, confidence


# 3. 数据集类
class COCOSegDataset(Dataset):
    def __init__(self, image_dir, label_dir, image_size=(256, 256), max_instances=10, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.image_size = image_size
        self.max_instances = max_instances
        self.transform = transform

        # 获取所有图像文件
        self.image_files = sorted([f for f in os.listdir(image_dir)
                                   if f.endswith(('.jpg', '.png', '.jpeg'))])

        print(f"找到 {len(self.image_files)} 张图片")

    def __len__(self):
        return len(self.image_files)

    def parse_yolo_seg(self, label_path, img_width, img_height):
        """解析YOLO格式的segmentation标签"""
        masks = []
        with open(label_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 7:  # 至少要有类别ID和两个点
                continue

            class_id = int(parts[0])
            # 将归一化的多边形坐标转换为像素坐标
            polygon = np.array([float(x) for x in parts[1:]], dtype=np.float32)

            # 重塑为(x, y)对
            polygon = polygon.reshape(-1, 2)

            # 转换为像素坐标
            polygon[:, 0] *= img_width
            polygon[:, 1] *= img_height

            # 创建mask
            mask = np.zeros((img_height, img_width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)

            masks.append(mask)

        return masks

    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        image_path = os.path.join(self.image_dir, image_name)
        label_path = os.path.join(self.label_dir,
                                  image_name.replace('.jpg', '.txt').replace('.png', '.txt'))

        # 加载图像
        image = Image.open(image_path).convert('RGB')
        img_width, img_height = image.size

        # 调整图像大小
        image = image.resize(self.image_size, Image.BILINEAR)
        image = np.array(image)

        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        # 加载和解析标签
        if os.path.exists(label_path):
            masks = self.parse_yolo_seg(label_path, img_width, img_height)

            # 调整masks大小
            resized_masks = []
            for mask in masks:
                mask_resized = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
                resized_masks.append(mask_resized)

            # 创建多实例mask
            if resized_masks:
                # 将所有实例合并到一个mask中
                combined_mask = np.stack(resized_masks, axis=0)

                # 填充到固定数量的实例
                if combined_mask.shape[0] < self.max_instances:
                    padding = np.zeros((self.max_instances - combined_mask.shape[0],
                                        self.image_size[1], self.image_size[0]))
                    combined_mask = np.concatenate([combined_mask, padding], axis=0)
                elif combined_mask.shape[0] > self.max_instances:
                    combined_mask = combined_mask[:self.max_instances]

                # 创建置信度标签
                confidence_labels = np.ones((self.max_instances, 1))
                confidence_labels[len(resized_masks):] = 0  # 填充的实例置信度为0

            else:
                combined_mask = np.zeros((self.max_instances, self.image_size[1], self.image_size[0]))
                confidence_labels = np.zeros((self.max_instances, 1))
        else:
            combined_mask = np.zeros((self.max_instances, self.image_size[1], self.image_size[0]))
            confidence_labels = np.zeros((self.max_instances, 1))

        # 转换为tensor
        mask_tensor = torch.FloatTensor(combined_mask)
        confidence_tensor = torch.FloatTensor(confidence_labels)

        return image, mask_tensor, confidence_tensor


# 4. 损失函数
class MultiInstanceLoss(nn.Module):
    def __init__(self):
        super(MultiInstanceLoss, self).__init__()
        self.bce_loss = nn.BCELoss()

    def forward(self, pred_masks, pred_confs, target_masks, target_confs):
        """
        pred_masks: [B, max_instances, H, W]
        pred_confs: [B, max_instances, 1, H, W]
        target_masks: [B, max_instances, H, W]
        target_confs: [B, max_instances, 1]
        """
        batch_size = pred_masks.size(0)
        max_instances = pred_masks.size(1)

        # 计算mask损失（只对有真实实例的位置）
        mask_loss = 0
        conf_loss = 0
        valid_count = 0

        for b in range(batch_size):
            for i in range(max_instances):
                if target_confs[b, i] > 0.5:  # 只计算有效实例
                    # Mask损失
                    mask_loss += self.bce_loss(pred_masks[b, i], target_masks[b, i])

                    # 置信度损失（从预测的置信度图中取平均值）
                    pred_conf_map = pred_confs[b, i].squeeze()  # [H, W]
                    pred_conf_mean = pred_conf_map.mean()
                    conf_loss += F.binary_cross_entropy(pred_conf_mean.unsqueeze(0),
                                                        target_confs[b, i])
                    valid_count += 1

        if valid_count > 0:
            mask_loss = mask_loss / valid_count
            conf_loss = conf_loss / valid_count
        else:
            mask_loss = torch.tensor(0.0, device=pred_masks.device)
            conf_loss = torch.tensor(0.0, device=pred_masks.device)

        total_loss = mask_loss + conf_loss

        return total_loss, mask_loss, conf_loss


# 5. 训练函数
def train_model(config):
    # 创建输出目录
    os.makedirs(config.output_dir, exist_ok=True)

    # 准备数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = COCOSegDataset(
        image_dir=config.images_dir,
        label_dir=config.labels_dir,
        image_size=config.image_size,
        max_instances=config.max_instances,
        transform=transform
    )

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size,
                            shuffle=False, num_workers=4)

    # 初始化模型
    model = UNet(n_channels=config.input_channels,
                 n_classes=config.num_classes,
                 bilinear=config.bilinear)
    model = model.to(config.device)

    # 损失函数和优化器
    criterion = MultiInstanceLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    # 移除verbose参数以适应新版PyTorch
    try:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5)
    except TypeError:
        # 如果仍有verbose参数，使用旧版本参数
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # 训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mask_loss': [],
        'train_conf_loss': [],
        'val_mask_loss': [],
        'val_conf_loss': []
    }

    best_val_loss = float('inf')

    print(f"开始训练，使用设备: {config.device}")
    print(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    for epoch in range(config.num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_mask_loss = 0
        train_conf_loss = 0

        train_bar = tqdm(train_loader, desc=f'Epoch [{epoch + 1}/{config.num_epochs}] Train')
        for images, masks, confs in train_bar:
            images = images.to(config.device)
            masks = masks.to(config.device)
            confs = confs.to(config.device)

            # 前向传播
            pred_masks, pred_confs = model(images)

            # 调整pred_confs形状以匹配损失函数期望
            # 注意：pred_confs形状是 [B, 1, H, W]，我们需要扩展到 [B, max_instances, 1, H, W]
            pred_confs_expanded = pred_confs.unsqueeze(1).repeat(1, config.max_instances, 1, 1, 1)

            # 计算损失
            loss, mask_loss, conf_loss = criterion(pred_masks, pred_confs_expanded, masks, confs)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_mask_loss += mask_loss.item()
            train_conf_loss += conf_loss.item()

            train_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mask_loss': f'{mask_loss.item():.4f}',
                'conf_loss': f'{conf_loss.item():.4f}'
            })

        # 验证阶段
        model.eval()
        val_loss = 0
        val_mask_loss = 0
        val_conf_loss = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f'Epoch [{epoch + 1}/{config.num_epochs}] Val')
            for images, masks, confs in val_bar:
                images = images.to(config.device)
                masks = masks.to(config.device)
                confs = confs.to(config.device)

                pred_masks, pred_confs = model(images)
                pred_confs_expanded = pred_confs.unsqueeze(1).repeat(1, config.max_instances, 1, 1, 1)

                loss, mask_loss, conf_loss = criterion(pred_masks, pred_confs_expanded, masks, confs)

                val_loss += loss.item()
                val_mask_loss += mask_loss.item()
                val_conf_loss += conf_loss.item()

                val_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'mask_loss': f'{mask_loss.item():.4f}',
                    'conf_loss': f'{conf_loss.item():.4f}'
                })

        # 计算平均损失
        train_loss = train_loss / len(train_loader)
        train_mask_loss = train_mask_loss / len(train_loader)
        train_conf_loss = train_conf_loss / len(train_loader)
        val_loss = val_loss / len(val_loader)
        val_mask_loss = val_mask_loss / len(val_loader)
        val_conf_loss = val_conf_loss / len(val_loader)

        # 更新学习率
        scheduler.step(val_loss)

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
                'config': config.__dict__
            }, config.model_save_path)
            print(f"保存最佳模型到 {config.model_save_path}, Val Loss: {val_loss:.4f}")

        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_mask_loss'].append(train_mask_loss)
        history['train_conf_loss'].append(train_conf_loss)
        history['val_mask_loss'].append(val_mask_loss)
        history['val_conf_loss'].append(val_conf_loss)

        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        print(f"Train Loss: {train_loss:.4f} (Mask: {train_mask_loss:.4f}, Conf: {train_conf_loss:.4f})")
        print(f"Val Loss: {val_loss:.4f} (Mask: {val_mask_loss:.4f}, Conf: {val_conf_loss:.4f})")
        print(f"Best Val Loss: {best_val_loss:.4f}")
        print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 50)

    # 保存训练历史
    history_path = os.path.join(config.output_dir, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f)

    # 绘制训练曲线
    plot_training_history(history, config.output_dir)

    return model, history


def plot_training_history(history, output_dir):
    """绘制训练曲线"""
    plt.figure(figsize=(15, 5))

    # 总损失
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss')
    plt.legend()
    plt.grid(True)

    # Mask损失
    plt.subplot(1, 3, 2)
    plt.plot(history['train_mask_loss'], label='Train Mask Loss')
    plt.plot(history['val_mask_loss'], label='Val Mask Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Mask Loss')
    plt.title('Mask Loss')
    plt.legend()
    plt.grid(True)

    # 置信度损失
    plt.subplot(1, 3, 3)
    plt.plot(history['train_conf_loss'], label='Train Conf Loss')
    plt.plot(history['val_conf_loss'], label='Val Conf Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Confidence Loss')
    plt.title('Confidence Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()


# 6. 推理函数
def predict_single_image(model, image_path, config, threshold=0.5):
    """对单张图片进行预测"""
    model.eval()

    # 加载和预处理图像
    image = Image.open(image_path).convert('RGB')
    original_size = image.size

    # 预处理
    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(image).unsqueeze(0).to(config.device)

    with torch.no_grad():
        pred_masks, pred_confs = model(input_tensor)

    # 将预测结果转换为numpy
    pred_masks = pred_masks.cpu().numpy()[0]  # [max_instances, H, W]
    pred_confs = pred_confs.cpu().numpy()[0]  # [1, H, W]

    # 提取每个实例的置信度（取平均值）
    instance_confs = []
    for i in range(config.max_instances):
        mask = pred_masks[i]
        conf_map = pred_confs[0] * mask  # 结合mask的置信度
        avg_conf = np.mean(conf_map[mask > threshold])
        if not np.isnan(avg_conf):
            instance_confs.append(avg_conf)
        else:
            instance_confs.append(0.0)

    # 将mask调整回原始尺寸
    resized_masks = []
    for i in range(config.max_instances):
        if instance_confs[i] > threshold:
            mask_resized = cv2.resize(pred_masks[i], original_size, interpolation=cv2.INTER_NEAREST)
            resized_masks.append((mask_resized > threshold).astype(np.uint8))
        else:
            resized_masks.append(None)

    return resized_masks, instance_confs


# 7. 主程序
def main():
    config = Config()

    # 检查数据集
    if not os.path.exists(config.images_dir):
        print(f"错误: 找不到图像目录 {config.images_dir}")
        print(f"请确保数据集结构如下:")
        print(f"{config.data_dir}/")
        print(f"  ├── images/train2017/  # 存放图片")
        print(f"  └── labels/train2017/  # 存放标签文件")
        return

    if not os.path.exists(config.labels_dir):
        print(f"错误: 找不到标签目录 {config.labels_dir}")
        return

    # 检查是否有图片文件
    image_files = [f for f in os.listdir(config.images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    if not image_files:
        print(f"错误: 在 {config.images_dir} 中没有找到图片文件")
        return

    # 检查标签文件
    label_files = [f for f in os.listdir(config.labels_dir) if f.endswith('.txt')]
    print(f"找到 {len(image_files)} 张图片, {len(label_files)} 个标签文件")

    # 训练模型
    model, history = train_model(config)

    print("\n训练完成!")
    print(f"模型已保存到: {config.model_save_path}")
    print(f"训练历史已保存到: {os.path.join(config.output_dir, 'training_history.json')}")
    print(f"训练曲线已保存到: {os.path.join(config.output_dir, 'training_curves.png')}")

    # 示例：加载模型进行推理
    print("\n加载最佳模型进行推理测试...")
    checkpoint = torch.load(config.model_save_path, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 查找一张测试图片
    test_images = [f for f in os.listdir(config.images_dir) if f.endswith('.jpg')]
    if test_images:
        test_image_path = os.path.join(config.images_dir, test_images[0])
        masks, confidences = predict_single_image(model, test_image_path, config)

        print(f"\n测试图片: {test_images[0]}")
        print("检测到的实例置信度:")
        for i, conf in enumerate(confidences):
            if conf > 0.5:
                print(f"  实例 {i}: 置信度 {conf:.3f}")
            elif i < 5:  # 只显示前5个低置信度实例
                print(f"  实例 {i}: 置信度 {conf:.3f} (低)")


if __name__ == "__main__":
    main()


