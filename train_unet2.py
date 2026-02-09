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
    data_dir = "mask1_output_no_overlap_method1"
    images_dir = os.path.join(data_dir, "images/train2017")
    labels_dir = os.path.join(data_dir, "labels/train2017")

    # 模型参数
    input_channels = 3
    num_classes = 1  # 二值分割 + 置信度
    bilinear = True

    # 训练参数
    batch_size = 4  # 减小batch_size以减少内存使用
    learning_rate = 0.001
    num_epochs = 50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 输出设置
    output_dir = "output2"
    model_save_path = os.path.join(output_dir, "unet_model.pth")

    # 其他
    image_size = (256, 256)  # 减小图像尺寸以减少内存使用
    max_instances = 8000  # 减少最大实例数，根据数据集实际情况调整


# 2. UNet模型定义 - 保持不变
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

        mask = torch.sigmoid(mask)
        confidence = torch.sigmoid(confidence)

        return mask, confidence


# 3. 优化的数据集类
class COCOSegDataset(Dataset):
    def __init__(self, image_dir, label_dir, image_size=(256, 256), max_instances=100, transform=None):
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
        try:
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

                # 创建mask（使用较小的数据类型）
                mask = np.zeros((img_height, img_width), dtype=np.uint8)
                cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
                masks.append(mask)
        except Exception as e:
            print(f"解析标签文件 {label_path} 时出错: {e}")

        return masks

    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        image_path = os.path.join(self.image_dir, image_name)
        label_path = os.path.join(self.label_dir,
                                  image_name.replace('.jpg', '.txt').replace('.png', '.txt'))

        # 加载图像
        try:
            image = Image.open(image_path).convert('RGB')
            img_width, img_height = image.size

            # 调整图像大小
            image = image.resize(self.image_size, Image.BILINEAR)
            image = np.array(image, dtype=np.float32) / 255.0  # 归一化

            if self.transform:
                image = self.transform(image)
            else:
                image = transforms.ToTensor()(image)
        except Exception as e:
            print(f"加载图像 {image_path} 时出错: {e}")
            # 返回一个空数据
            image = torch.zeros((3, self.image_size[0], self.image_size[1]), dtype=torch.float32)
            masks_tensor = torch.zeros((self.max_instances, self.image_size[0], self.image_size[1]),
                                       dtype=torch.float32)
            confidences_tensor = torch.zeros((self.max_instances, 1), dtype=torch.float32)
            return image, masks_tensor, confidences_tensor

        # 加载和解析标签
        if os.path.exists(label_path):
            try:
                masks = self.parse_yolo_seg(label_path, img_width, img_height)

                # 如果实例太多，只取前max_instances个
                if len(masks) > self.max_instances:
                    print(
                        f"警告: 图片 {image_name} 有 {len(masks)} 个实例，超过最大限制 {self.max_instances}，只取前 {self.max_instances} 个")
                    masks = masks[:self.max_instances]

                # 调整masks大小并创建张量
                combined_mask = np.zeros((self.max_instances, self.image_size[0], self.image_size[1]), dtype=np.float32)
                confidence_labels = np.zeros((self.max_instances, 1), dtype=np.float32)

                for i, mask in enumerate(masks):
                    if i >= self.max_instances:
                        break
                    # 使用最近邻插值保持二值特性
                    mask_resized = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
                    combined_mask[i] = mask_resized.astype(np.float32)
                    confidence_labels[i] = 1.0

            except Exception as e:
                print(f"处理标签 {label_path} 时出错: {e}")
                combined_mask = np.zeros((self.max_instances, self.image_size[0], self.image_size[1]), dtype=np.float32)
                confidence_labels = np.zeros((self.max_instances, 1), dtype=np.float32)
        else:
            combined_mask = np.zeros((self.max_instances, self.image_size[0], self.image_size[1]), dtype=np.float32)
            confidence_labels = np.zeros((self.max_instances, 1), dtype=np.float32)

        # 转换为tensor
        mask_tensor = torch.FloatTensor(combined_mask)
        confidence_tensor = torch.FloatTensor(confidence_labels)

        return image, mask_tensor, confidence_tensor


# 4. 优化的损失函数
class MultiInstanceLoss(nn.Module):
    def __init__(self, mask_weight=1.0, conf_weight=0.1):
        super(MultiInstanceLoss, self).__init__()
        self.bce_loss = nn.BCELoss()
        self.mask_weight = mask_weight
        self.conf_weight = conf_weight

    def forward(self, pred_masks, pred_confs, target_masks, target_confs):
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

                    # 置信度损失
                    # 使用预测置信度图的全局平均值作为实例置信度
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

        total_loss = self.mask_weight * mask_loss + self.conf_weight * conf_loss

        return total_loss, mask_loss, conf_loss


# 5. 训练函数
def train_model(config):
    # 创建输出目录
    os.makedirs(config.output_dir, exist_ok=True)

    # 准备数据集 - 使用更简单的transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("加载数据集...")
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

    # 使用更少的workers，避免内存问题
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size,
                              shuffle=True, num_workers=0)  # 设置为0避免多进程问题
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size,
                            shuffle=False, num_workers=0)

    # 初始化模型
    print("初始化模型...")
    model = UNet(n_channels=config.input_channels,
                 n_classes=config.num_classes,
                 bilinear=config.bilinear)
    model = model.to(config.device)

    # 损失函数和优化器
    criterion = MultiInstanceLoss(mask_weight=1.0, conf_weight=0.1)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    try:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3)
    except TypeError:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, verbose=True)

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
    print(f"图像尺寸: {config.image_size}, 最大实例数: {config.max_instances}, Batch Size: {config.batch_size}")

    for epoch in range(config.num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_mask_loss = 0
        train_conf_loss = 0

        train_bar = tqdm(train_loader, desc=f'Epoch [{epoch + 1}/{config.num_epochs}] Train')
        for batch_idx, (images, masks, confs) in enumerate(train_bar):
            try:
                images = images.to(config.device)
                masks = masks.to(config.device)
                confs = confs.to(config.device)

                # 前向传播
                pred_masks, pred_confs = model(images)

                # 调整pred_confs形状
                pred_confs_expanded = pred_confs.unsqueeze(1).repeat(1, config.max_instances, 1, 1, 1)

                # 计算损失
                loss, mask_loss, conf_loss = criterion(pred_masks, pred_confs_expanded, masks, confs)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()

                # 梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                train_loss += loss.item()
                train_mask_loss += mask_loss.item()
                train_conf_loss += conf_loss.item()

                train_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'mask_loss': f'{mask_loss.item():.4f}',
                    'conf_loss': f'{conf_loss.item():.4f}'
                })

                # 释放不需要的变量以节省内存
                del pred_masks, pred_confs, pred_confs_expanded
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

            except Exception as e:
                print(f"\n批次 {batch_idx} 训练时出错: {e}")
                continue

        # 验证阶段
        model.eval()
        val_loss = 0
        val_mask_loss = 0
        val_conf_loss = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f'Epoch [{epoch + 1}/{config.num_epochs}] Val')
            for batch_idx, (images, masks, confs) in enumerate(val_bar):
                try:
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

                    del pred_masks, pred_confs, pred_confs_expanded
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None

                except Exception as e:
                    print(f"\n批次 {batch_idx} 验证时出错: {e}")
                    continue

        # 计算平均损失
        train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0
        train_mask_loss = train_mask_loss / len(train_loader) if len(train_loader) > 0 else 0
        train_conf_loss = train_conf_loss / len(train_loader) if len(train_loader) > 0 else 0
        val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_mask_loss = val_mask_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_conf_loss = val_conf_loss / len(val_loader) if len(val_loader) > 0 else 0

        # 更新学习率
        scheduler.step(val_loss)

        # 保存最佳模型
        if val_loss < best_val_loss and len(val_loader) > 0:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
                'config': config.__dict__
            }, config.model_save_path)
            print(f"\n保存最佳模型到 {config.model_save_path}, Val Loss: {val_loss:.4f}")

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
    try:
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
    except Exception as e:
        print(f"绘制训练曲线时出错: {e}")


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

    # 检查数据集中的实际实例数
    print("分析数据集中的实例分布...")
    max_instances_in_dataset = 0
    label_files = [f for f in os.listdir(config.labels_dir) if f.endswith('.txt')]

    for label_file in label_files[:10]:  # 只检查前10个文件
        label_path = os.path.join(config.labels_dir, label_file)
        try:
            with open(label_path, 'r') as f:
                num_instances = len(f.readlines())
                if num_instances > max_instances_in_dataset:
                    max_instances_in_dataset = num_instances
        except:
            pass

    print(f"数据集中的最大实例数（采样）: {max_instances_in_dataset}")
    if max_instances_in_dataset > config.max_instances:
        print(f"警告: 数据集中的最大实例数({max_instances_in_dataset})超过设置的最大实例数({config.max_instances})")
        config.max_instances = min(max_instances_in_dataset * 2, 500)  # 适当增加但有限制
        print(f"已将最大实例数调整为: {config.max_instances}")

    # 训练模型
    try:
        model, history = train_model(config)

        print("\n训练完成!")
        print(f"模型已保存到: {config.model_save_path}")
        print(f"训练历史已保存到: {os.path.join(config.output_dir, 'training_history.json')}")
        print(f"训练曲线已保存到: {os.path.join(config.output_dir, 'training_curves.png')}")

    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

