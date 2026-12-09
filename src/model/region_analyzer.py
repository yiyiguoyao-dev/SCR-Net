import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class RegionAnalyzer(nn.Module):
    """
    缺失区域分析模块，用于评估电测井图像的修复难度
    """
    def __init__(self, in_channels=3):
        super(RegionAnalyzer, self).__init__()
        
        # 特征提取网络
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # 难度评估网络
        self.difficulty_estimator = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # 内容类型分类器
        self.content_classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)  # 3种类型：地层、裂缝、孔隙
        )
    
    def forward(self, mask, image):
        """
        分析缺失区域
        mask: 缺失区域掩码 [B, 1, H, W]
        image: 原始图像 [B, 3, H, W]（彩色测井图像为3通道）
        """
        # 提取缺失区域特征
        masked_image = image * (1 - mask) + mask * 0.5
        features = self.feature_extractor(masked_image)
        features = features.view(features.size(0), -1)
        
        # 评估修复难度
        difficulty = self.difficulty_estimator(features)
        difficulty = torch.sigmoid(difficulty)  # 归一化到0-1
        
        # 分类内容类型
        content_type = self.content_classifier(features)
        content_type = F.softmax(content_type, dim=1)
        
        # 计算缺失区域的统计信息
        batch_size = mask.size(0)
        region_stats = []
        
        for i in range(batch_size):
            mask_i = mask[i, 0].cpu().numpy()
            # 计算缺失区域大小
            region_area = np.sum(mask_i)
            # 计算缺失区域比例
            region_ratio = region_area / (mask_i.shape[0] * mask_i.shape[1])
            # 计算缺失区域边界框
            coords = np.where(mask_i > 0)
            if len(coords[0]) > 0:
                x_min, x_max = np.min(coords[1]), np.max(coords[1])
                y_min, y_max = np.min(coords[0]), np.max(coords[0])
                region_width = x_max - x_min + 1
                region_height = y_max - y_min + 1
                aspect_ratio = region_width / region_height if region_height > 0 else 1
            else:
                region_width = 0
                region_height = 0
                aspect_ratio = 1
            
            region_stats.append({
                'area': region_area,
                'ratio': region_ratio,
                'width': region_width,
                'height': region_height,
                'aspect_ratio': aspect_ratio
            })
        
        return {
            'difficulty': difficulty,
            'content_type': content_type,
            'region_stats': region_stats
        }

class DynamicRateGenerator(nn.Module):
    """
    动态生成AOT Block的感受野配置
    """
    def __init__(self, max_rate=16):
        super(DynamicRateGenerator, self).__init__()
        self.max_rate = max_rate
        
        # 网络结构
        self.fc = nn.Sequential(
            nn.Linear(8, 16),  # 输入特征：难度+内容类型(3)+区域统计(4)
            nn.ReLU(),
            nn.Linear(16, 4),  # 输出4个不同的感受野
            nn.Sigmoid()
        )
    
    def forward(self, analysis_result):
        """
        生成动态感受野配置
        analysis_result: 区域分析结果
        """
        batch_size = analysis_result['difficulty'].size(0)
        rates = []
        
        for i in range(batch_size):
            # 构建输入特征
            difficulty = analysis_result['difficulty'][i].item()
            content_type = analysis_result['content_type'][i].detach().cpu().numpy()
            stats = analysis_result['region_stats'][i]
            
            # 输入特征向量
            features = torch.tensor([
                difficulty,
                content_type[0],  # 地层
                content_type[1],  # 裂缝
                content_type[2],  # 孔隙
                stats['ratio'],
                stats['aspect_ratio'],
                min(stats['width'] / 100, 1.0),  # 归一化
                min(stats['height'] / 100, 1.0)  # 归一化
            ], dtype=torch.float32, device=analysis_result['difficulty'].device)
            
            # 生成感受野配置
            rate_weights = self.fc(features)
            # 映射到实际感受野值
            rate_values = [1, 2, 4, 8, 16]
            selected_rates = []
            for j in range(4):
                # 根据权重选择感受野
                weight = rate_weights[j].item()
                if weight < 0.25:
                    selected_rates.append(rate_values[0])
                elif weight < 0.5:
                    selected_rates.append(rate_values[1])
                elif weight < 0.75:
                    selected_rates.append(rate_values[2])
                else:
                    selected_rates.append(rate_values[3])
            
            # 确保感受野递增
            selected_rates.sort()
            rates.append(selected_rates)
        
        return rates
