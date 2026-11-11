import torch
import numpy as np
from model.aotgan import InpaintGenerator
from utils.option import args

# 创建模型实例
args.block_num = 8
args.rates = [1, 2, 4, 8]
model = InpaintGenerator(args)

# 创建测试输入
# 彩色测井图像是3通道的，大小为256x256
batch_size = 1
image_size = 256

# 创建随机输入图像（3通道）
x = torch.randn(batch_size, 3, image_size, image_size)

# 创建随机掩码
mask = torch.zeros(batch_size, 1, image_size, image_size)
# 在中心创建一个正方形缺失区域
mask[:, :, 100:156, 100:156] = 1.0

# 测试前向传播
print("Testing forward pass...")
output = model(x, mask)
print(f"Input shape: {x.shape}")
print(f"Mask shape: {mask.shape}")
print(f"Output shape: {output.shape}")

# 测试动态感受野配置
print("\nTesting dynamic rate generation...")
# 获取区域分析结果
analysis_result = model.region_analyzer(mask, x)
print(f"Difficulty: {analysis_result['difficulty']}")
print(f"Content type: {analysis_result['content_type']}")
print(f"Region stats: {analysis_result['region_stats']}")

# 生成动态感受野配置
dynamic_rates = model.rate_generator(analysis_result)
print(f"Dynamic rates: {dynamic_rates}")

print("\nTest completed successfully!")
