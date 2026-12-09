import os
import cv2
import numpy as np
import argparse
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import glob


def calculate_psnr(original, reconstructed, data_range=255.0):
    """
    计算两个图像之间的PSNR值
    
    Args:
        original: 原始图像
        reconstructed: 重建/生成的图像
        data_range: 像素值范围
        
    Returns:
        PSNR值
    """
    # 确保图像是相同尺寸
    if original.shape != reconstructed.shape:
        reconstructed = cv2.resize(reconstructed, (original.shape[1], original.shape[0]))
    
    # 如果图像是彩色的，转换为RGB格式
    if len(original.shape) == 3 and original.shape[2] == 3:
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        reconstructed = cv2.cvtColor(reconstructed, cv2.COLOR_BGR2RGB)
    
    # 计算PSNR
    psnr_value = psnr(original, reconstructed, data_range=data_range)
    return psnr_value


def calculate_ssim(original, reconstructed, data_range=255.0):
    """
    计算两个图像之间的SSIM值
    
    Args:
        original: 原始图像
        reconstructed: 重建/生成的图像
        data_range: 像素值范围
        
    Returns:
        SSIM值
    """
    # 确保图像是相同尺寸
    if original.shape != reconstructed.shape:
        reconstructed = cv2.resize(reconstructed, (original.shape[1], original.shape[0]))
    
    # 如果图像是彩色的，计算每个通道的SSIM并平均
    if len(original.shape) == 3 and original.shape[2] == 3:
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        reconstructed_gray = cv2.cvtColor(reconstructed, cv2.COLOR_BGR2GRAY)
        ssim_value = ssim(original_gray, reconstructed_gray, data_range=data_range)
    else:
        # 灰度图像直接计算SSIM
        ssim_value = ssim(original, reconstructed, data_range=data_range)
    
    return ssim_value


def evaluate_single_pair(original_path, reconstructed_path):
    """
    评估单对图像的PSNR和SSIM
    
    Args:
        original_path: 原始图像路径
        reconstructed_path: 重建图像路径
        
    Returns:
        (PSNR值, SSIM值)
    """
    # 读取图像
    original = cv2.imread(original_path)
    reconstructed = cv2.imread(reconstructed_path)
    
    if original is None:
        raise FileNotFoundError(f"无法读取原始图像: {original_path}")
    if reconstructed is None:
        raise FileNotFoundError(f"无法读取重建图像: {reconstructed_path}")
    
    # 计算指标
    psnr_value = calculate_psnr(original, reconstructed)
    ssim_value = calculate_ssim(original, reconstructed)
    
    return psnr_value, ssim_value


def evaluate_directory(original_dir, reconstructed_dir, image_extensions=["*.png", "*.jpg", "*.jpeg"]):
    """
    评估整个目录中图像对的PSNR和SSIM，并计算平均值
    
    Args:
        original_dir: 原始图像目录
        reconstructed_dir: 重建图像目录
        image_extensions: 要考虑的图像扩展名列表
        
    Returns:
        (平均PSNR, 平均SSIM, PSNR列表, SSIM列表)
    """
    # 获取所有图像文件
    original_files = []
    for ext in image_extensions:
        original_files.extend(glob.glob(os.path.join(original_dir, ext)))
    
    # 按文件名排序，确保匹配正确
    original_files.sort()
    
    psnr_values = []
    ssim_values = []
    
    print(f"正在评估 {len(original_files)} 对图像...")
    
    for original_path in original_files:
        # 构建对应的重建图像路径
        filename = os.path.basename(original_path)
        reconstructed_path = os.path.join(reconstructed_dir, filename)
        
        # 检查重建图像是否存在
        if not os.path.exists(reconstructed_path):
            print(f"警告: 未找到重建图像 {filename}，跳过该文件")
            continue
        
        try:
            # 计算指标
            psnr_val, ssim_val = evaluate_single_pair(original_path, reconstructed_path)
            psnr_values.append(psnr_val)
            ssim_values.append(ssim_val)
            
            print(f"图像: {filename} - PSNR: {psnr_val:.2f} dB, SSIM: {ssim_val:.4f}")
        except Exception as e:
            print(f"处理图像对 {filename} 时出错: {str(e)}")
    
    # 计算平均值
    avg_psnr = np.mean(psnr_values) if psnr_values else 0
    avg_ssim = np.mean(ssim_values) if ssim_values else 0
    
    print(f"\n评估结果汇总:")
    print(f"平均PSNR: {avg_psnr:.2f} dB")
    print(f"平均SSIM: {avg_ssim:.4f}")
    print(f"评估的图像对数量: {len(psnr_values)}")
    
    return avg_psnr, avg_ssim, psnr_values, ssim_values


def main():
    """
    主函数，处理命令行参数并运行评估
    """
    parser = argparse.ArgumentParser(description="评估图像的PSNR和SSIM指标")
    parser.add_argument("--original", type=str, required=True, 
                        help="原始图像的路径（单个图像或目录）")
    parser.add_argument("--reconstructed", type=str, required=True, 
                        help="重建图像的路径（单个图像或目录）")
    parser.add_argument("--output", type=str, default=None, 
                        help="可选的输出结果文件路径")
    
    args = parser.parse_args()
    
    # 检查路径类型
    original_is_dir = os.path.isdir(args.original)
    reconstructed_is_dir = os.path.isdir(args.reconstructed)
    
    if original_is_dir != reconstructed_is_dir:
        raise ValueError("原始路径和重建路径必须同为单个文件或同为目录")
    
    # 评估
    if original_is_dir:
        # 评估目录
        avg_psnr, avg_ssim, psnr_values, ssim_values = evaluate_directory(
            args.original, args.reconstructed
        )
        
        # 保存结果到文件
        if args.output:
            with open(args.output, 'w') as f:
                f.write(f"平均PSNR: {avg_psnr:.2f} dB\n")
                f.write(f"平均SSIM: {avg_ssim:.4f}\n")
                f.write(f"评估的图像对数量: {len(psnr_values)}\n\n")
                f.write("单个图像结果:\n")
                for i, (psnr_val, ssim_val) in enumerate(zip(psnr_values, ssim_values)):
                    f.write(f"图像 {i+1}: PSNR = {psnr_val:.2f} dB, SSIM = {ssim_val:.4f}\n")
            print(f"\n结果已保存到 {args.output}")
    else:
        # 评估单对图像
        try:
            psnr_val, ssim_val = evaluate_single_pair(args.original, args.reconstructed)
            print(f"\n评估结果:")
            print(f"PSNR: {psnr_val:.2f} dB")
            print(f"SSIM: {ssim_val:.4f}")
            
            # 保存结果到文件
            if args.output:
                with open(args.output, 'w') as f:
                    f.write(f"原始图像: {args.original}\n")
                    f.write(f"重建图像: {args.reconstructed}\n")
                    f.write(f"PSNR: {psnr_val:.2f} dB\n")
                    f.write(f"SSIM: {ssim_val:.4f}\n")
                print(f"\n结果已保存到 {args.output}")
        except Exception as e:
            print(f"评估失败: {str(e)}")


if __name__ == "__main__":
    main()