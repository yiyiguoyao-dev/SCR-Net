import os
from glob import glob

import numpy as np
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


class RandomMaskGenerator:
    """
    随机掩码生成器，支持多种掩码模式：
    - freeform: 随机自由形式掩码（模拟画笔涂鸦）
    - rectangle: 随机矩形掩码
    - mixed: 混合模式，随机选择不同类型
    """
    
    def __init__(self, height, width, max_coverage=0.3):
        self.height = height
        self.width = width
        self.max_coverage = max_coverage
    
    def _check_coverage(self, mask):
        """检查掩码覆盖率，超过max_coverage则重新生成"""
        mask_np = np.array(mask)
        coverage = np.sum(mask_np > 0) / (self.height * self.width)
        return coverage <= self.max_coverage, coverage
    
    def generate_freeform_mask(self, num_strokes=4, max_length=60, max_width=15):
        """
        生成随机自由形式掩码（模拟画笔涂鸦）
        默认覆盖率约10-25%
        """
        mask = Image.new('L', (self.width, self.height), 0)
        draw = ImageDraw.Draw(mask)
        
        for _ in range(num_strokes):
            start_x = np.random.randint(0, self.width)
            start_y = np.random.randint(0, self.height)
            
            for _ in range(np.random.randint(5, 10)):
                angle = np.random.uniform(0, 2 * np.pi)
                length = np.random.uniform(10, max_length)
                width = np.random.uniform(3, max_width)
                
                end_x = min(max(start_x + np.cos(angle) * length, 0), self.width - 1)
                end_y = min(max(start_y + np.sin(angle) * length, 0), self.height - 1)
                
                draw.line([(start_x, start_y), (end_x, end_y)], fill=255, width=int(width))
                
                start_x, start_y = end_x, end_y
        
        return mask
    
    def generate_rectangle_mask(self, num_rects=1, min_size=20, max_size=80):
        """
        生成随机矩形掩码
        默认覆盖率约10-25%
        """
        mask = Image.new('L', (self.width, self.height), 0)
        draw = ImageDraw.Draw(mask)
        
        for _ in range(num_rects):
            x1 = np.random.randint(0, self.width - min_size)
            y1 = np.random.randint(0, self.height - min_size)
            width = np.random.randint(min_size, min(max_size, self.width - x1))
            height = np.random.randint(min_size, min(max_size, self.height - y1))
            
            draw.rectangle([(x1, y1), (x1 + width, y1 + height)], fill=255)
        
        return mask
    
    def generate_irregular_mask(self):
        """
        生成随机不规则掩码（通过随机噪声和阈值处理）
        默认覆盖率约10-30%
        """
        threshold = np.random.uniform(120, 180)
        mask = np.random.randint(0, 256, (self.height, self.width), dtype=np.uint8)
        mask = (mask > threshold).astype(np.uint8) * 255
        return Image.fromarray(mask, mode='L')
    
    def generate(self, mask_type):
        """
        根据类型生成随机掩码，确保覆盖率不超过max_coverage
        """
        max_retries = 10
        for _ in range(max_retries):
            if mask_type == "freeform":
                mask = self.generate_freeform_mask()
            elif mask_type == "rectangle":
                mask = self.generate_rectangle_mask()
            elif mask_type == "mixed":
                types = ["freeform", "rectangle", "irregular"]
                selected_type = np.random.choice(types)
                if selected_type == "freeform":
                    mask = self.generate_freeform_mask()
                elif selected_type == "rectangle":
                    mask = self.generate_rectangle_mask()
                else:
                    mask = self.generate_irregular_mask()
            else:
                raise ValueError(f"Unknown mask type: {mask_type}")
            
            valid, _ = self._check_coverage(mask)
            if valid:
                return mask
        
        return mask


class InpaintingData(Dataset):
    def __init__(self, args):
        super(Dataset, self).__init__()
        self.w = self.h = args.image_size
        self.mask_type = args.mask_type
        self.dir_mask = args.dir_mask

        self.image_path = []
        image_pattern_with_subfolder = os.path.join(args.dir_image, args.data_train)
        if os.path.exists(image_pattern_with_subfolder):
            for ext in ["*.jpg", "*.png"]:
                self.image_path.extend(glob(os.path.join(image_pattern_with_subfolder, ext)))
                self.image_path.extend(glob(os.path.join(image_pattern_with_subfolder, "**", ext), recursive=True))
        else:
            for ext in ["*.jpg", "*.png"]:
                self.image_path.extend(glob(os.path.join(args.dir_image, ext)))
                self.image_path.extend(glob(os.path.join(args.dir_image, "**", ext), recursive=True))
        self.image_path = list(set(self.image_path))

        self.mask_path = []
        if self.mask_type == "pconv":
            mask_pattern_with_subfolder = os.path.join(args.dir_mask, args.mask_type)
            if os.path.exists(mask_pattern_with_subfolder):
                self.mask_path = glob(os.path.join(mask_pattern_with_subfolder, "*.png"))
            else:
                self.mask_path = glob(os.path.join(args.dir_mask, "*.png"))

        self.mask_generator = RandomMaskGenerator(self.h, self.w)

        if self.mask_type == "pconv":
            # 外部掩码与图片文件名配对：不做会破坏空间对齐的随机几何变换，
            # 只保留颜色抖动（不影响掩码位置）
            self.img_trans = transforms.Compose(
                [
                    transforms.Resize(args.image_size),
                    transforms.ColorJitter(0.05, 0.05, 0.05, 0.05),
                    transforms.ToTensor(),
                ]
            )
            self.mask_trans = transforms.Compose(
                [
                    transforms.Resize(args.image_size, interpolation=transforms.InterpolationMode.NEAREST),
                ]
            )
        else:
            self.img_trans = transforms.Compose(
                [
                    transforms.RandomResizedCrop(args.image_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(0.05, 0.05, 0.05, 0.05),
                    transforms.ToTensor(),
                ]
            )
            self.mask_trans = transforms.Compose(
                [
                    transforms.Resize(args.image_size, interpolation=transforms.InterpolationMode.NEAREST),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation((0, 45), interpolation=transforms.InterpolationMode.NEAREST),
                ]
            )

    def __len__(self):
        return len(self.image_path)

    def __getitem__(self, index):
        image = Image.open(self.image_path[index]).convert("RGB")
        filename = os.path.basename(self.image_path[index])

        if self.mask_type == "pconv":
            # 优先按与图片相同的文件名匹配掩码
            stem = os.path.splitext(filename)[0]
            paired = None
            for ext in [".png", ".jpg"]:
                candidate = os.path.join(self.dir_mask, stem + ext)
                if os.path.exists(candidate):
                    paired = candidate
                    break
            if paired is not None:
                mask = Image.open(paired).convert("L")
            else:
                mask_idx = np.random.randint(0, len(self.mask_path))
                mask = Image.open(self.mask_path[mask_idx]).convert("L")
        elif self.mask_type == "center":
            mask = np.zeros((self.h, self.w)).astype(np.uint8)
            mask[self.h // 4 : self.h // 4 * 3, self.w // 4 : self.w // 4 * 3] = 255
            mask = Image.fromarray(mask).convert("L")
        elif self.mask_type in ["freeform", "rectangle", "mixed"]:
            mask = self.mask_generator.generate(self.mask_type)
        else:
            mask = np.zeros((self.h, self.w)).astype(np.uint8)
            mask[self.h // 4 : self.h // 4 * 3, self.w // 4 : self.w // 4 * 3] = 255
            mask = Image.fromarray(mask).convert("L")

        image = self.img_trans(image) * 2.0 - 1.0
        mask = F.to_tensor(self.mask_trans(mask))
        
        mask = (mask > 0.5).float()

        return image, mask, filename


if __name__ == "__main__":
    from attrdict import AttrDict

    args = {
        "dir_image": "../../../dataset",
        "data_train": "places2",
        "dir_mask": "../../../dataset",
        "mask_type": "pconv",
        "image_size": 512,
    }
    args = AttrDict(args)

    data = InpaintingData(args)
    print(len(data), len(data.mask_path))
    img, mask, filename = data[0]
    print(img.size(), mask.size(), filename)
