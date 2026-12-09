import importlib
import os
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToTensor
from utils.option import args
from data.dataset import RandomMaskGenerator


def postprocess(image):
    image = torch.clamp(image, -1.0, 1.0)
    image = (image + 1) / 2.0 * 255.0
    image = image.permute(1, 2, 0)
    image = image.cpu().numpy().astype(np.uint8)
    return Image.fromarray(image)


def adjust_size_to_multiple(x, multiple=4):
    h, w = x.shape[2], x.shape[3]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    if h != new_h or w != new_w:
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=True)
    return x


def generate_random_mask(mask_type, height, width, mask_generator):
    """生成随机掩码"""
    mask = mask_generator.generate(mask_type)
    mask = ToTensor()(mask)
    mask = (mask > 0.5).float()
    mask = mask.unsqueeze(0)
    return mask


def generate_center_mask(height, width, ratio=0.33):
    """生成中心矩形掩码"""
    mask = torch.zeros(1, 1, height, width)
    margin_h = int(height * (1 - ratio) / 2)
    margin_w = int(width * (1 - ratio) / 2)
    mask[:, :, margin_h : height - margin_h, margin_w : width - margin_w] = 1.0
    return mask


def main_worker(args, use_gpu=True):
    if not args.pre_train or not os.path.isfile(args.pre_train):
        raise FileNotFoundError("SCR-Net generator checkpoint is required via --pre_train")
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    net = importlib.import_module("model." + args.model)
    model = net.InpaintGenerator(args).to(device)
    checkpoint = torch.load(args.pre_train, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint)
    model.eval()

    image_paths = []
    for ext in [".jpg", ".png"]:
        image_paths.extend(glob(os.path.join(args.dir_image, "*" + ext)))
    image_paths.sort()
    os.makedirs(args.outputs, exist_ok=True)
    
    print(f"[DEBUG] Image directory: {args.dir_image}")
    print(f"[DEBUG] Found {len(image_paths)} images")
    if image_paths:
        print(f"[DEBUG] Example images: {image_paths[:2]}")
    else:
        print(f"[DEBUG] No images found! Please check path and file format (.jpg, .png)")
        return

    mask_generator = None
    if hasattr(args, 'mask_type') and args.mask_type in ["freeform", "rectangle", "mixed"]:
        print(f"[DEBUG] Using random mask type: {args.mask_type}")
        # Initialized per image, after resizing, to ensure mask and input dimensions match.
        mask_generator = True
    elif hasattr(args, 'mask_type') and args.mask_type == "center":
        print(f"[DEBUG] Using center mask")
    else:
        mask_paths = sorted(glob(os.path.join(args.dir_mask, "*.png")))
        print(f"[DEBUG] Mask directory: {args.dir_mask}")
        print(f"[DEBUG] Found {len(mask_paths)} masks")

    print(f"[DEBUG] Starting to process {len(image_paths)} images")
    
    if hasattr(args, 'max_images') and args.max_images > 0:
        image_paths = image_paths[:args.max_images]
        print(f"[DEBUG] Limited to {len(image_paths)} images by --max_images {args.max_images}")
    
    for idx, ipath in enumerate(image_paths):
        print(f"[DEBUG] Processing image {idx+1}/{len(image_paths)}")
        print(f"[DEBUG] Image: {ipath}")
        
        image_pil = Image.open(ipath).convert("RGB")
        original_size = image_pil.size
        
        if hasattr(args, 'image_size') and args.image_size > 0:
            image_pil = image_pil.resize((args.image_size, args.image_size), Image.LANCZOS)
        
        image = ToTensor()(image_pil)
        image = (image * 2.0 - 1.0).unsqueeze(0)
        
        if mask_generator is not None:
            h, w = image_pil.size[1], image_pil.size[0]
            generator = RandomMaskGenerator(h, w, max_coverage=0.3)
            mask = generate_random_mask(args.mask_type, h, w, generator)
            print(f"[DEBUG] Generated random {args.mask_type} mask")
        elif hasattr(args, 'mask_type') and args.mask_type == "center":
            h, w = image_pil.size[1], image_pil.size[0]
            ratio = getattr(args, 'mask_ratio', 0.33)
            mask = generate_center_mask(h, w, ratio)
            print(f"[DEBUG] Generated center mask")
        else:
            # 按与图片相同的文件名匹配掩码
            image_name_full = os.path.basename(ipath)
            mpath = os.path.join(args.dir_mask, image_name_full)
            if not os.path.exists(mpath):
                stem = os.path.splitext(image_name_full)[0]
                for ext in [".png", ".jpg"]:
                    candidate = os.path.join(args.dir_mask, stem + ext)
                    if os.path.exists(candidate):
                        mpath = candidate
                        break
            if not os.path.isfile(mpath):
                raise FileNotFoundError(f"Missing mask for {image_name_full}: {mpath}")
            mask = ToTensor()(Image.open(mpath).convert("L"))
            mask = (mask > 0.5).float().unsqueeze(0)
            h, w = image_pil.size[1], image_pil.size[0]
            if mask.shape[-2:] != (h, w):
                mask = F.interpolate(mask, size=(h, w), mode="nearest")
            print(f"[DEBUG] Mask: {mpath}")
        
        image = adjust_size_to_multiple(image)
        if mask.shape[-2:] != image.shape[-2:]:
            mask = F.interpolate(mask, size=image.shape[-2:], mode="nearest")
        image, mask = image.to(device), mask.to(device)
        image_masked = image * (1 - mask.float()) + mask

        with torch.no_grad():
            pred_img = model(image_masked, mask)

        comp_imgs = (1 - mask) * image + mask * pred_img
        
        image_masked = F.interpolate(image_masked, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=True)
        pred_img = F.interpolate(pred_img, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=True)
        comp_imgs = F.interpolate(comp_imgs, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=True)
        
        image_name = os.path.basename(ipath).split(".")[0]
        ext = os.path.splitext(ipath)[1]
        
        if mask_generator is not None:
            output_path = os.path.join(args.outputs, f"{image_name}_{args.mask_type}{ext}")
        else:
            output_path = os.path.join(args.outputs, f"{image_name}{ext}")
        
        postprocess(comp_imgs[0]).save(output_path)
        print(f"saving to {output_path}")


if __name__ == "__main__":
    main_worker(args)
