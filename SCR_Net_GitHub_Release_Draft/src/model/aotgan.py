import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
import math

from .common import BaseNetwork

class LKA(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        return u * attn

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        out = self.avg_pool(x).view(batch_size, channels)
        out = F.relu(self.fc1(out))
        out = self.fc2(out).sigmoid()
        out = out.view(batch_size, channels, 1, 1)
        out = x * out.expand_as(x)
        return out

class CBAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_attention(x)
        x = x * ca
        sa = torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)
        sa = self.spatial_attention(sa)
        x = x * sa
        return x

class AxialAttention(nn.Module):
    """Axial Self-Attention: 分别沿高度和宽度方向进行自注意力计算"""
    def __init__(self, in_channels, heads=8):
        super(AxialAttention, self).__init__()
        self.heads = heads
        self.in_channels = in_channels
        assert in_channels % heads == 0
        self.head_dim = in_channels // heads

        self.query = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.out = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.norm = nn.InstanceNorm2d(in_channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        batch, channels, height, width = x.size()
        residual = x
        x = self.norm(x)
        x_h = self.axial_attention_height(x)
        x_w = self.axial_attention_width(x_h)
        out = self.out(x_w)
        out = out + residual
        return out

    def axial_attention_height(self, x):
        batch, channels, height, width = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(batch * width, channels, height, 1)
        q = self.query(x).view(batch * width, self.heads, self.head_dim, height)
        k = self.key(x).view(batch * width, self.heads, self.head_dim, height)
        v = self.value(x).view(batch * width, self.heads, self.head_dim, height)
        attention = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)
        out = torch.matmul(v, attention.transpose(-2, -1))
        out = out.view(batch * width, channels, height, 1)
        out = out.view(batch, width, channels, height, 1).permute(0, 2, 3, 1, 4).contiguous().squeeze(-1)
        return out

    def axial_attention_width(self, x):
        batch, channels, height, width = x.size()
        x = x.permute(0, 2, 1, 3).contiguous().view(batch * height, channels, 1, width)
        q = self.query(x).view(batch * height, self.heads, self.head_dim, width)
        k = self.key(x).view(batch * height, self.heads, self.head_dim, width)
        v = self.value(x).view(batch * height, self.heads, self.head_dim, width)
        attention = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)
        out = torch.matmul(v, attention.transpose(-2, -1))
        out = out.view(batch * height, channels, 1, width)
        out = out.view(batch, height, channels, 1, width).permute(0, 2, 1, 3, 4).contiguous().squeeze(-2)
        return out


class TransformerBlock(nn.Module):
    """Transformer Block: Axial Self-Attention + FFN"""
    def __init__(self, d_model, heads=8, ffn_dim=2048, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attention = AxialAttention(d_model, heads=heads)
        self.ffn = nn.Sequential(
            nn.Conv2d(d_model, ffn_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(ffn_dim, d_model, kernel_size=1),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.InstanceNorm2d(d_model)
        self.norm2 = nn.InstanceNorm2d(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout(x)
        x = x + residual
        return x


class HierarchicalTransformer(nn.Module):
    """
    HCT: 层次化上下文Transformer
    职责：只负责各层级内部的长距离依赖和全局上下文建模
    不再承担跨尺度融合职责（已由BiFPEM负责）
    每个尺度独立做Transformer/Axial Attention
    """
    def __init__(self, channels=[256, 256, 256], depths=[2, 2, 3],
                 heads=[8, 8, 16], ffn_dims=[1024, 1024, 2048], dropout=0.1):
        super().__init__()
        self.channels = channels
        self.num_levels = len(channels)

        # 为每个尺度创建独立Transformer（无跨尺度融合）
        self.transformers = nn.ModuleList()
        for i in range(self.num_levels):
            level_transformers = nn.ModuleList([
                TransformerBlock(
                    d_model=channels[i],
                    heads=heads[i],
                    ffn_dim=ffn_dims[i],
                    dropout=dropout
                ) for _ in range(depths[i])
            ])
            self.transformers.append(level_transformers)

    def forward(self, features):
        """
        features: list of feature maps [O3, O4, O5]
        每个尺度独立处理，不做跨尺度融合
        """
        outputs = []
        for i, feat in enumerate(features):
            x = feat
            for transformer in self.transformers[i]:
                x = transformer(x)
            outputs.append(x)
        return outputs


class FPEM(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LKA(d_model)
        self.SEb = SEBlock(d_model)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        se = self.SEb(shorcut)
        x = x + se
        return x


class BiFPEM(nn.Module):
    """
    BiFPEM: 五尺度双向特征金字塔融合模块
    职责：负责跨尺度双向特征融合
    Top-down: C5→C4→C3→C2→C1 (深层→浅层)
    Bottom-up: P1→P2→P3→P4→P5 (浅层→深层)
    """
    def __init__(self, channels=[64, 128, 256, 256, 256]):
        super(BiFPEM, self).__init__()
        self.channels = channels
        num_levels = len(channels)

        # Lateral 1x1 conv
        self.conv_lateral = nn.ModuleList([
            nn.Conv2d(channels[i], channels[i], 1) for i in range(num_levels)
        ])

        # Top-down conv (channels[i+1] -> channels[i])
        self.top_down_convs = nn.ModuleList([
            nn.Conv2d(channels[i + 1], channels[i], 1) for i in range(num_levels - 1)
        ])

        # Bottom-up conv (channels[i] -> channels[i+1])
        self.bottom_up_convs = nn.ModuleList([
            nn.Conv2d(channels[i], channels[i + 1], 1) for i in range(num_levels - 1)
        ])

        # 3x3 refine
        self.conv_refine = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels[i], channels[i], 3, padding=1),
                nn.BatchNorm2d(channels[i]),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels[i], channels[i], 3, padding=1),
                nn.BatchNorm2d(channels[i])
            ) for i in range(num_levels)
        ])

        # Fusion 1x1 conv (concat top-down + bottom-up)
        self.fusion_conv = nn.ModuleList([
            nn.Conv2d(channels[i] * 2, channels[i], 1) for i in range(num_levels)
        ])

        # CBAM attention
        self.attention = nn.ModuleList([
            CBAM(channels[i]) for i in range(num_levels)
        ])

    def upsample(self, x, target_size):
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def downsample(self, x, target_size):
        if x.shape[2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def forward(self, features):
        """
        features: [C1, C2, C3, C4, C5] from high to low resolution
        channels: [64, 128, 256, 256, 256]
        """
        num_levels = len(features)

        # 存储中间特征用于可视化
        self._input_features = [f.clone() for f in features]

        # Lateral connections
        lateral_features = []
        for i, feat in enumerate(features):
            lateral_features.append(self.conv_lateral[i](feat))

        # Top-down: C5→C4→C3→C2→C1
        top_down_features = [None] * num_levels
        top_down_features[-1] = lateral_features[-1]
        for i in range(num_levels - 2, -1, -1):
            upsampled = self.upsample(top_down_features[i + 1], lateral_features[i].shape[2:])
            upsampled = self.top_down_convs[i](upsampled)
            top_down_features[i] = lateral_features[i] + upsampled

        self._top_down_features = [f.clone() for f in top_down_features]

        # Bottom-up: P1→P2→P3→P4→P5
        bottom_up_features = [None] * num_levels
        bottom_up_features[0] = top_down_features[0]
        for i in range(1, num_levels):
            target_size = top_down_features[i].shape[2:]
            downsampled = self.downsample(bottom_up_features[i - 1], target_size)
            downsampled = self.bottom_up_convs[i - 1](downsampled)
            bottom_up_features[i] = top_down_features[i] + downsampled

        # Fusion + Refine + Attention
        refined_features = []
        for i in range(num_levels):
            fused = torch.cat([top_down_features[i], bottom_up_features[i]], dim=1)
            fused = self.fusion_conv[i](fused)
            refined = self.conv_refine[i](fused)
            refined = self.attention[i](refined)
            refined_features.append(refined)

        return refined_features


from .region_analyzer import RegionAnalyzer, DynamicRateGenerator

class InpaintGenerator(BaseNetwork):
    """
    AOTFDT2 Generator (B方案)
    流程: Encoder → DRFR → BiFPEM(5-scale) → HCT(O3,O4,O5) → 4-stage Decoder

    模块职责:
    - DRFR: 局部自适应感受野建模
    - BiFPEM: 跨尺度双向特征融合
    - HCT: 长距离依赖和全局上下文建模（无跨尺度融合）
    """
    def __init__(self, args):
        super(InpaintGenerator, self).__init__()

        # ==================== Encoder ====================
        # C1: [B,64,H,W]
        self.encoder_conv1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(4, 64, 7),
            nn.ReLU(True)
        )
        # C2: [B,128,H/2,W/2]
        self.encoder_conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(True)
        )
        # C3_pre: [B,256,H/4,W/4]
        self.encoder_conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(True)
        )

        # ==================== DRFR (局部自适应感受野) ====================
        self.region_analyzer = RegionAnalyzer(in_channels=3)
        self.rate_generator = DynamicRateGenerator()
        self.aot_blocks = nn.ModuleList([AOTBlock(256) for _ in range(args.block_num)])

        # C4: [B,256,H/8,W/8] - 从C3继续下采样
        self.encoder_conv4 = nn.Sequential(
            nn.Conv2d(256, 256, 4, stride=2, padding=1),
            nn.ReLU(True)
        )
        # C5: [B,256,H/16,W/16] - 从C4继续下采样
        self.encoder_conv5 = nn.Sequential(
            nn.Conv2d(256, 256, 4, stride=2, padding=1),
            nn.ReLU(True)
        )

        # ==================== BiFPEM (五尺度双向融合) ====================
        self.bifpem = BiFPEM(channels=[64, 128, 256, 256, 256])

        # ==================== HCT (长距离依赖，只处理O3/O4/O5) ====================
        self.hierarchical_transformer = HierarchicalTransformer(
            channels=[256, 256, 256],
            depths=[2, 2, 3],
            heads=[8, 8, 16],
            ffn_dims=[1024, 1024, 2048],
            dropout=0.1
        )

        # ==================== 4-stage Decoder ====================
        # Stage 1: enhanced_O5(H/16) → upsample → + enhanced_O4(H/8) → refine
        self.decoder_up1 = nn.Sequential(
            UpConv(256, 256), nn.ReLU(True)
        )
        self.decoder_refine1 = nn.Sequential(
            FPEM(256),
            CBAM(256)
        )

        # Stage 2: → upsample → + enhanced_O3(H/4) → refine
        self.decoder_up2 = nn.Sequential(
            UpConv(256, 256), nn.ReLU(True)
        )
        self.decoder_refine2 = nn.Sequential(
            FPEM(256),
            CBAM(256)
        )

        # Stage 3: → upsample → + O2(H/2) → refine
        self.decoder_up3 = nn.Sequential(
            UpConv(256, 128), nn.ReLU(True)
        )
        self.channel_adjust3 = nn.Conv2d(128, 128, 1)  # O2通道匹配
        self.decoder_refine3 = nn.Sequential(
            FPEM(128),
            CBAM(128)
        )

        # Stage 4: → upsample → + O1(H) → refine
        self.decoder_up4 = nn.Sequential(
            UpConv(128, 64), nn.ReLU(True)
        )
        self.channel_adjust4 = nn.Conv2d(64, 64, 1)  # O1通道匹配
        self.decoder_refine4 = nn.Sequential(
            FPEM(64),
            CBAM(64)
        )

        # Output
        self.output_conv = nn.Conv2d(64, 3, 3, stride=1, padding=1)

        self.init_weights()

    def forward(self, x, mask, return_intermediate=False):
        # ==================== Region Analysis & Dynamic Rates ====================
        analysis_result = self.region_analyzer(mask, x)
        dynamic_rates = self.rate_generator(analysis_result)

        # ==================== Encoder ====================
        x_input = torch.cat([x, mask], dim=1)

        C1 = self.encoder_conv1(x_input)       # [B,64,H,W]
        C2 = self.encoder_conv2(C1)             # [B,128,H/2,W/2]
        C3_pre = self.encoder_conv3(C2)         # [B,256,H/4,W/4]

        # ==================== DRFR (per-sample dynamic rates) ====================
        C3 = C3_pre
        for aot_block in self.aot_blocks:
            # 逐样本处理，每个样本使用自己的dynamic_rates
            block_outputs = []
            for b in range(C3.size(0)):
                single_feat = C3[b:b+1]
                single_rates = dynamic_rates[b]
                block_outputs.append(aot_block(single_feat, single_rates))
            C3 = torch.cat(block_outputs, dim=0)

        # 真实下采样得到C4, C5
        C4 = self.encoder_conv4(C3)             # [B,256,H/8,W/8]
        C5 = self.encoder_conv5(C4)             # [B,256,H/16,W/16]

        # ==================== BiFPEM (五尺度双向融合) ====================
        bifpem_input = [C1, C2, C3, C4, C5]
        enhanced_features = self.bifpem(bifpem_input)
        O1, O2, O3, O4, O5 = enhanced_features

        # ==================== HCT (只处理O3, O4, O5) ====================
        hct_input = [O3, O4, O5]
        enhanced_O3, enhanced_O4, enhanced_O5 = self.hierarchical_transformer(hct_input)

        # ==================== 4-stage Decoder ====================
        # Stage 1: enhanced_O5(H/16) → upsample → + enhanced_O4(H/8)
        dec = self.decoder_up1(enhanced_O5)
        dec = dec + enhanced_O4
        dec = self.decoder_refine1(dec)

        # Stage 2: → upsample → + enhanced_O3(H/4)
        dec = self.decoder_up2(dec)
        dec = dec + enhanced_O3
        dec = self.decoder_refine2(dec)

        # Stage 3: → upsample → + O2(H/2)
        dec = self.decoder_up3(dec)
        O2_adjusted = self.channel_adjust3(O2)
        dec = dec + O2_adjusted
        dec = self.decoder_refine3(dec)

        # Stage 4: → upsample → + O1(H)
        dec = self.decoder_up4(dec)
        O1_adjusted = self.channel_adjust4(O1)
        dec = dec + O1_adjusted
        dec = self.decoder_refine4(dec)

        # Output
        output = self.output_conv(dec)
        output = torch.tanh(output)

        if return_intermediate:
            return output, {
                'C1': C1, 'C2': C2, 'C3': C3, 'C4': C4, 'C5': C5,
                'O1': O1, 'O2': O2, 'O3': O3, 'O4': O4, 'O5': O5,
                'enhanced_O3': enhanced_O3, 'enhanced_O4': enhanced_O4, 'enhanced_O5': enhanced_O5,
                'top_down_features': getattr(self.bifpem, '_top_down_features', None),
                'input_features': getattr(self.bifpem, '_input_features', None),
            }

        return output


class UpConv(nn.Module):
    def __init__(self, inc, outc, scale=2):
        super(UpConv, self).__init__()
        self.scale = scale
        self.conv = nn.Conv2d(inc, outc, 3, stride=1, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True))


class AOTBlock(nn.Module):
    """DRFR: 动态感受野模块，局部自适应感受野建模"""
    def __init__(self, dim, max_rate=16):
        super(AOTBlock, self).__init__()
        self.dim = dim
        self.max_rate = max_rate

        for rate in [1, 2, 4, 8, 16]:
            self.__setattr__(
                f"block_rate{rate}",
                nn.Sequential(
                    nn.ReflectionPad2d(rate), nn.Conv2d(dim, dim // 4, 3, padding=0, dilation=rate), nn.ReLU(True)
                ),
            )
        self.fuse = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0, dilation=1))
        self.gate = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0, dilation=1))

    def forward(self, x, rates=None):
        if rates is None:
            rates = [1, 2, 4, 8]

        out = []
        for rate in rates:
            rate = min(rate, self.max_rate)
            block = self.__getattr__(f"block_rate{rate}")
            out.append(block(x))

        out = torch.cat(out, 1)
        out = self.fuse(out)
        mask = my_layer_norm(self.gate(x))
        mask = torch.sigmoid(mask)
        return x * (1 - mask) + out * mask


def my_layer_norm(feat):
    mean = feat.mean((2, 3), keepdim=True)
    std = feat.std((2, 3), keepdim=True) + 1e-9
    feat = 2 * (feat - mean) / std - 1
    feat = 5 * feat
    return feat


# ----- discriminator -----
class Discriminator(BaseNetwork):
    def __init__(
        self,
        in_channels=3,
    ):
        super(Discriminator, self).__init__()
        inc = in_channels
        self.conv = nn.Sequential(
            spectral_norm(nn.Conv2d(inc, 64, 4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, 4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 512, 4, stride=1, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, stride=1, padding=1),
        )
        self.init_weights()

    def forward(self, x):
        feat = self.conv(x)
        return feat
