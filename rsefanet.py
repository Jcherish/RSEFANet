import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Optimized channel attention branch"""

    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction_ratio, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class MultiScaleAttention(nn.Module):
    """Optimized multi-scale feature extraction branch"""

    def __init__(self, channels):
        super().__init__()

        self.block3x3 = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels, 1)
        )

        self.block5x5 = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels, 1)
        )
        self.block7x7 = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels, 1)
        )

        self.combine = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        x3 = self.block3x3(x)
        x5 = self.block5x5(x)
        x7= self.block7x7(x)
        return self.combine(torch.cat([x3, x5, x7], dim=1))


class SpatialAttention(nn.Module):
    """Optimized spatial attention branch"""

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd"

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.bn(self.conv(x)))


class MAFModule(nn.Module):
    """MAF Module with consistent input-output dimensions"""

    def __init__(self, channels):
        super().__init__()

        # Three attention branches
        self.channel_att = ChannelAttention(channels)
        self.multi_scale_att = MultiScaleAttention(channels)
        self.spatial_att = SpatialAttention()

        # Feature fusion (without dimensionality reduction)
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Compute attention weights
        ca = self.channel_att(x)
        msa = self.multi_scale_att(x)
        sa = self.spatial_att(x)

        # Apply attention
        channel_out = x * ca
        scale_out = x *  msa
        spatial_out = x * sa

        # Fuse features (without pooling)
        fused = self.fusion(torch.cat([channel_out, scale_out, spatial_out], dim=1))

        return fused + x  # Output has same dimensions as input
# Recalibration Block
class RecalibrationBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(RecalibrationBlock, self).__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = F.adaptive_avg_pool2d(x, 1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return x * out

# RegionEnhanceModule
class RegionEnhanceModule(nn.Module):
    def __init__(self, in_channels, pool_scales=[2, 4, 6, 8, 10], reduction=16):
        super(RegionEnhanceModule, self).__init__()
        self.pool_scales = pool_scales
        self.in_channels = in_channels
        self.recalibration_blocks = nn.ModuleList([
            RecalibrationBlock(in_channels, reduction) for _ in pool_scales
        ])
        self.matrix_proj = nn.Conv2d(len(pool_scales) * in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.size()
        pooled_features = []
        for scale, recalib in zip(self.pool_scales, self.recalibration_blocks):
            pooled = F.adaptive_avg_pool2d(x, output_size=(scale, scale))
            recalib_out = recalib(pooled)
            unpooled = F.interpolate(recalib_out, size=(H, W), mode='bilinear', align_corners=False)
            pooled_features.append(unpooled)
        cat_features = torch.cat(pooled_features, dim=1)
        matrix_out = self.matrix_proj(cat_features)
        out = matrix_out * x + x
        return out

# ConvBlock (basic U-Net block)
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

# UpConv (Decoder Up-sampling)
class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpConv, self).__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.up(x)

# U-Net with RegionEnhanceModule
class UNetWithRegionEnhance(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_channels=32):
        super(UNetWithRegionEnhance, self).__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.re1 = RegionEnhanceModule(base_channels)
        self.maf1=MAFModule(base_channels)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.re2 = RegionEnhanceModule(base_channels * 2)
        self.maf2 = MAFModule(base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.re3 = RegionEnhanceModule(base_channels * 4)
        self.maf3 = MAFModule(base_channels * 4)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)
        self.re4 = RegionEnhanceModule(base_channels * 8)
        self.maf4 = MAFModule(base_channels * 8)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16)

        # Decoder
        self.up4 = UpConv(base_channels * 16, base_channels * 8)
        self.dec4 = ConvBlock(base_channels * 16, base_channels * 8)

        self.up3 = UpConv(base_channels * 8, base_channels * 4)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)

        self.up2 = UpConv(base_channels * 4, base_channels * 2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)

        self.up1 = UpConv(base_channels * 2, base_channels)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)

        # Final Output
        self.final_conv = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        x1_re = self.re1(x1)
        x1_maf = self.maf1(x1_re)
        x1_p = self.pool1(x1_re)

        x2 = self.enc2(x1_p)
        x2_re = self.re2(x2)
        x2_maf = self.maf2(x2_re)
        x2_p = self.pool2(x2_re)

        x3 = self.enc3(x2_p)
        x3_re = self.re3(x3)
        x3_maf = self.maf3(x3_re)
        x3_p = self.pool3(x3_re)

        x4 = self.enc4(x3_p)
        x4_re = self.re4(x4)
        x4_maf = self.maf4(x4_re)
        x4_p = self.pool4(x4_re)

        # Bottleneck
        x5 = self.bottleneck(x4_p)

        # Decoder
        d4 = self.up4(x5)
        d4 = torch.cat([ d4,x4_maf], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([ d3,x3_maf], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([ d2,x2_maf], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([ d1, x1_maf], dim=1)
        d1 = self.dec1(d1)


        out = self.final_conv(d1)

        return out
import torch
from thop import profile
x = torch.rand(4,3,256,256)
model=UNetWithRegionEnhance(3,1)
flops, params = profile(model, (x,))
print('flops: ', flops, 'params: ', params)
print('flops: %.2f G, params: %.2f M' % (flops / 1000000000.0, params / 1000000.0))