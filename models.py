import torch
from torch import nn
import torch.nn.functional as F


class _DenseLayer(nn.Module):

    def __init__(
        self, num_input_features: int, growth_rate: int, bn_size: int, drop_rate: float
    ):
        super().__init__()
        self.norm1 = nn.BatchNorm3d(num_input_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv3d(
            num_input_features,
            bn_size * growth_rate,
            kernel_size=1,
            stride=1,
            bias=False,
        )
        self.norm2 = nn.BatchNorm3d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            bn_size * growth_rate,
            growth_rate,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.drop_rate = drop_rate

    def bn_function(self, inputs):
        concated_features = torch.cat(inputs, 1)
        bottleneck_output = self.conv1(self.relu1(self.norm1(concated_features)))
        return bottleneck_output

    def forward(self, input):
        prev_features = [input] if isinstance(input, torch.Tensor) else input
        bottleneck_output = self.bn_function(prev_features)
        new_features = self.conv2(self.relu2(self.norm2(bottleneck_output)))
        if self.drop_rate > 0:
            new_features = F.dropout(
                new_features, p=self.drop_rate, training=self.training
            )
        return new_features


class _DenseBlock(nn.ModuleDict):

    def __init__(
        self,
        num_layers: int,
        num_input_features: int,
        bn_size: int,
        growth_rate: int,
        drop_rate: float,
    ):
        super().__init__()
        for i in range(num_layers):
            layer = _DenseLayer(
                num_input_features + i * growth_rate, growth_rate, bn_size, drop_rate
            )
            self.add_module(f"denselayer{i + 1}", layer)

    def forward(self, init_features):
        features = [init_features]
        for name, layer in self.items():
            new_features = layer(features)
            features.append(new_features)
        return torch.cat(features, 1)


class _Transition(nn.Sequential):

    def __init__(self, num_input_features: int, num_output_features: int):
        super().__init__()
        self.norm = nn.BatchNorm3d(num_input_features)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv3d(
            num_input_features, num_output_features, kernel_size=1, stride=1, bias=False
        )
        self.pool = nn.AvgPool3d(2, 2)


class DenseNet3D(nn.Module):

    def __init__(
        self,
        growth_rate=32,
        block_config=(6, 12, 24, 16),
        num_init_features=64,
        bn_size=4,
        drop_rate=0,
    ):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(
                2, num_init_features, kernel_size=7, stride=2, padding=3, bias=False
            ),
            nn.BatchNorm3d(num_init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock(
                num_layers, num_features, bn_size, growth_rate, drop_rate
            )
            self.features.add_module(f"denseblock{i + 1}", block)
            num_features += num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _Transition(num_features, num_features // 2)
                self.features.add_module(f"transition{i + 1}", trans)
                num_features = num_features // 2
        self.features.add_module("norm5", nn.BatchNorm3d(num_features))

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.features(x)
        out = F.relu(features, inplace=True)
        out = F.adaptive_avg_pool3d(out, (1, 1, 1))
        out = torch.flatten(out, 1)
        return out


class Conv3DSimple(nn.Conv3d):

    def __init__(self, in_planes, out_planes, midplanes, stride=1, padding=1):
        super().__init__(
            in_planes,
            out_planes,
            kernel_size=3,
            stride=stride,
            padding=padding,
            bias=False,
        )

    @staticmethod
    def get_downsample_stride(stride):
        return (stride, stride, stride)


class Bottleneck3D(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, conv_builder, stride=1, downsample=None):
        super().__init__()
        mid = planes
        self.conv1 = nn.Sequential(
            nn.Conv3d(inplanes, mid, 1, bias=False), nn.BatchNorm3d(mid), nn.ReLU(True)
        )
        self.conv2 = nn.Sequential(
            conv_builder(mid, mid, mid, stride), nn.BatchNorm3d(mid), nn.ReLU(True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(mid, planes * self.expansion, 1, bias=False),
            nn.BatchNorm3d(planes * self.expansion),
        )
        self.relu = nn.ReLU(True)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet3D(nn.Module):

    def __init__(self, block, conv_makers, layers):
        super().__init__()
        self.inplanes = 64
        self.stem = nn.Sequential(
            nn.Conv3d(
                2,
                64,
                kernel_size=(3, 7, 7),
                stride=(1, 2, 2),
                padding=(1, 3, 3),
                bias=False,
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(True),
        )
        self.layer1 = self._make_layer(block, conv_makers[0], 64, layers[0], 1)
        self.layer2 = self._make_layer(block, conv_makers[1], 128, layers[1], 2)
        self.layer3 = self._make_layer(block, conv_makers[2], 256, layers[2], 2)
        self.layer4 = self._make_layer(block, conv_makers[3], 512, layers[3], 2)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, conv_builder, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.inplanes, planes * block.expansion, 1, ds_stride, bias=False
                ),
                nn.BatchNorm3d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, conv_builder, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, conv_builder))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class Mlp(nn.Module):

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class CrossAttention3D(nn.Module):

    def __init__(
        self, dim=1024, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** (-0.5)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.norm = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, dim, dim)

    def forward(self, feat1, feat2):
        (B, C) = feat1.shape
        feat1 = feat1.unsqueeze(1)
        feat2 = feat2.unsqueeze(1)
        feat1 = self.norm(feat1)
        feat2 = self.norm(feat2)
        qkv1 = (
            self.qkv(feat1)
            .reshape(B, 1, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        (q1, k1, v1) = (qkv1[0], qkv1[1], qkv1[2])
        qkv2 = (
            self.qkv(feat2)
            .reshape(B, 1, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        (q2, k2, v2) = (qkv2[0], qkv2[1], qkv2[2])
        attn12 = q1 @ k2.transpose(-2, -1) * self.scale
        attn12 = self.attn_drop(attn12.softmax(dim=-1))
        out1 = (attn12 @ v2).transpose(1, 2).reshape(B, 1, C)
        out1 = self.proj_drop(self.proj(out1))
        attn21 = q2 @ k1.transpose(-2, -1) * self.scale
        attn21 = self.attn_drop(attn21.softmax(dim=-1))
        out2 = (attn21 @ v1).transpose(1, 2).reshape(B, 1, C)
        out2 = self.proj_drop(self.proj(out2))
        feat1 = feat1 + out1
        feat2 = feat2 + out2
        feat1 = feat1 + self.mlp(self.norm(feat1))
        feat2 = feat2 + self.mlp(self.norm(feat2))
        return (feat1 + feat2).squeeze(1)


class ClinicalMLP(nn.Module):

    def __init__(self, in_dim, hidden_dims=[128, 256], out_dim=1024, drop=0.1):
        super().__init__()
        layers = []
        prev_dim = in_dim
        for hid_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, hid_dim),
                    nn.BatchNorm1d(hid_dim),
                    nn.ReLU(),
                    nn.Dropout(drop),
                ]
            )
            prev_dim = hid_dim
        layers.append(nn.Linear(prev_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class Basic3D(nn.Module):
    expansion = 1

    def __init__(self, inputs, width, conv, stride=1, downsample=None):
        super().__init__()
        self.skip = downsample or nn.Identity()
        self.path = nn.Sequential(
            conv(inputs, width, width, stride),
            nn.BatchNorm3d(width),
            nn.ReLU(),
            conv(width, width, width),
            nn.BatchNorm3d(width),
        )

    def forward(self, x):
        return F.relu(self.skip(x) + self.path(x))


DEPTHS = {
    "r18": [2, 2, 2, 2],
    "r34": [3, 4, 6, 3],
    "r50": [3, 4, 6, 3],
    "r101": [3, 4, 23, 3],
}
BACKBONES = [*DEPTHS, "d121"]
MODES = ["tumor", "tumor_mat", "tumor_clinical", "full"]


def ct_model(name):
    if name == "d121":
        net = DenseNet3D()
        net.features[0] = nn.Conv3d(1, 64, 7, 2, 3, bias=False)
        nn.init.kaiming_normal_(net.features[0].weight)
        width = 1024
    else:
        block = Basic3D if name in ("r18", "r34") else Bottleneck3D
        net = ResNet3D(block, [Conv3DSimple] * 4, DEPTHS[name])
        net.stem[0] = nn.Conv3d(1, 64, (3, 7, 7), (1, 2, 2), (1, 3, 3), bias=False)
        nn.init.kaiming_normal_(net.stem[0].weight, mode="fan_out", nonlinearity="relu")
        width = 512 * block.expansion
    return nn.Sequential(net, nn.Linear(width, 1), nn.Flatten(0))


class TStage(nn.Module):
    """S2. Inputs are CT/PET pairs in NCDHW order and optional clinical rows."""

    def __init__(self, mode="full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.tumor = ResNet3D(Bottleneck3D, [Conv3DSimple] * 4, DEPTHS["r50"])
        self.project = nn.Identity() if mode == "tumor" else nn.Linear(2048, 1024)
        self.mat = self.clinical = None
        if mode in ("full", "tumor_mat"):
            self.mat = nn.Sequential(DenseNet3D(), nn.Linear(1024, 1024))
            self.stage1 = CrossAttention3D()
        if mode in ("full", "tumor_clinical"):
            self.clinical = ClinicalMLP(3)
            self.stage2 = CrossAttention3D()
        self.head = nn.Linear(2048 if mode == "tumor" else 1024, 1)

    def forward(self, tumor, mat=None, clinical=None):
        x = self.project(self.tumor(tumor))
        if self.mat is not None:
            x = self.stage1(x, self.mat(mat))
        if self.clinical is not None:
            x = self.stage2(x, self.clinical(clinical))
        return self.head(x).squeeze(-1)
