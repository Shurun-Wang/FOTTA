import torch
import torch.nn as nn


class MultiStreamSeparableConv(nn.Module):
    def __init__(self, n_filters, ks_base) -> None:
        super(MultiStreamSeparableConv, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=n_filters, out_channels=n_filters,
                               groups=n_filters, kernel_size=ks_base + 1,
                               stride=1, padding=ks_base // 2)
        self.conv2 = nn.Conv1d(in_channels=n_filters, out_channels=n_filters,
                               groups=n_filters, kernel_size=ks_base * 2 + 1,
                               stride=1, padding=(ks_base // 2) * 2)
        self.conv3 = nn.Conv1d(in_channels=n_filters, out_channels=n_filters,
                               groups=n_filters, kernel_size=ks_base * 4 + 1,
                               stride=1, padding=(ks_base // 2) * 4)

    def forward(self, x):
        y1 = self.conv1(x)
        y2 = self.conv2(x)
        y3 = self.conv3(x)
        out = torch.cat([y1, y2, y3], dim=1)
        return out


class XceptionTimeModule(nn.Module):
    def __init__(self, c_in, n_filters, ks_base) -> None:
        super(XceptionTimeModule, self).__init__()
        self.path1 = nn.Sequential(
            nn.Conv1d(in_channels=c_in, out_channels=n_filters, kernel_size=1, stride=1),
            MultiStreamSeparableConv(n_filters, ks_base)
        )
        self.path2 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels=c_in, out_channels=n_filters, kernel_size=1, stride=1)
        )

    def forward(self, x):
        y1 = self.path1(x)
        y2 = self.path2(x)
        out = torch.cat([y1, y2], dim=1)
        return out


class XceptionTimeBlock(nn.Module):
    def __init__(self, c_in, n_filter1, n_filter2, ks_base) -> None:
        super(XceptionTimeBlock, self).__init__()
        self.path1 = nn.Sequential(
            XceptionTimeModule(c_in, n_filter1, ks_base),
            XceptionTimeModule(n_filter1 * 4, n_filter2, ks_base)
        )
        self.path2 = nn.Sequential(
            nn.Conv1d(in_channels=c_in, out_channels=n_filter2 * 4, kernel_size=1, stride=1),
            nn.BatchNorm1d(num_features=n_filter2 * 4)
        )

    def forward(self, x):
        y1 = self.path1(x)
        y2 = self.path2(x)
        out = y1 + y2
        return out


class XceptionTime(nn.Module):
    def __init__(self, features, n_classes):
        super(XceptionTime, self).__init__()

        in_channels = features
        n_filter1_block1 = 16
        n_filter2_block1 = 32
        n_filter1_block2 = 64
        n_filter2_block2 = 128
        ks_base = 10
        adaptivePoolSize = 50
        lc1 = 256
        lc2 = 128

        self.net = nn.Sequential(
            XceptionTimeBlock(c_in=in_channels, n_filter1=n_filter1_block1, n_filter2=n_filter2_block1,
                              ks_base=ks_base),
            nn.ReLU(inplace=True),
            XceptionTimeBlock(c_in=n_filter2_block1 * 4, n_filter1=n_filter1_block2, n_filter2=n_filter2_block2,
                              ks_base=ks_base),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(output_size=adaptivePoolSize),
            nn.Conv1d(in_channels=n_filter2_block2 * 4, out_channels=lc1, kernel_size=1, stride=1),
            nn.BatchNorm1d(num_features=lc1),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels=lc1, out_channels=lc2, kernel_size=1, stride=1),
            nn.BatchNorm1d(num_features=lc2),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels=lc2, out_channels=n_classes, kernel_size=1, stride=1),
            nn.BatchNorm1d(num_features=n_classes),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.AdaptiveAvgPool1d(output_size=1)

    def forward(self, x):
        x = x.squeeze(1)
        feature = self.net(x)
        out = self.classifier(feature)
        out = out.squeeze(-1)
        return feature.view(feature.shape[0], -1), out



