from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet

from .convlstm_cell import ConvLSTMCell

class Baseline(nn.Module):

    def __init__(self, base_pretrained=True):
        super().__init__()

        base = resnet.resnet18(pretrained=base_pretrained)
        base_channels = [64, 64, 32, 32, 16]
        up_sample     = [True, True, True, True, True]

        block1 = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool
        )

        self.encoder = nn.ModuleList([
            block1,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4
        ])

        self.encoder_lstm = ConvLSTMCell(512, 64, 3, True)
        C = 64

        self.decoder = nn.ModuleList([])
        for in_channels, up_sample in zip(base_channels, up_sample):
            self.decoder.append(nn.Sequential(
                nn.Conv2d(C, in_channels, 3, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels * 4, 1),
                nn.BatchNorm2d(in_channels * 4),
                nn.ReLU(inplace=True),
                nn.PixelShuffle(2),
            ))
            C = in_channels

        self.decoder.append(nn.Sequential(
            nn.Conv2d(in_channels, 3, 3, padding=1),
            nn.Sigmoid()
        ))

        self.state = None

    def reset_state(self):
        self.state = None

    def forward(self, x):
        for e in self.encoder: x = e(x)
        self.state = self.encoder_lstm(x, self.state)
        x = self.state[0]
        for d in self.decoder: x = d(x)
        return x

    @staticmethod
    def calc_loss(preds, im):
        mse_loss = F.mse_loss(preds, im, reduction='mean')
        return mse_loss
