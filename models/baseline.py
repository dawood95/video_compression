import torch

from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet

from .layers.sign import Sign
from .layers.convlstm_cell import ConvLSTMCell
from .layers.msssim import MSSSIM
from .layers.perceptual import PerceptualLoss

class DecoderBlock(nn.Module):
    def __init__(self, in_feat, out_feat, scale_factor=2):
        super().__init__()
        self.r    = scale_factor
        self.lstm = ConvLSTMCell(in_feat, in_feat, 3)
        self.conv = nn.Sequential(
            nn.Conv2d(in_feat, in_feat, 3, padding=1),
            nn.BatchNorm2d(in_feat),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_feat, out_feat, 1),
            nn.BatchNorm2d(out_feat),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, state):
        state = self.lstm(x, state)
        x = state[0]
        x = F.interpolate(x, scale_factor=self.r)
        x = self.conv(x)
        return x, state


class Baseline(nn.Module):

    def __init__(self, base_pretrained=True, repr_channels=256, bpp=2):
        super().__init__()

        base = resnet.resnet34(pretrained=base_pretrained)
        base_channels = [256, 128, 64, 32, 16]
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

        C = repr_channels
        self.encoder_lstm = ConvLSTMCell(512, C, 3)

        self.affine_fc = nn.Linear(C, 6)
        self.affine_fc.weight.data.zero_()
        self.affine_fc.bias.data.copy_(torch.Tensor([1, 0, 0, 0, 1, 0]).float())

        '''
        self.binarizer   = nn.Sequential(
            nn.Conv2d(C, C*bpp, 1, bias=False),
            Sign(), # [0, 1]
        )

        self.debinarizer = nn.Sequential(
            nn.Conv2d(C*bpp, C, 1, bias=False),
            nn.ReLU()
        )
        '''

        self.decoder = nn.ModuleList([])
        for in_channels, up_sample in zip(base_channels, up_sample):
            self.decoder.append(DecoderBlock(C, in_channels, 2))
            C = in_channels

        self.decoder_end = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
        )

        self.decoder_feat = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, C, 3, padding=1),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
        )

        self.decoder_pred = nn.Sequential(
            nn.Conv2d(C, 3, 1),
            nn.Sigmoid(),
        )

        self.mse_loss = nn.MSELoss(reduction='mean')
        self.msssim_loss = MSSSIM()
        #self.perceptual_loss = PerceptualLoss()

    def forward(self, x, last_feat, state):
        if state is None:
            state = [None]
            for i in range(len(self.decoder)):
                state.append(None)

        for e in self.encoder:
            x = e(x)

        state[0] = self.encoder_lstm(x, state[0])
        x = state[0][0]

        theta = F.adaptive_avg_pool2d(x, 1)
        theta = theta.squeeze(-1).squeeze(-1)
        theta = self.affine_fc(theta)
        theta = theta.view(-1, 2, 3)

        #x = self.binarizer(x)
        #x = self.debinarizer(x)

        for i, d in enumerate(self.decoder):
            x, state[i+1] = d(x, state[i+1])

        feat = self.decoder_end(x)

        if last_feat is None:
            last_feat = torch.zeros(feat.size())
            if feat.is_cuda:
                last_feat = last_feat.cuda()

        grid = F.affine_grid(theta, last_feat.size())
        if last_feat.is_cuda:
            grid = grid.cuda()

        last_feat = F.grid_sample(last_feat, grid)

        feat = feat + last_feat
        feat = self.decoder_feat(feat)
        x = self.decoder_pred(feat)

        return x, feat, state

    def calc_loss(self, preds, im):
        factor = {
            'msssim': 1,
            'mse'   : 1,
            'perceptual' : 0.05,
        }
        loss = {}
        loss['msssim']     = 1 - self.msssim_loss(preds, im)
        loss['mse']        = self.mse_loss(preds, im)
        return loss, factor
