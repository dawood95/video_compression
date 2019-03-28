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
        self.lstm = ConvLSTMCell(in_feat, in_feat, 3, False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_feat, in_feat, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_feat),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_feat, out_feat, 1, bias=False),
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

        base = resnet.resnet18(pretrained=base_pretrained)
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
        self.encoder_lstm = ConvLSTMCell(512, C, 3, False)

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
            nn.Conv2d(C, C, 3, padding=1),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, 3, 1),
            nn.Sigmoid(),
        )

        self.mse_loss = nn.MSELoss(reduction='mean')
        self.msssim_loss = MSSSIM()
        self.perceptual_loss = PerceptualLoss()

    def forward(self, x, state):
        if state is None:
            state = [None]
            for i in range(len(self.decoder)):
                state.append(None)
        p = []
        for e in self.encoder:
            x = e(x)
            p.append(x)
        p.pop(-1)
        p.reverse()

        state[0] = self.encoder_lstm(x, state[0])
        x = state[0][0]
        #x = self.binarizer(x)
        #x = self.debinarizer(x)
        for i, d in enumerate(self.decoder):
            try:
                if i > 0: x = x + p[i-1]
            except:
                pass
            x, state[i+1] = d(x, state[i+1])
        x = self.decoder_end(x)
        return x, state

    def calc_loss(self, preds, im):
        factor = {
            'msssim': 1,
            'mse'   : 1,
            'perceptual' : 0.01,
        }
        loss = {}
        loss['msssim']     = -self.msssim_loss(preds, im)
        loss['mse']        = self.mse_loss(preds, im)
        loss['perceptual'] = self.perceptual_loss(preds, im)
        return loss, factor
