import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import vgg

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        base = vgg.vgg19_bn(pretrained=True)

        self.features = nn.ModuleList([])
        self.features.append(base.features[0:6])
        self.features.append(base.features[6:13])
        self.features.append(base.features[13:26])
        self.features.append(base.features[26:39])
        self.features.append(base.features[39:])

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        output = []
        for f in self.features:
            x = f(x)
            output.append(x)

        x = self.pool(x)
        x = x.squeeze(-1).squeeze(-1)
        x = self.classifier(x)

        return x, output

    @staticmethod
    def calc_loss(real, fake):
        real_prob, real_feat = real
        fake_prob, fake_feat = fake

        feat_loss = 0
        for ff, rf in zip(fake_feat, real_feat):
            feat_loss += ((ff - rf) ** 2).mean()

        real_gt = torch.ones((real_prob.shape[0])).long()
        fake_gt = torch.zeros((real_prob.shape[0])).long()
        if real_prob.is_cuda:
            real_gt = real_gt.cuda()
            fake_gt = fake_gt.cuda()
            
        real_loss = F.cross_entropy(real_prob, real_gt)
        fake_loss = F.cross_entropy(fake_prob, fake_gt)

        return feat_loss, real_loss+fake_loss
