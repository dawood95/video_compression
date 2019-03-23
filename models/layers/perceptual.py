from torch import nn
from torch.nn import functional as F
from torchvision.models import vgg

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        feature_extractor = vgg.vgg19(pretrained=True).features
        self.layers = nn.ModuleList(
            feature_extractor[0:3],
            feature_extractor[3:8],
            feature_extractor[8:17],
            feature_extractor[17:26],
            feature_extractor[26:34]
        )
        for param in self.parameters():
            param.requires_grad=False

    def forward(self, x1, x2):
        # TODO : Try MSSSIM here ? or just SSIM
        loss = 0
        for l in self.layers:
            x1 = l(x1)
            x2 = l(x2)
            loss += F.mse_loss(x1, x2, reduction='mean')
        return loss
