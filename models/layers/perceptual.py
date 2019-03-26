import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import vgg

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        feature_extractor = vgg.vgg16(pretrained=True).features
        for f in feature_extractor:
            if isinstance(f, nn.ReLU):
                f.inplace=False
        self.layers = nn.ModuleList([
            feature_extractor[0:3],
            feature_extractor[3:8],
            #feature_extractor[8:17],
            #feature_extractor[17:26],
            #feature_extractor[26:34]
        ])
        mean = torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)
        self.mse_loss = nn.MSELoss(reduction='mean')
        
    def forward(self, x1, x2):
        # TODO : Try MSSSIM here ? or just SSIM
        loss = []
        x1 = (x1 - self.mean) / self.std
        x2 = (x2 - self.mean) / self.std
        
        for l in self.layers:
            x1 = l(x1)
            x2 = l(x2)
            loss.append(F.mse_loss(x1, x2, reduction='mean'))
        return sum(loss)
