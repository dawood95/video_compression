import torch
import matplotlib.pyplot as plt

from torch.optim.lr_scheduler import _LRScheduler
from tqdm import tqdm

class ExponentialLR(_LRScheduler):

    def __init__(self, optimizer, end_lr, num_iter, last_epoch=-1):
        self.end_lr = end_lr
        self.num_iter = num_iter
        super(ExponentialLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        curr_iter = self.last_epoch + 1
        r = curr_iter / self.num_iter
        return [base_lr * (self.end_lr / base_lr) ** r for base_lr in self.base_lrs]


class LR_Finder:

    def __init__(self, data, model, optim, seq_len=10, cuda=False, name='model'):

        self.loader  = data[0]
        self.model   = model
        self.module  = model.module if cuda else model
        self.optim   = optim
        self.sched   = ExponentialLR(optim, 1, 100)
        self.seq_len = seq_len
        self.cuda    = cuda
        self.name    = name

    def run(self):
        lr = []
        losses = {
            'total' : []
        }

        self.model.train()
        for param in self.module.perceptual_loss.parameters():
            param.requires_grad=False
        calc_loss = self.module.calc_loss

        state = None
        total_loss = {}
        num_steps = 0
        for img, end in tqdm(self.loader):
            if self.cuda:
                img = img.cuda(non_blocking=True)

            if torch.all(end.byte()).item() == 1:
                state = None

            pred, state = self.model(img, state)
            loss, factor = calc_loss(pred, img)
            for k in loss:
                if k not in total_loss: total_loss[k] = 0
                total_loss[k] += loss[k]

            if (num_steps+1) % self.seq_len == 0:
                self.sched.step()
                lr.append(self.sched.get_lr()[0])

                loss = 0
                for k in total_loss:
                    loss += total_loss[k]
                    if k not in losses: losses[k] = []
                    losses[k].append(total_loss[k].item() / self.seq_len)

                self.optim.zero_grad()
                loss.backward()
                self.optim.step()

                loss = loss.item()
                losses['total'].append(loss / self.seq_len)

                total_loss = {}
                for i in range(len(state)):
                    h, c = state[i]
                    state[i] = h.detach(), c.detach()

            num_steps +=1

        for k in losses:
            plt.figure()
            plt.plot(lr, losses[k])
            plt.xlabel("Learning rate")
            plt.xscale("log")
            plt.ylabel("%s Loss"%k)
            plt.savefig("%s_%s"%(self.name, k))
