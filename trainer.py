import torch
import numpy as np
from torch import nn

class Trainer:

    def __init__(self, data, model, D, scheduler, optimizer, logger, seq_len=10, cuda=False):

        self.train_loader = data[0]
        self.val_loader   = data[1]

        self.D      = D
        self.D_module = D.module if cuda else D
        self.model  = model
        self.module = model.module if cuda else model
        self.sched  = scheduler
        self.optim  = optimizer
        self.logger = logger
        self.cuda   = cuda
        self.seq_len = seq_len

        self.epoch      = 0
        self.train_step = 0
        self.val_step   = 0

        self.best_loss = np.inf

    def run(self, num_epoch):
        for i in range(num_epoch):
            self.sched.step()

            print("\nEPOCH #%d\n"%(self.epoch+1))

            with self.logger.comet.train():
                train_loss = self.train()

            with self.logger.comet.validate():
                val_loss   = self.validate()

            self.logger.comet.log_multiple_metrics({
                'train': train_loss,
                'val'  : val_loss
            }, prefix='total_loss', step=(self.epoch+1))

            self.save(val_loss)
            self.epoch += 1

    def save(self, loss):
        data = {
            'state_dict': self.module.state_dict(),
            'optim'     : self.optim.state
        }

        if loss < self.best_loss:
            self.best_loss = loss
            self.logger.save('model_best_loss.weights', data)

        self.logger.save('model_%d.weights'%(self.epoch+1), data)

    def train(self):
        self.model.train()
        #self.D.train()

        #for module in self.model.modules():
        #    if isinstance(module, nn.BatchNorm2d):
        #        module.eval()
        #        module.weight.requires_grad = False
        #        module.bias.requires_grad   = False

        state = None

        img_loss = self.module.calc_loss
        #dis_loss = self.D_module.calc_loss

        num_steps  = 0
        total_loss = 0

        loss = 0
        for img, end in self.train_loader:
            if self.cuda:
                img = img.cuda(non_blocking=True)

            if torch.all(end.byte()).item() == 1:
                state = None

            pred, state = self.model(img, state)
            #real = self.D(img)
            #fake = self.D(pred)

            mse_loss = img_loss(pred, img)
            loss += mse_loss
            #fea_loss, adv_loss = dis_loss(real, fake)
            #adv_loss *= 0.10
            #loss += fea_loss + adv_loss

            mse_loss = mse_loss.item()
            #fea_loss = fea_loss.item()
            #adv_loss = adv_loss.item()
            self.logger.comet.log_metric("mse", mse_loss, self.train_step)
            #self.logger.comet.log_metric("fea", fea_loss, self.train_step)
            #self.logger.comet.log_metric("adv", adv_loss, self.train_step)
            #self.logger.comet.log_metric("total",
            #                             mse_loss + fea_loss + adv_loss,
            #                             self.train_step)
            print("Train %d : mse=[%.5f]"%(num_steps, mse_loss))
            #print("%d : mse=[%.5f] : feat=[%.5f] : adv=[%.5f] : total=[%.5f]"%(
            #num_steps, mse_loss, fea_loss, adv_loss,
            #mse_loss+fea_loss+adv_loss))

            if (num_steps+1) % self.seq_len == 0:
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                loss = loss.item()
                total_loss += loss
                loss = 0
                for i in range(len(state)):
                    h, c = state[i]
                    state[i] = h.detach(), c.detach()

            self.train_step += 1
            num_steps  += 1

        total_loss /= num_steps

        print("Train : Total Loss=[%.5f]"%(total_loss))

        return total_loss

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        #self.D.eval()
        state = None

        img_loss = self.module.calc_loss
        #dis_loss = self.D_module.calc_loss

        num_steps  = 0
        total_loss = 0
        for img, end in self.val_loader:
            if self.cuda:
                img = img.cuda(non_blocking=True)

            if torch.all(end.byte()).item() == 1:
                state = None

            pred, state = self.model(img, state)
            #real = self.D(img)
            #fake = self.D(pred)

            mse_loss = img_loss(pred, img)
            #fea_loss, adv_loss = dis_loss(real, fake)
            #adv_loss *= 0.10

            loss = mse_loss #+ fea_loss + adv_loss

            mse_loss = mse_loss.item()
            #fea_loss = fea_loss.item()
            #adv_loss = adv_loss.item()
            loss = loss.item()
            #self.logger.comet.log_metric("mse", mse_loss, self.train_step)
            #self.logger.comet.log_metric("fea", fea_loss, self.train_step)
            #self.logger.comet.log_metric("adv", adv_loss, self.train_step)
            self.logger.comet.log_metric("loss", loss, self.train_step)
            print("Val %d : mse=[%.5f]"%(num_steps, mse_loss))
            #print("%d : mse=[%.5f] : feat=[%.5f] : adv=[%.5f] : loss=[%.5f]"%(
            #    num_steps, mse_loss, fea_loss, adv_loss, loss))

            total_loss += loss
            self.val_step += 1
            num_steps  += 1

        total_loss /= num_steps

        print("Val : Total Loss=[%.5f]"%(total_loss))

        return total_loss
