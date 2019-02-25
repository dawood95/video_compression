import torch
import numpy as np

class Trainer:

    def __init__(self, data, model, D, optimizer, logger, cuda):

        self.train_loader = data[0]
        self.val_loader   = data[1]

        self.D      = D
        self.model  = model
        self.optim  = optimizer
        self.logger = logger
        self.cuda   = cuda

        self.epoch      = 0
        self.train_step = 0
        self.val_step   = 0

        self.best_loss = np.inf

    def run(self, num_epoch):
        for i in range(num_epoch):
            print("\nEPOCH #%d\n"%(self.epoch+1))

            with self.logger.comet.train():
                train_loss = self.train()

            with self.logger.comet.validate():
                val_loss   = self.val()

            self.logger.comet.log_multiple_metrics({
                'train': train_loss,
                'val'  : val_loss
            }, prefix='total_loss', step=(self.epoch+1))

            self.save(val_loss)
            self.epoch += 1

    def save(self, loss):
        if args.cuda: state_dict = self.model.module.state_dict()
        else: state_dict = self.model.state_dict()

        data = {
            'state_dict': state_dict,
            'optim'     : self.optim.state
        }

        if loss < self.best_loss:
            self.best_loss = loss
            self.logger.save('model_best_loss.weights', data)

        self.logger.save('model_%d.weights'%(self.epoch+1), data)

    def train(self):
        self.model.train()
        self.D.train()

        if self.cuda:
            img_loss = self.model.module.calc_loss
            dis_loss = self.D.module.calc_loss
        else:
            img_loss = self.model.calc_loss
            dis_loss = self.D.calc_loss

        num_steps  = 0
        total_loss = 0
        for img, end in self.train_loader:
            if self.cuda:
                img = img.cuda(non_blocking=True)

            pred = self.model(img)
            real = self.D(img)
            fake = self.D(pred)

            mse_loss = img_loss(pred, img)
            fea_loss, adv_loss = dis_loss(real, fake)

            adv_loss *= 0.10
            
            loss = mse_loss + fea_loss + adv_loss

            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

            mse_loss = mse_loss.item()
            fea_loss = fea_loss.item()
            adv_loss = adv_loss.item()
            loss = loss.item()

            self.logger.comet.log_metric("loss", loss, self.train_step)
            self.logger.comet.log_metric("mse", mse_loss, self.train_step)
            self.logger.comet.log_metric("fea", fea_loss, self.train_step)
            self.logger.comet.log_metric("adv", adv_loss, self.train_step)

            self.train_step += 1

            print("%d : mse=[%.2f] : feat=[%.2f] : adv=[%.2f] : total=[%.2f]"%(
                num_steps, mse_loss, fea_loss, adv_loss, loss))

            total_loss += loss
            num_steps  += 1

        total_loss /= num_steps

        print("%s : Total Loss=[%.3f]"(total_loss))

        return total_loss

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        if self.cuda:
            img_loss = self.model.module.calc_loss
        else:
            img_loss = self.model.calc_loss

        num_steps  = 0
        total_loss = 0
        for img, end in tqdm(self.val_loader):
            if self.cuda:
                img = img.cuda(non_blocking=True)

            pred = self.model(img)
            mse_loss = img_loss(pred, img)
            loss = mse_loss
            loss = loss.item()
            self.logger.comet.log_metric("loss", loss, self.train_step)

            self.val_step += 1

            print("%d : total=[%.2f]"%(num_steps, loss))

            total_loss += loss
            num_steps  += 1

        total_loss /= num_steps

        print("Val : Total Loss=[%.3f]"(total_loss))

        return total_loss

