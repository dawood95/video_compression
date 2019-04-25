import git
import os
import argparse
import comet_ml
import torch

from torch.optim import lr_scheduler, Adam
from adabound import AdaBound

from data   import load_davis as load_data
from models import Baseline as Model
from models.layers.perceptual import PerceptualLoss
from utils  import Trainer, Logger, LR_Finder

parser = argparse.ArgumentParser()
parser.add_argument('--data-root'   , type=str, required=True)
parser.add_argument('--train-file'  , type=str, required=True)
parser.add_argument('--val-file'    , type=str, required=True)
parser.add_argument('--seq-len'     , type=int, default=10)
parser.add_argument('--log-root'    , type=str, default='~/Experiments/')
parser.add_argument('--image-size'  , type=int, default=512)
parser.add_argument('--pretrained'  , type=str, default='')
parser.add_argument('--batch-size'  , type=int, default=16)
parser.add_argument('--epoch'       , type=int, default=500)
parser.add_argument('--num-workers' , type=int, default=1)
parser.add_argument('--lr'          , type=float, default=1e-3)
parser.add_argument('--weight-decay', type=float, default=5e-4)
parser.add_argument('--lr-patience' , type=int, default=150)
parser.add_argument('--cuda'        , action='store_true', default=False)
parser.add_argument('--find-lr'     , action='store_true', default=False)
parser.add_argument('--track'       , action='store_true', default=False)
parser.add_argument('--comment'     , type=str, default='')
args = parser.parse_args()

torch.manual_seed(0)
if args.cuda:
    torch.cuda.manual_seed(0)
    torch.backends.cudnn.benchmark = True#args.track

# Setup Dataloader
data = load_data(
    args.data_root, args.train_file, args.val_file,
    args.image_size, args.batch_size,
    args.num_workers, args.cuda
)

# Setup Model
model = Model()
perceptual_loss = PerceptualLoss()
discriminator = None

if args.pretrained:
    model.load_state_dict(
        torch.load(args.pretrained, map_location='cpu'),
        strict=False
    )

if args.cuda:
    model = model.cuda()    
    model = torch.nn.DataParallel(model)

    perceptual_loss = perceptual_loss.cuda()
    perceptual_loss = torch.nn.DataParallel(perceptual_loss)

# Setup Optimizer
model_optimizer = Adam(
    model.parameters(),
    lr=args.lr,
    #final_lr=0.1,
    weight_decay=args.weight_decay
)

# Setup Logger
dirname   = os.path.dirname(os.path.realpath(__file__))
repo      = git.repo.Repo(dirname)

if args.find_lr:
    lr_finder = LR_Finder(
        data, model, model_optimizer,
        args.seq_len, args.cuda, name='model'
    )
    lr_finder.run()
    exit(0)

if args.track and repo.is_dirty():
    print("Commit before running trackable experiments")
    exit(-1)

commit_id = repo.commit().hexsha
logger    = Logger(
    args.log_root, 'video-compression',
    commit_id, comment=args.comment,
    disabled=(not args.track)
)

scheduler = lr_scheduler.StepLR(
    model_optimizer, args.lr_patience, gamma=0.5
)

# Setup and start Trainer
trainer = Trainer(
    data, model, perceptual_loss,
    scheduler, model_optimizer,
    logger, args.seq_len, args.cuda
)

trainer.run(args.epoch)
