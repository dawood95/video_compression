import git
import os
import argparse

from utils import Logger

parser = argparse.ArgumentParser()
parser.add_argument('--data-root'   , type=str, required=True)
parser.add_argument('--log-root'    , type=str, default='~/Experiments/')
parser.add_argument('--image-size'  , type=int, default=512)
parser.add_argument('--pretrained'  , type=str, default='')
parser.add_argument('--batch-size'  , type=int, default=16)
parser.add_argument('--epoch'       , type=int, default=500)
parser.add_argument('--num-workers' , type=int, default=1)
parser.add_argument('--lr'          , type=float, default=1e-3)
parser.add_argument('--weight-decay', type=float, default=5e-4)
parser.add_argument('--amsgrad'     , action='store_true', default=False)
parser.add_argument('--lr-patience' , type=int, default=5)
parser.add_argument('--cuda'        , action='store_true', default=False)
parser.add_argument('--track'       , action='store_true', default=False)
parser.add_argument('--comment'     , type=str, default='')
args = parser.parse_args()

# Setup Logger
dirname   = os.path.dirname(os.path.realpath(__file__))
repo      = git.repo.Repo(dirname)

if args.track and repo.is_dirty():
    print("Commit before running trackable experiments")
    exit(-1)

commit_id = repo.commit().hexsha
logger    = Logger(args.log_root, 'video-compression', commit_id,
                   comment=args.comment, disabled=(not args.track))

# Setup Dataloader
