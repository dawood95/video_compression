import torch
from PIL import Image
from pathlib import Path
from random import shuffle
from torch.utils import data
from torchvision import transforms as T

class DAVIS(data.Dataset):

    def __init__(self, root, seq_file, image_size=480):
        super().__init__()

        with open(seq_file) as seq_file:
            seqs = [i.strip() for i in seq_file.readlines()]

        self.data = []

        root = Path(root)
        for seq in seqs:
            img_path = root / 'JPEGImages/480p' / seq
            imgs     = list(img_path.glob('*.jpg'))
            imgs     = sorted(imgs)
            self.data.append(imgs)

        self.transform = T.Compose([
            T.Resize(image_size),
            T.CenterCrop(image_size),
            T.ToTensor()
        ])

    def shuffle(self):
        shuffle(self.data)

    def __getitem__(self, idx):
        video_idx, frame_idx = idx
        frames = self.data[video_idx]

        start = frame_idx == 0#>= len(frames)

        reverse = False
        while (frame_idx >= len(frames)):
            # Go in reverse if asking for more than what we have
            reverse = not reverse
            frame_idx -= len(frames)

        if reverse:
            frames = list(reversed(frames))

        img = frames[frame_idx]
        img = Image.open(img)
        img = self.transform(img)

        return img, torch.Tensor([start])

    def __len__(self):
        return len(self.data)

class BatchSampler(data.sampler.Sampler):

    def __init__(self, dataset, batch_size, shuffle=False):
        super().__init__(dataset)
        self.dataset    = dataset
        self.batch_size = batch_size
        self.shuffle    = shuffle

    def __iter__(self):
        if self.shuffle:
            self.dataset.shuffle()

        num_vids = len(self.dataset)
        for i in range(0, num_vids, self.batch_size):
            indices = []
            lengths = []
            for j in range(self.batch_size):
                if (i + j) >= num_vids: break
                indices.append(i+j)
                lengths.append(len(self.dataset.data[i + j]))
            max_len = max(lengths)
            for k in range(max_len):
                batch_idx = []
                for j in indices:
                    batch_idx.append([j, k])
                yield batch_idx

    def __len__(self):
        raise NotImplemented

