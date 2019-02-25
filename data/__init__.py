from torch.utils.data import DataLoader

def load_davis(data_root,
               train_file, val_file,
               image_size, batch_size,
               num_workers, cuda):

    from .davis import DAVIS, BatchSampler

    train_dataset = DAVIS(data_root, train_file, image_size)
    val_dataset   = DAVIS(data_root, val_file, image_size)

    train_loader  = DataLoader(
        train_dataset,
        batch_sampler = BatchSampler(train_dataset, batch_size, shuffle=True),
        pin_memory = cuda
    )

    val_loader  = DataLoader(
        val_dataset,
        batch_sampler = BatchSampler(val_dataset, batch_size, shuffle=True),
        pin_memory = cuda
    )

    return train_loader, val_loader
