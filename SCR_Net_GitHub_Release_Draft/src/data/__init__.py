from torch.utils.data import DataLoader

from .dataset import InpaintingData


def sample_data(loader):
    while True:
        for batch in loader:
            yield batch


def create_loader(args):
    dataset = InpaintingData(args)
    per_gpu_batch = max(1, args.batch_size // args.world_size)
    data_loader = DataLoader(
        dataset,
        batch_size=per_gpu_batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    return sample_data(data_loader)
