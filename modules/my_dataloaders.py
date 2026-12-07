import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .my_datasets import IuxrayMultiImageDataset, MimiccxrSingleImageDataset


class R2DataLoader(DataLoader):
    def __init__(self, args, tokenizer, split, shuffle, generator=None, worker_init_fn=None):
        self.args = args
        self.dataset_name = args.dataset_name
        self.batch_size = args.batch_size
        self.shuffle = shuffle
        self.num_workers = args.num_workers
        self.tokenizer = tokenizer
        self.split = split
        # a horizontal flip swaps patient-left / right, which breaks the fixed AAPR priors
        self.hflip = not (getattr(args, 'no_hflip', False) or getattr(args, 'use_aapr', False))

        if self.dataset_name == 'iu_xray':
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            if split == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize(256),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(p=0.5 if self.hflip else 0.0),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])
            self.dataset = IuxrayMultiImageDataset(self.args, self.tokenizer, self.split, transform=self.transform)
        else:
            mean, std = (0.5056, 0.5056, 0.5056), (0.252, 0.252, 0.252)
            if split == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize(256),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(p=0.5 if self.hflip else 0.0),
                    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])
            self.dataset = MimiccxrSingleImageDataset(self.args, self.tokenizer, self.split, transform=self.transform)

        self.init_kwargs = {
            'dataset': self.dataset,
            'batch_size': self.batch_size,
            'shuffle': self.shuffle,
            'collate_fn': self.collate_fn,
            'num_workers': self.num_workers,
            'worker_init_fn': worker_init_fn,
            'generator': generator,
            'pin_memory': torch.cuda.is_available(),
            'drop_last': False,
        }
        super().__init__(**self.init_kwargs)

    @staticmethod
    def collate_fn(data):
        (image_id_batch, image_batch, report_ids_batch,
         report_masks_batch, seq_lengths_batch, report_texts_batch) = zip(*data)

        image_batch = torch.stack(image_batch, 0)
        max_seq_length = max(seq_lengths_batch)

        target_batch = np.zeros((len(report_ids_batch), max_seq_length), dtype=int)
        target_masks_batch = np.zeros((len(report_masks_batch), max_seq_length), dtype=int)
        for i, report_ids in enumerate(report_ids_batch):
            target_batch[i, :len(report_ids)] = report_ids
        for i, report_masks in enumerate(report_masks_batch):
            target_masks_batch[i, :len(report_masks)] = report_masks

        # report_texts_batch (raw report strings) is returned for later stages
        return (image_id_batch,
                image_batch,
                torch.LongTensor(target_batch),
                torch.FloatTensor(target_masks_batch),
                report_texts_batch)
