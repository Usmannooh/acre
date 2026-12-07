import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """IU-Xray: two views per study. Corrupt and duplicate studies are dropped."""

    def __init__(self, args, tokenizer, split, transform=None):
        self.image_dir = args.image_dir
        self.ann_path = args.ann_path
        self.max_seq_length = args.max_seq_length
        self.split = split
        self.tokenizer = tokenizer
        self.transform = transform
        with open(self.ann_path, 'r') as f:
            self.ann = json.load(f)

        raw_examples = self.ann[self.split]
        self.examples = []
        seen_image_paths = set()

        for example in raw_examples:
            image_paths = example['image_path']
            valid = True
            for p in image_paths:
                try:
                    with Image.open(os.path.join(self.image_dir, p)) as img:
                        img.verify()
                except Exception:
                    valid = False
                    break
            if not valid:
                continue

            img_key = tuple(image_paths)
            if img_key in seen_image_paths:
                continue
            seen_image_paths.add(img_key)
            self.examples.append(example)

        if len(self.examples) == 0:
            self.examples = raw_examples

        for example in self.examples:
            example['ids'] = tokenizer(example['report'])[:self.max_seq_length]
            example['mask'] = [1] * len(example['ids'])

    def __len__(self):
        return len(self.examples)


class BaseMimicDataset(Dataset):
    """MIMIC-CXR: one image per study, loaded as is."""

    def __init__(self, args, tokenizer, split, transform=None):
        self.image_dir = args.image_dir
        self.ann_path = args.ann_path
        self.max_seq_length = args.max_seq_length
        self.split = split
        self.tokenizer = tokenizer
        self.transform = transform
        with open(self.ann_path, 'r') as f:
            self.ann = json.load(f)

        self.examples = self.ann[self.split]
        for example in self.examples:
            example['ids'] = tokenizer(example['report'])[:self.max_seq_length]
            example['mask'] = [1] * len(example['ids'])

    def __len__(self):
        return len(self.examples)


class IuxrayMultiImageDataset(BaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_path = example['image_path']

        image_1 = Image.open(os.path.join(self.image_dir, image_path[0])).convert('RGB')
        image_2 = Image.open(os.path.join(self.image_dir, image_path[1])).convert('RGB')
        if self.transform is not None:
            image_1 = self.transform(image_1)
            image_2 = self.transform(image_2)

        image = torch.stack((image_1, image_2), 0)
        report_ids = example['ids']
        report_masks = example['mask']
        return example['id'], image, report_ids, report_masks, len(report_ids), example['report']


class MimiccxrSingleImageDataset(BaseMimicDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image = Image.open(os.path.join(self.image_dir, example['image_path'][0])).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)

        report_ids = example['ids']
        report_masks = example['mask']
        return example['id'], image, report_ids, report_masks, len(report_ids), example['report']
