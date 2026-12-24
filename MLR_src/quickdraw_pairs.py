from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset, DataLoader

class QuickdrawPairDataset(TorchDataset):

    def __init__(
        self,
        npy_path='/home/bwyble/data/quickdraw_npy/full_numpy_bitmap_all_objs.npy',
        pair_csv=None,
        class_names_path=None,
        retina_size=64,
        imgsize=28,
        colorize=True,
        scale=True,
        frequent_ratio=10, # ratio of frequent pairs to non-frequent pairs
        epoch_len=60000,
    ):
        super().__init__()

        self.retina_size = retina_size
        self.imgsize = imgsize
        self.colorize = colorize
        self.scale = scale
        self.frequent_ratio = frequent_ratio
        self.epoch_len = epoch_len

        repo_root = Path(__file__).resolve().parents[1]
        npy_path = '/home/bwyble/data/quickdraw_npy/full_numpy_bitmap_all_objs.npy'
        pair_csv = repo_root / 'quickdraw_config' / 'pairs.csv'
        class_names_path = repo_root / 'quickdraw_config' / 'class_names.txt'

        arr = np.load(npy_path)
        self.pixels = arr[:, :-1].reshape(-1, imgsize, imgsize).astype(np.uint8)
        self.labels_raw = arr[:, -1].astype(np.int64)

        unique_labels = np.unique(self.labels_raw) # Unique labels (All available items in Quickdraw)
        self.vocab = unique_labels

        # Create a mapping from each label to its indices in the dataset
        self.class_indices = {
            int(lbl): np.where(self.labels_raw == lbl)[0]
            for lbl in unique_labels
        }

        # Create a mapping from class names to their integer labels
        with open(class_names_path, 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f if line.strip()]
        self.name_to_label = {name: i for i, name in enumerate(class_names)}

        # Load frequent pairs
        pairs_df = pd.read_csv(pair_csv)

        # Build the list of frequent class pairs from pairs.csv using label IDs
        self.frequent_pairs = []
        for _, row in pairs_df.iterrows():
            a_name = str(row['item_A']).strip()
            b_name = str(row['item_B']).strip()

            a = self.name_to_label[a_name]
            b = self.name_to_label[b_name]
            self.frequent_pairs.append((a, b))

        self.frequent_set = set(self.frequent_pairs) # Create a set of frequent pairs for fast lookup

    def __len__(self):
        return self.epoch_len

    def _sample_pair_labels(self):
        p_freq = self.frequent_ratio / (self.frequent_ratio + 1)
        if np.random.rand() < p_freq:
            idx = np.random.randint(len(self.frequent_pairs))
            a, b = self.frequent_pairs[idx]
            is_frequent = 1
        else:
            while True:
                i, j = np.random.choice(len(self.vocab), size=2, replace=False)
                a = int(self.vocab[i])
                b = int(self.vocab[j])
                if (a, b) not in self.frequent_set and (b, a) not in self.frequent_set:
                    break
            is_frequent = 0
        return a, b, is_frequent

    def _sample_exemplar(self, label):
        idxs = self.class_indices[int(label)]
        idx = idxs[np.random.randint(len(idxs))]
        x = torch.from_numpy(self.pixels[idx]).float().div(255.0)
        x = x.unsqueeze(0).repeat(3, 1, 1)
        return x

    def _maybe_colorize(self, x):
        if not self.colorize:
            return x
        color = torch.rand(3, 1, 1)
        return x * color

    def _to_retina(self, x):
        if self.scale:
            s = np.random.uniform(0.60, 1.00)
            new_hw = max(12, min(self.imgsize, int(round(self.imgsize * s))))
            x = F.interpolate(
                x.unsqueeze(0),
                size=(new_hw, new_hw),
                mode='bilinear',
                align_corners=False,
            ).squeeze(0)

        h, w = x.shape[-2:]
        retina = torch.zeros(3, self.retina_size, self.retina_size, dtype=torch.float32)

        max_y = self.retina_size - h
        max_x = self.retina_size - w
        y = np.random.randint(0, max_y + 1)
        x0 = np.random.randint(0, max_x + 1)

        retina[:, y:y+h, x0:x0+w] = x
        return retina

    def __getitem__(self, idx):
        label_A, label_B, is_frequent = self._sample_pair_labels()

        img_A = self._sample_exemplar(label_A)
        img_B = self._sample_exemplar(label_B)

        img_A = self._maybe_colorize(img_A)
        img_B = self._maybe_colorize(img_B)

        img_A = self._to_retina(img_A)
        img_B = self._to_retina(img_B)

        pair_img = torch.cat([img_A, img_B], dim=2)

        return pair_img, label_A, label_B, is_frequent

    def get_loader(self, batch_size, num_workers=4, pin_memory=True, drop_last=True):
        kwargs = dict(
            batch_size=batch_size,
            shuffle=False,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        return DataLoader(self, **kwargs)
