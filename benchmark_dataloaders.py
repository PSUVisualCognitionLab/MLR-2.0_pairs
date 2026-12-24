import argparse
import os
import time
import statistics
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset, DataLoader

from MLR_src.quickdraw_pairs import QuickdrawPairDataset


class QuickdrawPairDatasetOld(TorchDataset):
    """
    Benchmark-only approximation of the older pair loading idea:
    - build all frequent and infrequent pair lists up front
    - create a repeated index pool with frequent pairs repeated by ratio
    - shuffle that pool

    This is not wired into the repo; it exists only to provide a fair timing baseline.
    """

    def __init__(
        self,
        npy_path="/home/bwyble/data/quickdraw_npy/full_numpy_bitmap_all_objs.npy",
        pair_csv="quickdraw_config/pairs.csv",
        class_names_path="quickdraw_config/class_names.txt",
        retina_size=64,
        imgsize=28,
        colorize=True,
        scale=True,
        frequent_ratio=5,
    ):
        super().__init__()

        self.retina_size = retina_size
        self.imgsize = imgsize
        self.colorize = colorize
        self.scale = scale
        self.frequent_ratio = frequent_ratio

        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"Quickdraw .npy file not found: {npy_path}")
        if not os.path.exists(pair_csv):
            raise FileNotFoundError(f"pairs.csv not found: {pair_csv}")
        if not os.path.exists(class_names_path):
            raise FileNotFoundError(f"class_names.txt not found: {class_names_path}")

        arr = np.load(npy_path)
        self.pixels = arr[:, :-1].reshape(-1, imgsize, imgsize).astype(np.uint8)
        self.labels_raw = arr[:, -1].astype(np.int64)

        unique_labels = np.unique(self.labels_raw)
        self.class_indices = {
            int(lbl): np.where(self.labels_raw == lbl)[0]
            for lbl in unique_labels
        }

        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]
        self.name_to_label = {name: i for i, name in enumerate(class_names)}

        pairs_df = pd.read_csv(pair_csv)
        required_cols = {"item_A", "item_B"}
        if not required_cols.issubset(set(pairs_df.columns)):
            raise ValueError(
                f"{pair_csv} must contain columns {required_cols}, "
                f"but has {list(pairs_df.columns)}"
            )

        self.frequent_pairs = []
        for _, row in pairs_df.iterrows():
            a_name = str(row["item_A"]).strip()
            b_name = str(row["item_B"]).strip()

            if a_name not in self.name_to_label:
                raise ValueError(f"'{a_name}' in pairs.csv not found in {class_names_path}")
            if b_name not in self.name_to_label:
                raise ValueError(f"'{b_name}' in pairs.csv not found in {class_names_path}")

            a = self.name_to_label[a_name]
            b = self.name_to_label[b_name]
            self.frequent_pairs.append((a, b))

        if len(self.frequent_pairs) == 0:
            raise ValueError("No frequent pairs found in pairs.csv")

        self.frequent_set = set(self.frequent_pairs)

        vocab = set()
        for a, b in self.frequent_pairs:
            vocab.add(a)
            vocab.add(b)
        vocab = sorted(vocab)

        self.infrequent_pairs = []
        for a in vocab:
            for b in vocab:
                if a == b:
                    continue
                if (a, b) in self.frequent_set:
                    continue
                self.infrequent_pairs.append((a, b))

        self._index_pool = []
        for i in range(len(self.frequent_pairs)):
            self._index_pool.extend([("frequent", i)] * self.frequent_ratio)
        for i in range(len(self.infrequent_pairs)):
            self._index_pool.append(("infrequent", i))
        np.random.shuffle(self._index_pool)

    def __len__(self):
        return len(self._index_pool)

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
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        h, w = x.shape[-2:]
        retina = torch.zeros(3, self.retina_size, self.retina_size, dtype=torch.float32)
        max_y = self.retina_size - h
        max_x = self.retina_size - w
        y = np.random.randint(0, max_y + 1)
        x0 = np.random.randint(0, max_x + 1)
        retina[:, y:y + h, x0:x0 + w] = x
        return retina

    def __getitem__(self, index):
        pair_type, pair_idx = self._index_pool[index]

        if pair_type == "frequent":
            a, b = self.frequent_pairs[pair_idx]
            is_frequent = 1
        else:
            a, b = self.infrequent_pairs[pair_idx]
            is_frequent = 0

        img_a = self._to_retina(self._maybe_colorize(self._sample_exemplar(a)))
        img_b = self._to_retina(self._maybe_colorize(self._sample_exemplar(b)))
        pair_tensor = torch.cat([img_a, img_b], dim=2)
        meta = torch.tensor([a, b, is_frequent], dtype=torch.long)
        return pair_tensor, meta

    def get_loader(self, batch_size, num_workers=4, pin_memory=True, drop_last=True):
        kwargs = dict(
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        # if num_workers > 0:
        #     kwargs["persistent_workers"] = True
        #     kwargs["prefetch_factor"] = 2
        return DataLoader(self, **kwargs)


def make_single_quickdraw_loader(batch_size):
    """
    Optional baseline. Returns None if the repo's existing quickdraw loader
    cannot be built in the current environment.
    """
    try:
        from MLR_src.dataset_builder import Dataset
    except Exception as e:
        print(f"[single quickdraw baseline skipped] import failed: {e}")
        return None

    dataset_transforms = {
        "retina": True,
        "colorize": True,
        "rotate": False,
        "scale": True,
    }

    try:
        ds = Dataset("quickdraw", dataset_transforms)
        return ds.get_loader(batch_size)
    except Exception as e:
        print(f"[single quickdraw baseline skipped] loader build failed: {e}")
        return None


def extract_tensor(batch):
    """
    Recursively pull out the first torch.Tensor from a nested batch structure.
    Works for:
    - tensor
    - (tensor, meta)
    - [retina, crop, position, scale]
    - nested tuples/lists returned by older loaders
    """
    if torch.is_tensor(batch):
        return batch

    if isinstance(batch, (list, tuple)):
        for item in batch:
            out = extract_tensor(item)
            if out is not None:
                return out

    return None


def maybe_move_to_device(x, device):
    if device == "cpu":
        return x
    x = x.to(device, non_blocking=True)
    torch.cuda.synchronize()
    return x


def benchmark_loader(name, loader, batches, warmup, device="cpu"):
    if loader is None:
        return None

    it = iter(loader)

    def next_batch():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(loader)
            return next(it)

    t0 = time.perf_counter()
    batch = next_batch()
    x = extract_tensor(batch)
    if x is None:
        raise ValueError(f"Could not find a tensor in batch for loader: {name}")
    x = maybe_move_to_device(x, device)
    first_batch_sec = time.perf_counter() - t0
    shape = tuple(x.shape)

    for _ in range(warmup):
        batch = next_batch()
        x = extract_tensor(batch)
        if x is None:
            raise ValueError(f"Could not find a tensor in warmup batch for loader: {name}")
        x = maybe_move_to_device(x, device)

    times = []
    total_items = 0
    for _ in range(batches):
        t0 = time.perf_counter()
        batch = next_batch()
        x = extract_tensor(batch)
        if x is None:
            raise ValueError(f"Could not find a tensor in timed batch for loader: {name}")
        x = maybe_move_to_device(x, device)
        dt = time.perf_counter() - t0
        times.append(dt)
        total_items += x.shape[0]

    total_time = sum(times)

    return {
        "name": name,
        "shape": shape,
        "first_batch_sec": first_batch_sec,
        "mean_batch_sec": statistics.mean(times),
        "median_batch_sec": statistics.median(times),
        "std_batch_sec": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "batches_per_sec": batches / total_time,
        "items_per_sec": total_items / total_time,
    }

def print_result(r):
    if r is None:
        return
    print(f"\n=== {r['name']} ===")
    print(f"example shape      : {r['shape']}")
    print(f"first batch (sec)  : {r['first_batch_sec']:.6f}")
    print(f"mean batch (sec)   : {r['mean_batch_sec']:.6f}")
    print(f"median batch (sec) : {r['median_batch_sec']:.6f}")
    print(f"std batch (sec)    : {r['std_batch_sec']:.6f}")
    print(f"batches/sec        : {r['batches_per_sec']:.2f}")
    print(f"items/sec          : {r['items_per_sec']:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--pin_memory", action="store_true")

    parser.add_argument(
        "--npy_path",
        type=str,
        default="/home/bwyble/data/quickdraw_npy/full_numpy_bitmap_all_objs.npy",
        help="Absolute path to shared Quickdraw .npy file",
    )
    parser.add_argument(
        "--pair_csv",
        type=str,
        default="quickdraw_config/pairs.csv",
        help="Path to pairs.csv relative to repo root or absolute path",
    )
    parser.add_argument(
        "--class_names_path",
        type=str,
        default="quickdraw_config/class_names.txt",
        help="Path to class_names.txt relative to repo root or absolute path",
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    pin_memory = args.pin_memory or (args.device == "cuda")

    print("Using paths:")
    print(f"  npy_path         : {args.npy_path}")
    print(f"  pair_csv         : {args.pair_csv}")
    print(f"  class_names_path : {args.class_names_path}")

    t0 = time.perf_counter()
    old_ds = QuickdrawPairDatasetOld(
        npy_path=args.npy_path,
        pair_csv=args.pair_csv,
        class_names_path=args.class_names_path,
    )
    old_loader = old_ds.get_loader(
        args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    old_init = time.perf_counter() - t0

    t0 = time.perf_counter()
    new_ds = QuickdrawPairDataset(
        npy_path=args.npy_path,
        pair_csv=args.pair_csv,
        class_names_path=args.class_names_path,
    )
    new_loader = new_ds.get_loader(
        args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    new_init = time.perf_counter() - t0

    t0 = time.perf_counter()
    single_loader = make_single_quickdraw_loader(args.batch_size)
    single_init = time.perf_counter() - t0

    print(f"\nold pair init sec  : {old_init:.6f}")
    print(f"new pair init sec  : {new_init:.6f}")
    if single_loader is not None:
        print(f"single init sec    : {single_init:.6f}")
    else:
        print("single init sec    : skipped")

    old_res = benchmark_loader(
        "OLD pair loader (index pool)",
        old_loader,
        args.batches,
        args.warmup,
        args.device,
    )
    new_res = benchmark_loader(
        "NEW pair loader (probabilistic sampling)",
        new_loader,
        args.batches,
        args.warmup,
        args.device,
    )
    single_res = benchmark_loader(
        "Existing single quickdraw loader",
        single_loader,
        args.batches,
        args.warmup,
        args.device,
    )

    print_result(old_res)
    print_result(new_res)
    print_result(single_res)

    if old_res is not None and new_res is not None:
        speedup = old_res["mean_batch_sec"] / new_res["mean_batch_sec"]
        delta = (
            (old_res["mean_batch_sec"] - new_res["mean_batch_sec"])
            / old_res["mean_batch_sec"]
            * 100
        )
        print("\n=== Comparison ===")
        print(f"new vs old speedup : {speedup:.3f}x")
        print(f"batch time change  : {delta:.2f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()