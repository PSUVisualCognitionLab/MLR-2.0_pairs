import sys
import time
import argparse
import os
import torch
from itertools import cycle

from MLR_src.mVAE import load_checkpoint, vae_builder, load_dimensions
from MLR_src.dataset_builder import Dataset
from MLR_src.quickdraw_pairs import QuickdrawPairDataset
from MLR_src.train_mVAE import train_mVAE
from MLR_src.label_network import train_labelnet
from MLR_src.train_classifiers import train_classifiers
from training_constants import training_datasets, training_components

parser = argparse.ArgumentParser(description="Training of MLR-2.0")
parser.add_argument("--load_prev", type=bool, default=False, help="Begin training from previous checkpoints") #cmd line parsing problem; any non-empty string is interpreted as True even if it's "False"
parser.add_argument("--cuda", type=bool, default=True, help="Cuda availability") # Same cmd line parsing problem
parser.add_argument("--cuda_device", type=int, default=1, help="Which cuda device to use") # Is there a reason default is second GPU?
parser.add_argument("--folder", type=str, default="test", help="Where to store checkpoints in checkpoints/")
parser.add_argument(
    "--components",
    nargs="+",
    type=str,
    default=["shape", "color", "retinal", "object", "skip_cropped", "cropped", "retinal_object", "cropped_object", "retinal_pair"],
    help="Which components to train",
)
parser.add_argument("--z_dim", type=int, default=12, help="Size of the mVAE latent dimension") # Assuming the same latent dimensions for object pairs too?
parser.add_argument("--train_list", nargs="+", type=str, default=["mVAE", "label_net", "SVM"], help="Which models to train") # Order of training is hardcoded later. Cannot change training order from cmd line
parser.add_argument("--wandb", type=bool, default=False, help="Track training with wandb") #cmd line parsing problem; any non-empty string is interpreted as True even if it's "False"
parser.add_argument("--checkpoint_name", type=str, default="mVAE_checkpoint.pth", help="file name of checkpoint .pth")
parser.add_argument("--start_ep", type=int, default=1, help="what epoch to resume training")
parser.add_argument("--end_ep", type=int, default=134, help="what epoch to train to")
parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers for pair dataset")

args = parser.parse_args()

folder_name = args.folder
checkpoint_folder_path = f"checkpoints/{folder_name}/"

# Have to run the project from root folder. Paths below are created relative to cwd
# Cannot create nested folder arg such as "--folder experiment/Test1" since code uses os.mkdir instead of os.makedirs
if not os.path.exists("training_samples/"):
    os.mkdir("training_samples/")

if not os.path.exists('checkpoints/'):
    os.mkdir('checkpoints/')

if not os.path.exists(checkpoint_folder_path):
    os.mkdir(checkpoint_folder_path)

if not os.path.exists(f'training_samples/{folder_name}/'):
    os.mkdir(f'training_samples/{folder_name}/')

if args.cuda is True:
    d = args.cuda_device # which cuda GPU?

load = args.load_prev # use a previous checkpoint?

print(f'Device: {d}')
print(f'Load: {load}')

if torch.cuda.is_available() and args.cuda:
    device = torch.device(f"cuda:{d}")
    torch.cuda.set_device(d)
    print("CUDA")
else:
    device = torch.device("cpu")
    print("CUDA not available")

# Is there a reason that the values below are not part of args?
bs = 100   #batch size for training the main VAE
SVM_bs = 20000  #batch size for training the svm classifiers
obj_latent_flag = True   #this flag determines whether the VAE has an obj latent space

if load is True:
    vae = load_checkpoint(f'{checkpoint_folder_path}{args.checkpoint_name}', d, obj_latent_flag)
    dimensions = load_dimensions(f'{checkpoint_folder_path}/{args.checkpoint_name}', d)
    print('checkpoint loaded')     

else:
    dimensions = [-1, -1, 128, args.z_dim]
    vae, dimensions = vae_builder(dimensions, obj_latent_flag)

dataloaders = {}
SVM_dataloaders = {}
weighted_components = []

def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch

# init dataloaders for mVAE and label training
for component in args.components:
    weight = training_components[component][1]
    weighted_components += [component] * weight

    for dataset in training_components[component][0]:
        dataset_name = dataset.split("-")[0]
        dataset_transforms = training_datasets[dataset]
        batch_size_this = bs // len(training_components[component][0])

        if dataset_transforms.get("pair", False):
            pair_dataset = QuickdrawPairDataset(
                npy_path=args.pair_npy_path,
                pair_csv=args.pair_csv,
                class_names_path=args.class_names_path,
                retina_size=64,
                colorize=dataset_transforms.get("colorize", True),
                scale=dataset_transforms.get("scale", True),
                frequent_ratio=5,
            )
            loader = pair_dataset.get_loader(
                batch_size=batch_size_this,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available() and args.cuda,
            )
        else:
            loader = Dataset(dataset_name, dataset_transforms).get_loader(batch_size_this)

        dataloaders[dataset] = infinite_loader(loader)

# init dataloaders for SVM training
for component in args.components:
    for dataset in training_components[component][0]:
        dataset_name = dataset.split("-")[0]
        dataset_transforms = training_datasets[dataset]
        SVM_dataloaders[dataset] = cycle(Dataset(dataset_name, dataset_transforms).get_loader(SVM_bs))

vae.to(device)

print(f"Training: {args.train_list}")
epoch_count = args.end_ep

if "mVAE" in args.train_list:
    print("Training: mVAE")
    train_mVAE(dataloaders, weighted_components, vae, epoch_count, folder_name, args.wandb, args.start_ep, dimensions)

if "label_net" in args.train_list:
    print("Training: label networks")
    train_labelnet(dataloaders, vae, 15, args.z_dim, folder_name)

if "SVM" in args.train_list:
    print("Training: classifiers")
    train_classifiers(SVM_dataloaders, vae, folder_name)