import yaml
import argparse

import torch
import lightning as L
from torch.utils.data import DataLoader, RandomSampler
from pytorch3d.structures import Meshes
from pytorch3d.renderer import Textures
from tqdm.auto import tqdm
from omegaconf import OmegaConf

from micmatch.datasets.shape import *
from micmatch.utils.tensor_util import to_numpy
from micmatch.evaluation.metrics import calculate_geodesic_error
from micmatch.models.fmnet import FMNetModel


def parse_args():
    # parse arguments
    parser = argparse.ArgumentParser('Preprocess .off files')
    parser.add_argument('--config', type=str, required=True)

    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=1234, help='random seed')

    args_parsed = parser.parse_args()

    return args_parsed


MESH_PATH_A = '../../data/matching/SHREC07/off/'


if __name__ == '__main__':
    args = parse_args()
    base_config = OmegaConf.load(args.config)
    cli_config = OmegaConf.create(vars(args))
    config = OmegaConf.merge(base_config, cli_config)

    print(config)

    L.seed_everything(config.seed)

    device = torch.device(config.device)

    ##################################################################################
    # Load Model
    ##################################################################################
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = FMNetModel(opt=config)

