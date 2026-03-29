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


if __name__ == '__main__':
    args = parse_args()
    base_config = OmegaConf.load(args.config)
    cli_config = OmegaConf.create(vars(args))
    config = OmegaConf.merge(base_config, cli_config)

    print(config)

    L.seed_everything(config.seed)

    device = torch.device(config.device)

    ##################################################################################
    # Load Dataset
    ##################################################################################
    print('[INFO] loading datasets...')

    # setup test dataset
    data_configs = config.datasets.test_dataset
    data_class = data_configs['type']
    data_configs.pop('type')
    data_configs.pop('name')
    test_dataset = eval(data_class)(**data_configs)

    # setup dataloaders
    # train_loader = DataLoader(train_dataset, batch_size=config.datasets.batch_size, shuffle=True, drop_last=True,
    #                           num_workers=config.datasets.num_worker, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, drop_last=False)

    ##################################################################################
    # Load Model
    ##################################################################################
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = FMNetModel(opt=config)

    ##################################################################################
    # Evaluation
    ##################################################################################
    model.eval()
    torch.cuda.empty_cache()
    metrics_result = model.validation(test_loader, None, update=False)
    print(metrics_result)
