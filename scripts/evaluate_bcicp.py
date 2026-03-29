import os
import sys
import argparse
from omegaconf import OmegaConf

import torch
import numpy as np
import scipy.io as sio
import trimesh
import lightning as L
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from micmatch.datasets.shape import *
from micmatch.evaluation.metrics import calculate_geodesic_error
from micmatch.utils.tensor_util import to_numpy
from micmatch.utils.geometry_util import get_all_operators, to_basis, from_basis, compute_hks_autoscale, \
    compute_wks_autoscale, data_augmentation


def parse_args():
    # parse arguments
    parser = argparse.ArgumentParser('Preprocess .off files')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--res-dir', type=str, required=True)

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

    cache_dir = config.networks.feature_extractor.cache_dir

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
    # Evaluation
    ##################################################################################

    # geodesic errors
    geo_errors = []

    res_dir = args.res_dir

    for idx, batch in tqdm(enumerate(test_loader), total=len(test_dataset)):
        # print('[INFO] sample {} out of {}'.format(idx + 1, len(test_loader)))

        data_x, data_y = batch['first'], batch['second']

        name_x = data_x['name'][0]
        name_y = data_y['name'][0]

        res_path = os.path.join(res_dir, f'{name_x}_{name_y}.mat')

        if os.path.exists(res_path):
            res_mat = sio.loadmat(res_path)
            p2p = res_mat['T21'].squeeze()
        else:
            res_path = os.path.join(res_dir, f'{name_y}_{name_x}.mat')
            assert os.path.exists(res_path)
            res_mat = sio.loadmat(res_path)
            p2p = res_mat['T12'].squeeze()

        # get geodesic distance matrix
        if 'dist' in data_x:
            dist_x = data_x['dist']
        else:
            dist_x = torch.cdist(data_x['verts'], data_x['verts'])

        # get gt correspondence
        corr_x = data_x['corr']
        corr_y = data_y['corr']

        # convert torch.Tensor to numpy.ndarray
        dist_x = to_numpy(dist_x)
        corr_x = to_numpy(corr_x)
        corr_y = to_numpy(corr_y)

        # print(dist_x.shape, corr_x.shape, corr_y.shape, p2p.shape)

        # compute geodesic error
        geo_err = calculate_geodesic_error(dist_x, corr_x, corr_y, p2p, return_mean=False)

        geo_errors += [geo_err]

    geo_errors = np.concatenate(geo_errors)
    print('[INFO] avg geo-error:', np.mean(geo_errors), f'(STD: {np.std(geo_errors):.4f})')