import os
import sys
import argparse
from omegaconf import OmegaConf

import torch
import numpy as np
import trimesh
import lightning as L
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

sys.path.append('smoothFM/pyFM')
from pyFM.spectral.nn_utils import knn_query
from pyFM.mesh import TriMesh
from pyFM.functional import FunctionalMapping
from pyFM.refine.zoomout import mesh_zoomout_refine_p2p

from micmatch.datasets.shape import *
from micmatch.evaluation.metrics import calculate_geodesic_error
from micmatch.utils.tensor_util import to_numpy
from micmatch.utils.geometry_util import get_all_operators, to_basis, from_basis, compute_hks_autoscale, \
    compute_wks_autoscale, data_augmentation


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

    for idx, batch in tqdm(enumerate(test_loader), total=len(test_dataset)):
        # print('[INFO] sample {} out of {}'.format(idx + 1, len(test_loader)))

        data_x, data_y = batch['first'], batch['second']

        verts_x, faces_x = data_x['verts'], data_x['faces']
        verts_y, faces_y = data_y['verts'], data_y['faces']

        mesh1 = TriMesh(verts_x.squeeze().numpy(), faces_x.squeeze().numpy(), area_normalize=True, center=True).process(intrinsic=True)
        mesh2 = TriMesh(verts_y.squeeze().numpy(), faces_y.squeeze().numpy(), area_normalize=True, center=True).process(intrinsic=True)

        _, mass, L, evals, evecs, __, ___ = get_all_operators(verts_x.cpu(), faces_x.cpu(), k=200,
                                                              cache_dir=cache_dir)
        wks_x = compute_wks_autoscale(evals, evecs, mass).squeeze()

        _, mass, L, evals, evecs, __, ___ = get_all_operators(verts_y.cpu(), faces_y.cpu(), k=200,
                                                              cache_dir=cache_dir)
        wks_y = compute_wks_autoscale(evals, evecs, mass).squeeze()

        # WKS initialisation
        p2p_21_wks = knn_query(wks_x, wks_y, k=1)  # (n2,) initialisation with 1-NN

        FM_12_wks_zo, p2p_21_wks_zo = mesh_zoomout_refine_p2p(p2p_21=p2p_21_wks, mesh1=mesh1, mesh2=mesh2, k_init=20,
                                                              nit=16, step=5, return_p2p=True, n_jobs=10, verbose=True)

        p2p = p2p_21_wks_zo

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

        # compute geodesic error
        geo_err = calculate_geodesic_error(dist_x, corr_x, corr_y, p2p, return_mean=False)

        geo_errors += [geo_err]

    geo_errors = np.concatenate(geo_errors)
    print('[INFO] avg geo-error:', np.mean(geo_errors), f'(STD: {np.std(geo_errors):.4f})')
