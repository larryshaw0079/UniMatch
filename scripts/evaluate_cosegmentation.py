import os

import trimesh
import yaml
import random
import argparse

import torch
import torch.nn.functional as F
import lightning as L
import networkx as nx
from torch.utils.data import DataLoader, RandomSampler
from pytorch3d.structures import Meshes
from pytorch3d.renderer import Textures
from tqdm.auto import tqdm
from sklearn.cluster import AgglomerativeClustering, KMeans
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors
from omegaconf import OmegaConf

from micmatch.datasets.shape import *
from micmatch.utils.tensor_util import to_numpy
from micmatch.evaluation.metrics import calculate_geodesic_error
from micmatch.models.fmnet import FMNetModel
from micmatch.utils.seg_util import run_first_clustering, run_co_segmentation
from micmatch.utils.vis_util import get_colored_mesh


def parse_args():
    # parse arguments
    parser = argparse.ArgumentParser('Preprocess .off files')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--num-sample', type=int, default=10)
    parser.add_argument('--num-cluster', type=int, default=8)
    parser.add_argument('--anchor', type=str)

    parser.add_argument('--export', action='store_true')
    parser.add_argument('--export-path', type=str)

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

    if config.export:
        assert config.export_path is not None
        if not os.path.exists(config.export_path):
            os.makedirs(config.export_path, exist_ok=True)
        export_path = config.export_path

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

    ##################################################################################
    # Load Model
    ##################################################################################
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = FMNetModel(opt=config)

    names = []
    features = []
    meshes = []

    if config.anchor is not None:
        for data in test_dataset:
            if data['first']['name'].startswith(config.anchor):
                with torch.no_grad():
                    feat_x, feat_y, verts_x, verts_y, faces_x, faces_y, p2p, Pyx, Cxy = model(data)

                names.append(data['first']['name'])
                features.append(feat_x.squeeze().cpu().numpy())
                meshes.append(
                    trimesh.Trimesh(vertices=verts_x.squeeze().cpu().numpy(), faces=faces_x.squeeze().cpu().numpy(),
                                    process=False))
                break
            if data['second']['name'].startswith(config.anchor):
                with torch.no_grad():
                    feat_x, feat_y, verts_x, verts_y, faces_x, faces_y, p2p, Pyx, Cxy = model(data)

                names.append(data['second']['name'])
                features.append(feat_y.squeeze().cpu().numpy())
                meshes.append(
                    trimesh.Trimesh(vertices=verts_y.squeeze().cpu().numpy(), faces=faces_y.squeeze().cpu().numpy(),
                                    process=False))
                break

    sample_indices = np.arange(len(test_dataset))
    np.random.shuffle(sample_indices)

    for i_sample in tqdm(sample_indices):
        idx = i_sample

        if len(names) >= config.num_sample:
            break

        data = test_dataset[idx]
        with torch.no_grad():
            feat_x, feat_y, verts_x, verts_y, faces_x, faces_y, p2p, Pyx, Cxy = model(data)

        feat_x = F.normalize(feat_x, dim=-1, p=2)
        feat_y = F.normalize(feat_y, dim=-1, p=2)

        if data['first']['name'] not in names:
            names.append(data['first']['name'])
            features.append(feat_x.squeeze().cpu().numpy())
            meshes.append(
                trimesh.Trimesh(vertices=verts_x.squeeze().cpu().numpy(), faces=faces_x.squeeze().cpu().numpy(),
                                process=False))

        if data['second']['name'] not in names and len(names) < config.num_sample:
            names.append(data['second']['name'])
            features.append(feat_y.squeeze().cpu().numpy())
            meshes.append(
                trimesh.Trimesh(vertices=verts_y.squeeze().cpu().numpy(), faces=faces_y.squeeze().cpu().numpy(),
                                process=False))

    labels = []

    anchor_labels = run_first_clustering(meshes[0], features[0], num_clusters=config.num_cluster)
    feat_init = np.zeros((config.num_cluster, features[0].shape[-1]))
    for i in range(config.num_cluster):
        feat_init[i] = features[0][anchor_labels == i].mean(axis=0)

    if config.export:
        res_mesh = get_colored_mesh(meshes[0].vertices, meshes[0].faces, anchor_labels)
        res_mesh.export(os.path.join(export_path, f'anchor_{names[0]}.ply'))
        print(f'[INFO] exported to ', os.path.join(export_path, f'anchor_{names[0]}.ply'))
    labels.append(anchor_labels)

    for i in tqdm(range(1, len(names))):
        res = run_co_segmentation(meshes[i], features[i], feat_init, num_clusters=config.num_cluster)
        labels.append(res)

        if config.export:
            res_mesh = get_colored_mesh(meshes[i].vertices, meshes[i].faces, res)
            res_mesh.export(os.path.join(export_path, f'{names[i]}.ply'))
            print(f'[INFO] exported to ', os.path.join(export_path, f'{names[i]}.ply'))
