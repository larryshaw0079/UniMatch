import os
import shutil
from typing import Callable

import torch
import numpy as np
from matplotlib import pyplot as plt
from tqdm.auto import tqdm

from micmatch.utils.tensor_util import to_numpy
from .metrics import calculate_geodesic_error


def evaluate_geo_errors(val_loader, model_callback: Callable, visualize: bool = True):
    """Validation function.

    Args:
        val_loader (torch.utils.data.DataLoader): Validation dataloader.
        tb_logger (tensorboard logger): Tensorboard logger.
        update (bool): update best metric and best model. Default True
    """
    eval()

    # save results
    metrics_result = {}

    # geodesic errors
    geo_errors = []

    # one iteration
    pbar = tqdm(val_loader)
    for index, data in enumerate(pbar):
        p2p, Pyx, Cxy = model_callback(data)
        p2p, Pyx, Cxy = to_numpy(p2p), to_numpy(Pyx), to_numpy(Cxy)

        data_x, data_y = data['first'], data['second']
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
        geo_err = self.metrics['geo_error'](dist_x, corr_x, corr_y, p2p, return_mean=False)

        # show result
        pbar.set_description(f'geo error: {geo_err.mean():.4f}')

        geo_errors += [geo_err]

        # visualize results
        if visualize:
            data_x, data_y = data['first'], data['second']
            verts_x, verts_y = to_numpy(data_x['verts']), to_numpy(data_y['verts'])
            name_x, name_y = data['first']['name'][0], data['second']['name'][0]
            if 'faces' in data_x:
                if os.path.isfile('figures/texture.png'):
                    shutil.copy('figures/texture.png',
                                os.path.join(self.opt['path']['visualization'], 'texture.png'))
                faces_x, faces_y = to_numpy(data_x['faces']), to_numpy(data_y['faces'])
                file_x = os.path.join(self.opt['path']['visualization'], f'{name_x}.obj')
                file_y = os.path.join(self.opt['path']['visualization'], f'{name_x}-{name_y}.obj')
                write_obj_pair(file_x, file_y, verts_x, faces_x, verts_y, faces_y, Pyx, 'texture.png')
            else:
                file_x = os.path.join(self.opt['path']['visualization'], f'{name_x}.ply')
                file_y = os.path.join(self.opt['path']['visualization'], f'{name_y}-{name_x}.ply')
                write_point_cloud_pair(file_x, file_y, verts_x, verts_y, p2p)

            # save functional map and point-wise correspondences
            save_dict = {'Cxy': Cxy, 'p2p': p2p + 1}  # plus one for MATLAB
            sio.savemat(os.path.join(self.opt['path']['visualization'], f'{name_x}-{name_y}.mat'), save_dict)

    logger = get_root_logger()
    logger.info(f'Avg time: {timer.get_avg_time():.4f}')

    if len(geo_errors) != 0:
        geo_errors = np.concatenate(geo_errors)
        avg_geo_error = geo_errors.mean()
        metrics_result['avg_error'] = avg_geo_error

        auc, fig, pcks = self.metrics['plot_pck'](geo_errors)
        metrics_result['auc'] = auc

        # save image
        plt.savefig(os.path.join(self.opt['path']['visualization'], 'pck.png'))
        # save pcks
        np.save(os.path.join(self.opt['path']['visualization'], 'pck.npy'), pcks)

        # display results
        logger = get_root_logger()
        logger.info(f'Val auc: {auc:.4f}')
        logger.info(f'Val avg error: {avg_geo_error:.4f}')

        # update best model state dict
        if update and (self.best_metric is None or (metrics_result['avg_error'] < self.best_metric)):
            self.best_metric = metrics_result['avg_error']
            self.best_networks_state_dict = self._get_networks_state_dict()
            logger.info(f'Best model is updated, average geodesic error: {self.best_metric:.4f}')

    # train mode
    self.train()
