import yaml
import argparse

import torch
import lightning as L
from torch.utils.data import DataLoader, RandomSampler
from pytorch3d.structures import Meshes
from pytorch3d.renderer import Textures
from rich import print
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

    if 'train_dataset' not in config.datasets:
        train_dataset = None
        dataset_names = []
        for k, v in config.datasets.items():
            if k.startswith('train'):
                data_configs = v
                data_class = data_configs['type']
                data_name = data_configs['name']
                dataset_names.append(data_name)
                data_configs.pop('type')
                data_configs.pop('name')
                if train_dataset is None:
                    train_dataset = eval(data_class)(**data_configs)
                else:
                    train_dataset += eval(data_class)(**data_configs)

        print('[INFO] used multiple training datasets:', dataset_names)
    else:
        data_configs = config.datasets.train_dataset
        data_class = data_configs['type']
        data_name = data_configs['name']
        data_configs.pop('type')
        data_configs.pop('name')
        train_dataset = eval(data_class)(**data_configs)

        print('[INFO] used training dataset:', data_name)

    # setup test dataset
    data_configs = config.datasets.test_dataset
    data_class = data_configs['type']
    data_configs.pop('type')
    data_configs.pop('name')
    test_dataset = eval(data_class)(**data_configs)

    if config.name == 'snis':
        random_sampler = RandomSampler(train_dataset, num_samples=len(train_dataset) // 10)
        train_loader = DataLoader(train_dataset, batch_size=config.datasets.batch_size, sampler=random_sampler,
                              drop_last=True, num_workers=config.datasets.num_worker)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.datasets.batch_size, shuffle=True, drop_last=True,
                              num_workers=config.datasets.num_worker)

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
    # Training
    ##################################################################################
    epochs = config.train.total_epochs

    model.train()

    for epoch in range(epochs):
        loss_record = {}

        model.curr_epoch += 1

        with tqdm(train_loader) as t:
            t.set_description(f'Epoch [{epoch + 1}/{epochs}]')

            for data in t:
                model.curr_iter += 1

                # process data and forward pass
                model.feed_data(data)
                # backward pass
                losses = model.optimize_parameters()
                # update model per iteration
                model.update_model_per_iteration()

                for k, v in losses.items():
                    if k not in loss_record:
                        loss_record[k] = [v]
                    else:
                        loss_record[k].append(v)

                t.set_postfix({k: np.mean(v) for k, v in loss_record.items()})

        # update model per epoch
        model.update_model_per_epoch()

        if (epoch + 1) % config.val.val_freq == 0:
            torch.cuda.empty_cache()
            metrics_result = model.validation(test_loader, None)

            model.save_model(net_only=False, best=False, ext=metrics_result)

        # end of epoch

    model.save_model(net_only=False, best=False)

    ##################################################################################
    # Evaluation
    ##################################################################################
    torch.cuda.empty_cache()
    metrics_result = model.validation(test_loader, None, update=False)
    print(metrics_result)
