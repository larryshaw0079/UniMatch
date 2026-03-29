import os
import re
import json
import numpy as np
import pandas as pd
import scipy.io as sio
from itertools import product
from glob import glob

import torch
from torch.utils.data import Dataset

from micmatch.utils.shape_util import read_shape
from micmatch.utils.geometry_util import get_operators


def sort_list(l):
    try:
        return list(sorted(l, key=lambda x: int(re.search(r'\d+(?=\.)', x).group())))
    except AttributeError:
        return sorted(l)


def sort_dirs(dirs):
    try:
        return list(sorted(dirs, key=lambda x: int(re.search(r'/(\d+)/', x).group(1))))
    except AttributeError:
        return sorted(dirs)


def get_spectral_ops(item, num_evecs, cache_dir=None):
    if not os.path.isdir(cache_dir):
        os.makedirs(cache_dir)
    _, mass, L, evals, evecs, _, _ = get_operators(item['verts'], item.get('faces'),
                                                   k=num_evecs,
                                                   cache_dir=cache_dir)
    evecs_trans = evecs.T * mass[None]
    item['evecs'] = evecs[:, :num_evecs]
    item['evecs_trans'] = evecs_trans[:num_evecs]
    item['evals'] = evals[:num_evecs]
    item['mass'] = mass
    item['L'] = L.to_dense()

    return item


class SingleShapeDataset(Dataset):
    def __init__(self,
                 data_root, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False, suffix='off', num_shots=None):
        """
        Single Shape Dataset

        Args:
            data_root (str): Data root.
            return_evecs (bool, optional): Indicate whether return eigenfunctions and eigenvalues. Default True.
            return_faces (bool, optional): Indicate whether return faces. Default True.
            num_evecs (int, optional): Number of eigenfunctions and eigenvalues to return. Default 120.
            return_corr (bool, optional): Indicate whether return the correspondences to reference shape. Default True.
            return_dist (bool, optional): Indicate whether return the geodesic distance of the shape. Default False.
        """
        # sanity check
        assert os.path.isdir(data_root), f'Invalid data root: {data_root}.'

        # initialize
        self.data_root = data_root
        self.return_faces = return_faces
        self.return_evecs = return_evecs
        self.return_corr = return_corr
        self.return_dist = return_dist
        self.return_features = return_features
        self.num_evecs = num_evecs

        self.suffix = suffix
        self.num_shots = num_shots

        self.off_files = []
        self.corr_files = [] if self.return_corr else None
        self.dist_files = [] if self.return_dist else None
        self.feature_files = [] if self.return_features else None

        self._init_data()

        # sanity check
        self._size = len(self.off_files)
        assert self._size != 0

        if self.return_dist:
            assert self._size == len(self.dist_files)

        if self.return_corr:
            assert self._size == len(self.corr_files)

        if self.return_features:
            assert self._size == len(self.feature_files), f'{self._size}, {len(self.feature_files)}'

        if num_shots is not None:
            pass

    def _init_data(self):
        # check the data path contains .off files
        off_path = os.path.join(self.data_root, 'off')
        assert os.path.isdir(off_path), f'Invalid path {off_path} not containing .off files'

        self.off_files = sort_list(glob(f'{off_path}/*.{self.suffix}'))

        # check the data path contains .vts files
        if self.return_corr:
            corr_path = os.path.join(self.data_root, 'corres')
            assert os.path.isdir(corr_path), f'Invalid path {corr_path} not containing .vts files'
            if 'SNIS' in self.data_root or 'TOSCA' in self.data_root or 'SHREC07' in self.data_root:
                self.corr_files = [os.path.join(corr_path, off_file.split('/')[-1].replace('.off', '.vts')) for off_file in self.off_files]
            else:
                self.corr_files = sort_list(glob(f'{corr_path}/*.vts'))

        # check the data path contains .mat files
        if self.return_dist:
            dist_path = os.path.join(self.data_root, 'dist')
            assert os.path.isdir(dist_path), f'Invalid path {dist_path} not containing .mat files'
            if 'SNIS' in self.data_root or 'TOSCA' in self.data_root or 'SHREC07' in self.data_root:
                self.dist_files = [os.path.join(dist_path, off_file.split('/')[-1].replace('.off', '.mat')) for off_file
                                   in self.off_files]
            else:
                self.dist_files = sort_list(glob(f'{dist_path}/*.mat'))

        if self.return_features:
            feature_path = os.path.join(self.data_root, 'features')
            assert os.path.isdir(feature_path), f'Invalid path {feature_path} not containing .pth files'

            self.feature_files = []
            for off_file in self.off_files:
                contained_files = os.listdir(os.path.join(feature_path, off_file.split('/')[-1].replace('.off', '')))
                self.feature_files.append(
                    [os.path.join(feature_path, off_file.split('/')[-1].replace('.off', ''), a_file) for a_file in
                     contained_files])
                # if 'SNIS' in self.data_root:
                #     contained_files = os.listdir(os.path.join(feature_path, off_file.split('/')[-1].replace('.off', '')))
                #     self.feature_files.append([os.path.join(feature_path, off_file.split('/')[-1].replace('.off', ''), a_file) for a_file in contained_files])
                # else:
                #     self.feature_files.append(list(os.listdir(os.path.join(feature_path, off_file.split('/')[-1].replace('.off', '')))))


    def __getitem__(self, index):
        item = dict()

        # get shape name
        off_file = self.off_files[index]
        basename = os.path.splitext(os.path.basename(off_file))[0]
        item['name'] = basename

        # get vertices and faces
        verts, faces = read_shape(off_file)
        item['verts'] = torch.from_numpy(verts).float()
        if self.return_faces:
            item['faces'] = torch.from_numpy(faces).long()

        # get eigenfunctions/eigenvalues
        if self.return_evecs:
            item = get_spectral_ops(item, num_evecs=self.num_evecs, cache_dir=os.path.join(self.data_root, 'diffusion'))

        # get geodesic distance matrix
        if self.return_dist:
            mat = sio.loadmat(self.dist_files[index])
            item['dist'] = torch.from_numpy(mat['dist']).float()

        # get correspondences
        if self.return_corr:
            corr = np.loadtxt(self.corr_files[index], dtype=np.int32) - 1  # minus 1 to start from 0
            item['corr'] = torch.from_numpy(corr).long()

        if self.return_features:
            include_files = self.feature_files[index]
            for feat_file in include_files:
                if 'part_id' in feat_file:
                    feature = torch.load(feat_file)
                    feature.requires_grad = False
                    item['part_id'] = feature.long()
                elif 'part_name' in feat_file:
                    item['part_name'] = json.load(open(feat_file, 'r'))
                else:
                    feature = torch.load(feat_file)
                    feature.requires_grad = False
                    item[os.path.basename(feat_file).split('.')[0]] = feature.float()

        return item

    def __len__(self):
        return self._size


class SingleFaustDataset(SingleShapeDataset):
    def __init__(self, data_root,
                 phase, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False, num_shots=None):
        super(SingleFaustDataset, self).__init__(data_root, return_faces,
                                                 return_evecs, num_evecs,
                                                 return_corr, return_dist, return_features, num_shots=num_shots)
        assert phase in ['train', 'test', 'full'], f'Invalid phase {phase}, only "train" or "test" or "full"'
        assert len(self) == 100, f'FAUST dataset should contain 100 human body shapes, but get {len(self)}.'
        if phase == 'train':
            if self.off_files:
                self.off_files = self.off_files[:80]
            if self.corr_files:
                self.corr_files = self.corr_files[:80]
            if self.dist_files:
                self.dist_files = self.dist_files[:80]
            if self.return_features:
                self.feature_files = self.feature_files[:80]
            self._size = 80
        elif phase == 'test':
            if self.off_files:
                self.off_files = self.off_files[80:]
            if self.corr_files:
                self.corr_files = self.corr_files[80:]
            if self.dist_files:
                self.dist_files = self.dist_files[80:]
            if self.return_features:
                self.feature_files = self.feature_files[80:]
            self._size = 20


class SingleScapeDataset(SingleShapeDataset):
    def __init__(self, data_root,
                 phase, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        super(SingleScapeDataset, self).__init__(data_root, return_faces,
                                                 return_evecs, num_evecs,
                                                 return_corr, return_dist, return_features)
        assert phase in ['train', 'test', 'full'], f'Invalid phase {phase}, only "train" or "test" or "full"'
        assert len(self) == 71, f'FAUST dataset should contain 71 human body shapes, but get {len(self)}.'
        if phase == 'train':
            if self.off_files:
                self.off_files = self.off_files[:51]
            if self.corr_files:
                self.corr_files = self.corr_files[:51]
            if self.dist_files:
                self.dist_files = self.dist_files[:51]
            if self.return_features:
                self.feature_files = self.feature_files[:51]
            self._size = 51
        elif phase == 'test':
            if self.off_files:
                self.off_files = self.off_files[51:]
            if self.corr_files:
                self.corr_files = self.corr_files[51:]
            if self.dist_files:
                self.dist_files = self.dist_files[51:]
            if self.return_features:
                self.feature_files = self.feature_files[51:]
            self._size = 20


class SingleShrec19Dataset(SingleShapeDataset):
    def __init__(self, data_root,
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_dist=False, return_features=False):
        super(SingleShrec19Dataset, self).__init__(data_root, return_faces, return_evecs, num_evecs, False, return_dist,
                                                   return_features)


class SingleSmalDataset(SingleShapeDataset):
    def __init__(self, data_root, phase='train', category=True,
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        self.phase = phase
        self.category = category
        super(SingleSmalDataset, self).__init__(data_root, return_faces, return_evecs, num_evecs,
                                                return_corr, return_dist, return_features)

    def _init_data(self):
        if self.category:
            txt_file = os.path.join(self.data_root, f'{self.phase}_cat.txt')
        else:
            txt_file = os.path.join(self.data_root, f'{self.phase}.txt')
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                self.off_files += [os.path.join(self.data_root, 'off', f'{line}.off')]
                if self.return_corr:
                    self.corr_files += [os.path.join(self.data_root, 'corres', f'{line}.vts')]
                if self.return_dist:
                    self.dist_files += [os.path.join(self.data_root, 'dist', f'{line}.mat')]
                if self.return_features:
                    feature_path = os.path.join(self.data_root, 'features')
                    include_files = os.listdir(os.path.join(feature_path, f'{line}'))
                    self.feature_files += [[os.path.join(feature_path, f'{line}', feat_file) for feat_file in include_files]]


class SingleDT4DDataset(SingleShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        self.phase = phase
        self.ignored_categories = ['pumpkinhulk']
        super(SingleDT4DDataset, self).__init__(data_root, return_faces,
                                                return_evecs, num_evecs,
                                                return_corr, return_dist, return_features)

    def _init_data(self):
        with open(os.path.join(self.data_root, f'{self.phase}.txt'), 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if line.split('/')[0] not in self.ignored_categories:
                    self.off_files += [os.path.join(self.data_root, 'off', f'{line}.off')]
                    if self.return_corr:
                        self.corr_files += [os.path.join(self.data_root, 'corres', f'{line}.vts')]
                    if self.return_dist:
                        self.dist_files += [os.path.join(self.data_root, 'dist', f'{line}.mat')]
                    if self.return_features:
                        feature_path = os.path.join(self.data_root, 'features', f'{line}')
                        assert os.path.isdir(feature_path), f'Invalid path {feature_path} not containing .pth files'

                        contained_files = os.listdir(feature_path)
                            
                        self.feature_files += [[os.path.join(feature_path, a_file) for a_file in contained_files]] # [os.path.join(self.data_root, 'rendering', f'{line}', 'feature.pth')]


class SingleShrec20Dataset(SingleShapeDataset):
    def __init__(self, data_root,
                 return_faces=True,
                 return_evecs=True, num_evecs=200, return_dist=True, return_features=False):
        super(SingleShrec20Dataset, self).__init__(data_root, return_faces,
                                                   return_evecs, num_evecs, False, return_dist, return_features,
                                                   suffix='obj')


class SingleTopKidsDataset(SingleShapeDataset):
    def __init__(self, data_root,
                 return_faces=True,
                 return_evecs=True, num_evecs=200, return_dist=False, return_features=False):
        super(SingleTopKidsDataset, self).__init__(data_root, return_faces,
                                                   return_evecs, num_evecs, False, return_dist, return_features)


class PairShapeDataset(Dataset):
    def __init__(self, dataset):
        """
        Pair Shape Dataset

        Args:
            dataset (SingleShapeDataset): single shape dataset
        """
        assert isinstance(dataset, SingleShapeDataset), f'Invalid input data type of dataset: {type(dataset)}'
        self.dataset = dataset
        self.combinations = list(product(range(len(dataset)), repeat=2))

    def __getitem__(self, index):
        # get index
        first_index, second_index = self.combinations[index]

        item = dict()
        item['first'] = self.dataset[first_index]
        item['second'] = self.dataset[second_index]

        return item

    def __len__(self):
        return len(self.combinations)


class PairDataset(PairShapeDataset):
    def __init__(self, data_root, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleShapeDataset(data_root, return_faces, return_evecs, num_evecs,
                                     return_corr, return_dist, return_features)
        super(PairDataset, self).__init__(dataset)


class PairFaustDataset(PairShapeDataset):
    def __init__(self, data_root,
                 phase, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False, num_shots=None):
        dataset = SingleFaustDataset(data_root, phase, return_faces,
                                     return_evecs, num_evecs,
                                     return_corr, return_dist, return_features, num_shots=num_shots)
        super(PairFaustDataset, self).__init__(dataset)


class PairScapeDataset(PairShapeDataset):
    def __init__(self, data_root,
                 phase, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleScapeDataset(data_root, phase, return_faces,
                                     return_evecs, num_evecs,
                                     return_corr, return_dist, return_features)
        super(PairScapeDataset, self).__init__(dataset)


class PairShrec19Dataset(Dataset):
    def __init__(self, data_root, phase='test',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_dist=False, return_features=False):
        assert phase in ['train', 'test'], f'Invalid phase: {phase}'
        self.dataset = SingleShrec19Dataset(data_root, return_faces, return_evecs, num_evecs, return_dist,
                                            return_features)
        self.phase = phase
        if phase == 'test':
            corr_path = os.path.join(data_root, 'corres')
            assert os.path.isdir(corr_path), f'Invalid path {corr_path} not containing .vts files'
            # ignore the shape 40, since it is a partial shape
            self.corr_files = list(filter(lambda x: '40' not in x, sort_list(glob(f'{corr_path}/*.map'))))
            self._size = len(self.corr_files)
        else:
            self.combinations = list(product(range(len(self.dataset)), repeat=2))
            self._size = len(self.combinations)

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if self.phase == 'train':
            # get index
            first_index, second_index = self.combinations[index]
        else:
            # extract pair index
            basename = os.path.basename(self.corr_files[index])
            indices = os.path.splitext(basename)[0].split('_')
            first_index = int(indices[0]) - 1
            second_index = int(indices[1]) - 1

        item = dict()
        item['first'] = self.dataset[first_index]
        item['second'] = self.dataset[second_index]

        if self.phase == 'test':
            corr = np.loadtxt(self.corr_files[index], dtype=np.int32) - 1  # minus 1 to start from 0
            item['first']['corr'] = torch.arange(0, len(corr)).long()
            item['second']['corr'] = torch.from_numpy(corr).long()
        return item


class PairSmalDataset(PairShapeDataset):
    def __init__(self, data_root, phase='train',
                 category=True, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleSmalDataset(data_root, phase, category, return_faces,
                                    return_evecs, num_evecs,
                                    return_corr, return_dist, return_features)
        super(PairSmalDataset, self).__init__(dataset=dataset)


class PairDT4DDataset(PairShapeDataset):
    def __init__(self, data_root, phase='train',
                 inter_class=False, return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleDT4DDataset(data_root, phase, return_faces,
                                    return_evecs, num_evecs,
                                    return_corr, return_dist, return_features)

        super(PairDT4DDataset, self).__init__(dataset=dataset)
        self.inter_class = inter_class
        self.combinations = []
        if self.inter_class:
            self.inter_cats = set()
            files = os.listdir(os.path.join(self.dataset.data_root, 'corres', 'cross_category_corres'))
            for file in files:
                cat1, cat2 = os.path.splitext(file)[0].split('_')
                self.inter_cats.add((cat1, cat2))
        for i in range(len(self.dataset)):
            for j in range(len(self.dataset)):
                # same category
                cat1, cat2 = self.dataset.off_files[i].split('/')[-2], self.dataset.off_files[j].split('/')[-2]
                if cat1 == cat2:
                    if not self.inter_class:
                        self.combinations.append((i, j))
                else:
                    if self.inter_class and (cat1, cat2) in self.inter_cats:
                        self.combinations.append((i, j))

    def __getitem__(self, index):
        # get index
        first_index, second_index = self.combinations[index]

        item = dict()
        item['first'] = self.dataset[first_index]
        item['second'] = self.dataset[second_index]
        if self.dataset.return_corr and self.inter_class:
            # read inter-class correspondence
            first_cat = self.dataset.off_files[first_index].split('/')[-2]
            second_cat = self.dataset.off_files[second_index].split('/')[-2]
            corr = np.loadtxt(os.path.join(self.dataset.data_root, 'corres', 'cross_category_corres',
                                           f'{first_cat}_{second_cat}.vts'), dtype=np.int32) - 1
            item['second']['corr'] = item['second']['corr'][corr]

        return item


class PairShrec20Dataset(Dataset):
    test_pairs = [
        ["giraffe_a", "giraffe_b"],
        ["elephant_a", "elephant_b"],
        ["camel_a", "giraffe_a"],
        ["giraffe_b", "camel_a"],
        ["cow", "bison"],
        ["dog", "leopard"],
        ["pig", "leopard"],
        ["leopard", "cow"],
        ["dog", "pig"],
        ["cow", "dog"],
        ["camel_a", "cow"],
        ["dog", "camel_a"],
        ["rhino", "cow"],
        ["pig", "elephant_a"],
        ["bison", "elephant_b"],
        ["rhino", "elephant_a"],
        ["cow", "elephant_a"],
        ["elephant_a", "giraffe_a"],
        ["cow", "giraffe_b"],
        ["dog", "giraffe_a"],
    ]

    def __init__(self, data_root, phase='train',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_dist=False, return_features=False):
        assert phase in ['train', 'test'], f'Invalid phase: {phase}'
        self.dataset = SingleShrec20Dataset(data_root, return_faces, return_evecs, num_evecs, return_dist,
                                            return_features)
        self.phase = phase

        if phase == 'test':
            corr_path = os.path.join(data_root, 'corres')
            assert os.path.isdir(corr_path), f'Invalid path {corr_path} not containing .vts files'
            self.corr_files = sort_list(glob(f'{corr_path}/*.mat'))
            self.combinations = self.test_pairs
            self._size = len(self.test_pairs)
        else:
            self.combinations = list(product(range(len(self.dataset)), repeat=2))
            self._size = len(self.combinations)

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if self.phase == 'train':
            # get index
            first_index, second_index = self.combinations[index]
        else:
            # extract pair index
            first_name = self.combinations[index][0]
            second_name = self.combinations[index][1]

            first_index = self.dataset.off_files.index(os.path.join(self.dataset.data_root, 'off', f"{first_name}.obj"))
            second_index = self.dataset.off_files.index(
                os.path.join(self.dataset.data_root, 'off', f"{second_name}.obj"))

        item = dict()
        item['first'] = self.dataset[first_index]
        item['second'] = self.dataset[second_index]

        if self.phase == 'test':
            # s = scipy.io.loadmat(f"{gt_path}/{filenames[idxs[0]]}.mat")
            # t = scipy.io.loadmat(f"{gt_path}/{filenames[idxs[1]]}.mat")
            # cp = np.intersect1d(s["points"], t["points"])
            # s_idx = np.where(np.isin(s["points"], cp))[0]
            # t_idx = np.where(np.isin(t["points"], cp))[0]
            # s = s["verts"][s_idx] - 1
            # t = t["verts"][t_idx] - 1
            # all_maps[idxs_string] = np.hstack([s, t])

            s = sio.loadmat(self.corr_files[first_index])
            t = sio.loadmat(self.corr_files[second_index])
            cp = np.intersect1d(s["points"], t["points"])
            s_idx = np.where(np.isin(s["points"], cp))[0]
            t_idx = np.where(np.isin(t["points"], cp))[0]
            s = s["verts"][s_idx] - 1
            t = t["verts"][t_idx] - 1

            # corr = np.loadtxt(self.corr_files[index], dtype=np.int32) - 1  # minus 1 to start from 0
            item['first']['corr'] = torch.from_numpy(s).squeeze().long()
            item['second']['corr'] = torch.from_numpy(t).squeeze().long()

        return item


class PairTopKidsDataset(Dataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_dist=False, return_features=False):
        assert phase in ['train', 'test'], f'Invalid phase: {phase}'
        self.dataset = SingleTopKidsDataset(data_root, return_faces, return_evecs, num_evecs, return_dist,
                                            return_features)
        self.phase = phase
        if phase == 'test':
            corr_path = os.path.join(data_root, 'corres')
            assert os.path.isdir(corr_path), f'Invalid path {corr_path} not containing .vts files'
            self.corr_files = sort_list(glob(f'{corr_path}/*.vts'))
            self._size = len(self.corr_files)
        else:
            self.combinations = list(product(range(len(self.dataset)), repeat=2))
            self._size = len(self.combinations)

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if self.phase == 'train':
            # get index
            first_index, second_index = self.combinations[index]
        else:
            # extract pair index
            first_index, second_index = 0, index + 1

        item = dict()
        item['first'] = self.dataset[first_index]
        item['second'] = self.dataset[second_index]

        if self.phase == 'test':
            corr = np.loadtxt(self.corr_files[index], dtype=np.int32) - 1  # minus 1 to start from 0
            item['first']['corr'] = torch.from_numpy(corr).long().squeeze()
            item['second']['corr'] = torch.arange(0, len(corr)).long().squeeze()

        return item


class SingleSNISDataset(SingleShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        self.phase = phase
        super(SingleSNISDataset, self).__init__(data_root, return_faces,
                                                return_evecs, num_evecs,
                                                return_corr, return_dist, return_features)

class PairSNISDataset(PairShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True, return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleSNISDataset(data_root, phase, return_faces,
                                    return_evecs, num_evecs,
                                    return_corr, return_dist, return_features)

        super(PairSNISDataset, self).__init__(dataset=dataset)


        filename_2_id = {file_name.split("/")[-1]: k for k, file_name in enumerate(dataset.off_files)}
        id_2_filename = {k: file_name.split("/")[-1] for k, file_name in enumerate(dataset.off_files)}

        df = pd.read_csv(os.path.join(data_root, 'shape_pairs.csv'))

        test_combinations = []
        for i_row in range(df.shape[0]):
            test_combinations.append((filename_2_id[df.loc[i_row, 'meshA']], filename_2_id[df.loc[i_row, 'meshB']]))
            test_combinations.append((filename_2_id[df.loc[i_row, 'meshB']], filename_2_id[df.loc[i_row, 'meshA']]))

        if phase == 'train':
            self.combinations = list(set(self.combinations) - set(test_combinations))
        elif phase == 'test':
            self.combinations = test_combinations


class SingleTOSCADataset(SingleShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        self.phase = phase
        super(SingleTOSCADataset, self).__init__(data_root, return_faces,
                                                return_evecs, num_evecs,
                                                return_corr, return_dist, return_features)

class PairTOSCADataset(PairShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True, return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleTOSCADataset(data_root, phase, return_faces,
                                    return_evecs, num_evecs,
                                    return_corr, return_dist, return_features)

        super(PairTOSCADataset, self).__init__(dataset=dataset)


        filename_2_id = {file_name.split("/")[-1]: k for k, file_name in enumerate(dataset.off_files)}
        id_2_filename = {k: file_name.split("/")[-1] for k, file_name in enumerate(dataset.off_files)}

        df = pd.read_csv(os.path.join(data_root, 'shape_pairs.csv'))

        test_combinations = []
        for i_row in range(df.shape[0]):
            test_combinations.append((filename_2_id[df.loc[i_row, 'meshA']], filename_2_id[df.loc[i_row, 'meshB']]))
            test_combinations.append((filename_2_id[df.loc[i_row, 'meshB']], filename_2_id[df.loc[i_row, 'meshA']]))

        if phase == 'train':
            self.combinations = list(set(self.combinations) - set(test_combinations))
        elif phase == 'test':
            self.combinations = test_combinations


class SingleSHREC07Dataset(SingleShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True,
                 return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        self.phase = phase
        super(SingleSHREC07Dataset, self).__init__(data_root, return_faces,
                                                return_evecs, num_evecs,
                                                return_corr, return_dist, return_features)

class PairSHREC07Dataset(PairShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True, return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleSHREC07Dataset(data_root, phase, return_faces,
                                    return_evecs, num_evecs,
                                    return_corr, return_dist, return_features)

        super(PairSHREC07Dataset, self).__init__(dataset=dataset)


        filename_2_id = {file_name.split("/")[-1]: k for k, file_name in enumerate(dataset.off_files)}
        id_2_filename = {k: file_name.split("/")[-1] for k, file_name in enumerate(dataset.off_files)}

        df = pd.read_csv(os.path.join(data_root, 'shape_pairs.csv'))

        test_combinations = []
        for i_row in range(df.shape[0]):
            test_combinations.append((filename_2_id[df.loc[i_row, 'meshA']], filename_2_id[df.loc[i_row, 'meshB']]))
            test_combinations.append((filename_2_id[df.loc[i_row, 'meshB']], filename_2_id[df.loc[i_row, 'meshA']]))

        if phase == 'train':
            self.combinations = list(set(self.combinations) - set(test_combinations))
        elif phase == 'test':
            self.combinations = test_combinations


class PairSHREC07WildDataset(PairShapeDataset):
    def __init__(self, data_root, phase='train',
                 return_faces=True, return_evecs=True, num_evecs=200,
                 return_corr=True, return_dist=False, return_features=False):
        dataset = SingleSHREC07Dataset(data_root, phase, return_faces,
                                    return_evecs, num_evecs,
                                    return_corr, return_dist, return_features)

        super(PairSHREC07WildDataset, self).__init__(dataset=dataset)

        filename_2_id = {file_name.split("/")[-1]: k for k, file_name in enumerate(dataset.off_files)}
        id_2_filename = {k: file_name.split("/")[-1] for k, file_name in enumerate(dataset.off_files)}

        df = pd.read_csv(os.path.join(data_root, 'shape_pairs.csv'))

        combinations = []
        for i_row in range(df.shape[0]):
            combinations.append((filename_2_id[df.loc[i_row, 'meshA']], filename_2_id[df.loc[i_row, 'meshB']]))
            combinations.append((filename_2_id[df.loc[i_row, 'meshB']], filename_2_id[df.loc[i_row, 'meshA']]))

        self.combinations = combinations

        # if phase == 'train':
        #     self.combinations = self.combinations
        # elif phase == 'test':
        #     self.combinations = self.combinations


if __name__ == '__main__':
    train_dataset = PairSNISDataset(data_root='../../data/matching/SNIS', phase='train')
    print(len(train_dataset))

    for item in train_dataset:
        print(item['first']['verts'].shape, item['first']['corr'].shape, item['first']['corr'])

    test_dataset = PairSNISDataset(data_root='../../data/matching/SNIS', phase='test')
    print(len(test_dataset))

    for item in test_dataset:
        print(item['first']['verts'].shape, item['first']['corr'].shape, item['first']['corr'])

    print(len(list(product(range(len(train_dataset.dataset)), repeat=2))))
