import warnings

import torch
import torch.nn.functional as F
import numpy as np

from micmatch.models.base import BaseModel
from micmatch.utils.tensor_util import to_device
from micmatch.utils.fmap_util import nn_query, fmap2pointmap


class FMNetModel(BaseModel):
    def __init__(self, opt):
        self.with_refine = opt.get('refine', -1)
        self.partial = opt.get('partial', False)
        self.non_isometric = opt.get('non-isometric', False)
        self.lang_emb = opt.get('lang_emb', 'fgclip')
        self.contrast_mode = opt.get('contrast_mode', 'rnc')

        self.opt = opt
        if self.with_refine > 0:
            opt.is_train = True
        super(FMNetModel, self).__init__(opt)

    def feed_data(self, data):
        # get data pair
        data_x, data_y = data['first'], data['second']

        verts_x, verts_y = data_x['verts'].to(self.device), data_y['verts'].to(self.device)
        faces_x, faces_y = data_x['faces'].to(self.device), data_y['faces'].to(self.device)
        sddino_x, sddino_y = data_x['sddino'].to(self.device), data_y['sddino'].to(self.device)
        part_feat_x, part_feat_y = data_x['part_feat'].to(self.device), data_y['part_feat'].to(self.device)

        # data_x, data_y = to_device(data_x, self.device), to_device(data_y, self.device)

        assert sddino_x.shape[-1] == 768
        assert sddino_y.shape[-1] == 768
        assert part_feat_x.shape[-1] == 448
        assert part_feat_y.shape[-1] == 448

        feat_x = self.networks['feature_extractor'](verts_x, faces_x, feats=sddino_x, concat=True)
        feat_y = self.networks['feature_extractor'](verts_y, faces_y, feats=sddino_y, concat=True)

        if self.lang_emb == 'fgclip':
            lang_x = data_x['lang_emb']
            lang_y = data_y['lang_emb']
        elif self.lang_emb == 'clip':
            lang_x = data_x['clip_emb']
            lang_y = data_y['clip_emb']
        elif self.lang_emb == 'siglip':
            lang_x = data_x['siglip_emb']
            lang_y = data_y['siglip_emb']
        else:
            raise ValueError(f'Invalid language embedding: {self.lang_emb}')

        lang_x = lang_x.to(self.device)
        lang_y = lang_y.to(self.device)

        # get spectral operatorsß
        evals_x = data_x['evals'].to(feat_x.device)
        evals_y = data_y['evals'].to(feat_x.device)
        evecs_x = data_x['evecs'].to(feat_x.device)
        evecs_y = data_y['evecs'].to(feat_x.device)
        evecs_trans_x = data_x['evecs_trans'].to(feat_x.device)  # [B, K, Nx]
        evecs_trans_y = data_y['evecs_trans'].to(feat_x.device)  # [B, K, Ny]

        self.loss_metrics = {}

        losses = self.calculate_losses(feat_x, feat_y, evals_x, evals_y, evecs_x, evecs_y, evecs_trans_x, evecs_trans_y)

        self.loss_metrics.update(losses)

        if self.contrast_mode == 'rnc':
            name_x = np.asarray(data_x['part_name']).reshape(-1)
            name_y = np.asarray(data_y['part_name']).reshape(-1)

            part_names = np.unique(np.concatenate([name_x, name_y], axis=0))
            name_to_id = {name: i for i, name in enumerate(part_names)}

            region_x = torch.from_numpy(np.array([name_to_id[name] for name in name_x])).long().to(feat_x.device)
            region_y = torch.from_numpy(np.array([name_to_id[name] for name in name_y])).long().to(feat_y.device)


            l_cont_xy = self.losses['contrastive_loss'](feat_x.squeeze(), feat_y.squeeze(),
                                                        lang_x.squeeze(), lang_y.squeeze(),
                                                        region_x.squeeze(), region_y.squeeze())
            l_cont_xx = self.losses['contrastive_loss'](feat_x.squeeze(), feat_x.squeeze(),
                                                        lang_x.squeeze(), lang_x.squeeze(),
                                                        region_x.squeeze(), region_x.squeeze())
            l_cont_yy = self.losses['contrastive_loss'](feat_y.squeeze(), feat_y.squeeze(),
                                                        lang_y.squeeze(), lang_y.squeeze(),
                                                        region_y.squeeze(), region_y.squeeze())
            self.loss_metrics['l_cont'] = l_cont_xy + l_cont_xx + l_cont_yy
        elif self.contrast_mode == 'supcon':
            name_x = np.asarray(data_x['part_name']).reshape(-1)
            name_y = np.asarray(data_y['part_name']).reshape(-1)

            part_names = np.unique(np.concatenate([name_x, name_y], axis=0))
            name_to_id = {name: i for i, name in enumerate(part_names)}

            if len(np.unique(name_x)) > len(np.unique(name_y)):
                region_x = torch.from_numpy(np.array([name_to_id[name] for name in name_x])).long().to(feat_x.device)
                region_y = region_x[(lang_y.squeeze() @ lang_x.squeeze().T).argmax(dim=-1)]
            else:
                region_y = torch.from_numpy(np.array([name_to_id[name] for name in name_y])).long().to(feat_y.device)
                region_x = region_y[(lang_x.squeeze() @ lang_y.squeeze().T).argmax(dim=-1)]

            self.loss_metrics['l_cont'] = self.losses['contrastive_loss'](feat_x.squeeze(), feat_y.squeeze(),
                                                                          region_x, region_y)
        else:
            raise ValueError

    def calculate_losses(self, feat_x, feat_y, evals_x, evals_y, evecs_x, evecs_y, evecs_trans_x, evecs_trans_y):
        Cxy, Cyx = self.networks['fmap_net'](feat_x, feat_y, evals_x, evals_y, evecs_trans_x, evecs_trans_y)

        # loss_metrics = self.losses['surfmnet_loss'](Cxy, Cyx, evals_x, evals_y)
        loss_metrics = self.losses['surfmnet_loss'](Cxy, Cyx, evals_x, evals_y, evecs_x, evecs_y, evecs_trans_x, evecs_trans_y)
        Pxy, Pyx = self.compute_permutation_matrix(feat_x, feat_y, bidirectional=True)

        # compute C
        Cxy_est = torch.bmm(evecs_trans_y, torch.bmm(Pyx, evecs_x))

        loss_metrics[f'l_align'] = self.losses['align_loss'](Cxy, Cxy_est)

        if not self.partial:
            Cyx_est = torch.bmm(evecs_trans_x, torch.bmm(Pxy, evecs_y))
            loss_metrics[f'l_align'] += self.losses['align_loss'](Cyx, Cyx_est)

        return loss_metrics

    def validate_single(self, data, timer):
        # get data pair
        # data_x, data_y = to_device(data['first'], self.device), to_device(data['second'], self.device)

        data_x, data_y = data['first'], data['second']

        verts_x, verts_y = data_x['verts'].to(self.device), data_y['verts'].to(self.device)
        faces_x, faces_y = data_x['faces'].to(self.device), data_y['faces'].to(self.device)
        sddino_x, sddino_y = data_x['sddino'].to(self.device), data_y['sddino'].to(self.device)

        # print(data_x['verts'].shape, data_y['verts'].shape)

        # get previous network state dict
        if self.with_refine > 0:
            warnings.warn('Using refinement.')
            state_dict = {'networks': self._get_networks_state_dict()}

        # start record
        timer.start()

        # test-time refinement
        if self.with_refine > 0:
            self.refine(data)

        # feat_x = self.networks['feature_extractor'](data_x['verts'], data_x['faces'], feats=data_x['sddino'],
        #                                             concat=True)
        # feat_y = self.networks['feature_extractor'](data_y['verts'], data_y['faces'], feats=data_y['sddino'],
        #                                             concat=True)

        feat_x = self.networks['feature_extractor'](verts_x, faces_x, feats=sddino_x, concat=True)
        feat_y = self.networks['feature_extractor'](verts_y, faces_y, feats=sddino_y, concat=True)

        # get spectral operators
        evecs_x = data_x['evecs'].to(self.device).squeeze()
        evecs_y = data_y['evecs'].to(self.device).squeeze()
        evecs_trans_x = data_x['evecs_trans'].to(self.device).squeeze()
        evecs_trans_y = data_y['evecs_trans'].to(self.device).squeeze()

        if self.non_isometric:
            warnings.warn('Using non-isometric prediction.')
            feat_x = F.normalize(feat_x, dim=-1, p=2)
            feat_y = F.normalize(feat_y, dim=-1, p=2)

            # nearest neighbour query
            p2p = nn_query(feat_x, feat_y).squeeze()

            # compute Pyx from functional map
            Cxy = evecs_trans_y @ evecs_x[p2p]
            Pyx = evecs_y @ Cxy @ evecs_trans_x
        else:
            warnings.warn('Using isometric prediction.')
            # compute Pxy
            Pyx = self.compute_permutation_matrix(feat_y, feat_x, bidirectional=False).squeeze()
            Cxy = evecs_trans_y @ (Pyx @ evecs_x)

            # convert functional map to point-to-point map
            p2p = fmap2pointmap(Cxy, evecs_x, evecs_y)

            # compute Pyx from functional map
            Pyx = evecs_y @ Cxy @ evecs_trans_x

            # evals_x = data_x['evals']
            # evals_y = data_y['evals']
            # Cxy, _ = self.networks['fmap_net'](feat_x, feat_y, evals_x, evals_y, evecs_trans_x.unsqueeze(0), evecs_trans_y.unsqueeze(0))
            #
            # # convert functional map to point-to-point map
            # evecs_x = data_x['evecs']
            # evecs_y = data_y['evecs']
            # p2p = fmap2pointmap(Cxy.squeeze(), evecs_x.squeeze(),
            #                     evecs_y.squeeze())
            # # compute Pyx from functional map
            # Pyx = evecs_y.squeeze() @ Cxy.squeeze() @ evecs_trans_x.squeeze()

        # finish record
        timer.record()

        # resume previous network state dict
        if self.with_refine > 0:
            self.resume_model(state_dict, net_only=True, verbose=False)
        return p2p, Pyx, Cxy

    def compute_permutation_matrix(self, feat_x, feat_y, bidirectional=False, normalize=True):
        if normalize:
            feat_x = F.normalize(feat_x, dim=-1, p=2)
            feat_y = F.normalize(feat_y, dim=-1, p=2)
        similarity = torch.bmm(feat_x, feat_y.transpose(1, 2))

        # sinkhorn normalization
        Pxy = self.networks['permutation'](similarity)

        if bidirectional:
            Pyx = self.networks['permutation'](similarity.transpose(1, 2))
            return Pxy, Pyx
        else:
            return Pxy

    def refine(self, data):
        warnings.warn('Using test time refinement.')

        self.networks['permutation'].hard = False
        self.networks['fmap_net'].bidirectional = True

        with torch.set_grad_enabled(True):
            for _ in range(self.with_refine):
                self.feed_data(data)
                self.optimize_parameters()

        self.networks['permutation'].hard = True
        self.networks['fmap_net'].bidirectional = False

    @torch.no_grad()
    def validation(self, dataloader, tb_logger, update=True):
        # change permutation prediction status
        if 'permutation' in self.networks:
            self.networks['permutation'].hard = True
        if 'fmap_net' in self.networks:
            self.networks['fmap_net'].bidirectional = False

        metrics_result = super().validation(dataloader, tb_logger, update)

        if 'permutation' in self.networks:
            self.networks['permutation'].hard = False
        if 'fmap_net' in self.networks:
            self.networks['fmap_net'].bidirectional = True

        return metrics_result

    def __call__(self, data):
        data_x, data_y = data['first'], data['second']

        verts_x, verts_y = data_x['verts'].to(self.device), data_y['verts'].to(self.device)
        faces_x, faces_y = data_x['faces'].to(self.device), data_y['faces'].to(self.device)
        sddino_x, sddino_y = data_x['sddino'].to(self.device), data_y['sddino'].to(self.device)

        verts_x, verts_y = verts_x.unsqueeze(0), verts_y.unsqueeze(0)
        faces_x, faces_y = faces_x.unsqueeze(0), faces_y.unsqueeze(0)
        sddino_x, sddino_y = sddino_x.unsqueeze(0), sddino_y.unsqueeze(0)

        feat_x = self.networks['feature_extractor'](verts_x, faces_x, feats=sddino_x, concat=True)
        feat_y = self.networks['feature_extractor'](verts_y, faces_y, feats=sddino_y, concat=True)

        # get spectral operators
        evecs_x = data_x['evecs'].to(self.device).squeeze()
        evecs_y = data_y['evecs'].to(self.device).squeeze()
        evecs_trans_x = data_x['evecs_trans'].to(self.device).squeeze()
        evecs_trans_y = data_y['evecs_trans'].to(self.device).squeeze()

        if self.non_isometric:
            warnings.warn('Using non-isometric prediction.')
            feat_x = F.normalize(feat_x, dim=-1, p=2)
            feat_y = F.normalize(feat_y, dim=-1, p=2)

            # nearest neighbour query
            p2p = nn_query(feat_x, feat_y).squeeze()

            # compute Pyx from functional map
            Cxy = evecs_trans_y @ evecs_x[p2p]
            Pyx = evecs_y @ Cxy @ evecs_trans_x
        else:
            warnings.warn('Using isometric prediction.')
            # compute Pxy
            Pyx = self.compute_permutation_matrix(feat_y, feat_x, bidirectional=False).squeeze()
            Cxy = evecs_trans_y @ (Pyx @ evecs_x)

            # convert functional map to point-to-point map
            p2p = fmap2pointmap(Cxy, evecs_x, evecs_y)

            # compute Pyx from functional map
            Pyx = evecs_y @ Cxy @ evecs_trans_x

        return feat_x, feat_y, verts_x, verts_y, faces_x, faces_y, p2p, Pyx, Cxy
