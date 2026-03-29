import torch
import torch.nn as nn
import torch.nn.functional as F

# from pytorch_memlab import profile, LineProfiler


r"""
        # calculate logits
        label_similarity = torch.einsum('ml,nl->mn',
                                   F.normalize(label_x, p=2, dim=-2),
                                   F.normalize(label_y, p=2, dim=-2)) # [Nx, Ny]
        
        print(torch.sort(torch.unique(label_similarity, dim=-1), dim=-1)[0])


        logits = -torch.cdist(feat_x, feat_y).div(self.t) # [Nx, Ny]
        exp_logits = logits.exp() # [Nx, Ny]

        # number of vertices
        ny = feat_y.shape[0]
        nx = feat_x.shape[0]

        # number of regions
        n_region_x = torch.max(region_x).item() + 1
        n_region_y = torch.max(region_y).item() + 1

        # remove self
        if exclude_self:
            logits = logits.masked_select((1 - torch.eye(ny).to(logits.device)).bool()).view(ny, ny - 1)
            exp_logits = exp_logits.masked_select((1 - torch.eye(ny).to(logits.device)).bool()).view(ny, ny - 1)
            label_similarity = label_similarity.masked_select((1 - torch.eye(ny).to(logits.device)).bool()).view(ny, ny - 1)


        loss = 0.0
        # for each region in y
        for k in range(n_region_y):
            pos_logits = logits[:, region_y == k] # the positive vertices in y [Nx, Nry]
            pos_label_similarity = label_similarity[:, region_y == k][:, 0] # the positive label similarities in y [Nx]
            # print(pos_logits.shape, pos_label_similarity.shape)
            # print(label_similarity[:, (region_y == k)])

            #exclude self

            # for each point in x, the mask of negative points in y
            neg_mask = (label_similarity <= pos_label_similarity.view(-1, 1)).float() # [Nx, Ny]
            # print('neg_mask:', neg_mask.shape)

            # (similarity of the anchor and k-th point) - (similarities of all negative points and k-th point)
            pos_log_probs = pos_logits.sum(dim=-1) / (region_y == k).sum() - torch.log((neg_mask * exp_logits).sum(dim=-1)) # log P
            # pos_log_probs = pos_logits - torch.logsumexp(neg_mask * logits, dim=-1)
            # sum over all points in x
            loss += - (pos_log_probs / (nx * ny)).sum()

        return loss
"""


class RnCLossLegacy(nn.Module):
    def __init__(self, temperature=2):
        super(RnCLossLegacy, self).__init__()
        self.t = temperature

    # @profile
    def forward(self, feat_x, feat_y, label_x, label_y, region_x, region_y):
        features = torch.cat([feat_x, feat_y], dim=0)  # [Nx + Ny, C]
        labels = torch.cat([label_x, label_y], dim=0)  # [Nx + Ny, L]
        regions = torch.cat([region_x, region_y], dim=0)  # [Nx + Ny]

        labels = F.normalize(labels, p=2, dim=-1)

        logits = -torch.cdist(features, features).div(self.t)  # [Nx + Ny, Nx + Ny]
        exp_logits = logits.exp()  # [Nx + Ny, Nx + Ny]

        label_similarity = torch.einsum('ml,nl->mn', labels, labels) # [Nx + Ny, Nx + Ny]

        # number of vertices
        ny = feat_y.shape[0]
        nx = feat_x.shape[0]
        n = nx + ny
        # number of regions
        n_region = torch.max(regions).item() + 1

        region_indicator = regions.view(1, -1).repeat(n, 1) # [n, n]

        # remove diagonal
        diagonal_mask = ~(torch.eye(n).to(logits.device).bool())

        logits = logits[diagonal_mask].view(n, n - 1)
        exp_logits = exp_logits[diagonal_mask].view(n, n - 1)
        label_similarity = label_similarity[diagonal_mask].view(n, n - 1)
        region_indicator = region_indicator[diagonal_mask].view(n, n - 1)

        # logits = logits.masked_select(diagonal_mask).view(n, n - 1)
        # exp_logits = exp_logits.masked_select(diagonal_mask).view(n, n - 1)
        # label_similarity = label_similarity.masked_select(diagonal_mask).view(n, n - 1)
        # region_indicator = region_indicator.masked_select(diagonal_mask).view(n, n - 1)

        loss = 0.0
        
        # for each region
        for k in range(n_region):
            pos_logits = logits * (region_indicator == k).float() # the positive vertices [n, n-1]
            pos_label_similarity = torch.where(region_indicator == k, label_similarity, -1e6).max(dim=-1)[0]

            # for all points in x, set points in y as negative when their label similarities are less than the k-th point
            neg_mask = (label_similarity <= pos_label_similarity.view(-1, 1)).float()

            # (similarity of the anchor and k-th point) - (similarities of all negative points and k-th point)
            pos_log_probs = pos_logits.sum(dim=-1) - torch.log((neg_mask * exp_logits).sum(dim=-1)) # log P
            # pos_log_probs = pos_logits - torch.logsumexp(neg_mask * logits, dim=-1)
            # sum over all points in x
            loss += - (pos_log_probs / (n * (n - 1))).sum()

        return loss


class RnCLoss_(nn.Module):
    def __init__(self, temperature=2):
        super(RnCLoss_, self).__init__()
        self.t = temperature

    # @profile
    def forward(self, feat_x, feat_y, label_x, label_y, region_x, region_y):
        features = torch.cat([feat_x, feat_y], dim=0)  # [Nx + Ny, C]
        labels = torch.cat([label_x, label_y], dim=0)  # [Nx + Ny, L]
        regions = torch.cat([region_x, region_y], dim=0)  # [Nx + Ny]

        labels = F.normalize(labels, p=2, dim=-1)

        logits = -torch.cdist(features, features).div(self.t)  # [Nx + Ny, Nx + Ny]
        exp_logits = logits.exp()  # [Nx + Ny, Nx + Ny]

        label_similarity = torch.einsum('ml,nl->mn', labels, labels) # [Nx + Ny, Nx + Ny]

        # number of vertices
        ny = feat_y.shape[0]
        nx = feat_x.shape[0]
        n = nx + ny
        # number of regions
        n_region = torch.max(regions).item() + 1

        region_indicator = regions.view(1, -1).repeat(n, 1) # [n, n]

        # remove diagonal
        diagonal_mask = ~(torch.eye(n).to(logits.device).bool())

        logits = logits[diagonal_mask].view(n, n - 1)
        exp_logits = exp_logits[diagonal_mask].view(n, n - 1)
        label_similarity = label_similarity[diagonal_mask].view(n, n - 1)
        region_indicator = region_indicator[diagonal_mask].view(n, n - 1)

        # Vectorized version - process all regions at once
        # Create one-hot encoding for regions: [n, n-1, n_region] to [n_region, n, n-1]
        region_one_hot = F.one_hot(region_indicator, num_classes=n_region).permute(2, 0, 1).float()  # [n_region, n, n-1]

        # Positive logits for all regions at once: [n_region, n, n-1]
        pos_logits_all = logits.unsqueeze(0) * region_one_hot  # [n_region, n, n-1]
        
        # Positive label similarity for all regions: [n_region, n]
        label_sim_masked = torch.where(
            region_indicator.unsqueeze(0) == torch.arange(n_region, device=logits.device).view(-1, 1, 1),
            label_similarity.unsqueeze(0),
            torch.tensor(-1e6, device=logits.device)
        )  # [n_region, n, n-1]
        pos_label_similarity_all = label_sim_masked.max(dim=-1)[0]  # [n_region, n]
        
        # Negative mask for all regions: [n_region, n, n-1]
        neg_mask_all = (label_similarity.unsqueeze(0) <= pos_label_similarity_all.unsqueeze(-1)).float()
        
        # Compute log probabilities for all regions: [n_region, n]
        pos_log_probs_all = pos_logits_all.sum(dim=-1) - torch.log((neg_mask_all * exp_logits.unsqueeze(0)).sum(dim=-1))
        
        # Sum over all regions and points
        loss = -(pos_log_probs_all / (n * (n - 1))).sum()

        return loss


class PointInfoNCELoss(nn.Module):
    def __init__(self, loss_weight=1.0, tau=0.07, normalize=True):
        super(PointInfoNCELoss, self).__init__()
        assert loss_weight >= 0, f'loss weight should be non-negative, but get: {loss_weight}'
        assert tau > 0, f'tau should be positive, but get: {tau}'
        self.loss_weight = loss_weight
        self.tau = tau
        self.normalize = normalize

    def forward(self, feat_x, feat_y):
        """
        Forward pass
        Args:
            feat_x (torch.Tensor): feature vector of data x. [B, V, C].
            feat_y (torch.Tensor): feature vector of data y. [B, V, C].
        Returns:
            loss (torch.Tensor): loss.
        """
        assert feat_x.shape == feat_y.shape, f'Both data shapes should be equal, but {feat_x.shape} != {feat_y.shape}'
        if self.loss_weight > 0:
            if self.normalize:
                feat_x = F.normalize(feat_x, p=2, dim=-1)
                feat_y = F.normalize(feat_y, p=2, dim=-1)
            logits = torch.bmm(feat_x, feat_y.transpose(1, 2)) / self.tau  # [B, V, V]
            B, V = logits.shape[:2]
            labels = torch.arange(0, V, device=logits.device, dtype=torch.long).repeat(B, 1)
            loss = F.cross_entropy(logits, labels)

            return self.loss_weight * loss
        else:
            return 0.0


class SupConLoss(nn.Module):
    def __init__(self, tau=0.07, normalize=True):
        super().__init__()

        assert tau > 0, f'tau should be positive, but get: {tau}'
        self.tau = tau
        self.normalize = normalize

    def forward(self, feat_x, feat_y, label_x, label_y):
        if self.normalize:
            feat_x = F.normalize(feat_x, p=2, dim=-1)
            feat_y = F.normalize(feat_y, p=2, dim=-1)

        logits = torch.matmul(feat_x, feat_y.transpose(0, 1)) / self.tau
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

        mask = torch.eq(label_x.view(-1, 1), label_y.view(1, -1)).float()
        pos_counts = mask.sum(dim=1)
        valid = pos_counts > 0

        mean_log_prob_pos = torch.zeros_like(pos_counts)
        if valid.any():
            mean_log_prob_pos[valid] = (mask[valid] * log_prob[valid]).sum(dim=1) / pos_counts[valid]

        loss = -(mean_log_prob_pos[valid].mean()) if valid.any() else logits.new_tensor(0.0)
        return loss
    

class RnCLoss(nn.Module):
    def __init__(self, temperature=2):
        super(RnCLoss, self).__init__()
        self.t = temperature

    def forward(self, feat_x, feat_y, label_x, label_y, region_x, region_y, exclude_self=False):
        logits = -torch.cdist(feat_x, feat_y).div(self.t)  # [Nx, Ny]
        exp_logits = logits.exp()  # [Nx, Ny]

        label_x = F.normalize(label_x, p=2, dim=-1)
        label_y = F.normalize(label_y, p=2, dim=-1)
        label_similarity = torch.einsum('ml,nl->mn', label_x, label_y) # [Nx, Ny]

        # number of vertices
        ny = feat_y.shape[0]
        nx = feat_x.shape[0]

        region_indicator = region_y.view(1, -1).repeat(nx, 1) # [Nx, Ny]

        regions = torch.unique(region_y)
        n_region = len(regions)

        if exclude_self:
            assert nx == ny
            assert torch.allclose(feat_x, feat_y)
            assert torch.allclose(label_x, label_y)
            assert torch.allclose(region_x, region_y)
            # remove diagonal
            diagonal_mask = ~(torch.eye(nx).to(logits.device).bool())
            logits = logits[diagonal_mask].view(nx, nx - 1)
            exp_logits = exp_logits[diagonal_mask].view(nx, nx - 1)
            label_similarity = label_similarity[diagonal_mask].view(nx, nx - 1)
            region_indicator = region_indicator[diagonal_mask].view(nx, nx - 1)

        loss = 0.0
        
        # for each region
        for k in regions:
            pos_logits = logits * (region_indicator == k).float() 
            pos_label_similarity = torch.where(region_indicator == k, label_similarity, -1e6).max(dim=-1)[0]

            # for all points in x, set points in y as negative when their label similarities are less than the k-th point
            neg_mask = (label_similarity <= pos_label_similarity.view(-1, 1)).float()

            # (similarity of the anchor and k-th point) - (similarities of all negative points and k-th point)
            pos_log_probs = pos_logits.sum(dim=-1) - torch.log((neg_mask * exp_logits).sum(dim=-1)) # log P
            # pos_log_probs = pos_logits - torch.logsumexp(neg_mask * logits, dim=-1)
            # sum over all points in x
            loss += - (pos_log_probs / (nx * (nx - 1))).sum()

        return loss


if __name__ == '__main__':
    import lightning as L

    L.seed_everything(2222)

    criterion = RnCLoss()
    Nx = 5000
    Ny = 5050
    C = 256
    L = 448

    feat_x = torch.randn(Nx, C, requires_grad=True).cuda()
    feat_y = torch.randn(Ny, C, requires_grad=True).cuda()

    label_x = torch.randn(Nx, L).cuda()
    label_y = torch.randn(Ny, L).cuda()

    region_x = torch.randint(0, 10, (Nx,)).cuda()
    region_y = torch.randint(0, 12, (Ny,)).cuda()

    loss1 = criterion(feat_x, feat_y, label_x, label_y, region_x, region_y)
    loss2 = criterion(feat_x, feat_x, label_x, label_x, region_x, region_x, exclude_self=True)
    loss3 = criterion(feat_y, feat_y, label_y, label_y, region_y, region_y, exclude_self=True)

    loss = loss1 + loss2 + loss3

    loss.backward()
