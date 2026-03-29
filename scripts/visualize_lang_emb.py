import os
import json

import torch
import matplotlib.pyplot as plt
import scienceplots
from sklearn.manifold import TSNE

DATA_FOLDER_1 = '../../data/matching/SNIS/features/cougar_01'
DATA_FOLDER_2 = '../../data/matching/SNIS/features/RifleTurnAndKick003'


if __name__ == '__main__':
    clip_emb_1 = torch.load(os.path.join(DATA_FOLDER_1, 'clip_emb.pth'))
    clip_emb_2 = torch.load(os.path.join(DATA_FOLDER_2, 'clip_emb.pth'))

    siglip_emb_1 = torch.load(os.path.join(DATA_FOLDER_1, 'siglip_emb.pth'))
    siglip_emb_2 = torch.load(os.path.join(DATA_FOLDER_2, 'siglip_emb.pth'))

    fgclip_emb_1 = torch.load(os.path.join(DATA_FOLDER_1, 'lang_emb.pth'))
    fgclip_emb_2 = torch.load(os.path.join(DATA_FOLDER_2, 'lang_emb.pth'))

    with open(os.path.join(DATA_FOLDER_1, 'part_name.json'), 'r') as f:
        part_names_1 = json.load(f)

    with open(os.path.join(DATA_FOLDER_2, 'part_name.json'), 'r') as f:
        part_names_2 = json.load(f)

    print(part_names_1)
    print(part_names_2)

    clip_reduce_1 = TSNE(n_components=2, learning_rate='auto', init='random', perplexity=3).fit_transform(clip_emb_1.cpu().numpy())
    clip_reduce_2 = TSNE(n_components=2, learning_rate='auto', init='random', perplexity=3).fit_transform(clip_emb_2.cpu().numpy())

    with plt.style.context('science'):
        plt.scatter(clip_reduce_1[:, 0], clip_reduce_1[:, 1], cmap='viridis', alpha=0.5)
        plt.show()
