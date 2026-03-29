import os
import json
import argparse
from omegaconf import OmegaConf

import torch
import numpy as np
import trimesh
import lightning as L

from micmatch.features.language import (
    load_fgclip_model, get_fgclip_feature,
    load_clip_model, get_clip_feature,
    load_siglip_model, get_siglip_feature,
)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    base_config = OmegaConf.load(args.config)
    cli_config = OmegaConf.create(vars(args))
    config = OmegaConf.merge(base_config, cli_config)

    L.seed_everything(config.seed)

    off_files = os.listdir(os.path.join(config.dataset.data_path))
    off_files = [f for f in off_files if f.endswith('.off')]

    # Extract language embeddings
    fgclip_model = load_fgclip_model()
    # clip_model = load_clip_model()
    # siglip_model = load_siglip_model()

    for off_file in off_files:
        with open(os.path.join(config.features.output_dir, off_file.replace('.off', '_0_vertex.json')), 'r') as f:
            part_names = json.load(f)

        mesh = trimesh.load(os.path.join(config.dataset.data_path, off_file), process=False)
        vertices = mesh.vertices
        faces = mesh.faces

        print(vertices.shape, faces.shape)

        # [V, F (768)]
        part_embedding_dict = {part_name: get_fgclip_feature(fgclip_model, [part_name]) for part_name in np.unique(part_names)}
        language_embeddings = torch.concat([part_embedding_dict[part_name] for part_name in part_names], dim=0)

        # for ablation
        # part_embedding_dict = {part_name: get_clip_feature(clip_model, part_name) for part_name in
        #                        np.unique(part_names)}
        # clip_embeddings = torch.concat([part_embedding_dict[part_name] for part_name in part_names], dim=0)
        #
        # part_embedding_dict = {part_name: get_siglip_feature(siglip_model, [part_name]) for part_name in
        #                        np.unique(part_names)}
        # siglip_embeddings = torch.concat([part_embedding_dict[part_name] for part_name in part_names], dim=0)

        # save the language embeddings
        dump_dir = os.path.join(config.features.output_dir, off_file.replace('.off', ''))
        if not os.path.exists(dump_dir):
            os.makedirs(dump_dir, exist_ok=True)
        torch.save(language_embeddings.cpu(), os.path.join(dump_dir, 'lang_emb.pth'))
        # torch.save(clip_embeddings.cpu(), os.path.join(dump_dir, 'clip_emb.pth'))
        # torch.save(siglip_embeddings.cpu(), os.path.join(dump_dir, 'siglip_emb.pth'))

        part_name_to_id = {part_name: i for i, part_name in enumerate(np.unique(part_names))}
        part_name_ids = [part_name_to_id[part_name] for part_name in part_names]
        part_name_ids = torch.from_numpy(np.array(part_name_ids)).long()
        torch.save(part_name_ids, os.path.join(dump_dir, 'part_id.pth'))

        with open(os.path.join(dump_dir, 'part_name.json'), 'w') as f:
            json.dump(part_names, f)

        part_face_features = np.load(os.path.join(config.result_name, 'part_feat_' + off_file.replace('.off', '_0_batch.npy')))
        part_face_features = torch.from_numpy(part_face_features)

        part_vertex_features = torch.zeros(len(vertices), part_face_features.shape[1]) # [V, F (448)]
        vertex_faces = mesh.vertex_faces
        assert len(vertex_faces) == len(vertices)
        for i in range(len(vertex_faces)):
            include_faces = vertex_faces[i][vertex_faces[i] != -1]
            part_vertex_features[i] = torch.mean(part_face_features[include_faces], dim=0)
        torch.save(part_vertex_features, os.path.join(dump_dir, 'part_feat.pth'))



