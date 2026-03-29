import os
import copy
import argparse
import json
import warnings

import torch
import trimesh
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist

from omegaconf import OmegaConf
from tqdm.auto import tqdm

# Visualization imports
try:
    import polyscope as ps
    import polyscope.imgui as psim
except Exception as e:
    ps = None
    imgui = None


def nearest_face_geodesic_nx(mesh: trimesh.Trimesh, face_idx: int, candidates = None):
    """
    Nearest face by geodesic distance via NetworkX multi-source Dijkstra.
    Slower than SciPy on large meshes.
    """
    # Build a weighted graph of vertices
    G = mesh.vertex_adjacency_graph  # NetworkX graph with unit weights by default
    # Replace unit weights with actual edge lengths
    # Note: NetworkX graph uses vertex adjacency; assign 'weight' per edge
    eu = mesh.edges_unique
    lengths = mesh.edges_unique_length
    for (u, v), w in zip(eu, lengths):
        if G.has_edge(u, v):
            G[u][v]['weight'] = float(w)
            G[v][u]['weight'] = float(w)

    # Multi-source: three vertices of the face
    sources = list(mesh.faces[face_idx])
    dist_dict = nx.multi_source_dijkstra_path_length(G, sources=sources, weight='weight')

    if candidates is None:
        candidates = np.setdiff1d(np.arange(len(mesh.faces)), np.array([face_idx]), assume_unique=True)

    # Distance to face = min distance among its 3 vertices
    best_face = None
    best_dist = np.inf
    for f in candidates:
        verts = mesh.faces[f]
        d = min(dist_dict.get(int(v), np.inf) for v in verts)
        if d < best_dist:
            best_dist = d
            best_face = f

    return int(best_face), float(best_dist)


def clik_handler():
    global face_labels

    io = psim.GetIO()
    if io.MouseClicked[0]: # if clicked
        screen_coords = io.MousePos
        pick_result = ps.pick(screen_coords=screen_coords)

        # check out pick_result.is_hit, pick_result.structureName, pick_result.depth, etc

        # get additional information if we clicked on a mesh
        if(pick_result.is_hit and pick_result.structure_name == "my mesh"):
            # print(pick_result.structure_data) # additional dictionary of element type, coords, etc.
            face_idx = pick_result.structure_data['index']
            print("[INFO] clicked face: ", face_labels[face_idx])



def visualize_mesh_with_labels(vertices, faces, face_colors):
    """
    Visualize a mesh with per-face colors and labels.
    parameters:
    - vertices: (N, 3) float32 array
    - faces: (M, 3) int64 array
    - face_colors: either (M, 3) float32 array in [0,1] or a list of M color names
    """
    if ps is None:
        raise ImportError("polyscope is required for this visualization. Install with: pip install polyscope")

    ps.init()
    ps.set_user_callback(clik_handler)

    ps_mesh = ps.register_surface_mesh("my mesh", vertices, faces)

    ps_mesh.set_selection_mode('faces_only')
    
    ps_mesh.add_color_quantity("face_color", face_colors, defined_on='faces', enabled=True)

    ps_mesh.set_smooth_shade(True)

    ps.show()


COLOR_PALETTE = {
        "red": (0.894, 0.102, 0.110),
        "blue": (0.216, 0.494, 0.722),
        "green": (0.302, 0.686, 0.290),
        "purple": (0.596, 0.306, 0.639),
        "orange": (1.000, 0.498, 0.000),
        "yellow": (1.000, 1.000, 0.200),
        "brown": (0.651, 0.337, 0.157),
        "pink": (0.969, 0.506, 0.749),
        "gray": (0.600, 0.600, 0.600),
        "cyan": (0.000, 0.686, 0.937),
        "magenta": (0.894, 0.000, 0.706),
        "teal": (0.000, 0.588, 0.533),
        "lime": (0.650, 0.890, 0.000),
        "navy": (0.100, 0.100, 0.440),
        "olive": (0.420, 0.557, 0.137),
        "maroon": (0.502, 0.000, 0.000),
        "gold": (1.000, 0.843, 0.000),
        "turquoise": (0.251, 0.878, 0.816),
        "indigo": (0.294, 0.000, 0.510),
        "coral": (1.000, 0.498, 0.314),
        "slate": (0.439, 0.502, 0.565),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--visualize', action='store_true')

    args = parser.parse_args()
    base_config = OmegaConf.load(args.config)
    cli_config = OmegaConf.create(vars(args))
    config = OmegaConf.merge(base_config, cli_config)

    part_rendering_dir = config.rendering.output_dir
    gpt_output_dir = config.gpt.output_dir
    mesh_path = config.dataset.data_path
    part_clustering_dir = config.clustering.dump_dir

    for a_file in os.listdir(os.path.join(part_clustering_dir, "cluster_out")):
        if not a_file.endswith(f"{config.processing.num_parts:02d}.npy"):
            continue

        # dump_dir = config.features.output_dir
        # if os.path.exists(os.path.join(dump_dir, a_file.replace('.npy', '')[:-3] + '_vertex.json')):
        #     continue

        print(f'[INFO] Processing {a_file}...')
        
        base_filename = a_file[:a_file[:a_file.rfind('_')].rfind('_')]
        mesh_filename = os.path.join(mesh_path, base_filename + ".off")

        mesh = trimesh.load(mesh_filename, process=False)
        vertices = mesh.vertices
        faces = mesh.faces

        with open(os.path.join(gpt_output_dir, base_filename + '_front_answer.json'), 'r') as f:
            gpt_answer_front = json.load(f)
        
        with open(os.path.join(gpt_output_dir, base_filename + '_back_answer.json'), 'r') as f:
            gpt_answer_back = json.load(f)

        # the face color indices (V, )
        face_color_ids = torch.load(os.path.join(part_rendering_dir, base_filename + "_face_colors.pt")).cpu().numpy()
        with open(os.path.join(part_rendering_dir, base_filename + ".json"), 'r') as f:
            color_name_dict = json.load(f)

        # print('face_color_ids.shape', face_color_ids.shape)

        face_color_names = [color_name_dict[f'{col}'] for col in face_color_ids]

        # print('face_color_names.shape', len(face_color_names))

        # prefer the front view
        gpt_answer = copy.deepcopy(gpt_answer_back)
        gpt_answer.update(gpt_answer_front)

        # print('gpt_answer', gpt_answer)

        unique_colors = np.unique(face_color_names)
        warned = False
        for col in unique_colors:
            if col not in gpt_answer:
                warnings.warn(f"Color {col} not found in GPT answer")
                gpt_answer[col] = "unknown"
                warned = True

        face_labels = [gpt_answer[face_color] for face_color in face_color_names]
        face_colors = np.asarray([COLOR_PALETTE[face_color] for face_color in face_color_names])

        # print('gpt_answer2', gpt_answer)

        if config.visualize:
            visualize_mesh_with_labels(vertices, faces, face_colors)

        # for faces marked as unknown, assign the color to the nearest face
        face_labels = np.asarray(face_labels)
        if len(np.unique(face_labels)) == 1 and np.unique(face_labels)[0] == "unknown":
            warnings.warn(f"[WARN] all faces are unknown for {a_file}, skipping nearest face assignment")
        else:
            faces_unknown = np.where(face_labels == "unknown")[0]
            faces_known = np.where(face_labels != "unknown")[0]
            face_label_output = np.asarray(copy.deepcopy(face_labels))
            for face_idx in faces_unknown:
                nearest_face_idx, _ = nearest_face_geodesic_nx(mesh, face_idx, candidates=faces_known)
                face_label_output[face_idx] = face_label_output[nearest_face_idx]
            assert 'unknown' not in face_label_output
        # print(np.unique(face_label_output))
        # print(face_label_output[faces_unknown])

        if config.visualize and warned:
            print('[INFO] before processing')
            visualize_mesh_with_labels(vertices, faces, face_colors)
            face_labels = face_label_output
            print('[INFO] after processing')
            visualize_mesh_with_labels(vertices, faces, face_colors)

        # convert per-face labels to per-vertex labels
        vertex_labels = [""] * len(mesh.vertices)
        for i_f, f_vs in enumerate(mesh.faces):
            for v in f_vs:
                vertex_labels[v] = face_label_output[i_f]

        print(vertex_labels)

        dump_dir = config.features.output_dir
        if not os.path.exists(dump_dir):
            os.makedirs(dump_dir, exist_ok=True)
        with open(os.path.join(dump_dir, a_file.replace('.npy', '')[:-3] + '_vertex.json'), 'w') as f:
            json.dump(vertex_labels, f)
