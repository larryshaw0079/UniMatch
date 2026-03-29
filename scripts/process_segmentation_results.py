import os
import sys
import json
import argparse

sys.path.append('./')

import torch
import trimesh
import numpy as np
import matplotlib as mpl
from tqdm.auto import tqdm
from typing import Dict, Tuple
from PIL import Image
from matplotlib import pyplot as plt
from omegaconf import OmegaConf

# PyTorch3D imports for mesh rendering
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    MeshRenderer,
    MeshRasterizer,
    RasterizationSettings,
    SoftPhongShader,
    TexturesAtlas,
    FoVPerspectiveCameras,
    look_at_view_transform,
    PointLights,
)

from micmatch.utils.geometry_util import laplacian_decomposition


def _label_palette(num_colors: int) -> np.ndarray:
    """
    Create a reproducible color palette of shape (num_colors, 3) in [0,1].
    """
    colors = {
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

    if num_colors <= len(colors):
        return np.asarray(list(colors.values()))[:num_colors], list(colors.keys())[:num_colors]
    else:
        raise ValueError("Number of colors requested is greater than the number of colors in the base palette.")

    # base = np.array([
    #     [0.894, 0.102, 0.110],  # red        (#e41a1c)
    #     [0.216, 0.494, 0.722],  # blue       (#377eb8)
    #     [0.302, 0.686, 0.290],  # green      (#4daf4a)
    #     [0.596, 0.306, 0.639],  # purple     (#984ea3)
    #     [1.000, 0.498, 0.000],  # orange     (#ff7f00)
    #     [1.000, 1.000, 0.200],  # yellow     (#ffff33)
    #     [0.651, 0.337, 0.157],  # brown      (#a65628)
    #     [0.969, 0.506, 0.749],  # pink       (#f781bf)
    #     [0.600, 0.600, 0.600],  # gray       (#999999)
    #     [0.7372549019607844,   0.7411764705882353, 0.13333333333333333], # olive
    #     [0.09019607843137255,  0.7450980392156863, 0.8117647058823529],  # cyan
    # ], dtype=np.float32)
    # names = ["red", "blue", "green", "purple", "orange", "yellow", "brown", "pink", "gray", "olive", "cyan"]
    # if num_colors <= base.shape[0]:
    #     return base[:num_colors], names[:num_colors]
    # else:
    #     raise ValueError("Number of colors requested is greater than the number of colors in the base palette.")

def recenter(mesh):
    '''
    move a pair of meshes to the center of the first mesh's bounding box
    mesh & mesh simp: pytorch3d Meshes
    '''
    bbox = mesh.get_bounding_boxes() # [1, 3, 2]
    center = bbox.mean(2)
    n = mesh.verts_list()[0].shape[0]
    mesh.offset_verts_(-center.repeat(n, 1))


def render_front_back_with_pix_to_face(
    vertices,
    faces,
    face_labels,
    image_size: int = 512,
    dist: float = None,
    azim_front: float = 0.0,
    azim_back: float = 180.0,
    elev_front: float = 0.0,
    elev_back: float = 0.0,
    device = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Render a mesh with per-face integer labels into two views (front/back) using PyTorch3D.

    Inputs:
    - vertices: (V, 3) float32 array/tensor in world units
    - faces: (F, 3) int64 array/tensor indexing into vertices
    - face_labels: (F,) int array/tensor with per-face integer colors/segments
    - image_size: output image size (square)
    - dist: camera distance for look_at_view_transform
    - device: torch device or string; if None, auto-select cuda if available

    Returns a dict with:
    {
        'front': {
            'image': (H, W, 3) uint8 numpy array,
            'pix_to_face': (H, W, K) int32 numpy array
        },
        'back': { ... }
    }

    Note: pix_to_face stores face indices for up to K faces per pixel; -1 denotes background.
    """
    # Resolve device
    if device is None:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    else:
        device = torch.device(device)

    # Convert inputs to tensors on device
    if isinstance(vertices, np.ndarray):
        verts = torch.from_numpy(vertices).float().to(device)
    else:
        verts = vertices.to(device).float()

    if isinstance(faces, np.ndarray):
        faces_idx = torch.from_numpy(faces).long().to(device)
    else:
        faces_idx = faces.to(device).long()

    if isinstance(face_labels, np.ndarray):
        labels = torch.from_numpy(face_labels).long().to(device)
    else:
        labels = face_labels.to(device).long()

    # Build per-face color atlas (F, 1, 1, 3) -> TexturesAtlas expects (N, F, T, T, 3)
    num_faces = faces_idx.shape[0]
    palette, names = _label_palette(len(torch.unique(labels)))
    label_2_color = {label.item(): k for k, label in enumerate(torch.unique(labels))}
    face_colors = torch.from_numpy(np.asarray([palette[label_2_color[label.item()]] for label in labels])).to(device)  # (F, 3) in [0,1]
    face_color_ids = torch.from_numpy(np.asarray([label_2_color[label.item()] for label in labels])).long()
    atlas = face_colors.view(num_faces, 1, 1, 3).unsqueeze(0)  # (1, F, 1, 1, 3)
    textures = TexturesAtlas(atlas=atlas)

    color_name_dict = {k: name for k, name in enumerate(names)}

    # Build mesh (batch size 1)
    meshes = Meshes(verts=[verts], faces=[faces_idx], textures=textures)

    recenter(meshes)

    bb = meshes.get_bounding_boxes()
    camera_dist = bb.abs().max() * (np.random.rand() * 0.5 + 2)

    if dist is None:
        dist = camera_dist

    # Rasterization and rendering setup
    raster_settings = RasterizationSettings(
        image_size=image_size,
        blur_radius=0.0,
        faces_per_pixel=1,
        perspective_correct=False,
    )

    # Simple white point light to make colors visible with Phong shader
    lights = PointLights(device=device, location=[[2.0, 2.0, 2.0]], ambient_color=((0.9, 0.9, 0.9),))

    # Helper to render for a given azimuth
    def render_for_azim(azim_deg: float, elev_deg: float = 0) -> Tuple[np.ndarray, np.ndarray]:
        R, T = look_at_view_transform(dist=dist, elev=elev_deg, azim=azim_deg, device=device)
        cameras = FoVPerspectiveCameras(device=device, R=R, T=T)
        rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
        shader = SoftPhongShader(device=device, cameras=cameras, lights=lights)
        renderer = MeshRenderer(rasterizer=rasterizer, shader=shader)

        # We need pix_to_face, which comes from the rasterizer fragments
        fragments = rasterizer(meshes)
        images = shader(fragments, meshes)

        # Convert to uint8 HxWx3
        rgb = images[0, ..., :3].clamp(0, 1)
        rgb_np = (rgb.detach().cpu().numpy() * 255.0).astype(np.uint8)
        p2f_np = fragments.pix_to_face[0].detach().cpu().numpy().astype(np.int32)
        return rgb_np, p2f_np

    front_img, front_p2f = render_for_azim(azim_front, elev_deg=elev_front)
    back_img, back_p2f = render_for_azim(azim_back, elev_deg=elev_back)

    return {
        'front': {
            'image': front_img,
            'pix_to_face': front_p2f,
        },
        'back': {
            'image': back_img,
            'pix_to_face': back_p2f,
        }, 
        'color_name_dict': color_name_dict,
        'face_colors': face_color_ids
    }


"""
Process the segmentation results and renderings
"""
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=str)
    args = parser.parse_args()
    base_config = OmegaConf.load(args.config)
    cli_config = OmegaConf.create(vars(args))
    configs = OmegaConf.merge(base_config, cli_config)

    NUM_PARTS = configs.processing.num_parts
    SEGMENTATION_RESULT_DIR = os.path.join(configs.clustering.dump_dir, 'cluster_out')
    OUTPUT_DIR = configs.rendering.output_dir
    DATASET_DIR = configs.dataset.data_path

    seg_files = os.listdir(SEGMENTATION_RESULT_DIR)

    mpl.use('Agg')

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    for seg in tqdm(seg_files):
        if not seg.endswith(f"_{NUM_PARTS:02d}.npy"):
            continue
        seg_result = np.load(os.path.join(SEGMENTATION_RESULT_DIR, seg))

        assert (len(np.unique(seg_result)) == NUM_PARTS)

        base_filename = seg[:seg[:seg.rfind('_')].rfind('_')]

        mesh_filename = base_filename + ".off"

        mesh = trimesh.load(os.path.join(DATASET_DIR, mesh_filename), process=False)

        vertices = mesh.vertices
        faces = mesh.faces

        vertices -= np.mean(vertices, axis=0)
        # normalize verts by sqrt face area
        old_sqrt_area = laplacian_decomposition(verts=vertices, faces=faces, k=1)[-1]
        vertices /= old_sqrt_area

        if hasattr(configs.rendering, 'azim_front'):
            azim_front = configs.rendering.azim_front
        else:
            azim_front = 0.0

        if hasattr(configs.rendering, 'azim_back'):
            azim_back = configs.rendering.azim_back
        else:
            azim_back = 180.0

        if hasattr(configs.rendering, 'elev_front'):
            elev_front = configs.rendering.elev_front
        else:
            elev_front = 0.0

        if hasattr(configs.rendering, 'elev_back'):
            elev_back = configs.rendering.elev_back
        else:
            elev_back = 0.0

        render_result = render_front_back_with_pix_to_face(vertices, faces, seg_result,
                                                           azim_front=azim_front, azim_back=azim_back,
                                                           elev_front=elev_front, elev_back=elev_back)

        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR, exist_ok=True)

        with open(os.path.join(OUTPUT_DIR, base_filename + ".json"), 'w') as f:
            json.dump(render_result['color_name_dict'], f)

        torch.save(render_result['face_colors'], os.path.join(OUTPUT_DIR, base_filename + "_face_colors.pt"))

        torch.save(render_result['front']['pix_to_face'], os.path.join(OUTPUT_DIR, base_filename + "_front_pix_to_face.pt"))
        torch.save(render_result['back']['pix_to_face'], os.path.join(OUTPUT_DIR, base_filename + "_back_pix_to_face.pt"))

        plt.imshow(render_result['front']['image'])
        plt.axis('off')
        plt.savefig(os.path.join(OUTPUT_DIR, base_filename + "_front.png"))
        plt.imshow(render_result['back']['image'])
        plt.axis('off')
        plt.savefig(os.path.join(OUTPUT_DIR, base_filename + "_back.png"))
