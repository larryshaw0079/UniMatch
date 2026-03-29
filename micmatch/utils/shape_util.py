import os
import numpy as np
import torch
import trimesh
import networkx as nx
import open3d as o3d

import pywavefront
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn import neighbors
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import Textures, Materials
from pytorch3d.renderer.cameras import look_at_view_transform

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


def compute_geodesic_distmat(verts, faces):
    """
    Compute geodesic distance matrix using Dijkstra algorithm

    Args:
        verts (np.ndarray): array of vertices coordinates [n, 3]
        faces (np.ndarray): array of triangular faces [m, 3]

    Returns:
        geo_dist: geodesic distance matrix [n, n]
    """
    NN = 500

    # get adjacency matrix
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    vertex_adjacency = mesh.vertex_adjacency_graph
    assert nx.is_connected(vertex_adjacency), 'Graph not connected'
    vertex_adjacency_matrix = nx.adjacency_matrix(vertex_adjacency, range(verts.shape[0]))
    # get adjacency distance matrix
    graph_x_csr = neighbors.kneighbors_graph(verts, n_neighbors=NN, mode='distance', include_self=False)
    distance_adj = csr_matrix((verts.shape[0], verts.shape[0])).tolil()
    distance_adj[vertex_adjacency_matrix != 0] = graph_x_csr[vertex_adjacency_matrix != 0]
    # compute geodesic matrix
    geodesic_x = shortest_path(distance_adj, directed=False)
    if np.any(np.isinf(geodesic_x)):
        print('Inf number in geodesic distance. Increase NN.')
    return geodesic_x


def read_shape(file, as_cloud=False):
    """
    Read mesh from file.

    Args:
        file (str): file name
        as_cloud (bool, optional): read shape as point cloud. Default False
    Returns:
        verts (np.ndarray): vertices [V, 3]
        faces (np.ndarray): faces [F, 3] or None
    """
    if as_cloud:
        verts = np.asarray(o3d.io.read_point_cloud(file).points)
        faces = None
    else:
        mesh = o3d.io.read_triangle_mesh(file)
        verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)

    return verts, faces


def write_off(file, verts, faces):
    with open(file, 'w') as f:
        f.write("OFF\n")
        f.write(f"{verts.shape[0]} {faces.shape[0]} {0}\n")
        for x in verts:
            f.write(f"{' '.join(map(str, x))}\n")
        for x in faces:
            f.write(f"{len(x)} {' '.join(map(str, x))}\n")


def write_color_mesh(output_path, verts, faces, face_cls, color_map):
    # Now color the facees according to the predicted class
    face_colors = np.zeros((len(faces), 4), dtype=np.uint8)
    # print(face_colors.shape, face_cls.shape, color_map.shape)

    for i in range(len(faces)):
        face_colors[i][0:3] = color_map[face_cls[i]] * 255
        face_colors[i][-1] = 255

    # Create trimesh
    scene = trimesh.Scene()
    output_mesh = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
    )
    output_mesh.visual.face_colors = face_colors
    scene.add_geometry(output_mesh, node_name="output")
    _ = scene.export(output_path)


def normalize_mesh(verts):
    class Normalizer:
        @classmethod
        def get_bounding_box_normalizer(cls, x):
            shift = torch.mean(x, dim=0)
            scale = torch.max(torch.norm(x - shift, p=1, dim=1))
            return Normalizer(scale=scale, shift=shift)

        @classmethod
        def get_bounding_sphere_normalizer(cls, x):
            shift = torch.mean(x, dim=0)
            scale = torch.max(torch.norm(x - shift, p=2, dim=1))
            return Normalizer(scale=scale, shift=shift)

        def __init__(self, scale, shift):
            self._scale = scale
            self._shift = shift

        def __call__(self, x):
            return (x - self._shift) / self._scale

        def get_de_normalizer(self):
            inv_scale = 1 / self._scale
            inv_shift = -self._shift / self._scale
            return Normalizer(scale=inv_scale, shift=inv_shift)

    normalizer = Normalizer.get_bounding_sphere_normalizer(verts)

    verts = normalizer(verts)

    return verts


def color_mesh_and_save(vertices, faces, face_cls, colors, output_filename="test.obj"):
    # Now color the facees according to the predicted class
    face_colors = torch.zeros((len(faces), 4), dtype=torch.uint8)

    for i in range(len(faces)):
        face_colors[i][0:3] = torch.tensor(colors[face_cls[i]]) * 255
        face_colors[i][-1] = 255

    # Create trimesh
    scene = trimesh.Scene()
    output_mesh = trimesh.Trimesh(
        vertices=vertices.cpu().numpy(),
        faces=faces.cpu().numpy(),
    )
    output_mesh.visual.face_colors = face_colors.cpu().numpy()
    scene.add_geometry(output_mesh, node_name="output")
    _ = scene.export(output_filename)


def load_pytorch3d_mesh(filename, device=torch.device("cpu"), remesh_verts=-1, check_manifold=False, load_with_o3d=False):
    '''

    1. good explanation of obj file: https://pytorch3d.readthedocs.io/en/latest/modules/io.html#pytorch3d.io.load_obj
    2. In pytorch 3d, UV map is flipped by the Y-axis
    Source: https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/renderer/mesh/textures.py#L1220
    '''
    mesh = load_objs_as_meshes([filename], device=device)
    # for trimesh, process=False to not merge vertices, since pytorch3d doesnt merge vertices
    # for pywavefront, create_materials=True in case some materials encoded in usemtl in .obj file are missing
    wavefront = pywavefront.Wavefront(filename, create_materials=True)
    vertex_colors = np.array([vertex[3:6] for vertex in wavefront.vertices])
    assert len(vertex_colors) == len(mesh.verts_list()[0]), "Number of vertex colors does not match number of vertices"
    # assert 0 <= vertex_colors.min() and vertex_colors.max() <= 1, "Vertex colors are not in [0, 1]"
    # pytorch3d only loads uv texture from objs. if UV texture is missing, use vertex colors
    if mesh.textures is None :
        warnings.warn('[WARN] No textures found')
        mesh.textures = Textures(verts_rgb=[torch.tensor(vertex_colors, dtype=torch.float32)])
    return mesh


def get_uniform_SO3_RT(num_azimuth, num_elevation, distance, center, device="cpu", add_angle_azi=0, add_angle_ele=0):
    '''
    Get a bunch of camera extrinsics centered towards center with uniform distance in polar coordinates(elevation and azimuth)
    Args:
        num_elevation: int, number of elevation angles, excluding the poles
        num_azimuth: int, number of azimuth angles
        distance: radius of those transforms
        center: center around which the transforms are generated. Needs to be torch.tensor of shape [1, 3]
    Returns:
        rotation: torch.tensor of shape [num_views, 3, 3]
        translation: torch.tensor of shape [num_views, 3]
        Weirdly in pytorch3d y-axis is for world coordinate's up axis
        pytorch3d also has a weird as convention where R is right mulplied, so its actually the inverse of the normal rotation matrix
    '''
    grid = torch.zeros((num_elevation, num_azimuth, 2))  # First channel azimuth, second channel elevation
    azimuth = torch.linspace(0, 360, num_azimuth + 1)[:-1]
    elevation = torch.linspace(-90, 90, num_elevation + 2)[1:-1]
    grid[:, :, 0] = azimuth[None, :]
    grid[:, :, 1] = elevation[:, None]
    grid = grid.view(-1, 2)
    top_down = torch.tensor([[0, -90], [0, 90]])  # [2, 2]
    grid = torch.cat([grid, top_down], dim=0)  # [num_views, 2]
    azimuth = grid[:, 0] + add_angle_azi
    elevation = grid[:, 1] + add_angle_ele

    rotation, translation = look_at_view_transform(
        dist=distance, azim=azimuth, elev=elevation, device=device, at=center
    )
    return rotation, translation, azimuth, elevation


def recenter(mesh):
    '''
    move a pair of meshes to the center of the first mesh's bounding box
    mesh & mesh simp: pytorch3d Meshes
    '''
    bbox = mesh.get_bounding_boxes() # [1, 3, 2]
    center = bbox.mean(2)
    n = mesh.verts_list()[0].shape[0]
    mesh.offset_verts_(-center.repeat(n, 1))
