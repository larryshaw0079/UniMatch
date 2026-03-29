import os
import shutil

import cv2
import trimesh
import supervision as sv
import torch
import numpy as np
import matplotlib.pyplot as plt
import meshplot as mp
import matplotlib.colors
import pyvista as pv
from featup.util import pca, remove_axes, norm, unnorm
from supervision.draw.color import ColorPalette


plt.switch_backend('agg')


def get_base_cmap(n_vert, pc=False):
    """
    Outputs a white or red colormap for each point. Red one is usually used for point clouds.

    Parameters
    ----------------------------
    n_vert : int - number of vertices
    pc     : bool - Specify if the colormap concerns a point cloud.

    Output
    ---------------------------
    cmap : (n_vert,3) with each line filled with [1,1,1] or [1,0,0]
    """
    if pc:
        return np.tile([1, 0, 0], (n_vert, 1))

    return np.ones((n_vert, 3))


def get_cmap(cmap, colormap='viridis'):
    """
    Outputs a RGB-valued colormap from scalar values. Uses all matplotlib colormap and a binary
    red-white one.

    Parameters
    ----------------------------
    cmap     : (n,) scalar values for quantities
    colormap : str - Name of the colormap. 'binary' sets positive values to red and others to white.

    Output
    ---------------------------
    cmap : (n,3) colormap
    """
    if colormap == 'binary':
        inds = cmap > 0
        cmap = np.ones((len(cmap), 3))
        cmap[inds, 1:] = 0

    else:
        # normalize and transform with matplotlib
        cmap = (cmap - np.min(cmap)).astype(float)
        cmap /= np.max(cmap)
        cmap = plt.get_cmap(colormap)(cmap)[:, :3]

    return cmap


def color_list(n):
    """
    Outputs a list of n evenly spaced colors.

    Parameters
    ----------------------------
    n : int - number of colors

    Output
    ---------------------------
    colors : (n,3) - n different colors
    """
    cm = plt.get_cmap('rainbow')
    colors = np.array([cm(1. * i / (n - 1))[:3] for i in range(n)])
    return colors


def base_colors():
    """
    Outputs the list of base colors from matplotlib when doing plots

    Output
    -------------------------
    base_colors : list of standard colors of matplotlib.
    """
    return plt.rcParams['axes.prop_cycle'].by_key()['color']


def normalize(f, vmin=0, vmax=1):
    """
    Normalize a function or a set of functions between vmin and vmax

    Parameters
    ----------------------------
    f : (n,) or (n,p) - one or multiple functions
    vmin : minimum value for the normalized function(s)
    vmax : maximum value for the normalized function(s)

    Output
    ---------------------------
    f_normalized : (n,) or (n,p) - normalized function(s)
    """
    if f.ndim == 1:
        f_norm = f - np.min(f)
        f_norm = vmin + (vmax - vmin) * f_norm / np.max(f_norm)

    else:
        f_norm = f - np.min(f, axis=0, keepdims=True)
        f_norm = vmin + (vmax - vmin) * f_norm / np.max(f_norm, axis=0, keepdims=True)

    return f_norm


def vertices_to_rgb_basic(vertices):
    """
    Transforms (x,y,z) coordinates into RGB values using normalization

    Parameters
    ----------------------------
    vertices : (n,3) - x,y,z coordinates of vertices

    Output
    ----------------------------
    cmap : (n,3) RGB value for each vertex
    """
    cmap = normalize(vertices, vmin=0, vmax=1)
    return cmap


def vertices_to_rgb_pretty(vertices, param=[-2, -1, 3]):
    """
    Transforms (x,y,z) coordinates into RGB values using a prettier procedure, parametrized by
    a rearangement of the array [1,2,3] up to sign flip and column reordering.
    Default parameter value is [-2, -1, 3].

    Parameters
    ----------------------------
    vertices : (n,3) - x,y,z coordinates of vertices
    param    : (3,) - rearangement of the [1,2,3] array up to sign flip and column reordering.

    Output
    ----------------------------
    cmap : (n,3) RGB value for each vertex
    """
    param = np.asarray(param)

    if np.any(np.sort(np.abs(param)) != np.arange(1, 4)):
        raise ValueError("'param' should use a reorganization of \
                          [1,2,3] up to sign flip and column switch")

    # Invert some colors and switch some channels
    cmap = np.sign(param)[None, :] * vertices
    cmap = cmap[:, np.abs(param) - 1]

    cmap = normalize(np.cos(normalize(cmap)))

    return cmap


def digitize_cmap(cmap, n_colors):
    """
    Digitize a colormap into a finite number of colors for each channel

    Parameters
    ----------------------------
    cmap     : (n,) or (n,3) - scalar or RGB values.
    n_colors : int - number of colors for each coordinate.

    Output
    ----------------------------
    cmap_new : (n,) or (n,3) quantized values
    """
    # Trick is to use the midpoints as bins
    bins = np.linspace(0, 1, n_colors)
    midpoints = (bins[1:] + bins[:-1]) / 2

    cmap = bins[np.digitize(cmap, midpoints)]

    return cmap


def vert2rgb(vertices, pretty=False, param=[-2, -1, 3], n_colors=-1):
    """
    Convert (x,y,z) coordinates of vertices to RGB values, using either `vertices_to_rgb_basic` or
    `vertices_to_rgb_basic`.

    If n_colors is specified as a positive integer, each channel only supports the given number of
    colors.

    Parameters
    ----------------------------
    vertices : (n,3) - x,y,z coordinates of vertices
    pretty   : bool - whether to use the 'pretty' procedure.
    param    : (3,) - rearangement of the [1,2,3] array up to sign flip and column reordering. Only
               used if `pretty` is set to "True".
    n_colors : int - If positive, limits the number of possible colors per channel

    Output
    ----------------------------
    cmap : (n,3) RGB value for each vertex
    """
    if pretty:
        cmap = vertices_to_rgb_pretty(vertices, param=param)
    else:
        cmap = vertices_to_rgb_basic(vertices)

    if n_colors > 0:
        cmap = digitize_cmap(cmap, n_colors)

    return cmap


def vert2_rgb_mesh(mesh, pretty=False, param=[-2, -1, 3], n_colors=-1):
    """
    Similar to `vert2rgb` but takes a TriMesh as an input.
    """
    cmap = vert2rgb(mesh.vertlist, pretty=pretty, param=param, n_colors=n_colors)
    return cmap


def rotate_mesh(vertices, rotation=None):
    """
    rotate one vertex or multiple vertices with a given rotation

    Parameters
    ----------------------------
    vertices : (n,3) or (3,) - x,y,z coordinates of vertices
    rotation : (3,3) - matrix of rotation

    Output
    ----------------------------
    rotated_vertices : (n,3) or (3,) rotated vertices
    """
    if rotation is None:
        return vertices

    return vertices @ rotation.T


def get_smooth_shading(flat=False):
    """
    Some basic shading parameters for rough texture

    Parameters
    ----------------------------
    flat : bool - whether to use flat faces or not

    Output
    ----------------------------
    shading : shading parameters for meshplot
    """
    shading = {"flat": flat, "metalness": 0.25, "reflectivity": 0, "roughness": .9}

    return shading


def _find_shading(shading=None, pretty=False, flat=False):
    """
    Compute some basic shading and update it with given values

    Parameters
    ---------------------------
    shading : dict - shading parameters to enforce
    pretty  : bool - if True, uses `get_smooth_shading`
    flat    : bool - whether to use flat shading or smooth
    """
    new_shading = dict()
    if pretty:
        new_shading = get_smooth_shading(flat=flat)

    if shading is not None:
        new_shading.update(shading)

    return new_shading


def _find_cmap(mesh1, cmap=None, colormap='viridis'):
    """
    Returns either the cmap itself, white values or transforms
    scalar values into RGB values.

    Parameters
    ---------------------------
    mesh1     : TriMesh - must have n_vertices and n_faces attributes
    cmap      : None, or (n,3) or (n,) - nothing, RGB or scalar values
    colormap  : colormap to use when converting scalar to RGB
    """
    if cmap is None:
        cmap = get_base_cmap(mesh1.n_vertices, pc=(mesh1.n_faces == 0))
    elif cmap.ndim == 1:  # Scalar quantity
        cmap = get_cmap(cmap, colormap=colormap)

    return cmap


#######################################################################################################################
# Methods
#######################################################################################################################

def plot(mesh1, cmap=None, points=None, cmap_p=None, rotation=None, colormap='viridis',
         shading=None, shading_p=None, flat=True, pretty=False, point_size=None):
    """
    Plot a mesh (or a point cloud) with a pointcloud on top of it

    Parameters
    -----------------------------
    mesh1      : TriMesh - mesh to plot
    cmap       : (n,3) RGB values or (n,) scalar values for each face or vertex
    points     : int or (m,) for single or multiple landmarks, or (m,3) coordinates of an eventual
                 point cloud to plot
    cmap_p     : (m,3) RGB values or (m,) scalar values for each point
    rotation   : (3,3) rotation matrix
    colormap   : str - matplotlib name of a colormap, or "binary" if cmap only takes values 0 and 1
    shading    : dict - shading values of the mesh for meshplot plots
    shading_p  : dict - shading values of the point cloud for meshplot plots
    flat       : bool - whether to use flat shading
    pretty     : sets some Matlab-like shading parameters
    point_size : point size of the point cloud. Will be automatically computed else.

    Output
    ------------------------------
    Viewer - meshplot.Viewer class
    """
    # Obtain shadings
    shading_m = {}
    if pretty:
        shading_m = get_smooth_shading(flat=flat)
    if shading is not None:
        shading_m.update(shading)
        if 'flat' not in shading.keys():
            shading_m['flat'] = flat
    if shading is None and not pretty:
        shading_m['flat'] = flat

    # Compute RGB colormap
    if cmap is None:
        cmap = get_base_cmap(mesh1.n_vertices, pc=(mesh1.n_faces == 0))
    elif cmap.ndim == 1:  # Scalar quantity
        cmap = get_cmap(cmap, colormap=colormap)

    # Rotate vertices
    vertices = rotate_mesh(mesh1.vertlist, rotation=rotation)
    faces = mesh1.facelist

    p = mp.plot(vertices, faces, c=cmap, shading=shading_m)

    # When adding a point_cloud
    if points is not None:
        # Obtain shading
        if shading_p is None:
            shading_p = {}
        if point_size is not None:
            shading_p['point_size'] = point_size
        elif 'point_size' not in shading_p.keys():
            mesh_area = mesh1.area
            if mesh_area is not None:
                shading_p['point_size'] = .1 * np.sqrt(mesh_area)

        # Get points coordinates
        if type(points) is list or np.issubdtype(type(points), np.integer) or (points.ndim == 1):
            points = vertices[points]
            if points.ndim == 1:
                points = points[None, :]
        else:
            points = rotate_mesh(points, rotation=rotation)

        # Get the point cloud colormap
        if cmap_p is not None and cmap_p.ndim == 1:
            cmap_p = get_cmap(cmap_p, colormap=colormap)

        p.add_points(points, c=cmap_p, shading=shading_p)

    return p


def plot_lines(mesh1, mesh2, p2p, n_points=10, pretty=False, dist_ratio=1, rotation=None,
               rev=False, shading=None, param=[-2, -1, 3], flat=False):
    """
    Plot two meshes in correspondences with mathcing colors and some random lines between
    correspondences

    Parameters
    -----------------------------
    mesh1      : TriMesh - first mesh to plot
    mesh2      : TriMesh - second mesh to plot
    p2p        : (n2,) assignment from vertices of mesh2 to vertices on mesh1. Can be a (n,3) matrix
                 of barycentric coordinates
    n_points   : int number of lines to plot
    pretty     : sets some Matlab-like shading parameters
    dist_ratio : float - space between the two meshes is set as 1/dist_ratio* width1
    rotation   : (3,3) rotation matrix
    rev        : bool - reverse the colormap
    colormap   : str - matplotlib name of a colormap, or "binary" if cmap only takes values 0 and 1
    shading    : dict - shading values of the mesh for meshplot plots
    param      : transformation of [1,2,3] up to swap and sign flips.
    flat       : bool - whether to use flat shading

    Output
    ------------------------------
    Viewer - meshplot.Viewer class
    """
    # Compute colormap from RGB coordinates and parameters
    cmap1 = vert2rgb(rotate_mesh(mesh1.vertlist, rotation=rotation),
                     pretty=pretty, param=param)
    if rev:
        cmap1 = 1 - cmap1

    # Set shading
    shading_m = {}
    if pretty:
        shading_m = get_smooth_shading(flat=flat)
    if shading is not None:
        shading_m.update(shading)

    # Set the colormaps using the pointwise
    if p2p.ndim == 1:
        cmap2 = cmap1[p2p]
    else:
        assert p2p.shape == (mesh2.n_vertices, mesh1.n_vertices), 'Pb with p2p dimension'
        cmap2 = p2p @ cmap1

    # Compute the center of mass
    if mesh1.vertex_areas is not None:
        cm1 = np.average(mesh1.vertlist, axis=0, weights=mesh1.vertex_areas)
    else:
        cm1 = mesh1.mean(axis=0)
    if mesh2.vertex_areas is not None:
        cm2 = np.average(mesh2.vertlist, axis=0, weights=mesh2.vertex_areas)
    else:
        cm2 = mesh2.mean(axis=0)

    # Center both mesg
    vert1 = mesh1.vertlist - cm1[None, :]
    vert1 = rotate_mesh(vert1, rotation=rotation)

    vert2 = mesh2.vertlist - cm2[None, :]
    vert2 = rotate_mesh(vert2, rotation=rotation)

    # Translate second mesh
    xmin1, xmax1 = vert1[:, 0].min(), vert1[:, 0].max()
    xmin2 = vert2[:, 0].min()

    transl_x = xmax1 - xmin2 + (xmax1 - xmin1) / dist_ratio
    transl = np.array([transl_x, 0, 0])

    vert2 += transl[None, :]

    # Extract poins from which to draw lines
    fps2 = mesh2.extract_fps(n_points, geodesic=False)

    p = mp.plot(vert1, mesh1.facelist, c=cmap1, shading=shading_m)
    p.add_mesh(vert2, mesh2.facelist, c=cmap2, shading=shading_m)

    for ind in fps2:
        p.add_lines(vert1[p2p[ind]], vert2[ind],
                    shading={"line_color": matplotlib.colors.to_hex(cmap2[ind])})


def double_plot(mesh1, mesh2, cmap1=None, cmap2=None, pretty=False, rotation=None, shading=None,
                colormap='viridis', colormap2=None, flat=False, shading2=None):
    """
    Plot two meshes (or a point clouds) on two different windows

    Parameters
    -----------------------------
    mesh1      : TriMesh - first mesh to plot
    mesh1      : TriMesh - second mesh to plot
    cmap1      : (n,3) RGB values or (n,) scalar values for each face or vertex of the first mesh
    cmap2      : (n,3) RGB values or (n,) scalar values for each face or vertex of the second mesh
    rotation   : (3,3) rotation matrix
    colormap   : str - matplotlib name of a colormap, or "binary" if cmap only takes values 0 and 1
    colormap2  : str - matplotlib name of a colormap, or "binary" if cmap only takes values 0 and 1.
                 If specified will be applied only to cmap2
    shading    : dict - shading values of the first mesh for meshplot plots
    shading2   : dict - shading values of the second mesh for meshplot plots
    flat       : bool - whether to use flat shading
    pretty     : sets some Matlab-like shading parameters

    Output
    ------------------------------
    Viewer - meshplot.Subplot class
    """
    # Get colormaps parameters and shadings
    if colormap2 is None:
        colormap2 = colormap

    shading_m1 = _find_shading(shading=shading, pretty=pretty, flat=flat)
    if shading2 is None:
        shading_m2 = shading_m1
    else:
        shading_m2 = _find_shading(shading=shading2, pretty=pretty, flat=flat)

    # Obtain RGB colormaps
    cmap1 = _find_cmap(mesh1, cmap=cmap1, colormap=colormap)
    cmap2 = _find_cmap(mesh2, cmap=cmap2, colormap=colormap2)

    vertices_1 = rotate_mesh(mesh1.vertlist, rotation=rotation)
    faces_1 = mesh1.facelist

    vertices_2 = rotate_mesh(mesh2.vertlist, rotation=rotation)
    faces_2 = mesh2.facelist

    d = mp.subplot(vertices_1, faces_1, c=cmap1, s=[2, 2, 0], shading=shading_m1)
    p = mp.subplot(vertices_2, faces_2, c=cmap2, s=[2, 2, 1], shading=shading_m2, data=d)

    return p


def plot_p2p(mesh1, mesh2, p2p, rotation=None, pretty=False, rev=False, shading=None, n_colors=-1,
             param=[-2, -1, 3], flat=False):
    """
    Plot two meshes in correspondences on two separate Viewers.

    Parameters
    -----------------------------
    mesh1      : TriMesh - first mesh to plot
    mesh2      : TriMesh - second mesh to plot
    p2p        : (n2,) assignment from vertices of mesh2 to vertices on mesh1. Can be a (n,3) matrix
                 of barycentric coordinates
    pretty     : sets some Matlab-like shading parameters
    rotation   : (3,3) rotation matrix
    rev        : bool - reverse the colormap
    shading    : dict - shading values of the mesh for meshplot plots
    param      : transformation of [1,2,3] up to swap and sign flips - used if `pretty`
    flat       : bool - whether to use flat shading
    n_colors   : int - if positive, restricts the number of colors per x,y and z coordinates

    Output
    ------------------------------
    Viewer - meshplot.Viewer class
    """
    # Obtain the RGB values from coordinates
    cmap1 = vert2rgb(rotate_mesh(mesh1.vertlist, rotation=rotation),
                     pretty=pretty, param=param, n_colors=n_colors)

    if rev:
        cmap1 = 1 - cmap1

    # Set shadings
    shading_m = {}
    if pretty:
        shading_m = get_smooth_shading(flat=flat)
    if shading is not None:
        shading_m.update(shading)

    # Transfer the colormap using the pointwise map
    if p2p.ndim == 1:
        cmap2 = cmap1[p2p]
    else:
        assert p2p.shape == (mesh2.n_vertices, mesh1.n_vertices), 'Pb with p2p dimension'
        cmap2 = p2p @ cmap1

    return double_plot(mesh1, mesh2, cmap1=cmap1, cmap2=cmap2, rotation=rotation, shading=shading_m)


def save_renderings(batched_renderings, render_dir):
    '''
    batched_renderings: [total_views, H, W, 3]
    '''
    if os.path.exists(render_dir):
        shutil.rmtree(render_dir)
    os.makedirs(render_dir, exist_ok=True)
    for i in range(len(batched_renderings)):
        plt.imsave(f"{render_dir}/view_{i}.png", batched_renderings[i].cpu().numpy().clip(0, 1))


@torch.no_grad()
def plot_featup_feats(image, lr, hr, show=False, save_path=None):
    assert len(image.shape) == len(lr.shape) == len(hr.shape) == 3

    # seed_everything(0)
    [lr_feats_pca, hr_feats_pca], _ = pca([lr.unsqueeze(0), hr.unsqueeze(0)])
    plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(image.detach().cpu())
    ax[0].set_title("Image")
    ax[1].imshow(lr_feats_pca[0].permute(1, 2, 0).detach().cpu())
    ax[1].set_title("Original Features")
    ax[2].imshow(hr_feats_pca[0].permute(1, 2, 0).detach().cpu())
    ax[2].set_title("Upsampled Features")
    remove_axes(ax)

    if save_path is not None:
        plt.savefig(save_path)

    if show:
        plt.show()


def visualize_omni_results(image_path, boxes=None, masks=None, points=None, labels=None, point_labels=None,
                           save_path=None, show=False):
    img = cv2.imread(image_path)  # [INFO] the shape of cv2 image is (h, w, 3)

    annotated_frame = img.copy()

    if boxes is not None or masks is not None:
        assert labels is not None
        class_ids = np.array(list(range(len(labels))))

        detections = sv.Detections(
            xyxy=boxes,  # (n, 4)
            mask=masks.astype(bool) if masks is not None else None,  # (n, h, w)
            class_id=class_ids
        )

        if boxes is not None:
            box_annotator = sv.BoxAnnotator(color=ColorPalette.DEFAULT)
            annotated_frame = box_annotator.annotate(annotated_frame, detections=detections)

        label_annotator = sv.LabelAnnotator(color=ColorPalette.DEFAULT, text_padding=1)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

        if masks is not None:
            mask_annotator = sv.MaskAnnotator(color=ColorPalette.DEFAULT)
            annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)

    if points is not None:
        # assert point_labels is not None
        # point_ids = np.array(list(range(len(points))))

        if point_labels is None:
            key_points = sv.KeyPoints(xy=points[:, None, :], class_id=None)

            vertex_annotator = sv.VertexAnnotator(color=sv.Color.RED, radius=5)

            annotated_frame = vertex_annotator.annotate(
                scene=annotated_frame,
                key_points=key_points,
            )
        else:
            key_points = sv.KeyPoints(xy=points[None, :, :], class_id=None)

            vertex_annotator = sv.VertexLabelAnnotator(color=sv.Color.RED, text_color=sv.Color.WHITE,
                                                       border_radius=4, text_padding=2, text_scale=0.6)

            annotated_frame = vertex_annotator.annotate(
                scene=annotated_frame,
                key_points=key_points,
                labels=point_labels
            )

    if show:
        cv2.imshow("", annotated_frame)

    if save_path is not None:
        cv2.imwrite(save_path, annotated_frame)

    return annotated_frame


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


def visualize_mesh_bounds(mesh, bbox, head_face=None, end_face=None, left_side_face=None, right_side_face=None, axes=None, plotter_args=None):
    if plotter_args is None:
        pl = pv.Plotter()
    else:
        pl = pv.Plotter(**plotter_args)
    _ = pl.add_mesh(mesh)

    if head_face is not None:
        _ = pl.add_mesh(head_face, color='blue', line_width=5)

    if end_face is not None:
        _ = pl.add_mesh(end_face, color='red', line_width=5)

    if left_side_face is not None:
        _ = pl.add_mesh(left_side_face, color='yellow', line_width=5)

    if right_side_face is not None:
        _ = pl.add_mesh(right_side_face, color='green', line_width=5)

    if axes is not None:
        center = pv.merge(bbox).points.mean(axis=0)
        scale = bbox.length / 2
        transform = pv.Transform().scale(scale).rotate(axes.T).translate(center)
        axes_assembly = pv.AxesAssemblySymmetric(user_matrix=transform.matrix)
        _ = pl.add_actor(axes_assembly)

    return pl


def get_colored_mesh(V, F, FL, on='vertex'):
    """
    Export a mesh with per-face segmentation labels into a colored PLY file.

    Parameters:
    - V (np.ndarray): Vertices array of shape (N, 3)
    - F (np.ndarray): Faces array of shape (M, 3)
    - FL (np.ndarray): Face labels of shape (M,)
    - filename (str): Output filename
    """
    assert V.shape[1] == 3
    assert F.shape[1] == 3
    if on == 'vertex':
        assert V.shape[0] == FL.shape[0]
    elif on == 'face':
        assert F.shape[0] == FL.shape[0]
    else:
        raise ValueError

    # Generate distinct colors for each unique label
    unique_labels = np.unique(FL)
    colormap = plt.cm.get_cmap("tab20", len(unique_labels))
    label_to_color = {
        label: (np.array(colormap(i)[:3]) * 255).astype(np.uint8)
        for i, label in enumerate(unique_labels)
    }

    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    FL = np.squeeze(FL)

    if on == 'vertex':
        for i, vert in enumerate(V):
            label = FL[i]
            color = label_to_color[label]
            color_with_alpha = np.append(color, 255)  # Add alpha value
            mesh.visual.vertex_colors[i] = color_with_alpha
    elif on == 'face':
        for i, face in enumerate(F):
            label = FL[i]
            color = label_to_color[label]
            color_with_alpha = np.append(color, 255)  # Add alpha value
            mesh.visual.face_colors[i] = color_with_alpha
    else:
        raise ValueError

    return mesh
