import os

import numpy
import torch
import igl


NUM_SAMPLES = 1024
WKS_DIM = 100
WKS_FACTOR = 1000


class MeshProcessor:
    '''
    Extracts all preprocessing-related data (sample points  for pointnet; wave-kernel-signature, etc.)
    '''

    def __init__(self, vertices, faces, ttype, source_dir=None, from_file=False,
                 cpuonly=False, load_wks_samples=False, load_wks_centroids=False,
                 compute_splu=True, load_splu=False):
        '''
        :param vertices:
        :param faces:
        :param ttype: the torch data type to use (float, half, double)
        :param source_dir: the directory to load the preprocessed data from; if given, will try to load the data before computing, if not given, always compute
        '''

        self.ttype = ttype
        self.num_samples = NUM_SAMPLES
        self.vertices = vertices.squeeze()
        self.faces = faces.squeeze()
        self.normals = igl.per_vertex_normals(self.vertices, self.faces)
        # self.__use_wks = use_wks
        self.samples = EasyDict()
        self.samples.xyz = None
        self.samples.normals = None
        self.samples.wks = None
        self.centroids = EasyDict()
        self.centroids.points_and_normals = None
        self.centroids.wks = None
        self.diff_ops = EasyDict()
        self.diff_ops.splu = EasyDict()
        self.diff_ops.splu.L = None
        self.diff_ops.splu.U = None
        self.diff_ops.splu.perm_c = None
        self.diff_ops.splu.perm_r = None
        self.diff_ops.frames = None
        self.diff_ops.rhs = None
        self.diff_ops.grad = None
        self.diff_ops.poisson_sys_mat = None
        self.faces_wks = None
        self.vert_wks = None
        self.diff_ops.poisson = None
        self.source_dir = source_dir
        self.from_file = from_file
        self.cpuonly = cpuonly
        self.load_wks_samples = load_wks_samples
        self.load_wks_centroids = load_wks_centroids
        self.compute_splu = compute_splu
        self.load_splu = load_splu

    @staticmethod
    def meshprocessor_from_directory(source_dir, ttype, cpuonly=False, load_wks_samples=False,
                                     load_wks_centroids=False):
        try:
            vertices = np.load(os.path.join(source_dir, "vertices.npy"))
            faces = np.load(os.path.join(source_dir, "faces.npy"))
        except:
            print(os.path.join(source_dir, "vertices.npy"))
            import traceback
            traceback.print_exc()
        return MeshProcessor(vertices, faces, ttype, source_dir, cpuonly=cpuonly, load_wks_samples=load_wks_samples,
                             load_wks_centroids=load_wks_centroids, compute_splu=False)

    @staticmethod
    def meshprocessor_from_file(fname, ttype, cpuonly=False, load_wks_samples=False, load_wks_centroids=False):
        if fname[-4:] == '.obj':
            V, _, _, F, _, _ = igl.read_obj(fname)
        elif fname[-4:] == '.off':
            V, F, _ = igl.read_off(fname)
        elif fname[-4:] == '.ply':
            V, F = igl.read_triangle_mesh(fname)
        return MeshProcessor(V, F, ttype, os.path.dirname(fname), True, cpuonly=cpuonly,
                             load_wks_samples=load_wks_samples, load_wks_centroids=load_wks_centroids,
                             compute_splu=False)

    @staticmethod
    def meshprocessor_from_array(vertices, faces, source_dir, ttype, cpuonly=False, load_wks_samples=False,
                                 load_wks_centroids=False):
        return MeshProcessor(vertices, faces, ttype, source_dir, cpuonly=cpuonly, load_wks_samples=load_wks_samples,
                             load_wks_centroids=load_wks_centroids, compute_splu=False)

    def get_vertices(self):
        return self.vertices

    def get_faces(self):
        return self.faces

    def load_centroids(self):
        self.centroids.points_and_normals = np.load(os.path.join(self.source_dir, "centroids_and_normals.npy"))
        if self.load_wks_centroids:
            self.centroids.wks = np.load(os.path.join(self.source_dir, "centroids_wks.npy"))

    def get_samples(self):
        if self.samples.xyz is None:
            if not self.from_file:
                try:
                    self.load_samples()
                except Exception as e:
                    self.compute_samples()
                    self.save_samples()
        return self.samples

    def load_samples(self):
        if self.samples.xyz is None:
            self.samples.xyz = np.load(os.path.join(self.source_dir, 'samples.npy'))
        if self.samples.normals is None:
            self.samples.normals = np.load(os.path.join(self.source_dir, 'samples_normals.npy'))
        if self.load_wks_samples:
            if self.samples.wks is None:
                self.samples.wks = np.load(os.path.join(self.source_dir, 'samples_wks.npy'))
            if self.centroids.wks is None:
                self.centroids.wks = np.load(os.path.join(self.source_dir, 'centroid_wks.npy'))

    def save_samples(self):
        os.makedirs(self.source_dir, exist_ok=True)
        np.save(os.path.join(self.source_dir, 'samples.npy'), self.samples.xyz)
        np.save(os.path.join(self.source_dir, 'samples_normals.npy'), self.samples.normals)
        if self.load_wks_samples:
            np.save(os.path.join(self.source_dir, 'samples_wks.npy'), self.samples.wks)
            np.save(os.path.join(self.source_dir, 'centroid_wks.npy'), self.centroids.wks)

    def compute_samples(self):
        sstime = time()
        if self.load_wks_centroids or self.load_wks_centroids:
            self.computeWKS()
        # print(f"WKS {time() - sstime}")
        pt_samples, normals_samples, wks_samples, bary = self.sample_points(self.num_samples)
        self.samples.xyz = pt_samples
        self.samples.normals = normals_samples
        self.samples.wks = wks_samples
        self.centroids.wks = self.faces_wks

    def get_centroids(self):
        if self.centroids.points_and_normals is None:
            if not self.from_file:
                try:
                    self.load_centroids()
                except Exception as e:
                    self.compute_centroids()
                    # self.save_centroids() # centroid WKS and samples WKS are intertwined right now and you cannot really use one without the other. So this is redondont with function save_samples
        return self.centroids

    def compute_centroids(self):
        m = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
        self.centroids.points_and_normals = np.hstack((np.mean(m.triangles, axis=1), m.face_normals))
        self.get_samples()  # this is to compute WKS for centroids

    def get_differential_operators(self):
        if self.diff_ops.grad is None:
            if not self.from_file:
                try:
                    self.load_differential_operators()
                except Exception as e:
                    warnings.warn(f'while loading data, got file not exists exception: {e} ')
                    self.compute_differential_operators()
                    self.save_differential_operators()
        if self.load_splu:
            self.get_poisson_system()
        return self.diff_ops

    def load_poisson_system(self):
        try:
            self.diff_ops.splu.L = load_npz(os.path.join(self.source_dir, 'lap_L.npz'))
            self.diff_ops.splu.U = load_npz(os.path.join(self.source_dir, 'lap_U.npz'))
            self.diff_ops.splu.perm_c = np.load(os.path.join(self.source_dir, 'lap_perm_c.npy'))
            self.diff_ops.splu.perm_r = np.load(os.path.join(self.source_dir, 'lap_perm_r.npy'))
        except:
            print(f"FAILED load poisson on: {os.path.join(self.source_dir)}")
            raise Exception("FAILED load poisson on: {os.path.join(self.source_dir)}")

    def load_differential_operators(self):
        self.diff_ops.rhs = SparseMat.from_coo(load_npz(os.path.join(self.source_dir, 'new_rhs.npz')),
                                               ttype=torch.float64)
        self.diff_ops.grad = SparseMat.from_coo(load_npz(os.path.join(self.source_dir, 'new_grad.npz')),
                                                ttype=torch.float64)
        self.diff_ops.frames = np.load(os.path.join(self.source_dir, 'w.npy'))
        self.diff_ops.laplacian = SparseMat.from_coo(load_npz(os.path.join(self.source_dir, 'laplacian.npz')),
                                                     ttype=torch.float64)

    def save_differential_operators(self):
        save_npz(os.path.join(self.source_dir, 'new_rhs.npz'), self.diff_ops.rhs.to_coo())
        save_npz(os.path.join(self.source_dir, 'new_grad.npz'), self.diff_ops.grad.to_coo())
        np.save(os.path.join(self.source_dir, 'w.npy'), self.diff_ops.frames)
        save_npz(os.path.join(self.source_dir, 'laplacian.npz'), self.diff_ops.laplacian.to_coo())

    def compute_differential_operators(self):
        '''
        process the given mesh
        '''
        poisson_sys_mat = poisson_system_matrices_from_mesh(V=self.vertices, F=self.faces, cpuonly=self.cpuonly)
        self.diff_ops.grad = poisson_sys_mat.igl_grad
        self.diff_ops.rhs = poisson_sys_mat.rhs
        self.diff_ops.laplacian = poisson_sys_mat.lap
        self.diff_ops.frames = poisson_sys_mat.w
        self.diff_ops.poisson_sys_mat = poisson_sys_mat

    def compute_poisson(self):
        poissonsolver = poissonbuilder.compute_poisson_solver_from_laplacian(compute_splu=self.compute_splu)
        # new_grad = poissonbuilder.get_new_grad() # This is now done in poisson_system_matrices_from_mesh
        if self.compute_splu:
            self.diff_ops.splu.L, self.diff_ops.splu.U, self.diff_ops.splu.perm_c, self.diff_ops.splu.perm_r = poissonbuilder.compute_splu()
        self.diff_ops.frames = poissonbuilder.w

    def prepare_differential_operators_for_use(self, ttype):
        diff_ops = self.get_differential_operators()  # call 1
        ## WARNING : we commented these two lines because they seemed redundant.
        if self.diff_ops.poisson_sys_mat is None:  # not created if loaded from disk the diff ops
            diff_ops.poisson_sys_mat = PoissonSystemMatrices(self.vertices, self.faces, diff_ops.grad, diff_ops.rhs,
                                                             diff_ops.frames, ttype, lap=diff_ops.laplacian,
                                                             cpuonly=self.cpuonly)

        self.diff_ops.poisson_solver = diff_ops.poisson_sys_mat.create_poisson_solver()  # call 2

    def get_writeable(self):
        '''
        get dictionaries to write numpy and npz
        :return: two args, np, npz, each dicts with field_name --> data to save
        '''
        out_np = {}
        out_npz = {}
        out_np['vertices'] = self.vertices
        out_np['faces'] = self.faces
        if self.samples is not None:
            out_np["samples"] = self.samples.xyz
            out_np["samples_normals"] = self.samples.normals
            out_np["samples_wks"] = self.samples.wks
        if self.centroids is not None:
            out_np["centroids_wks"] = self.centroids.wks
            out_np["centroids_and_normals"] = self.centroids.points_and_normals
        if self.diff_ops is not None:
            out_np['lap_perm_c'] = self.diff_ops.splu.perm_c
            out_np['lap_perm_r'] = self.diff_ops.splu.perm_r
            out_np['w'] = self.diff_ops.frames
            out_npz['new_grad'] = self.diff_ops.grad.to_coo()
            out_npz['new_rhs'] = self.diff_ops.rhs
            out_npz['lap_L'] = self.diff_ops.splu.L
            out_npz['lap_U'] = self.diff_ops.splu.U
            out_npz['lap'] = self.diff_ops.poisson.lap
        return {key: value for key, value in out_np.items() if value is not None}, {key: value for key, value in
                                                                                    out_npz.items() if
                                                                                    value is not None}

    def get_data(self, key, file_type='npy'):
        if key == 'samples':
            return self.get_samples().xyz
        elif key == "samples_normals":
            return self.get_samples().normals
        elif key == "samples_wks":
            return self.get_samples().wks
        elif key == 'vertices':
            return self.vertices
        elif key == 'faces':
            return self.faces
        if file_type == 'npy':
            return np.load(os.path.join(self.source_dir, f'{key}.npy'))
        elif file_type == 'npz':
            return load_npz(os.path.join(self.source_dir, f'{key}.npz'))
        else:
            raise RuntimeError("wrong file type")

    def computeWKS(self):
        if self.faces_wks is None or self.vert_wks is None:
            st = time()
            w = WaveKernelSignature(self.vertices, self.faces, top_k_eig=50)
            w.compute()
            print(f"Ellapsed {time() - st}")
            wk = w.wks
            faces_wks = np.zeros((self.faces.shape[0], wk.shape[1]))
            for i in range(3):
                faces_wks += wk[self.faces[:, i], :]
            faces_wks /= 3
            self.faces_wks = faces_wks
            self.vert_wks = wk
            assert (self.faces_wks.shape[0] == self.faces.shape[0])
            assert (self.vert_wks.shape[0] == self.vertices.shape[0])

    def sample_points(self, n):
        bary, found_faces = igl.random_points_on_mesh(n, self.vertices, self.faces)
        vert_ind = self.faces[found_faces]
        point_samples = self.vertices[vert_ind[:, 0]] * bary[:, 0:1] + self.vertices[vert_ind[:, 1]] * bary[:, 1:2] + \
                        self.vertices[vert_ind[:, 2]] * bary[:, 2:3]
        normal_samples = self.normals[vert_ind[:, 0]] * bary[:, 0:1] + self.normals[vert_ind[:, 1]] * bary[:, 1:2] + \
                         self.normals[vert_ind[:, 2]] * bary[:, 2:3]
        wks_samples = None
        if self.load_wks_centroids or self.load_wks_samples:
            wks_samples = self.vert_wks[vert_ind[:, 0]] * bary[:, 0:1] + self.vert_wks[vert_ind[:, 1]] * bary[:, 1:2] + \
                          self.vert_wks[vert_ind[:, 2]] * bary[:, 2:3]
        return point_samples, normal_samples, wks_samples, bary


class SourceMesh:
    '''
    datastructure for the source mesh to be mapped
    '''

    def __init__(self, source_ind, source_dir, extra_source_fields,
                 random_scale, ttype, use_wks=False, random_centering=False,
                 cpuonly=False):
        self.__use_wks = use_wks
        self.source_ind = source_ind
        self.source_dir = source_dir
        self.centroids_and_normals = None
        self.center_source = True
        self.poisson = None
        self.__source_global_translation_to_original = 0
        self.__extra_keys = extra_source_fields
        self.__loaded_data = {}
        self.__ttype = ttype
        self.__random_scale = random_scale
        self.random_centering = random_centering
        self.source_mesh_centroid = None
        self.mesh_processor = None
        self.cpuonly = cpuonly

    def get_vertices(self):
        return self.source_vertices

    def get_global_translation_to_original(self):
        return self.__source_global_translation_to_original

    def vertices_from_jacobians(self, d):
        return self.poisson.solve_poisson(d)

    def jacobians_from_vertices(self, v):
        return self.poisson.jacobians_from_vertices(v)

    def restrict_jacobians(self, J):
        return self.poisson.restrict_jacobians(J)

    def get_loaded_data(self, key: str):

        return self.__loaded_data.get(key)

    def get_source_triangles(self):
        # if self.__source_triangles is None:
        #     self.__source_triangles = np.load(os.path.join(self.source_dir, 'faces.npy'))
        return self.mesh_processor.get_faces()

    def to(self, device):
        self.poisson = self.poisson.to(device)
        self.centroids_and_normals = self.centroids_and_normals.to(device)
        for key in self.__loaded_data.keys():
            self.__loaded_data[key] = self.__loaded_data[key].to(device)
        return self

    def __init_from_mesh_data(self):
        assert self.mesh_processor is not None
        self.mesh_processor.prepare_differential_operators_for_use(self.__ttype) # call 1
        self.source_vertices = torch.from_numpy(self.mesh_processor.get_vertices()).type(
            self.__ttype)
        if self.__random_scale != 1:
            print("Diff ops and WKS need to be multiplied accordingly. Not implemented for now")
            sys.exit()
        self.source_vertices *= self.__random_scale

        bb = igl.bounding_box(self.source_vertices.numpy())[0]
        diag = igl.bounding_box_diagonal(self.source_vertices.numpy())

        # self.source_mesh_centroid = torch.mean(self.source_vertices, axis=0)
        self.source_mesh_centroid =  (bb[0] + bb[-1] ) /2
        if self.random_centering:
            # centering augmentation
            self.source_mesh_centroid =  self.source_mesh_centroid + [( 2 *random.random() - 1 ) *dia g *0.2, ( 2 *random.random() - 1 ) *dia g *0.2, ( 2 *random.random() - 1 ) *dia g *0.2]
        # self.source_mesh_centroid =  (bb[0] + bb[-1])/2 - np.array([-0.00033245, -0.2910367 ,  0.02100835])

        # Load input to NJF MLP
        # start = time.time()
        centroids = self.mesh_processor.get_centroids()
        centroid_points_and_normals = centroids.points_and_normals
        if self.__use_wks:
            wks = WKS_FACTOR * centroids.wks
            centroid_points_and_normals = numpy.hstack((centroid_points_and_normals, wks))
        self.centroids_and_normals = torch.from_numpy(
            centroid_points_and_normals).type(self.__ttype)
        if self.center_source:
            c = self.source_mesh_centroid
            self.centroids_and_normals[:, 0:3] -= c
            self.source_vertices -= c
            self.__source_global_translation_to_original = c
        self.poisson = self.mesh_processor.diff_ops.poisson_solver


        # Essentially here we load pointnet data and apply the same preprocessing
        for key in self.__extra_keys:
            data = self.mesh_processor.get_data(key)
            # if data is None:  # not found in mesh data so try loading from disk
            #     data = np.load(os.path.join(self.source_dir, key + ".npy"))
            data = torch.from_numpy(data)
            if key == 'samples':
                if self.center_source:
                    data -= self.get_mesh_centroid()
                scale = self.__random_scale
                data *= scale
            data = data.unsqueeze(0).type(self.__ttype)

            self.__loaded_data[key] = data
        # print("Ellapsed load source mesh ", time.time() - start)

    def load(self, source_v=None, source_f=None):
        # mesh_data = SourceMeshData.SourceMeshData.meshprocessor_from_file(self.source_dir)
        if source_v is not None and source_f is not None:
            self.mesh_processor = MeshProcessor.MeshProcessor.meshprocessor_from_array(source_v ,source_f, self.source_dir, self.__ttype, cpuonly=self.cpuonly, load_wks_samples=self.__use_wks, load_wks_centroids=self.__use_wks)
        else:
            if os.path.isdir(self.source_dir):
                self.mesh_processor = MeshProcessor.MeshProcessor.meshprocessor_from_directory(self.source_dir, self.__ttype, cpuonly=self.cpuonly, load_wks_samples=self.__use_wks, load_wks_centroids=self.__use_wks)
            else:
                self.mesh_processor = MeshProcessor.MeshProcessor.meshprocessor_from_file(self.source_dir, self.__ttype, cpuonly=self.cpuonly, load_wks_samples=self.__use_wks, load_wks_centroids=self.__use_wks)
        self.__init_from_mesh_data()

    def get_point_dim(self):
        return self.centroids_and_normals.shape[1]

    def get_centroids_and_normals(self):
        return self.centroids_and_normals

    def get_mesh_centroid(self):
        return self.source_mesh_centroid

    def pin_memory(self):
        # self.poisson.pin_memory()
        # self.centroids_and_normals.pin_memory()
        # self.source_vertices.pin_memory()
        # for key in self.__loaded_data.keys():
        #     self.__loaded_data[key].pin_memory()
        return self

