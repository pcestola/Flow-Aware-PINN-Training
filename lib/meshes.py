import ctypes
import logging
from time import perf_counter
import trimesh
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import point_cloud_utils as pcu



# GEOMETRY

def get_topological_boundary(mesh:trimesh.Trimesh) -> np.ndarray:
    edges = mesh.edges_sorted
    view = np.ascontiguousarray(edges).view(
        np.dtype((np.void, edges.dtype.itemsize * edges.shape[1]))
    )
    _, idx, counts = np.unique(view, return_index=True, return_counts=True)
    boundary = edges[idx[counts == 1]]
    return boundary

def classify_boundary(mesh:trimesh.Trimesh, time_axis:int):

    minimum = np.min(mesh.vertices[:, time_axis])
    maximum = np.max(mesh.vertices[:, time_axis])
    classes = []

    edges = get_topological_boundary(mesh)

    for edge in edges:
        p1 = mesh.vertices[edge[0]]
        p2 = mesh.vertices[edge[1]]
        t1, t2 = p1[time_axis], p2[time_axis]

        if np.isclose(t1, minimum) and np.isclose(t2, minimum):
            classes.append(0)
        elif np.isclose(t1, maximum) and np.isclose(t2, maximum):
            classes.append(2)
        else:
            classes.append(1)

    classes = np.array(classes)

    return classes

def get_geodesic_distance(mesh:trimesh.Trimesh, boundary:np.ndarray, normalize=True) -> np.array:

    G = nx.Graph()
    for (v1, v2), w in zip(mesh.edges_unique, mesh.edges_unique_length):
        G.add_edge(int(v1), int(v2), weight=float(w))

    sources = list(np.unique(boundary.flatten()))

    dist_map = nx.multi_source_dijkstra_path_length(G, sources)
    distance = np.full(mesh.vertices.shape[0], np.inf)
    for i, val in dist_map.items():
        distance[i] = val
    if normalize:
        m = np.isfinite(distance)
        mn, mx = distance[m].min(), distance[m].max()
        distance[m] = (distance[m] - mn) / (mx - mn)

    return distance


def _set_sampling_seed(seed: int):
    # Reproduce the original sequential sampling independently of run order.
    libc = ctypes.CDLL(None)
    libc.srand.argtypes = [ctypes.c_uint]
    libc.srand.restype = None
    libc.rand.argtypes = []
    libc.rand.restype = ctypes.c_int
    libc.srand(1)
    for _ in range(seed - 42):
        libc.rand()


def sample_points_on_mesh_poisson_disk(mesh:trimesh.Trimesh, num_samples:int, radius:float=None, *, seed=None):

    v = mesh.vertices
    f = mesh.faces

    if seed is not None:
        _set_sampling_seed(seed)

    if radius == None:
        fid, bc = pcu.sample_mesh_poisson_disk(v, f, num_samples=num_samples)
        rand_positions = pcu.interpolate_barycentric_coords(f, fid, bc, v)
    else:
        fid, bc = pcu.sample_mesh_poisson_disk(v, f, num_samples=-1, radius=radius)
        rand_positions = pcu.interpolate_barycentric_coords(f, fid, bc, v)

    return rand_positions[:,:2], fid.reshape(-1)

def sample_points_on_boundary(mesh: trimesh.Trimesh, boundary: np.ndarray, n: int) -> np.ndarray:
    # Estrai i vertici 2D
    v2d = mesh.vertices[:, :2]

    # Estrai i segmenti (archi)
    s = v2d[boundary[:, 0]]
    e = v2d[boundary[:, 1]]

    # Calcola lunghezza di ciascun segmento
    seg_lengths = np.linalg.norm(e - s, axis=1)
    total_length = np.sum(seg_lengths)

    # Punti equispaziati lungo tutto il contorno
    target_distances = np.linspace(0, total_length, n, endpoint=False)

    # Posizioni cumulative dei segmenti
    cumulative = np.insert(np.cumsum(seg_lengths), 0, 0.0)

    # Costruzione dei punti equispaziati
    points = []
    seg_idx = 0
    for d in target_distances:
        # Avanza finché trovi il segmento giusto
        while seg_idx + 1 < len(cumulative) and cumulative[seg_idx + 1] < d:
            seg_idx += 1

        # Interpolazione lineare
        local_d = d - cumulative[seg_idx]
        t = local_d / seg_lengths[seg_idx] if seg_lengths[seg_idx] > 0 else 0.0
        pt = (1 - t) * s[seg_idx] + t * e[seg_idx]
        points.append(pt)

    # Aggiungi estremi di ogni arco
    arc_endpoints = np.vstack([s, e])  # shape (2M, 2)

    # Combina e rimuovi duplicati (se desiderato)
    all_points = np.vstack([points, arc_endpoints])
    all_points = np.unique(all_points, axis=0)

    return all_points


def get_progressive_dataset(
    mesh,
    epochs: int = 100,
    layers: int = 10,
    time_axis: int = None,
    directed_axis: int = None,
    boundary_type: str = "all",
    bulk_n: int = 1000,
    boundary_n: int = 100,
    initial_n: int = 0,
    *, seed=None):

    boundary = get_topological_boundary(mesh)

    # Get Spatial, Initial, Information Boundaries
    if time_axis is not None:
        boundary_classes = classify_boundary(mesh, time_axis=time_axis)
        initial_boundary = boundary[boundary_classes == 0]
        spatial_boundary = boundary[boundary_classes == 1]
        if boundary_type == 'all':
            information_boundary = np.vstack((initial_boundary,spatial_boundary))
        elif boundary_type == 'spatial':
            information_boundary = spatial_boundary
        elif boundary_type == 'initial':
            information_boundary = initial_boundary
    elif directed_axis is not None:
        boundary_classes = classify_boundary(mesh, time_axis=directed_axis)
        initial_boundary = None
        spatial_boundary = boundary
        if boundary_type == 'all' or boundary_type == 'spatial':
            information_boundary = boundary
        elif boundary_type == 'directed':
            information_boundary = boundary[boundary_classes == 0]
    else:
        initial_boundary = None
        spatial_boundary = boundary
        information_boundary = boundary

    # 1. Generazione dei punti bulk sull'intero dominio
    bulk_points, faces_id = sample_points_on_mesh_poisson_disk(mesh, bulk_n, seed=seed)

    # 2. Mappa di distanza geodetica su tutti i vertici
    start = perf_counter()
    distance_map = get_geodesic_distance(mesh, information_boundary)

    # Allo stato attuale la divisione è uniforme nella distanza
    # Pertanto non lo è necessariamente nel numero di elementi per classe
    distance_map = distance_map[mesh.faces].min(axis=1)
    bins = np.linspace(0, 1, layers + 1)
    faces_class = np.clip(np.digitize(distance_map, bins), 0, layers)

    points_class = faces_class[faces_id]

    # Ordina i punti in base alla classe
    sorted_idx = np.argsort(points_class)
    bulk_points = bulk_points[sorted_idx]
    points_class = points_class[sorted_idx]

    # Scheduler lineare
    sched = list(np.linspace(0, epochs, layers + 1, dtype=int)[1:])

    # Indici per separare le classi
    idxs = np.cumsum(np.unique(points_class, return_counts=True)[1]).tolist()

    # Gestione casi particolari
    if len(idxs) < layers:
        idxs += [idxs[-1]] * (layers - len(idxs))
    elif len(idxs) > layers:
        idxs = idxs[:layers]

    logging.getLogger(__name__).info("preprocessing_s %.9f", perf_counter() - start)

    # Campionamento dei punti di bordo
    boundary_points = sample_points_on_boundary(mesh, spatial_boundary, boundary_n)

    # Campionamento iniziale se richiesto
    if initial_boundary is not None:
        initial_points = sample_points_on_boundary(mesh, initial_boundary, initial_n)
    else:
        initial_points = None


    return bulk_points, boundary_points, initial_points, idxs


# DRAWING


def visualize_scalar_field(mesh, s, face=False, cmap='bwr', save_path=None, vmin=None, vmax=None):
    v = mesh.vertices[:, :2]
    f = mesh.faces
    if face:
        plt.tripcolor(v[:,0], v[:,1], f, facecolors=s, cmap=cmap, edgecolors='k', vmin=vmin, vmax=vmax)
    else:
        plt.tripcolor(v[:,0], v[:,1], f, s, cmap=cmap, edgecolors='k', vmin=vmin, vmax=vmax)
    plt.colorbar()
    plt.axis('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


# MAIN
def mesh_preprocessing(
        path:str,
        epochs:int,
        layers:int,
        time_axis:int,
        directed_axis:int,
        boundary_type:str,
        bulk_n:int,
        boundary_n:int,
        init_n:int,
        *, seed=None):

    mesh = trimesh.load(path, process=False)

    bulk_points, boundary_points, initial_points, idxs = get_progressive_dataset(
        mesh,
        epochs,
        layers,
        time_axis,
        directed_axis,
        boundary_type,
        bulk_n,
        boundary_n,
        init_n,
        seed=seed
    )

    return mesh, bulk_points, boundary_points, initial_points, idxs
