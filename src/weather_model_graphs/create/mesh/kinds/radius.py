import networkx
import numpy as np
import scipy.spatial

from ....networkx_utils import prepend_node_index


def create_radius_mesh_graph(xy, mesh_node_distance: float, radius: float = None):
    """
    Create a radius-based mesh graph by connecting each mesh node to all
    other mesh nodes within the given radius.

    Parameters
    ----------
    xy : np.ndarray [N_grid_points, 2]
        Grid point coordinates, with first column representing
        x coordinates and second column y coordinates.
    mesh_node_distance : float
        Distance (in x- and y-direction) between created mesh nodes,
        in coordinate system of xy
    radius : float or None
        Radius within which to connect mesh nodes. If None, defaults to
        1.5 * mesh_node_distance.

    Returns
    -------
    networkx.DiGraph
        Radius-based mesh graph with bidirectional edges.
    """
    xm, xM = np.amin(xy[:, 0]), np.amax(xy[:, 0])
    ym, yM = np.amin(xy[:, 1]), np.amax(xy[:, 1])

    range_x = xM - xm
    range_y = yM - ym
    nx = int(range_x / mesh_node_distance)
    ny = int(range_y / mesh_node_distance)

    if nx == 0 or ny == 0:
        raise ValueError(
            "The given `mesh_node_distance` is too large for the provided coordinates. "
            f"Got mesh_node_distance={mesh_node_distance}, but the x-range is {range_x} "
            f"and y-range is {range_y}."
        )

    if radius is None:
        radius = 1.5 * mesh_node_distance

    dx = range_x / nx
    dy = range_y / ny
    lx = np.linspace(xm + dx / 2, xM - dx / 2, nx)
    ly = np.linspace(ym + dy / 2, yM - dy / 2, ny)

    mg = np.meshgrid(lx, ly)
    mesh_coords = np.stack([mg[0].ravel(), mg[1].ravel()], axis=1)
    num_mesh_nodes = len(mesh_coords)

    kdt = scipy.spatial.KDTree(mesh_coords)
    pairs = kdt.query_pairs(r=radius)

    if len(pairs) == 0:
        raise ValueError(
            f"No mesh node pairs found within radius={radius}. "
            "Try increasing the radius or decreasing mesh_node_distance."
        )

    dg = networkx.DiGraph()
    for idx in range(num_mesh_nodes):
        j = idx // ny
        i = idx % ny
        dg.add_node((j, i), pos=mesh_coords[idx], type="mesh")

    node_list = list(dg.nodes)

    for u_idx, v_idx in pairs:
        u_node = node_list[u_idx]
        v_node = node_list[v_idx]
        pos_u = dg.nodes[u_node]["pos"]
        pos_v = dg.nodes[v_node]["pos"]
        d = np.sqrt(np.sum((pos_u - pos_v) ** 2))

        dg.add_edge(u_node, v_node)
        dg.edges[u_node, v_node]["len"] = d
        dg.edges[u_node, v_node]["vdiff"] = pos_u - pos_v

        dg.add_edge(v_node, u_node)
        dg.edges[v_node, u_node]["len"] = d
        dg.edges[v_node, u_node]["vdiff"] = pos_v - pos_u

    dg.graph["dx"] = dx
    dg.graph["dy"] = dy

    dg = prepend_node_index(dg, 0)

    return dg
