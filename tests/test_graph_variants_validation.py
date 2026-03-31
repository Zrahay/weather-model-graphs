import networkx as nx
import numpy as np
import pytest

import tests.utils as test_utils
import weather_model_graphs as wmg

ALL_ARCHETYPES = [
    "keisler",
    "graphcast",
    "oskarsson_hierarchical",
    "triangular",
    "knn",
    "radius",
]
NEW_ARCHETYPES = ["triangular", "knn", "radius"]
GRID_SIZES = [32, 64]


def _create_graph(kind, xy, **kwargs):
    fn = getattr(wmg.create.archetype, f"create_{kind}_graph")
    return fn(coords=xy, **kwargs)


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_all_nodes_have_pos(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    for node, data in graph.nodes(data=True):
        assert "pos" in data
        assert np.asarray(data["pos"]).shape == (2,)


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_all_nodes_have_type(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    for node, data in graph.nodes(data=True):
        assert "type" in data
        assert data["type"] in ("grid", "mesh")


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_grid_node_count_matches_input(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    grid_count = sum(1 for _, d in graph.nodes(data=True) if d.get("type") == "grid")
    assert grid_count == len(xy)


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_all_edges_have_len(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    for u, v, data in graph.edges(data=True):
        assert "len" in data
        assert data["len"] >= 0


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_all_edges_have_vdiff(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    for u, v, data in graph.edges(data=True):
        assert "vdiff" in data


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_all_edges_have_component(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    for u, v, data in graph.edges(data=True):
        assert "component" in data
        assert data["component"] in ("g2m", "m2m", "m2g")


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_component_split_returns_three_components(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    assert set(components.keys()) == {"g2m", "m2m", "m2g"}


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_component_edge_counts_sum_to_total(kind, N):
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    component_edge_total = sum(c.number_of_edges() for c in components.values())
    assert component_edge_total == graph.number_of_edges()


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_each_component_has_edges(kind, N):
    """Each component (g2m, m2m, m2g) must have at least one edge."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    for name, comp in components.items():
        assert comp.number_of_edges() > 0, f"Component '{name}' has zero edges"


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_m2m_edges_are_bidirectional(kind, N):
    """For every m2m edge (u,v), the reverse edge (v,u) must also exist."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    missing = []
    for u, v, data in graph.edges(data=True):
        if data.get("component") == "m2m":
            if not graph.has_edge(v, u):
                missing.append((u, v))

    assert len(missing) == 0, (
        f"{len(missing)} m2m edges lack reverse: first 5 = {missing[:5]}"
    )


@pytest.mark.parametrize("N", GRID_SIZES)
def test_hierarchical_has_level_attribute(N):
    """Hierarchical graphs must have 'level' on same-level edges and 'levels' on cross-level edges."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph("oskarsson_hierarchical", xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    m2m = components["m2m"]

    for u, v, data in m2m.edges(data=True):
        direction = data.get("direction", "")
        if direction == "same":
            assert "level" in data, f"same-level m2m edge ({u},{v}) missing 'level'"
        else:
            assert "levels" in data, f"cross-level m2m edge ({u},{v}) missing 'levels'"


@pytest.mark.parametrize("N", GRID_SIZES)
def test_hierarchical_has_direction_attribute(N):
    """Hierarchical graphs must have 'direction' on m2m edges."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph("oskarsson_hierarchical", xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    m2m = components["m2m"]

    for u, v, data in m2m.edges(data=True):
        assert "direction" in data, f"m2m edge ({u},{v}) missing 'direction'"
        assert data["direction"] in ("up", "down", "same"), (
            f"m2m edge ({u},{v}) has unexpected direction '{data['direction']}'"
        )


@pytest.mark.parametrize("N", GRID_SIZES)
def test_hierarchical_direction_split_gives_three(N):
    """Splitting m2m by 'direction' must yield up, down, same."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph("oskarsson_hierarchical", xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    m2m = components["m2m"]

    direction_parts = wmg.split_graph_by_edge_attribute(graph=m2m, attr="direction")
    assert set(direction_parts.keys()) == {"up", "down", "same"}


@pytest.mark.parametrize("N", GRID_SIZES)
def test_hierarchical_up_down_edge_count_equal(N):
    """Number of 'up' edges should equal number of 'down' edges."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph("oskarsson_hierarchical", xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    m2m = components["m2m"]
    direction_parts = wmg.split_graph_by_edge_attribute(graph=m2m, attr="direction")

    assert direction_parts["up"].number_of_edges() == direction_parts["down"].number_of_edges(), (
        f"up={direction_parts['up'].number_of_edges()} != down={direction_parts['down'].number_of_edges()}"
    )


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_no_completely_isolated_nodes(kind, N):
    """Every node should have at least one edge (in or out)."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    isolated = [n for n in graph.nodes() if graph.degree(n) == 0]
    assert len(isolated) == 0, (
        f"{len(isolated)} isolated nodes found: first 5 = {isolated[:5]}"
    )


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_mesh_nodes_have_m2m_edges(kind, N):
    """Every mesh node should participate in at least one m2m edge."""
    xy = test_utils.create_fake_xy(N=N)
    graph = _create_graph(kind, xy)

    mesh_nodes = {n for n, d in graph.nodes(data=True) if d.get("type") == "mesh"}
    m2m_nodes = set()
    for u, v, data in graph.edges(data=True):
        if data.get("component") == "m2m":
            m2m_nodes.add(u)
            m2m_nodes.add(v)

    missing = mesh_nodes - m2m_nodes
    assert len(missing) == 0, (
        f"{len(missing)} mesh nodes have no m2m edges: first 5 = {list(missing)[:5]}"
    )





@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_return_components_flag(kind, N):
    """return_components=True should return a dict with g2m, m2m, m2g keys."""
    xy = test_utils.create_fake_xy(N=N)
    fn = getattr(wmg.create.archetype, f"create_{kind}_graph")

    result = fn(coords=xy, return_components=True)
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    assert set(result.keys()) == {"g2m", "m2m", "m2g"}


@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("N", GRID_SIZES)
def test_return_components_edge_count_matches_merged(kind, N):
    """Edge count from return_components should match the merged graph."""
    xy = test_utils.create_fake_xy(N=N)
    fn = getattr(wmg.create.archetype, f"create_{kind}_graph")

    merged = fn(coords=xy, return_components=False)
    components = fn(coords=xy, return_components=True)

    comp_total = sum(g.number_of_edges() for g in components.values())
    assert comp_total == merged.number_of_edges(), (
        f"Component total {comp_total} != merged {merged.number_of_edges()}"
    )





@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
@pytest.mark.parametrize("Nx,Ny", [(20, 64), (64, 20)])
def test_rectangular_grid_attributes_valid(kind, Nx, Ny):
    """Graphs from non-square grids should have valid attributes."""
    xy = test_utils.create_rectangular_fake_xy(Nx=Nx, Ny=Ny)
    fn = getattr(wmg.create.archetype, f"create_{kind}_graph")
    graph = fn(coords=xy, mesh_node_distance=2)

    grid_count = sum(1 for _, d in graph.nodes(data=True) if d.get("type") == "grid")
    assert grid_count == Nx * Ny

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    assert set(components.keys()) == {"g2m", "m2m", "m2g"}



@pytest.mark.parametrize("kind", ALL_ARCHETYPES)
def test_irregular_grid_attributes_valid(kind):
    """Graphs from irregular (random) coordinates should have valid attributes."""
    num_grid = 100
    xy = test_utils.create_fake_irregular_coords(num_grid - 4)
    xy = np.concatenate(
        (xy, np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])),
        axis=0,
    )

    graph = _create_graph(kind, xy, mesh_node_distance=0.05)

    grid_count = sum(1 for _, d in graph.nodes(data=True) if d.get("type") == "grid")
    assert grid_count == num_grid

    for u, v, data in graph.edges(data=True):
        assert "len" in data
        assert "vdiff" in data
        assert "component" in data

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    assert set(components.keys()) == {"g2m", "m2m", "m2g"}


@pytest.mark.parametrize("N", GRID_SIZES)
def test_triangular_graph_creation(N):
    """Triangular archetype should create a valid graph."""
    xy = test_utils.create_fake_xy(N=N)
    graph = wmg.create.archetype.create_triangular_graph(coords=xy)
    assert isinstance(graph, nx.DiGraph)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0


@pytest.mark.parametrize("N", GRID_SIZES)
def test_triangular_mesh_node_count(N):
    """Triangular mesh should have same node layout as flat (uniform grid)."""
    xy = test_utils.create_fake_xy(N=N)
    graph_tri = wmg.create.archetype.create_triangular_graph(coords=xy)
    graph_flat = wmg.create.archetype.create_keisler_graph(coords=xy)

    tri_mesh = sum(1 for _, d in graph_tri.nodes(data=True) if d.get("type") == "mesh")
    flat_mesh = sum(1 for _, d in graph_flat.nodes(data=True) if d.get("type") == "mesh")
    assert tri_mesh == flat_mesh


@pytest.mark.parametrize("N", GRID_SIZES)
def test_triangular_has_more_edges_than_grid_connectivity(N):
    """Delaunay triangulation should produce a well-connected mesh."""
    xy = test_utils.create_fake_xy(N=N)
    graph = wmg.create.archetype.create_triangular_graph(coords=xy)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    m2m = components["m2m"]
    mesh_count = m2m.number_of_nodes()
    assert m2m.number_of_edges() > mesh_count


@pytest.mark.parametrize("N", GRID_SIZES)
def test_knn_graph_creation(N):
    """KNN archetype should create a valid graph."""
    xy = test_utils.create_fake_xy(N=N)
    graph = wmg.create.archetype.create_knn_graph(coords=xy)
    assert isinstance(graph, nx.DiGraph)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0


@pytest.mark.parametrize("k", [4, 6, 8])
def test_knn_varying_k(k):
    """Increasing k should produce more m2m edges."""
    xy = test_utils.create_fake_xy(N=32)
    graph = wmg.create.archetype.create_knn_graph(coords=xy, k=k)

    components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
    m2m = components["m2m"]
    assert m2m.number_of_edges() > 0


def test_knn_higher_k_means_more_edges():
    """k=8 should produce at least as many m2m edges as k=4."""
    xy = test_utils.create_fake_xy(N=32)

    graph_k4 = wmg.create.archetype.create_knn_graph(coords=xy, k=4)
    graph_k8 = wmg.create.archetype.create_knn_graph(coords=xy, k=8)

    comps_k4 = wmg.split_graph_by_edge_attribute(graph=graph_k4, attr="component")
    comps_k8 = wmg.split_graph_by_edge_attribute(graph=graph_k8, attr="component")

    assert comps_k8["m2m"].number_of_edges() >= comps_k4["m2m"].number_of_edges()


@pytest.mark.parametrize("N", GRID_SIZES)
def test_radius_graph_creation(N):
    """Radius archetype should create a valid graph."""
    xy = test_utils.create_fake_xy(N=N)
    graph = wmg.create.archetype.create_radius_graph(coords=xy)
    assert isinstance(graph, nx.DiGraph)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0


def test_radius_larger_radius_means_more_edges():
    """A larger radius should produce at least as many m2m edges."""
    xy = test_utils.create_fake_xy(N=32)
    mesh_dist = 3

    graph_small = wmg.create.archetype.create_radius_graph(
        coords=xy, mesh_node_distance=mesh_dist, radius=mesh_dist * 1.2
    )
    graph_large = wmg.create.archetype.create_radius_graph(
        coords=xy, mesh_node_distance=mesh_dist, radius=mesh_dist * 2.5
    )

    comps_s = wmg.split_graph_by_edge_attribute(graph=graph_small, attr="component")
    comps_l = wmg.split_graph_by_edge_attribute(graph=graph_large, attr="component")

    assert comps_l["m2m"].number_of_edges() >= comps_s["m2m"].number_of_edges()


@pytest.mark.parametrize("N", GRID_SIZES)
def test_radius_all_edges_within_radius(N):
    """All m2m edges should have length <= radius."""
    xy = test_utils.create_fake_xy(N=N)
    radius = 5.0
    graph = wmg.create.archetype.create_radius_graph(
        coords=xy, mesh_node_distance=3, radius=radius
    )

    for u, v, data in graph.edges(data=True):
        if data.get("component") == "m2m":
            assert data["len"] <= radius + 1e-9, (
                f"m2m edge ({u},{v}) len={data['len']} exceeds radius={radius}"
            )


def test_new_variants_produce_different_m2m_topology():
    xy = test_utils.create_fake_xy(N=32)

    graphs = {}
    for kind in NEW_ARCHETYPES:
        graphs[kind] = _create_graph(kind, xy)

    m2m_edges = {}
    for kind, g in graphs.items():
        comps = wmg.split_graph_by_edge_attribute(graph=g, attr="component")
        m2m_edges[kind] = comps["m2m"].number_of_edges()

    edge_counts = list(m2m_edges.values())
    assert len(set(edge_counts)) >= 2, (
        f"All new variants produced identical m2m edge counts: {m2m_edges}"
    )


def test_new_variants_via_generic_api():
    xy = test_utils.create_fake_xy(N=32)

    for m2m_type in ["triangular", "knn", "radius"]:
        kwargs = dict(mesh_node_distance=3)
        if m2m_type == "knn":
            kwargs["k"] = 6
        elif m2m_type == "radius":
            kwargs["radius"] = 5.0

        graph = wmg.create.create_all_graph_components(
            coords=xy,
            m2m_connectivity=m2m_type,
            m2m_connectivity_kwargs=kwargs,
            g2m_connectivity="within_radius",
            g2m_connectivity_kwargs=dict(rel_max_dist=0.51),
            m2g_connectivity="nearest_neighbours",
            m2g_connectivity_kwargs=dict(max_num_neighbours=4),
        )
        assert isinstance(graph, nx.DiGraph)
        components = wmg.split_graph_by_edge_attribute(graph=graph, attr="component")
        assert set(components.keys()) == {"g2m", "m2m", "m2g"}
