"""Zero thickness is no mass, but remains geometry on the R1 seam."""
import ast
import itertools
from pathlib import Path
import types

import numpy as np
import pytest
from test_bouguer_polyhedra import BC, GM

R = 6371000.
R1 = 5250.


def _meshes():
    path = Path(__file__).resolve().parents[1] / 'relgravpy/_bouguer_correction.py'
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {'mesh_ls', 'mesh_sb'}]
    module = types.ModuleType('terrain_meshes')
    module.np, module.R_wgs84 = np, R
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module


def test_far_mesh_only_removes_exact_zero_and_retains_thin_positive():
    mesh = _meshes()
    x, y = np.meshgrid(np.arange(4.), np.arange(2.))
    heights = np.array([[0., .05, 2.]])
    cells, densities = mesh.mesh_ls(x, y, heights, R1=0., z_shift=False)
    np.testing.assert_array_equal(cells[:, 5] - cells[:, 4], [.05, 2.])
    np.testing.assert_array_equal(densities, [2670., 2670.])
    # Near cells retain the empty footprint to define the R1 interface.
    near, _ = mesh.mesh_ls(x, y, heights, R1=None, z_shift=False)
    np.testing.assert_array_equal(near[:, 5] - near[:, 4], [0., .05, 2.])


def test_seafloor_far_mesh_keeps_thin_positive_layer():
    mesh = _meshes()
    x, y = np.meshgrid(np.arange(4.), np.arange(2.))
    cells, _ = mesh.mesh_sb(x, y, np.array([[-10., -9.95, -20.]]),
                            hst=-10., R1=0., z_shift=False)
    dz = cells[:, 5] - cells[:, 4]
    assert np.any(np.isclose(dz, .05))
    assert np.all(dz > 0.)


def test_zero_cells_do_not_change_near_or_far_gravity():
    observation = np.array([0., 0., 200.])
    nonzero = [1000., 1100., 1000., 1100., 0., .05]
    zero = [1200., 1300., 1000., 1100., 0., 0.]
    one = np.array([nonzero])
    both = np.array([nonzero, zero])
    near_one = GM.prism_grav(observation.reshape(1, 3), one, [2670.]).gz()
    near_both = GM.prism_grav(observation.reshape(1, 3), both, [2670., 2670.]).gz()
    np.testing.assert_allclose(near_both, near_one, rtol=0, atol=1e-14)
    far_one = BC._polyhedral_gz(one, [2670.], observation, R)
    far_both = BC._polyhedral_gz(both, [2670., 2670.], observation, R)
    assert far_both == far_one
    assert far_one != 0.
    assert BC._polyhedral_gz(np.array([zero]), [2670.], observation, R) == 0.


@pytest.mark.parametrize('sx,sy', itertools.product((-1, 1), repeat=2))
def test_all_corner_zero_vertices_are_closed_and_match_positive_limit(sx, sy):
    def limits(sign, inner, outer):
        return (inner, outer) if sign > 0 else (-outer, -inner)
    w, e = limits(sx, R1, R1+1500)
    s, n = limits(sy, R1, R1+1500)
    nw, ne = limits(sx, R1-100, R1)
    ns, nn = limits(sy, R1-100, R1)
    cell = [w, e, s, n, -50., 0.]
    near = np.array([[nw, ne, ns, nn, -4., -4.]])
    xyz, faces = BC._corner_mesh(cell, near, R, R1)
    exact = GM.polydron_grav(xyz, faces, -1640.).compute_gz([0, 0, 0], method='surface')
    near[0, 5] += 1e-4
    xyz, faces = BC._corner_mesh(cell, near, R, R1)
    perturbed = GM.polydron_grav(xyz, faces, -1640.).compute_gz([0, 0, 0], method='surface')
    assert abs(exact - perturbed) < 1e-9


@pytest.mark.parametrize('heights', [h for h in itertools.product((0., 25., 50.), repeat=3) if 0. in h])
def test_side_bridge_handles_any_pattern_of_empty_segments(heights):
    cell = [R1, R1+1500, -750, 750, -50, 0]
    near = np.array([[R1-100, R1, -750+500*i, -250+500*i, -h, 0.]
                     for i, h in enumerate(heights)])
    xyz, faces = BC._bridge_mesh(cell, near, 'east', R)
    exact = GM.polydron_grav(xyz, faces, -1640.).compute_gz([0, 0, 0], method='surface')
    near[near[:, 4] == 0., 4] = -1e-4
    xyz, faces = BC._bridge_mesh(cell, near, 'east', R)
    limit = GM.polydron_grav(xyz, faces, -1640.).compute_gz([0, 0, 0], method='surface')
    assert abs(exact - limit) < 2e-10


def test_transition_ignores_empty_far_cell_and_empty_corner_material():
    far = np.array([[R1, R1+1500, R1, R1+1500, -50., 0.],
                    [R1+1500, R1+3000, R1, R1+1500, 0., 0.]])
    near = np.array([[R1-100, R1, R1-100, R1, -4., -4.]])
    val, rest, dens = BC._transition_polyhedral_gz(far, [-1640., -1640.],
                              near, [2670.], [0, 0, 0], R, R1)
    assert rest.shape == (0, 6)
    assert dens.size == 0
    assert val != 0.
    only, _, _ = BC._transition_polyhedral_gz(far[:1], [-1640.],
                              near, [2670.], [0, 0, 0], R, R1)
    assert only == val


def test_bridge_rejects_disjoint_zero_segment_instead_of_crossing_surface():
    cell = [R1, R1+1500, -750, 750, -50, 0]
    near = np.array([[R1-100, R1, -750, 0, -50, 0],
                     [R1-100, R1, 0, 750, 5, 5]])
    with pytest.raises(ValueError, match='height intervals are disjoint'):
        BC._bridge_mesh(cell, near, 'east', R)
