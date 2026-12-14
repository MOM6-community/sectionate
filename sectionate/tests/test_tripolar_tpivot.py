"""Sections across the fold of a tripolar grid whose poles sit on tracer points (a "T-pivot" grid).

NEMO's ORCA grids come in two kinds. In an F-pivot grid (eORCA1), as in MOM5 and MOM6, the fold runs along
the top row of vorticity points, and that row folds onto itself. In a T-pivot grid (ORCA2, eORCA025), the
fold runs along the top row of tracer points instead. The top row of vorticity points then lies half a cell
beyond the fold, and repeats the row below it, mirrored: (top, i) is the same point as (top - 1, twin(i)).

The test grid reuses the bipolar cap of `test_tripolar_fold`, but takes the tracer points from the even rows
and columns of its supergrid (so the fold row is a row of tracer points) and the vorticity points from the
odd ones. The supergrid is extended by one row beyond the fold, mirrored, as a T-pivot model does.

Transports again come from a streamfunction on vorticity points that is single-valued across the fold, so
the transport across any section is the streamfunction difference between its ends.
"""
import numpy as np
import pytest
import xarray as xr
import xgcm

from sectionate.section import grid_section, fold_partner_offset
from sectionate.transports import convergent_transport, uvindices_from_qindices, uvcoords_from_uvindices
from sectionate.tracers import extract_tracer

from test_tripolar_fold import tripolar_supergrid, tripolar_grid, NX, LON0


def tpivot_supergrid():
    """
    Supergrid with tracer points on its odd rows and columns and vorticity points on its even ones.

    Compared to `tripolar_supergrid`, it has one more column on the west (the periodic copy of the last
    column), one more row on the south, and one more row beyond the fold, which mirrors the row below
    the fold. The fold itself is then the second-to-last row, an odd row: a row of tracer points.
    """
    x, y = tripolar_supergrid()                   # rows 0..L, the fold is row L; columns 0..2*NX
    m = 2*NX
    # one more row beyond the fold: supergrid point (L+1, c) is the same point as (L-1, m - c)
    twin = (m - np.arange(m+1)) % m
    x = np.concatenate([x, x[-2:-1, twin]], axis=0)
    y = np.concatenate([y, y[-2:-1, twin]], axis=0)
    # one more row on the south, half a model row further south
    x = np.concatenate([x[:1], x], axis=0)
    y = np.concatenate([2*y[:1] - y[1:2], y], axis=0)
    # one more column on the west: the periodic copy of column m-1
    x = np.concatenate([x[:, m-1:m] - 360., x], axis=1)
    y = np.concatenate([y[:, m-1:m], y], axis=1)
    return x, y


def tpivot_grid(symmetric, seed=0):
    x, y = tpivot_supergrid()
    lon_c, lat_c = x[::2, ::2], y[::2, ::2]       # vorticity points, (NY+1, NX+1) including both edges
    c = slice(1, 2*NX, 2)                          # tracer-point columns, without the periodic copy
    twin = (NX + 1 - np.arange(NX+1)) % NX         # (top, i) is the same point as (top-1, twin[i])
    assert np.allclose(lat_c[-1], lat_c[-2, twin])

    psi = np.random.default_rng(seed).standard_normal(lon_c.shape)
    psi[:, -1] = psi[:, 0]                         # periodic
    psi[-1] = psi[-2, twin]                        # single-valued across the fold
    u = psi[1:, :] - psi[:-1, :]                   # (yh, xq)
    v = -(psi[:, 1:] - psi[:, :-1])                # (yq, xh)
    ny = u.shape[0]
    ds = xr.Dataset(
        {"u": (("yh", "xq"), u), "v": (("yq", "xh"), v), "psi": (("yq", "xq"), psi)},
        coords={
            "xh": np.arange(NX) + 0.5, "xq": np.arange(NX+1) + 0.,
            "yh": np.arange(ny) + 0.5, "yq": np.arange(ny+1) + 0.,
            "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
            "geolon": (("yh", "xh"), x[1::2, c]), "geolat": (("yh", "xh"), y[1::2, c]),
            "geolon_u": (("yh", "xq"), x[1::2, ::2]), "geolat_u": (("yh", "xq"), y[1::2, ::2]),
            "geolon_v": (("yq", "xh"), x[::2, c]), "geolat_v": (("yq", "xh"), y[::2, c]),
        },
    )
    position = "outer"
    if not symmetric:
        # vorticity points to the north-east of tracer points only, as in NEMO
        ds = ds.isel(xq=slice(1, None), yq=slice(1, None))
        position = "right"
    return xgcm.Grid(
        ds,
        coords={"X": {"center": "xh", position: "xq"}, "Y": {"center": "yh", position: "yq"}},
        boundary={"X": "periodic", "Y": "extend"},
        autoparse_metadata=False,
    )


def section_transport(grid, lons, lats, topology="tripolar-Tpivot"):
    i_c, j_c, _, _ = grid_section(grid, lons, lats, topology=topology)
    conv = convergent_transport(grid, i_c, j_c, utr="u", vtr="v", layer=None)
    return float(conv["conv_mass_transport"].sum()), i_c, j_c


def test_tpivot_fixture_top_row_repeats_row_below():
    """The test grid is a T-pivot grid: a pole on a tracer point, and a top row of vorticity points that
    repeats the row below it, mirrored."""
    grid = tpivot_grid(symmetric=False)
    lat_t = grid._ds.geolat.values
    assert np.isclose(lat_t[-1].max(), 90.) or np.isclose(lat_t[-2].max(), 90.)   # a pole on tracer points
    lon_c, lat_c = grid._ds.geolon_c.values, grid._ds.geolat_c.values
    twin = (-1 - np.arange(NX)) % NX
    assert np.allclose(lat_c[-1], lat_c[-2, twin])                                    # top row repeats the
    assert np.allclose(np.cos(np.deg2rad(lon_c[-1] - lon_c[-2, twin])), 1.)          # row below, mirrored


@pytest.mark.parametrize("symmetric, offset", [(True, 1), (False, -1)])
def test_fold_partner_offset_tpivot(symmetric, offset):
    """The top-row point i coincides with point (s - i) of the row below, with s read from the coordinates."""
    grid = tpivot_grid(symmetric)
    lon, lat = grid._ds.geolon_c.values, grid._ds.geolat_c.values
    if symmetric:
        lon, lat = lon[:, :-1], lat[:, :-1]     # as passed to the path finder: no repeated periodic column
    assert fold_partner_offset(lon, lat, topology="tripolar-Tpivot") == offset


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("lat", [61., 70., 80., 88.])
def test_closed_section_at_constant_latitude_across_tpivot_fold(symmetric, lat):
    """The net transport is zero around a closed ring of waypoints at one latitude (joined by great circles,
    10 degrees apart) that crosses the T-pivot fold."""
    grid = tpivot_grid(symmetric)
    lons = np.linspace(3., 363., 37)
    transport, _, _ = section_transport(grid, lons, np.full(lons.size, lat))
    assert abs(transport) < 1.e-10


@pytest.mark.parametrize("symmetric", [True, False])
def test_open_section_across_tpivot_fold(symmetric):
    """Across the fold and the pole: the transport is the streamfunction difference between the ends."""
    grid = tpivot_grid(symmetric)
    lons, lats = [LON0 + 40., LON0 + 220.], [70., 70.]
    with pytest.warns(UserWarning, match="orientation of open sections"):
        transport, i_c, j_c = section_transport(grid, lons, lats)
    assert j_c.max() >= grid._ds.yq.size - 2         # the section does reach the fold
    psi = grid._ds.psi.values
    dpsi = psi[j_c[-1], i_c[-1]] - psi[j_c[0], i_c[0]]
    assert abs(dpsi) > 0.1
    assert np.isclose(abs(transport), abs(dpsi), rtol=0., atol=1.e-10)


@pytest.mark.parametrize("symmetric", [True, False])
def test_closed_section_through_top_row_points(symmetric):
    """Waypoints on the top row of vorticity points, beyond the fold, reached from both sides of it."""
    grid = tpivot_grid(symmetric)
    lon_c, lat_c = grid._ds.geolon_c.values, grid._ds.geolat_c.values
    lons = [lon_c[-1, 6], LON0 + 150., lon_c[-1, 30], LON0 + 250., lon_c[-1, 6]]
    lats = [lat_c[-1, 6], 72., lat_c[-1, 30], 70., lat_c[-1, 6]]
    transport, _, _ = section_transport(grid, lons, lats)
    assert abs(transport) < 1.e-10


def cells_used_by_extract_tracer(grid, i_c, j_c, topology):
    """
    Flat indices (a, b) of the two tracer cells that `extract_tracer` averages at each velocity point.

    `extract_tracer` only returns the average of the two cells, not which cells they were. To recover them,
    number the cells n = 1, 2, 3, ... and extract both n and n**2. That gives mean = (a + b)/2 and
    mean_sq = (a**2 + b**2)/2, so the product is ab = ((2*mean)**2 - 2*mean_sq)/2, and a and b are the two
    roots mean -/+ sqrt(mean**2 - ab) of t**2 - (a + b) t + ab. Subtracting 1 turns n into a flat index.
    """
    shape = grid._ds.geolat.shape
    n = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    grid._ds["cell_number"] = (("yh", "xh"), n)
    grid._ds["cell_number_squared"] = (("yh", "xh"), n**2)
    mean = extract_tracer("cell_number", grid, i_c, j_c, topology=topology).values
    mean_sq = extract_tracer("cell_number_squared", grid, i_c, j_c, topology=topology).values
    product = ((2*mean)**2 - 2*mean_sq)/2
    root = np.sqrt(np.maximum(mean**2 - product, 0.))
    return np.rint(mean - root).astype(int) - 1, np.rint(mean + root).astype(int) - 1


@pytest.mark.parametrize("symmetric", [True, False])
def test_tracer_across_tpivot_fold(symmetric):
    """Each velocity point lies halfway between the two cells whose tracer values are averaged there,
    including where the section runs along the top row of vorticity points, beyond the fold."""
    from sectionate.section import distance_on_unit_sphere
    grid = tpivot_grid(symmetric)
    # along the top row of vorticity points (beyond the fold), then back along the row below it
    top = grid._ds.yq.size - 1
    i_c = np.concatenate([np.arange(10, 30), np.arange(29, 9, -1)])
    j_c = np.concatenate([np.full(20, top), np.full(20, top - 1)])
    a, b = cells_used_by_extract_tracer(grid, i_c, j_c, "tripolar-Tpivot")
    uv = uvindices_from_qindices(grid, i_c, j_c)
    lons_uv, lats_uv = uvcoords_from_uvindices(grid, uv)
    lon_t, lat_t = grid._ds.geolon.values.ravel(), grid._ds.geolat.values.ravel()
    d_a = distance_on_unit_sphere(lons_uv, lats_uv, lon_t[a], lat_t[a])
    d_b = distance_on_unit_sphere(lons_uv, lats_uv, lon_t[b], lat_t[b])
    d_ab = distance_on_unit_sphere(lon_t[a], lat_t[a], lon_t[b], lat_t[b])
    assert np.all(a != b)
    assert np.allclose(d_a + d_b, d_ab, rtol=0.01)      # the velocity point lies between the two cells
    assert np.allclose(d_a, d_b, rtol=0.2)              # ... roughly halfway
    on_top_row = (uv["var"] == "V") & (uv["j"] == uv["j"][uv["var"] == "V"].max())
    assert on_top_row.sum() >= 19                       # including beyond the fold


@pytest.mark.parametrize("symmetric", [True, False])
def test_fpivot_is_mom_tripolar(symmetric):
    """On a grid whose fold runs along its top row of vorticity points, "tripolar-Fpivot" and
    "MOM-tripolar" are the same topology."""
    grid = tripolar_grid(symmetric)
    lons = np.linspace(3., 363., 37)
    lats = np.full(lons.size, 80.)
    mom = grid_section(grid, lons, lats, topology="MOM-tripolar")
    nemo = grid_section(grid, lons, lats, topology="tripolar-Fpivot")
    for a, b in zip(mom, nemo):
        np.testing.assert_array_equal(a, b)


def test_wrong_pivot_raises():
    """The pivot named by the topology has to match the grid's coordinates."""
    lons, lats = [LON0 + 40., LON0 + 220.], [70., 70.]
    with pytest.raises(ValueError, match="tripolar-Tpivot"):
        grid_section(tripolar_grid(False), lons, lats, topology="tripolar-Tpivot")
    with pytest.raises(ValueError, match="tripolar-Fpivot"):
        grid_section(tpivot_grid(False), lons, lats, topology="tripolar-Fpivot")


@pytest.mark.parametrize("make_grid, topology", [
    (lambda: tripolar_grid(True), "tripolar-Fpivot"),
    (lambda: tripolar_grid(False), "tripolar-Fpivot"),
    (lambda: tpivot_grid(True), "tripolar-Tpivot"),
    (lambda: tpivot_grid(False), "tripolar-Tpivot"),
], ids=["F symmetric", "F non-symmetric", "T symmetric", "T non-symmetric"])
def test_closed_latitude_circle_sections_carry_no_transport(make_grid, topology):
    """Closed sections made of latitude-circle segments in the bipolar cap, some crossing the fold, return
    to their starting point and carry zero net transport."""
    grid = make_grid()
    rng = np.random.default_rng(3)
    for _ in range(40):
        lat = rng.uniform(61., 89.)
        lon0 = rng.uniform(0., 360.)
        lons = [lon0, lon0 + rng.uniform(5., 120.), lon0]
        i_c, j_c, _, _ = grid_section(grid, lons, [lat]*3, topology=topology, curve="latitude circle")
        assert (i_c[0], j_c[0]) == (i_c[-1], j_c[-1])
        conv = convergent_transport(grid, i_c, j_c, utr="u", vtr="v", layer=None)
        assert abs(float(conv["conv_mass_transport"].sum())) < 1.e-10


def test_unknown_topology_raises_on_tripolar_grid():
    """A misspelt topology raises rather than being treated as a grid without a fold."""
    grid = tpivot_grid(False)
    lons, lats = [LON0 + 40., LON0 + 220.], [70., 70.]
    with pytest.raises(ValueError, match="topology must be one of"):
        grid_section(grid, lons, lats, topology="tripolar-tpivot")
    i_c, j_c, _, _ = grid_section(grid, lons, lats, topology="tripolar-Tpivot")
    grid._ds["tracer"] = grid._ds.geolat
    with pytest.raises(ValueError, match="topology must be one of"):
        extract_tracer("tracer", grid, i_c, j_c, topology="tripolar-tpivot")
    with pytest.raises(ValueError, match="topology must be one of"):
        fold_partner_offset(grid._ds.geolon_c.values, grid._ds.geolat_c.values, topology="latlon")


@pytest.mark.parametrize("make_grid, topology", [
    (lambda: tripolar_grid(False), "MOM-tripolar"),
])
def test_long_latitude_circle_segment_in_the_cap_raises(make_grid, topology):
    """In the curvilinear cap of a tripolar grid, a long latitude-circle segment can be traced the wrong way
    around. That raises instead of returning the other side of the globe; shorter segments are traced fine."""
    grid = make_grid()
    with pytest.raises(ValueError, match="does not have one clear direction"):
        grid_section(grid, [21.22, 174.49], [68.05, 68.05], topology=topology, curve="latitude circle")
    _, _, lons_c, _ = grid_section(
        grid, [21.22, 97.855, 174.49], [68.05, 68.05, 68.05], topology=topology, curve="latitude circle"
    )
    eastward = (np.asarray(lons_c[1:]) - np.asarray(lons_c[:-1]) + 180.) % 360. - 180.
    assert 140. < eastward.sum() < 170.
