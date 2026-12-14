import numpy as np
import xarray as xr
import xgcm

# define simple xgcm grid
xq = np.array([0., 60, 120, 180, 240, 300., 360.])
yq = np.array([-80., -40, 0, 40, 80.])

lon_c, lat_c = np.meshgrid(xq, yq)
ds = xr.Dataset({}, coords={
    "xq":xr.DataArray(xq, dims=("xq",)),
    "yq":xr.DataArray(yq, dims=("yq",)),
    "lon_c":xr.DataArray(lon_c, dims=("yq", "xq",)),
    "lat_c":xr.DataArray(lat_c, dims=("yq", "xq",))
})
coords = {
    'X': {'outer': 'xq'},
    'Y': {'outer': 'yq'}
}
boundary = {
    'X': 'periodic',
    'Y': 'extend'
}
grid = xgcm.Grid(ds, coords=coords, boundary=boundary, autoparse_metadata=False)

def modequal(a,b):
    return np.equal(np.mod(a, 360.), np.mod(b, 360.))

def test_open_gridded_section():
    from sectionate.section import Section, GriddedSection
    lonseg = np.array([0., 120, 120, 0])
    latseg = np.array([-80., -80, 0, 0])
    sec = Section("testsec", (lonseg, latseg))
    sec_gridded = GriddedSection(sec, grid)

    assert np.all([
        modequal(sec_gridded.i_c, np.array([0, 1, 2, 2, 2, 1, 0])),
        modequal(sec_gridded.j_c, np.array([0, 0, 0, 1, 2, 2, 2])),
        modequal(sec_gridded.lons_c, np.array([0.,  60., 120., 120., 120.,  60., 0.])),
        modequal(sec_gridded.lats_c, np.array([-80., -80., -80., -40.,   0.,   0.,   0.]))
    ])

def test_closed_gridded_parent_section():
    from sectionate.section import Section, join_sections, GriddedSection
    lonseg = np.array([  0., 120, 120,  0,   0])
    latseg = np.array([-80., -80,   0,  0, -80.])
    # Test join_sections and children/parent relationships
    sec1 = Section("sec1", (lonseg[0:3], latseg[0:3]))
    sec2 = Section("sec2", (lonseg[2: ], latseg[2: ]))
    sec = join_sections("sec", sec1, sec2)
    assert isinstance(sec.children["sec1"], Section)
    # Test results from join_section
    sec_gridded = GriddedSection(sec, grid)
    assert np.all([
        modequal(sec_gridded.i_c, np.array([0, 1, 2, 2, 2, 1, 0, 0, 0])),
        modequal(sec_gridded.j_c, np.array([0, 0, 0, 1, 2, 2, 2, 1, 0])),
        modequal(sec_gridded.lons_c, np.array([0.,  60., 120., 120., 120.,  60., 0., 0., 0.])),
        modequal(sec_gridded.lats_c, np.array([-80., -80., -80., -40.,   0.,   0.,   0., -40., -80.]))
    ])

def test_gridded_section_takes_its_curve_from_the_section():
    """A GriddedSection follows the curve of its Section, so passing a curve (or tracing options together with
    ready-made indices) to GriddedSection raises instead of being silently ignored."""
    import pytest
    from sectionate.section import Section, GriddedSection

    section = Section("s", ([0., 120.], [40., 40.]), curve="latitude circle")
    with pytest.raises(ValueError, match="pass `curve` to Section"):
        GriddedSection(section, grid, curve="great circle", topology="latlon")
    gridded = GriddedSection(section, grid, topology="latlon")
    assert np.all(gridded.lats_c == 40.)
    with pytest.raises(ValueError, match="does not trace the section"):
        GriddedSection(section, grid, i_c=gridded.i_c, j_c=gridded.j_c, topology="latlon")
