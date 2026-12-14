import numpy as np
import xarray as xr


# define simple lat-lon grid
lon, lat = np.meshgrid(np.arange(360), np.arange(-80, 81))
ds = xr.Dataset()
ds["lon"] = xr.DataArray(lon, dims=("y", "x"))
ds["lat"] = xr.DataArray(lat, dims=("y", "x"))

def test_distance_on_unit_sphere():
    from sectionate.section import distance_on_unit_sphere

    # test of few points with unit radius
    d = distance_on_unit_sphere(0, 0, 1.e-20, 0, R=1.)
    assert np.isclose(d, 0., atol=1.e-14)
    d = distance_on_unit_sphere(0, 0, 360, 0, R=1.)
    assert np.isclose(d, 0., atol=1.e-14)
    d = distance_on_unit_sphere(0, 45, 0, -45, R=1.)
    assert np.isclose(d, np.pi/2, atol=1.e-14)
    d = distance_on_unit_sphere(0, 0, 180, 0, R=1.)
    assert np.isclose(d, np.pi, atol=1.e-14)
    d = distance_on_unit_sphere(180, 0, 90, 0, R=1.)
    assert np.isclose(d, np.pi/2, atol=1.e-14)
    d = distance_on_unit_sphere(180, 45, 180, 0, R=1.)
    assert np.isclose(d, np.pi/4, atol=1.e-14)


def test_find_closest_grid_point():
    from sectionate.section import find_closest_grid_point

    # check it works with numpy arrays
    i, j = find_closest_grid_point(0, 0, lon, lat)
    assert np.equal(i, 0)
    assert np.equal(j, 80)

    # and xarray
    i, j = find_closest_grid_point(0, 0, ds["lon"], ds["lat"])
    assert np.equal(i, 0)
    assert np.equal(j, 80)

    i, j = find_closest_grid_point(180, 80, ds["lon"], ds["lat"])
    assert np.equal(i, 180)
    assert np.equal(j, 160)


def test_grid_path():
    from sectionate.section import infer_grid_path

    # test great circle as a latitude circle at the equator
    assert all(lat[80,:] == 0)
    isec, jsec, lonsec, latsec = infer_grid_path(0, 80, 179, 80, lon, lat, curve="great circle")
    assert len(isec) == 180
    assert lonsec[0] == 0.0
    assert lonsec[-1] == 179.0
    assert latsec[0] == 0.0
    assert latsec[-1] == 0.0

    # test latitude circle off the equator
    isec, jsec, lonsec, latsec = infer_grid_path(0, 20, 179, 20, lon, lat, curve="latitude circle")
    assert len(isec) == 180
    assert lonsec[0] == 0.0
    assert lonsec[-1] == 179.0
    assert all(latsec == lat[20, 0])

    # test merid line
    isec, jsec, lonsec, latsec = infer_grid_path(7, 0, 7, 160, lon, lat, curve="great circle")
    assert len(isec) == 161
    assert all(lonsec == lon[0, 7])
    assert latsec[0] == lat[0, 7]
    assert latsec[-1] == lat[160, 7]

    # test diagonal
    isec, jsec, lonsec, latsec = infer_grid_path(0, 0, 100, 100, lon, lat)
    assert len(isec) == 201  # expect ni+nj+1 values
    isec, jsec, lonsec, latsec = infer_grid_path(0, 0, 50, 100, lon, lat)
    assert len(isec) == 151  # expect ni+nj+1 values
    isec, jsec, lonsec, latsec = infer_grid_path(10, 10, 100, 50, lon, lat)
    assert len(isec) == 131  # expect ni+nj+1 values


def test_infer_grid_path_from_geo():
    from sectionate.section import infer_grid_path_from_geo

    # test great circle as a latitude circle at the equator
    isec, jsec, lonsec, latsec = infer_grid_path_from_geo(0, 0, 179, 0, lon, lat, curve="great circle")
    assert len(isec) == 180
    assert lonsec[0] == 0.0
    assert lonsec[-1] == 179.0
    assert all(latsec == 0.0)

    # test merid line
    isec, jsec, lonsec, latsec = infer_grid_path_from_geo(180, -80, 180, 80, lon, lat, curve="great circle")
    assert len(isec) == 161
    assert all(lonsec  == 180.0)
    assert latsec[0]  == -80.0
    assert latsec[-1] == 80.0

    # test latitude circle off the equator
    isec, jsec, lonsec, latsec = infer_grid_path_from_geo(0, -60, 179, -60, lon, lat, curve="latitude circle")
    assert len(isec) == 180
    assert lonsec[0] == 0.0
    assert lonsec[-1] == 179.0
    assert all(latsec == -60)

def test_latitude_circle_needs_equal_latitudes():
    """A latitude circle between two different latitudes is ambiguous, so it raises and names the alternative."""
    import pytest
    from sectionate.section import Section, infer_grid_path_from_geo

    with pytest.raises(ValueError, match="same latitude"):
        Section("s", ([0., 50.], [20., 30.]), curve="latitude circle")
    with pytest.raises(ValueError, match="latitude and great circle"):
        infer_grid_path_from_geo(0, 20, 50, 30, lon, lat, curve="latitude circle")


def test_latitude_circle_segment_must_be_unambiguous():
    """A latitude-circle segment goes the shorter way around, so a segment half or all the way around raises,
    also when it only becomes 180 degrees long once its ends are snapped to the grid."""
    import pytest
    from sectionate.section import infer_grid_path_from_geo

    for lonstart, lonend in [(0., 180.), (0., 360.), (0., 540.), (76.1, 256.1),   # 180 or 360 degrees apart
                             (75.8, 256.)]:                                         # 180 apart once on the grid
        with pytest.raises(ValueError, match="does not have one clear direction"):
            infer_grid_path_from_geo(lonstart, 40, lonend, 40, lon, lat, curve="latitude circle")
    lons_west = infer_grid_path_from_geo(0, 40, 270, 40, lon, lat, curve="latitude circle")[2]
    assert len(lons_west) == 91                  # 0, 359, ..., 270: the shorter way


def test_latitude_and_great_circle():
    """Each segment follows a latitude circle if its ends are at the same latitude, a great circle otherwise."""
    from sectionate.section import create_section_composite, infer_grid_path_from_geo

    lons, lats = [0., 100., 100.], [40., 40., 10.]
    i_c, j_c, lons_c, lats_c = create_section_composite(
        lon, lat, lons, lats, symmetric=False, curve="latitude and great circle"
    )
    _, _, _, zonal_lats = infer_grid_path_from_geo(0, 40, 100, 40, lon, lat, curve="latitude circle")
    _, _, meridional_lons, _ = infer_grid_path_from_geo(100, 40, 100, 10, lon, lat, curve="great circle")
    np.testing.assert_array_equal(lats_c[:len(zonal_lats)], zonal_lats)
    assert np.all(lats_c[:len(zonal_lats)] == 40.)          # stays on 40N, unlike the great circle
    np.testing.assert_array_equal(lons_c[-len(meridional_lons):], meridional_lons)


def test_latitude_circle_between_rows_ends_at_its_end_point():
    """Between points on different rows, a latitude-circle path follows their mean latitude but still ends at
    the end point it was given: reaching the right longitude on the wrong row is not arriving."""
    from sectionate.section import infer_grid_path

    isec, jsec, lonsec, latsec = infer_grid_path(0, 90, 50, 100, lon, lat, curve="latitude circle")
    assert (isec[-1], jsec[-1]) == (50, 100)
    assert np.all((np.abs(np.diff(isec)) + np.abs(np.diff(jsec))) == 1)   # each step to a neighbour


def test_unknown_curve_raises():
    """A misspelt curve raises, listing the valid curves, instead of falling back to a great circle."""
    import pytest
    from sectionate.section import Section, infer_grid_path_from_geo

    with pytest.raises(ValueError, match="curve must be one of"):
        Section("s", ([0., 50.], [20., 20.]), curve="latitude-circle")
    with pytest.raises(ValueError, match="curve must be one of"):
        infer_grid_path_from_geo(0, 20, 50, 20, lon, lat, curve="latitude-circle")


def test_unknown_topology_raises_on_latlon_grid():
    """A misspelt topology raises, listing the valid topologies, instead of being treated as "latlon"."""
    import pytest
    from sectionate.section import infer_grid_path_from_geo

    with pytest.raises(ValueError, match="topology must be one of"):
        infer_grid_path_from_geo(10, 10, 10, 10, lon, lat, topology="tripolar-tpivot")


def test_join_sections_keeps_the_curve():
    """Joining sections keeps the curve they share, and sections that follow different curves cannot be joined."""
    import pytest
    from sectionate.section import Section, join_sections

    north = Section("north", ([0., 50.], [40., 40.]), curve="latitude circle")
    east = Section("east", ([50., 100.], [40., 40.]), curve="latitude circle")
    assert join_sections("both", north, east).curve == "latitude circle"

    other = Section("other", ([100., 120.], [40., 10.]), curve="great circle")
    with pytest.raises(ValueError, match="different curves"):
        join_sections("mixed", north, other)
    south = Section("south", ([50., 100.], [30., 30.]), curve="latitude circle")
    with pytest.raises(ValueError, match="same latitude"):
        join_sections("two latitudes", north, south)
