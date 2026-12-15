"""`convergent_transport(..., positive_in=mask)`: the mask must agree with the section on every face.

The transport through a closed section into a region equals the sum of the flux divergence over the cells
inside it (the discrete divergence theorem). That gives an answer independent of the section code, which
the transport must match whatever face the section starts on and whichever way it winds. A mask that does
not describe the region the section encloses must raise rather than silently pick a sign.
"""
import numpy as np
import pytest
import xarray as xr
import xgcm

from sectionate.section import grid_section
from sectionate.transports import convergent_transport

DLON = 5.


def latlon_grid(symmetric):
    """Global 5-degree grid with random u and v (one per face), symmetric ('outer') or not ('right')."""
    nx, ny = 72, 30
    xq = np.arange(nx + 1)*DLON if symmetric else np.arange(1, nx + 1)*DLON
    yq = -75. + np.arange(ny + 1)*DLON if symmetric else -75. + np.arange(1, ny + 1)*DLON
    xh, yh = np.arange(nx)*DLON + DLON/2, -75. + np.arange(ny)*DLON + DLON/2
    rng = np.random.default_rng(42)
    u = rng.standard_normal((ny, xq.size))
    v = rng.standard_normal((yq.size, nx))
    if symmetric:
        u[:, -1] = u[:, 0]                       # the repeated periodic column is the same face
    lon_c, lat_c = np.meshgrid(xq, yq)
    lon, lat = np.meshgrid(xh, yh)
    ds = xr.Dataset({"u": (("yh", "xq"), u), "v": (("yq", "xh"), v)}, coords={
        "xq": xq, "yq": yq, "xh": xh, "yh": yh,
        "geolon_c": (("yq", "xq"), lon_c), "geolat_c": (("yq", "xq"), lat_c),
        "geolon": (("yh", "xh"), lon), "geolat": (("yh", "xh"), lat),
    })
    pos = "outer" if symmetric else "right"
    return xgcm.Grid(ds, coords={"X": {"center": "xh", pos: "xq"}, "Y": {"center": "yh", pos: "yq"}},
                     boundary={"X": "periodic", "Y": "extend"}, autoparse_metadata=False)


def box_divergence(grid, lon0, lon1, lat0, lat1):
    """Independent answer: sum over the box's cells of (inflow - outflow), and the box's cell mask."""
    ds = grid._ds
    sym = ds.xq.size == ds.xh.size + 1
    u, v = ds.u.values, ds.v.values
    if not sym:                                  # 'right': prepend the face on each cell's west/south side
        u = np.concatenate([u[:, -1:], u], axis=1)               # periodic in X
        v = np.concatenate([np.zeros_like(v[:1]), v], axis=0)
    lon = (ds.geolon - lon0) % 360.                              # the box may straddle the periodic seam
    inside = ((lon < (lon1 - lon0) % 360.) & (ds.geolat > lat0) & (ds.geolat < lat1)).values
    div_in = u[:, :-1] - u[:, 1:] + v[:-1, :] - v[1:, :]
    return div_in[inside].sum(), xr.DataArray(inside, dims=("yh", "xh"))


BOX = (10., 50., -20., 30.)
lo0, lo1, la0, la1 = BOX
# The same box traced from different corners and in both senses, so the first face is a U face
# for some and a V face for others.
TRACES = {
    "SW ccw (first face V)": ([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0]),
    "SW cw (first face U)":  ([lo0, lo0, lo1, lo1, lo0], [la0, la1, la1, la0, la0]),
    "NW ccw (first face U)": ([lo0, lo0, lo1, lo1, lo0], [la1, la0, la0, la1, la1]),
    "NE cw (first face V)":  ([lo1, lo0, lo0, lo1, lo1], [la1, la1, la0, la0, la1]),
}


SEAM_BOX = (340., 20., -10., 25.)


@pytest.mark.parametrize("symmetric", [True, False], ids=["outer", "right"])
@pytest.mark.parametrize("trace", list(TRACES), ids=list(TRACES))
@pytest.mark.parametrize("box", [BOX, SEAM_BOX], ids=["box", "box across the periodic seam"])
def test_mask_and_default_match_divergence_theorem(symmetric, trace, box):
    grid = latlon_grid(symmetric)
    want, inside = box_divergence(grid, *box)
    lons, lats = TRACES[trace]
    lons = [{lo0: box[0], lo1: box[1]}[x] for x in lons]
    lats = [{la0: box[2], la1: box[3]}[y] for y in lats]
    i, j, _, _ = grid_section(grid, lons, lats)
    for positive_in in (True, inside):
        got = float(convergent_transport(grid, i, j, utr="u", vtr="v", layer=None,
                                         positive_in=positive_in)["conv_mass_transport"].sum())
        assert got == pytest.approx(want, abs=1e-12)
    out = float(convergent_transport(grid, i, j, utr="u", vtr="v", layer=None,
                                     positive_in=~inside)["conv_mass_transport"].sum())
    assert out == pytest.approx(-want, abs=1e-12)


@pytest.mark.parametrize("symmetric", [True, False], ids=["outer", "right"])
@pytest.mark.parametrize("bad", ["all False", "all True", "shifted one row", "shifted one column"])
def test_mask_that_does_not_match_the_section_raises(symmetric, bad):
    grid = latlon_grid(symmetric)
    _, inside = box_divergence(grid, *BOX)
    mask = {
        "all False": inside & False,
        "all True": inside | True,
        "shifted one row": inside.roll(yh=1),
        "shifted one column": inside.roll(xh=1),
    }[bad]
    i, j, _, _ = grid_section(grid, *TRACES["SW ccw (first face V)"])
    with pytest.raises(ValueError, match="does not match the section"):
        convergent_transport(grid, i, j, utr="u", vtr="v", layer=None, positive_in=mask)
