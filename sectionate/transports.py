import warnings
import numpy as np
import xarray as xr
import dask

from .gridutils import check_symmetric, coord_dict, get_geo_corners
from .section import distance_on_unit_sphere

def _face_steps(grid, i_c, j_c, symmetric):
    """
    Indices k of the steps (i_c[k], j_c[k]) -> (i_c[k+1], j_c[k+1]) that cross a velocity face.

    A step between adjacent vorticity points crosses one face. A step between two indices of the same
    geographic point (the two sides of a tripolar fold, see `sectionate.section.infer_grid_path`) crosses
    none and is skipped. Any other step does not correspond to a velocity face, and raises an error rather
    than silently picking one.
    """
    coords = coord_dict(grid)
    periodic = grid.axes["X"]._boundary == "periodic"
    nx = grid._ds[coords["X"]["corner"]].size - (1 if symmetric else 0)
    geo_corners = None
    steps = []
    for k in range(0, len(i_c)-1):
        di = abs(int(i_c[k+1]) - int(i_c[k]))
        if periodic:
            di = min(di % nx, (-di) % nx)
        dj = abs(int(j_c[k+1]) - int(j_c[k]))
        if di + dj == 1:
            steps.append(k)
            continue
        if geo_corners is None:
            geo_corners = {ax: np.asarray(c) for (ax, c) in get_geo_corners(grid).items()}
        lon, lat = geo_corners["X"], geo_corners["Y"]
        d = distance_on_unit_sphere(
            lon[j_c[k], i_c[k]], lat[j_c[k], i_c[k]],
            lon[j_c[k+1], i_c[k+1]], lat[j_c[k+1], i_c[k+1]],
            R=1.
        )
        if d > 1.e-6:
            raise ValueError(
                f"Consecutive section points (j, i) = ({j_c[k]}, {i_c[k]}) and ({j_c[k+1]}, {i_c[k+1]}) "
                "are neither adjacent grid points nor the same point, so they do not define a velocity face."
            )
    return steps

def uvindices_from_qindices(grid, i_c, j_c):
    """
    Find the `grid` indices of the velocity points defined by the consecutive indices of
    N vorticity points. Follows MOM6 conventions (https://mom6.readthedocs.io/en/main/api/generated/pages/Horizontal_Indexing.html),
    automatically checking `grid` metadata to determine whether the grid is symmetric or non-symmetric.

    Each step between adjacent vorticity points gives one velocity point. A step between two indices of the
    same point (where a section crosses a tripolar fold) gives none, so for a section that crosses the fold
    there are fewer than N-1 velocity points.

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables
    i_c: int
        vorticity point indices along "X" dimension 
    j_c: int
        vorticity point indices along "Y" dimension

    RETURNS:
    --------
    uvindices : dict
        Dictionary containing:
          - "var" : "U" if corresponding to "X"-direction velocity (usually nominally zonal), "V" otherwise
          - "i" : "X"-dimension index of appropriate "U" or "V" velocity
          - "j" : "Y"-dimension index of appropriate "U" or "V" velocity
          - "nward" : True if point was passed through while going in positive "j"-index direction
          - "eward" : True if point was passed through while going in positive "i"-index direction
    """
    symmetric = check_symmetric(grid)
    steps = _face_steps(grid, i_c, j_c, symmetric)
    uvindices = {
        "var":np.zeros(len(steps), dtype="<U2"),
        "i":np.zeros(len(steps), dtype=np.int64),
        "j":np.zeros(len(steps), dtype=np.int64),
        "nward":np.zeros(len(steps), dtype=bool),
        "eward":np.zeros(len(steps), dtype=bool)
    }
    for n, k in enumerate(steps):
        zonal = not(j_c[k+1] != j_c[k])
        eward = i_c[k+1] > i_c[k]
        nward = j_c[k+1] > j_c[k]
        # Handle corner cases for wrapping boundaries
        if (i_c[k+1] - i_c[k])>1: eward = False
        elif (i_c[k+1] - i_c[k])<-1: eward = True
        uvindex = {
            "var": "V" if zonal else "U", 
            "i": i_c[k+(1 if not(eward) and zonal else 0)],
            "j": j_c[k+(1 if not(nward) and not(zonal) else 0)],
            "nward": nward,
            "eward": eward,
        }
        uvindex["i"] += (1 if not(symmetric) and zonal else 0)
        uvindex["j"] += (1 if not(symmetric) and not(zonal) else 0)
        for (key, v) in uvindices.items():
            v[n] = uvindex[key]
    return uvindices

def uvcoords_from_uvindices(grid, uvindices):
    """
    Find the (lons,lats) coordinates of the velocity points defined by `uvindices` (returned by `uvindices_from_qindices`):
    one for each of them, which is fewer than N-1 for a section of N vorticity points that crosses a tripolar fold.
    Assumes the names of longitude and latitude coordinates in `grid` contain the sub-strings "lon" and "lat", respectively,
    but otherwise finds the names using `grid` metadata.

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables
    uvindices : dict
        Dictionary returned by `sectionate.transports.uvindices_from_qindices`, containing:
          - "var" : "U" if corresponding to "X"-direction velocity (usually nominally zonal), "V" otherwise
          - "i" : "X"-dimension index of appropriate "U" or "V" velocity
          - "j" : "Y"-dimension index of appropriate "U" or "V" velocity
          - "nward" : True if point was passed through while going in positive "j"-index direction
          - "eward" : True if point was passed through while going in positive "i"-index direction

    RETURNS:
    --------
    lons : np.ndarray(float)
    lats : np.ndarray(float)
    """
    lons, lats = np.zeros(len(uvindices["var"])), np.zeros(len(uvindices["var"]))

    ds = grid._ds
    coords = coord_dict(grid)
    geo_coords = [c for c in list(ds.coords) if ("lon" in c) or ("lat" in c)]
    center_names = {f"geo{d}_center":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["center"] in ds[c].coords) and
                   (coords["Y"]["center"] in ds[c].coords))
               if d in c}.items()}
    u_names = {f"geo{d}_u":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["corner"] in ds[c].coords) and 
                   (coords["Y"]["center"] in ds[c].coords))
               if d in c}.items()}
    v_names = {f"geo{d}_v":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["center"] in ds[c].coords) and
                   (coords["Y"]["corner"] in ds[c].coords))
               if d in c}.items()}
    corner_names = {f"geo{d}_corner":c for d,c in
              {d:c for d in ["lon", "lat"] for c in geo_coords
               if ((coords["X"]["corner"] in ds[c].coords) and
                   (coords["Y"]["corner"] in ds[c].coords))
               if d in c}.items()}

    for p in range(len(uvindices["var"])):
        var, i, j = uvindices["var"][p], uvindices["i"][p], uvindices["j"][p]
        if var == "U":
            if (f"geolon_u" in u_names) and (f"geolat_u" in u_names):
                lon = ds[u_names[f"geolon_u"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["center"]:j
                }).values
                lat = ds[u_names[f"geolat_u"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["center"]:j
                }).values
            elif (f"geolon_corner" in corner_names) and (f"geolat_center" in center_names):
                lon = ds[corner_names[f"geolon_corner"]].isel({
                    coords["X"]["corner"]:i,
                    coords["Y"]["corner"]:wrap_corner_idx(j, grid, "Y")
                }).values
                lat = ds[center_names[f"geolat_center"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["center"]:wrap_idx(j, grid, "Y")
                }).values
            else:
                raise ValueError("Cannot locate grid coordinates necessary to\
                identify U-velociy faces.")
        elif var == "V":
            if (f"geolon_v" in v_names) and (f"geolat_v" in v_names):
                lon = ds[v_names[f"geolon_v"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["corner"]:j
                }).values
                lat = ds[v_names[f"geolat_v"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["corner"]:j
                }).values
            elif (f"geolon_center" in center_names) and (f"geolat_corner" in corner_names):
                lon = ds[center_names[f"geolon_center"]].isel({
                    coords["X"]["center"]:wrap_idx(i, grid, "X"),
                    coords["Y"]["center"]:wrap_idx(j, grid, "Y")
                }).values
                # On a non-symmetric grid, the "X" index of a V point at the periodic seam is one past
                # the last vorticity point, so it has to be wrapped before indexing a corner variable.
                lat = ds[corner_names[f"geolat_corner"]].isel({
                    coords["X"]["corner"]:wrap_corner_idx(i, grid, "X"),
                    coords["Y"]["corner"]:j
                }).values
            else:
                raise ValueError("Cannot locate grid coordinates necessary to\
                identify V-velociy faces.")
        lons[p] = lon
        lats[p] = lat
    return lons, lats
    
def uvcoords_from_qindices(grid, i_c, j_c):
    """
    Directly finds coordinates of velocity points from vorticity point indices, wrapping other functions.

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables
    i_c: int
        vorticity point indices along "X" dimension 
    j_c: int
        vorticity point indices along "Y" dimension

    RETURNS:
    --------
    lons : np.ndarray(float)
    lats : np.ndarray(float)
        One per velocity point, as returned by `uvindices_from_qindices`: N-1 for N vorticity points, or fewer
        if the section crosses a tripolar fold (the crossing point is listed twice and has no velocity point
        between its two indices).
    """
    return uvcoords_from_uvindices(
        grid,
        uvindices_from_qindices(grid, i_c, j_c),
    )

def convergent_transport(
    grid,
    i_c,
    j_c,
    utr="umo",
    vtr="vmo",
    layer="z_l",
    interface="z_i",
    outname="conv_mass_transport",
    sect_coord="sect",
    geometry="spherical",
    positive_in=True,
    cell_widths={"U":"dyCu", "V":"dxCv"},
    ):
    """
    Lazily calculates extensive transports normal to a section, with the sign convention of positive into the spherical polygon
    defined by the section, unless overridden by changing the "positive_in=True" keyword argument. Supports curvlinear geometries
    and complicated grid topologies, as long as the grid is *locally* orthogonal (as in MOM6).
    Lazily broadcasts the calculation in all dimensions except ("X", "Y").

    PARAMETERS:
    -----------
    grid: xgcm.Grid
        Grid object describing ocean model grid and containing data variables. Must include variables "utr" and "vtr" (see kwargs).
    i_c: int
        Vorticity point indices along "X" dimension. 
    j_c: int
        Vorticity point indices along "Y" dimension.
    utr: str
        Name of "X"-direction tracer transport
    vtr: str
        Name of "Y"-direction tracer transport
    layer : str or None
    interface : str or None
    outname : str
        Name of output xr.DataArray variable. Default: "conv_mass_transport".
    sect_coord: str
        Name of the dimension describing along-section data in the output. Default: "sect".
    geometry : str
        Geometry to use to check orientation of the section. Supported geometries are ["cartesian", "spherical"].
        Default: "spherical".
    positive_in : bool or xr.DataArray of type bool
        If True, convergence is defined as "inwards" with respect to the corresponding "geometry".
        If False, convergence is defined as "outwards" (equivalently, negative the inward convergence).
        If a boolean mask on the tracer cells (the region the section encloses), convergence is into the
        cells where the mask is True. The mask must be True on one side of every face of the section and
        False on the other; otherwise a ValueError is raised (see `is_mask_inside`).
    cell_widths : dict
        Values of "U" and "V" items in `cell_widths` correspond to the names of the coordinates describing the width of
        velocity cells. If they are both present in `grid._ds`, accumulate distance along the section and add it to the
        returned xr.DataArray.

    RETURNS:
    --------
    dsout : xr.DataArray
        Contains the calculated normal transport and the coordinates of the contributing velocity points (`lon`, `lat`),
        as well as some useful metadata, such as whether each point corresponds to a "U" or "V" velocity and whether
        the sign of the transport had to be flipped to make it point inwards.
    """
    
    if (layer is not None) and (interface is not None):
        if layer.replace("l", "i") != interface:
            raise ValueError("Inconsistent layer and interface grid variables!")
            
    uvindices = uvindices_from_qindices(grid, i_c, j_c)
    uvcoords = uvcoords_from_qindices(grid, i_c, j_c)
    
    sect = xr.Dataset()
    sect = sect.assign_coords({
        sect_coord: xr.DataArray(
            np.arange(uvindices["i"].size),
            dims=(sect_coord,)
        )
    })
    sect["i"] = xr.DataArray(uvindices["i"], dims=sect_coord)
    sect["j"] = xr.DataArray(uvindices["j"], dims=sect_coord)
    sect["Usign"] = xr.DataArray(
        np.array([1 if i else -1 for i in ~uvindices["nward"]]),
        dims=sect_coord
    )
    sect["Vsign"] = xr.DataArray(
        np.array([1 if i else -1 for i in uvindices["eward"]]),
        dims=sect_coord
    )
    sect["var"] = xr.DataArray(uvindices["var"], dims=sect_coord)
    sect["Umask"] = xr.DataArray(uvindices["var"]=="U", dims=sect_coord)
    sect["Vmask"] = xr.DataArray(uvindices["var"]=="V", dims=sect_coord)
    
    mask_types = (np.ndarray, dask.array.Array, xr.DataArray)
    if isinstance(positive_in, mask_types):
        positive_in = is_mask_inside(positive_in, grid, sect)
        
    else:
        if (geometry == "cartesian") and (grid.axes["X"]._boundary == "periodic"):
            raise ValueError("Periodic cartesian domains are not yet supported!")
        coords = coord_dict(grid)
        geo_corners = get_geo_corners(grid)
        idx = {
            coords["X"]["corner"]:xr.DataArray(i_c, dims=("pt",)),
            coords["Y"]["corner"]:xr.DataArray(j_c, dims=("pt",)),
        }
        counterclockwise = is_section_counterclockwise(
            geo_corners["X"].isel(idx).values,
            geo_corners["Y"].isel(idx).values,
            geometry=geometry
        )
        positive_in = positive_in ^ (not(counterclockwise))
    orient_fact = 1 if positive_in else -1
    
    coords = coord_dict(grid)
    # `usel` is applied to every point of the section and the V points are masked out afterwards. On a
    # non-symmetric grid, the "X" index of a V point at the periodic seam is one past the last U point,
    # so clip it to a valid index; this never changes the index of a U point.
    usel = {
        coords["X"]["corner"]: np.minimum(sect["i"], grid._ds[coords["X"]["corner"]].size-1),
        coords["Y"]["center"]: wrap_idx(sect["j"], grid, "Y")
    }
    vsel = {
        coords["X"]["center"]: wrap_idx(sect["i"], grid, "X"),
        coords["Y"]["corner"]: sect["j"]
    }
    
    u = grid._ds[utr]
    v = grid._ds[vtr]
    
    conv_umo_masked = (
        u.isel(usel).fillna(0.)
        *sect["Usign"]*sect["Umask"]
    )
    conv_vmo_masked = (
        v.isel(vsel).fillna(0.)
        *sect["Vsign"]*sect["Vmask"]
    )
    conv_transport = xr.DataArray(
        (conv_umo_masked + conv_vmo_masked)*orient_fact,
    )
    dsout = xr.Dataset({outname: conv_transport})
    
    if ((cell_widths["U"] in grid._ds.coords) and
        (cell_widths["V"] in grid._ds.coords)):
        
        dsout = dsout.assign_coords({
            "dl": xr.DataArray(
                (
                    (grid._ds[cell_widths["U"]].isel(usel).fillna(0.)
                     *sect["Umask"])+
                    (grid._ds[cell_widths["V"]].isel(vsel).fillna(0.)
                     *sect["Vmask"])
                ),
                dims=(sect_coord,),
                attrs={"units":"m"}
            )
        })

    dsout = dsout.assign_coords({
        "sign": orient_fact*(
            sect["Usign"]*sect["Umask"] +
            sect["Vsign"]*sect["Vmask"]
        ),
        "dir": xr.DataArray(
            np.array(["U" if u else "V" for u in sect["Umask"]]),
            coords=(dsout[sect_coord],),
            dims=(sect_coord,)
        ),
        "lon": xr.DataArray(
            uvcoords[0],
            coords=(dsout[sect_coord],),
            dims=(sect_coord,)
        ),
        "lat": xr.DataArray(
            uvcoords[1],
            coords=(dsout[sect_coord],),
            dims=(sect_coord,)
        ),
    })
    dsout[outname].attrs = {**dsout[outname].attrs, **{
        "orient_fact":orient_fact,
        "positive_in":positive_in,
    }}
    dsout[outname].attrs
    
    if layer is not None:
        dsout[layer] = grid._ds[layer]
        if interface is not None:
            dsout[interface] = grid._ds[interface]

    return dsout

def is_section_counterclockwise(lons_c, lats_c, geometry="spherical"):
    """
    Check if the polygon defined by the consecutive (lons_c, lats_c) is `counterclockwise` (with respect to a given
    `geometry`). Under the hood, it does this by checking whether the signed area (or determinant) of the polygon
    is negative (counterclockwise) or positive (clockwise). This is only a meaningful calculation if the section
    is closed, i.e. (lons_c[-1], lats_c[-1]) == (lons_c[0], lats_c[0]), and therefore defines a polygon.
    
    For the case `geometry="spherical"`, the periodic nature of the longitude coordinate complicates things;
    instead of working in spherical coordinates, we use a South-Pole stereographic projection of the surface of the sphere
    and evaluate the orientation of the projected polygon with respect to the stereographic plane.

    PARAMETERS:
    -----------
    lons_c : np.ndarray(float), longitude of corner points, in degrees
    lats_c : np.ndarray(float), latitude of corner points, in degrees
    geometry : str
        Geometry to use to check orientation of the section. Supported geometries are ["cartesian", "spherical"].
        Default: "spherical".

    RETURNS:
    --------
    counterclockwise : bool
    """
    if distance_on_unit_sphere(lons_c[0], lats_c[0], lons_c[-1], lats_c[-1]) > 10.:
        warnings.warn("The orientation of open sections is ambiguous–verify that it matches expectations!")
        lons_c = np.append(lons_c, lons_c[0])
        lats_c = np.append(lats_c, lats_c[0])
    
    if geometry == "spherical":
        X, Y = stereographic_projection(lons_c, lats_c)
    elif geometry == "cartesian":
        X, Y = lons_c, lats_c
    else:
        raise ValueError("""Only "spherical" and "cartesian" geometries are currently supported.""")
    
    signed_area = 0.
    for i in range(X.size-1):
        signed_area += (X[i+1]-X[i])*(Y[i+1]+Y[i])
    return signed_area < 0.

def stereographic_projection(lons, lats):
    """
    Projects longitudes and latitudes onto the South-Polar stereographic plane.

    PARAMETERS:
    -----------
    lons : np.ndarray(float), in degrees
    lats : np.ndarray(float), in degrees

    RETURNS:
    --------
    X : np.ndarray(float)
    Y : np.ndarray(float)
    """
    lats = np.clip(lats, -90. +1.e-3, 90. -1.e-3)
    varphi = np.deg2rad(-lats+90.)
    theta = np.deg2rad(lons)
    
    R = np.sin(varphi)/(1. - np.clip(np.cos(varphi), -1. +1.e-14, 1. -1.e-14))
    Theta = -theta
    
    X, Y = R*np.cos(Theta), R*np.sin(Theta)
    
    return X, Y

def is_mask_inside(mask, grid, sect):
    """
    Decide from a tracer-cell `mask` which side of the section is "inside".

    Every velocity face of the section separates two tracer cells: one on the side its sign points to and
    one on the other. A mask describes the region the section encloses only if it takes the same value on
    the first side of every face and the opposite value on the second. That common value is returned.

    A face at the edge of a non-periodic grid has a cell on one side only, and only that cell is checked.

    PARAMETERS:
    -----------
    mask : xr.DataArray, np.ndarray or dask.array.Array of bool
        On the grid's tracer cells. A bare array must be ordered (Y, X).
    grid : xgcm.Grid
    sect : dict
        Dictionary of uvindices (see `sectionate.transports.uvindices_from_qindices`).

    RETURNS:
    --------
    positive_in : bool

    RAISES:
    -------
    ValueError
        If the mask does not take one value on every face's first side and the other value on every
        face's second side.
    """
    symmetric = check_symmetric(grid)
    coords = coord_dict(grid)
    xc, yc = coords["X"]["center"], coords["Y"]["center"]
    nx, ny = grid._ds[xc].size, grid._ds[yc].size
    if isinstance(mask, xr.DataArray):
        mask = mask.transpose(yc, xc)
    mask = np.asarray(mask).astype(bool)
    if mask.shape != (ny, nx):
        raise ValueError(
            f"`positive_in` mask has shape {mask.shape}; expected ({ny}, {nx}) on the tracer cells "
            f"({yc}, {xc})."
        )

    var = np.asarray(sect["var"])
    i = np.asarray(sect["i"]).astype(int)
    j = np.asarray(sect["j"]).astype(int)
    shift = 0 if symmetric else 1
    is_u = var == "U"
    sign = np.where(is_u, np.asarray(sect["Usign"]), np.asarray(sect["Vsign"]))
    # Index, along the face's own axis, of the cell on the side the sign points to, and of the other cell.
    k = np.where(is_u, i, j) + shift
    k_in = k - (sign == -1)
    k_out = k - (sign == 1)

    x_periodic = grid.axes["X"]._boundary == "periodic"
    y_periodic = grid.axes["Y"]._boundary == "periodic"

    def values(kk):
        n = np.where(is_u, nx, ny)
        periodic = np.where(is_u, x_periodic, y_periodic)
        kk = np.where(periodic, np.mod(kk, n), kk)
        valid = (0 <= kk) & (kk < n)
        kk = np.where(valid, kk, 0)
        # The index across the face's own axis names a cell directly; it can name the repeated periodic
        # column of a symmetric grid, which is the first column.
        ii = np.where(is_u, kk, np.mod(i, nx) if x_periodic else i)
        jj = np.where(is_u, np.mod(j, ny) if y_periodic else j, kk)
        return mask[jj, ii], valid

    m_in, valid_in = values(k_in)
    m_out, valid_out = values(k_out)
    if not (valid_in.any() or valid_out.any()):
        raise ValueError("The section has no face with a tracer cell on either side to read the mask at.")
    # The value the mask should take on the side each sign points to, read off each face.
    votes = np.concatenate([m_in[valid_in], ~m_out[valid_out]])
    positive_in = bool(votes[0])
    n_bad = int((votes != positive_in).sum())
    if n_bad:
        raise ValueError(
            f"The `positive_in` mask does not match the section: on {n_bad} of {votes.size} face sides it "
            f"is not {positive_in} inside and {not positive_in} outside, as it is next to the first face. "
            "Pass the mask of the region the section encloses, or a bool."
        )
    return positive_in


def wrap_idx(idx, grid, axis):
    coords = coord_dict(grid)
    if grid.axes[axis]._boundary == "periodic":
        idx = np.mod(idx, grid._ds[coords[axis]["center"]].size)
    else:
        idx = np.minimum(idx, grid._ds[coords[axis]["center"]].size-1)
    return idx


def wrap_corner_idx(idx, grid, axis):
    """
    As `wrap_idx`, but for an index into the corner (vorticity-point) dimension of `axis`, whose size
    differs from that of the center dimension on a symmetric grid.

    On a periodic non-symmetric grid the index wraps around. On a symmetric grid the corner dimension
    includes the repeated periodic point, so every index that can arise is already valid and is only
    clipped, as on a non-periodic grid.
    """
    coords = coord_dict(grid)
    n_corner = grid._ds[coords[axis]["corner"]].size
    n_center = grid._ds[coords[axis]["center"]].size
    if (grid.axes[axis]._boundary == "periodic") and (n_corner == n_center):
        idx = np.mod(idx, n_corner)
    else:
        idx = np.minimum(idx, n_corner-1)
    return idx
