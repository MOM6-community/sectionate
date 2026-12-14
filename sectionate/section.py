import numpy as np
import xarray as xr

from .gridutils import get_geo_corners, check_symmetric

# The tripolar topologies, each mapped to the number of rows between the top row of vorticity points and
# the row it folds onto:
# - 0 when the fold runs along the top row of vorticity points, which then folds onto itself. This is the
#   case when the poles sit on vorticity points (an "F pivot"), as in MOM5, MOM6 and NEMO's eORCA1.
# - 1 when the fold runs along the top row of tracer points instead (a "T pivot", as in NEMO's ORCA2 and
#   eORCA025). The top row of vorticity points then lies beyond the fold and repeats the row below it.
# "MOM-tripolar" and "tripolar-Fpivot" are two names for the same topology.
TRIPOLAR_FOLD_ROWS = {"MOM-tripolar": 0, "tripolar-Fpivot": 0, "tripolar-Tpivot": 1}

TOPOLOGIES = ("latlon", "cartesian") + tuple(TRIPOLAR_FOLD_ROWS)
CURVES = ("great circle", "latitude circle", "latitude and great circle")


def check_topology(topology):
    """Raise a ValueError unless `topology` is one of `TOPOLOGIES`."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {TOPOLOGIES}; got {topology!r}.")


def check_curve(curve):
    """Raise a ValueError unless `curve` is one of `CURVES`."""
    if curve not in CURVES:
        raise ValueError(f"curve must be one of {CURVES}; got {curve!r}.")

class Section():
    """A named hydrographic section"""
    def __init__(self, name, coords, children = {}, parent = None, curve = "great circle"):
        """Initiate named hydrographic section

        Arguments
        ---------
        name [str] -- name of the section
        coords [list or tuple] -- coordinates that define the section
        
            If type is list, elements of the list must all be 2-tuples
            of the form (lon, lat).
            
            If type is tuple, it must be of the form (lons, lats), where
            lons and lats are lists of np.ndarray instances of the same
            length with elements of type float.

        Keyword Arguments
        -----------------
        children [mapping from str to Section (default: {})] -- dictionary
            mapping the names of child sections to their Section instances.
            This attribute will generally be populated automatically from
            the function `join_sections`.

        parent [Section (default: None)] -- TO DO

        curve [str (default: "great circle")] -- the curve followed between consecutive coordinates.
            - "great circle": the shortest path on the sphere.
            - "latitude circle": a line of constant latitude, so all coordinates must share one latitude.
              Each segment goes the shorter way around in longitude: use waypoints less than 180 degrees
              apart (e.g. every 120 degrees for a whole latitude circle).
            - "latitude and great circle": a latitude circle between consecutive coordinates with the
              same latitude, and a great circle between the others.

        Returns
        -------
        instance of Section

        Examples
        --------
        >>> sec.Section("Bering Strait", [(-170.3, 66.1), (-167.6,65.7)])
        Section(Bering Strait, [(-170.3, 66.1), (-167.6, 65.7)])
        """
        self.name = name
        if type(coords) is tuple:
            if len(coords) == 2:
                self.update_coords(coords_from_lonlat(coords[0], coords[1]))
            else:
                raise ValueError("If coords is a tuple, must be (lons, lats)")
        elif type(coords) is list:
            if all([(type(c) is tuple) and (len(c)==2) for c in coords]):
                self.coords = coords.copy()
                self.lons_c, self.lats_c = lonlat_from_coords(self.coords)
            else:
                raise ValueError("If coords is a list, its elements must be (lon,lat) 2-tuples")
        else:
            raise ValueError("coords must be a 2-tuple of lists/arrays or a list of 2-tuples")

        check_curve(curve)
        self.curve = curve
        self.check_latitudes()

        self.children = children.copy() # need this to be a copy or get a recursion error in __repr__...
        self.parent = parent
        self.save = {}

    def reverse(self):
        """Reverse the section's direction"""
        self.update_coords(self.coords[::-1])
        return self

    def update_coords(self, coords):
        """Update coordinates (including longitude and latitude arrrays)"""
        self.coords = coords
        self.lons_c, self.lats_c = lonlat_from_coords(self.coords)
        if hasattr(self, "curve"):
            self.check_latitudes()

    def check_latitudes(self):
        """Raise a ValueError if this is a latitude-circle section whose coords are not all at one latitude."""
        if self.curve == "latitude circle" and not all(x == self.lats_c[0] for x in self.lats_c):
            raise ValueError(
                f"curve='latitude circle' needs all coords at the same latitude; got {sorted(set(self.lats_c))}. "
                "Use curve='latitude and great circle' to follow great circles between points at different latitudes."
            )

    def copy(self):
        """Create a deep copy of the Section instance"""
        section = Section(
            self.name,
            self.coords,
            children=self.children,
            parent=self.parent,
            curve=self.curve
        )
        section.save = self.save.copy()
        return section
    
    def __repr__(self, indent=0, show_attributes=True):
        indent_str = "  " * indent
        summary = f"{indent_str}Section({self.name}, {self.coords})"
        
        # Automatically extract and add attributes
        if show_attributes:
            summary += f"\n{indent_str}attributes:"
            for attr, value in vars(self).items():
                if attr not in ['children', 'save'] and not attr.startswith('_'):
                    summary += f"\n{indent_str}  {attr}"
    
        if len(self.children) > 0:
            summary += f"\n{indent_str}  children:"
            for child in self.children.values():
                child_repr = child.__repr__(indent + 3, show_attributes=False)
                summary += f"\n{indent_str}    - {child_repr.lstrip()}"
        return summary
        
class GriddedSection(Section):
    """Initiate named hydrographic section specific to an ocean model grid

    Arguments
    ---------
    section [sectionate.Section] -- named Sectionate section
    grid [xgcm.Grid] -- ocean model grid object

    Keyword Arguments
    -----------------
    i_c [list or np.ndarray] -- x corner indices
    j_c [list or np.ndarray] -- y corner indices
        If both are given, they are used as they are and the section is not traced again.
    **kwargs -- passed to `sectionate.grid_section` to trace the section, e.g. `topology="tripolar-Tpivot"`.
        Not allowed when `i_c` and `j_c` are given. The curve comes from `section.curve`.

    Returns
    -------
    instance of GriddedSection
    """
    def __init__(self, section, grid, i_c=None, j_c=None, **kwargs):
        super().__init__(
            section.name,
            section.coords,
            children = section.children,
            parent = section.parent,
            curve = section.curve
        )
        self.grid = grid
        if isinstance(i_c, (list, np.ndarray)) & isinstance(j_c, (list, np.ndarray)):
            if kwargs:
                raise ValueError(
                    f"GriddedSection got i_c and j_c, so it does not trace the section and cannot use {sorted(kwargs)}."
                )
            self.i_c = i_c
            self.j_c = j_c
        else:
            self.grid_section(**kwargs)

    def grid_section(self, **kwargs):
        """Pass this Section's coordinates to sectionate.grid_section

        Arguments
        ---------
        grid

        Keyword Arguments
        -----------------
        **kwargs passed directly to sectionate.grid_section, e.g. `topology`. The curve is not one of
            them: it is set on the Section (`Section(..., curve=...)`).
        """
        if "curve" in kwargs:
            raise ValueError(
                "The curve of a GriddedSection is the curve of its Section: pass `curve` to Section(), "
                "not to GriddedSection() or GriddedSection.grid_section()."
            )
        self.i_c, self.j_c, self.lons_c, self.lats_c = grid_section(
            self.grid,
            self.lons_c,
            self.lats_c,
            curve=self.curve,
            **kwargs
        )
        
        return self.i_c, self.j_c, self.lons_c, self.lats_c
    
    def copy(self):
        """Creates a copy of a GriddedSection, with deep copies of all attributes except the grid."""
        super().copy()
        self.i_c = self.i_c.copy()
        self.j_c = self.j_c.copy()


def join_sections(name, *sections, **kwargs):
    """
    Joins child Sections together to create a parent Section.

    Arguments
    ---------
    name [str] -- name of the parent section
    *sections [Section] -- the sequence of child sections to be joined

    Keyword Arguments
    -----------------
    align [bool (Default : True)] -- reverse sections as needed to minimize
        the distance between end/start points of consecutive sections

    All sections must follow the same `curve`, which the joined section keeps.

    Returns
    -------
    instance of Section

    Example
    -------
    >>> section1 = sec.Section("section1", ([0., 100.], [0., 0.]))
    >>> section2 = sec.Section("section2", ([100., 200.], [0., 0.]))
    >>> section = sec.join_sections("section", section1, section2)
    >>> section
    Section(section, [(0.0, 0.0), (100.0, 0.0), (100.0, 0.0), (200.0, 0.0)])
 Children:
  - Section(section1, [(0.0, 0.0), (100.0, 0.0)])
  - Section(section2, [(100.0, 0.0), (200.0, 0.0)])
    """
    if type(name) is not str:
        raise ValueError("first argument (name) must be a str.")
    elif any([not(isinstance(s, Section)) for s in sections]):
        raise ValueError("all positional arguments after the first must be instances of Section")
    align = kwargs["align"] if "align" in kwargs else True
    extend = kwargs["extend"] if "extend" in kwargs else False
    
    curves = {s.curve for s in sections}
    if len(curves) > 1:
        raise ValueError(
            f"Cannot join sections that follow different curves: {sorted(curves)}. "
            "Give them all the same `curve` (note that 'latitude and great circle' turns great circles between "
            "points at the same latitude into latitude circles)."
        )
    section = Section(name, sections[0].coords, curve=curves.pop())
    if len(sections) > 1:
        for i, s in enumerate(sections[1:], start=1):
            if not(align):
                coords1, coords2 = section.coords, s.coords
            else:
                coords1, coords2 = align_coords(
                    section.coords,
                    s.coords,
                    extend=extend
                )

            s.update_coords(coords2)
            section.update_coords(coords1 + coords2)
            
            if i == 1:
                sections[0].update_coords(coords1)
                section.children[sections[0].name] = sections[0]
            section.children[s.name] = s
            
    return section
        
def grid_section(grid, lons, lats, topology="latlon", curve="great circle"):
    """
    Compute composite section along model `grid` velocity faces that approximates the requested `curve`
    between consecutive points defined by (lons, lats).

    Parameters
    ----------
    grid: xgcm.Grid
        Object describing the geometry of the ocean model grid, including metadata about variable names for
        the staggered C-grid dimensions and coordinates.
    lons: list or np.ndarray
        Longitudes, in degrees, of consecutive vertices of the section.
    lats: list or np.ndarray
        Latitudes, in degrees (in range [-90, 90]), of consecutive vertices of the section.
    topology: str
        How the grid connects across its edges. Default: "latlon".
        - "latlon" or "cartesian": a logically rectangular grid, with no fold.
        - "tripolar-Fpivot" (or its alias "MOM-tripolar"): a tripolar grid whose two northern poles sit on
          vorticity (F) points, so the top row of vorticity points folds onto itself (MOM5, MOM6, NEMO eORCA1).
        - "tripolar-Tpivot": a tripolar grid whose two northern poles sit on tracer (T) points, so the top
          row of vorticity points repeats the row below it, mirrored (NEMO ORCA2, eORCA025).
    curve: str
        The curve followed between consecutive points. Default: "great circle".
        - "great circle": the shortest path on the sphere.
        - "latitude circle": constant latitude. Both ends of every segment must have exactly the same latitude.
          Each segment goes the shorter way around in longitude, so it must span less than 180 degrees: add
          waypoints to follow a longer arc or a whole latitude circle (e.g. every 120 degrees). A segment
          that would come out going the wrong way around raises an error; this can happen near a tripolar
          fold for segments longer than about 90 degrees.
        - "latitude and great circle": a latitude circle between consecutive points with exactly the same
          latitude, and a great circle otherwise.

    Returns
    -------
    i_c, j_c, lons_c, lats_c: `np.ndarray` of types (int, int, float, float) 
        (i_c, j_c) correspond to indices of vorticity points that define velocity faces.
        (lons_c, lats_c) are the corresponding longitude and latitudes.
    """
    check_topology(topology)
    check_curve(curve)
    geocorners = get_geo_corners(grid)
    return create_section_composite(
        geocorners["X"],
        geocorners["Y"],
        lons,
        lats,
        check_symmetric(grid),
        boundary={ax:grid.axes[ax]._boundary for ax in grid.axes},
        topology=topology,
        curve=curve
    )

def create_section_composite(
    gridlon,
    gridlat,
    lons,
    lats,
    symmetric,
    boundary={"X":"periodic", "Y":"extend"},
    topology="latlon",
    curve="great circle"
    ):
    """
    Compute composite section along velocity faces, as defined by coordinates of vorticity points (gridlon, gridlat),
    that most closely approximates the requested `curve` between consecutive points defined by (lons, lats).

    PARAMETERS:
    -----------

    gridlon: np.ndarray
        2d array of longitude (with dimensions ("Y", "X")), in degrees
    gridlat: np.ndarray
        2d array of latitude (with dimensions ("Y", "X")), in degrees
    lons: list of float
        longitude of section starting, intermediate and end points, in degrees
    lats: list of float
        latitude of section starting, intermediate and end points, in degrees
    symmetric: bool
        True if symmetric (vorticity on "outer" positions); False if non-symmetric (assuming "right" positions).
    boundary: dictionary mapping grid axis to boundary condition
        Default: {"X":"periodic", "Y":"extend"}. Set to {"X":"extend", "Y":"extend"} if using a non-periodic regional domain.
    topology: str
        How the grid connects across its edges. Default: "latlon".
        - "latlon" or "cartesian": a logically rectangular grid, with no fold.
        - "tripolar-Fpivot" (or its alias "MOM-tripolar"): a tripolar grid whose two northern poles sit on
          vorticity (F) points, so the top row of vorticity points folds onto itself (MOM5, MOM6, NEMO eORCA1).
        - "tripolar-Tpivot": a tripolar grid whose two northern poles sit on tracer (T) points, so the top
          row of vorticity points repeats the row below it, mirrored (NEMO ORCA2, eORCA025).
    curve: str
        The curve followed between consecutive points. Default: "great circle".
        - "great circle": the shortest path on the sphere.
        - "latitude circle": constant latitude. Both ends of every segment must have exactly the same latitude.
          Each segment goes the shorter way around in longitude, so it must span less than 180 degrees: add
          waypoints to follow a longer arc or a whole latitude circle (e.g. every 120 degrees). A segment
          that would come out going the wrong way around raises an error; this can happen near a tripolar
          fold for segments longer than about 90 degrees.
        - "latitude and great circle": a latitude circle between consecutive points with exactly the same
          latitude, and a great circle otherwise.

    RETURNS:
    -------

    i_c, j_c, lons_c, lats_c: `np.ndarray` of types (int, int, float, float) 
        (i_c, j_c) correspond to indices of vorticity points that define velocity faces.
        (lons_c, lats_c) are the corresponding longitude and latitudes.
    """

    i_c = np.array([], dtype=np.int64)
    j_c = np.array([], dtype=np.int64)
    lons_c = np.array([], dtype=np.float64)
    lats_c = np.array([], dtype=np.float64)

    if len(lons) != len(lats):
        raise ValueError("lons and lats should have the same length")

    for k in range(len(lons) - 1):
        i_c_seg, j_c_seg, lons_c_seg, lats_c_seg = create_section(
            gridlon,
            gridlat,
            lons[k],
            lats[k],
            lons[k + 1],
            lats[k + 1],
            symmetric,
            boundary=boundary,
            topology=topology,
            curve=curve
        )

        i_c = np.concatenate([i_c, i_c_seg[:-1]], axis=0)
        j_c = np.concatenate([j_c, j_c_seg[:-1]], axis=0)
        lons_c = np.concatenate([lons_c, lons_c_seg[:-1]], axis=0)
        lats_c = np.concatenate([lats_c, lats_c_seg[:-1]], axis=0)
        
    i_c = np.concatenate([i_c, [i_c_seg[-1]]], axis=0)
    j_c = np.concatenate([j_c, [j_c_seg[-1]]], axis=0)
    lons_c = np.concatenate([lons_c, [lons_c_seg[-1]]], axis=0)
    lats_c = np.concatenate([lats_c, [lats_c_seg[-1]]], axis=0)

    return i_c.astype(np.int64), j_c.astype(np.int64), lons_c, lats_c

def create_section(gridlon, gridlat, lonstart, latstart, lonend, latend, symmetric, boundary={"X":"periodic", "Y":"extend"}, topology="latlon", curve="great circle"):
    """
    Compute a section segment along velocity faces, as defined by coordinates of vorticity points (gridlon, gridlat),
    that most closely approximates the requested `curve` between points (lonstart, latstart) and (lonend, latend).

    PARAMETERS:
    -----------

    gridlon: np.ndarray
        2d array of longitude (with dimensions ("Y", "X")), in degrees
    gridlat: np.ndarray
        2d array of latitude (with dimensions ("Y", "X")), in degrees
    lonstart: float
        longitude of starting point, in degrees
    lonend: float
        longitude of end point, in degrees
    latstart: float
        latitude of starting point, in degrees
    latend: float
        latitude of end point, in degrees
    symmetric: bool
        True if symmetric (vorticity on "outer" positions); False if non-symmetric (assuming "right" positions).
    boundary: dictionary mapping grid axis to boundary condition
        Default: {"X":"periodic", "Y":"extend"}. Set to {"X":"extend", "Y":"extend"} if using a non-periodic regional domain.
    topology: str
        How the grid connects across its edges. Default: "latlon".
        - "latlon" or "cartesian": a logically rectangular grid, with no fold.
        - "tripolar-Fpivot" (or its alias "MOM-tripolar"): a tripolar grid whose two northern poles sit on
          vorticity (F) points, so the top row of vorticity points folds onto itself (MOM5, MOM6, NEMO eORCA1).
        - "tripolar-Tpivot": a tripolar grid whose two northern poles sit on tracer (T) points, so the top
          row of vorticity points repeats the row below it, mirrored (NEMO ORCA2, eORCA025).
    curve: str
        The curve followed between consecutive points. Default: "great circle".
        - "great circle": the shortest path on the sphere.
        - "latitude circle": constant latitude. Both ends of every segment must have exactly the same latitude.
          Each segment goes the shorter way around in longitude, so it must span less than 180 degrees: add
          waypoints to follow a longer arc or a whole latitude circle (e.g. every 120 degrees). A segment
          that would come out going the wrong way around raises an error; this can happen near a tripolar
          fold for segments longer than about 90 degrees.
        - "latitude and great circle": a latitude circle between consecutive points with exactly the same
          latitude, and a great circle otherwise.
    
    RETURNS:
    -------

    i_c, j_c, lons_c, lats_c: `np.ndarray` of types (int, int, float, float) 
        (i_c, j_c) correspond to indices of vorticity points that define velocity faces.
        (lons_c, lats_c) are the corresponding longitude and latitudes.
    """

    if symmetric and boundary["X"] == "periodic":
        gridlon=gridlon[:,:-1]
        gridlat=gridlat[:,:-1]

    i_c_seg, j_c_seg, lons_c_seg, lats_c_seg = infer_grid_path_from_geo(
        lonstart,
        latstart,
        lonend,
        latend,
        gridlon,
        gridlat,
        boundary=boundary,
        topology=topology,
        curve=curve
    )
    return (
        i_c_seg,
        j_c_seg,
        lons_c_seg,
        lats_c_seg
    )

def infer_grid_path_from_geo(lonstart, latstart, lonend, latend, gridlon, gridlat, boundary={"X":"periodic", "Y":"extend"}, topology="latlon", curve="great circle"):
    """
    Find the grid indices (and coordinates) of vorticity points that most closely approximate
    the requested `curve` between points (lonstart, latstart) and (lonend, latend).

    PARAMETERS:
    -----------

    lonstart: float
        longitude of section starting point, in degrees
    latstart: float
        latitude of section starting point, in degrees
    lonend: float
        longitude of section end point, in degrees
    latend: float
        latitude of section end point, in degrees
    gridlon: np.ndarray
        2d array of longitude, in degrees
    gridlat: np.ndarray
        2d array of latitude, in degrees
    boundary: dictionary mapping grid axis to boundary condition
        Default: {"X":"periodic", "Y":"extend"}. Set to {"X":"extend", "Y":"extend"} if using a non-periodic regional domain.
    topology: str
        How the grid connects across its edges. Default: "latlon".
        - "latlon" or "cartesian": a logically rectangular grid, with no fold.
        - "tripolar-Fpivot" (or its alias "MOM-tripolar"): a tripolar grid whose two northern poles sit on
          vorticity (F) points, so the top row of vorticity points folds onto itself (MOM5, MOM6, NEMO eORCA1).
        - "tripolar-Tpivot": a tripolar grid whose two northern poles sit on tracer (T) points, so the top
          row of vorticity points repeats the row below it, mirrored (NEMO ORCA2, eORCA025).
    curve: str
        The curve followed between consecutive points. Default: "great circle".
        - "great circle": the shortest path on the sphere.
        - "latitude circle": constant latitude. Both ends of every segment must have exactly the same latitude.
          Each segment goes the shorter way around in longitude, so it must span less than 180 degrees: add
          waypoints to follow a longer arc or a whole latitude circle (e.g. every 120 degrees). A segment
          that would come out going the wrong way around raises an error; this can happen near a tripolar
          fold for segments longer than about 90 degrees.
        - "latitude and great circle": a latitude circle between consecutive points with exactly the same
          latitude, and a great circle otherwise.

    RETURNS:
    -------

    i_c, j_c, lons_c, lats_c: `np.ndarray` of types (int, int, float, float) 
        (i_c, j_c) correspond to indices of vorticity points that define velocity faces.
        (lons_c, lats_c) are the corresponding longitude and latitudes.
    """
    check_curve(curve)
    if curve == "latitude and great circle":
        if latstart == latend:
            curve = "latitude circle"
        else:
            curve = "great circle"
    elif curve == "latitude circle" and latstart != latend:
        raise ValueError(
            f"curve='latitude circle' needs both ends of each segment at the same latitude; got {latstart} "
            f"and {latend}. Use curve='latitude and great circle' to follow great circles between waypoints "
            "at different latitudes."
        )

    istart, jstart = find_closest_grid_point(
        lonstart,
        latstart,
        gridlon,
        gridlat
    )
    iend, jend = find_closest_grid_point(
        lonend,
        latend,
        gridlon,
        gridlat
    )
    i_c_seg, j_c_seg, lons_c_seg, lats_c_seg = infer_grid_path(
        istart,
        jstart,
        iend,
        jend,
        gridlon,
        gridlat,
        boundary=boundary,
        topology=topology,
        curve=curve
    )
    if curve == "latitude circle":
        check_latitude_circle_direction(lonstart, lonend, lons_c_seg)

    return i_c_seg, j_c_seg, lons_c_seg, lats_c_seg


def infer_grid_path(i1, j1, i2, j2, gridlon, gridlat, boundary={"X":"periodic", "Y":"extend"}, topology="latlon", curve="great circle"):
    """
    Find the grid indices (and coordinates) of vorticity points that most closely approximate
    the requested `curve` between points (gridlon[j1,i1], gridlat[j1,i1]) and
    (gridlon[j2,i2], gridlat[j2,i2]).

    PARAMETERS:
    -----------

    i1: integer
        i-coord of point1
    j1: integer
        j-coord of point1
    i2: integer
        i-coord of point2
    j2: integer
        j-coord of point2
    gridlon: np.ndarray
        2d array of longitude, in degrees
    gridlat: np.ndarray
        2d array of latitude, in degrees
    boundary: dictionary mapping grid axis to boundary condition
        Default: {"X":"periodic", "Y":"extend"}. Set to {"X":"extend", "Y":"extend"} if using a non-periodic regional domain.
    topology: str
        How the grid connects across its edges. Default: "latlon".
        - "latlon" or "cartesian": a logically rectangular grid, with no fold.
        - "tripolar-Fpivot" (or its alias "MOM-tripolar"): a tripolar grid whose two northern poles sit on
          vorticity (F) points, so the top row of vorticity points folds onto itself (MOM5, MOM6, NEMO eORCA1).
        - "tripolar-Tpivot": a tripolar grid whose two northern poles sit on tracer (T) points, so the top
          row of vorticity points repeats the row below it, mirrored (NEMO ORCA2, eORCA025).
        For the tripolar topologies, which point across the fold each top-row point coincides with is read
        from the coordinates (see `fold_partner_offset`).
    curve: str
        The curve followed from (i1, j1) to (i2, j2): "great circle" (the default) or "latitude circle".
        "latitude and great circle" is resolved into one of the two by `infer_grid_path_from_geo`, which
        knows the exact latitudes of the section's points; here they come from `gridlat`.
        A "latitude circle" between points on different rows (different latitudes) follows their mean
        latitude and then steps to the end point's row, so the path still ends at (i2, j2).

    RETURNS:
    -------

    i_c_seg, j_c_seg: list of int
        list of (i,j) pairs bounded by (i1, j1) and (i2, j2). Where the path crosses the tripolar fold, the
        crossing point appears twice in a row, once with its index on each side of the fold.
    lons_c_seg, lats_c_seg: list of float
        corresponding longitude and latitude for i_c_seg, j_c_seg
    """
    check_topology(topology)
    ny, nx = gridlon.shape
    
    if isinstance(gridlon, xr.core.dataarray.DataArray):
        gridlon = gridlon.values
    if isinstance(gridlat, xr.core.dataarray.DataArray):
        gridlat = gridlat.values

    fold = topology in TRIPOLAR_FOLD_ROWS
    if fold:
        # top-row point (ny-1, i) is the same point as (ny-1-r, (s - i) % nx), its twin across the fold
        r = TRIPOLAR_FOLD_ROWS[topology]
        s = fold_partner_offset(gridlon, gridlat, topology=topology)
        def twin(i):
            """Index (j, i) of the twin of top-row point (ny-1, i)."""
            return (ny-1-r, (s - i) % nx)

        def same_point(j_a, i_a, j_b, i_b):
            """Whether (j_a, i_a) and (j_b, i_b) are the same point: the same index, or twins across the fold."""
            return (
                ((j_a, i_a % nx) == (j_b, i_b % nx))
                or (j_a == ny-1 and twin(i_a) == (j_b, i_b % nx))
                or (j_b == ny-1 and twin(i_b) == (j_a, i_a % nx))
            )

    # target coordinates
    lon1, lat1 = gridlon[j1, i1], gridlat[j1, i1]
    lon2, lat2 = gridlon[j2, i2], gridlat[j2, i2]
    
    # init loop index to starting position
    i = i1
    j = j1

    # confirm the start point is within the bounds of the grid
    if not (0 <= i < nx and 0 <= j < ny):
        raise ValueError(f"Expected 0 <= i < nx = {nx} and 0 <= j < ny = {ny}; found (i, j) = ({i}, {j})")

    i_c_seg = [i]  # add first point to list of points
    j_c_seg = [j]  # add first point to list of points

    # Each step moves to a neighbouring point that is closer to the end point (lon2, lat2), and among
    # those, to the one that deviates least from the requested curve between (lon1, lat1) and (lon2, lat2).
    # Closeness to the end point is the great-circle distance for both curves. On a latitude-longitude grid
    # it also shrinks with every step along a latitude circle, and it is zero only at the end point itself.
    # In the curvilinear cap of a tripolar grid a long latitude-circle path can wind the wrong way around,
    # which `infer_grid_path_from_geo` checks for (see `check_latitude_circle_direction`).
    # The deviation from the curve is only compared between neighbours, so its units can differ per curve:
    # an angle in radians for a great circle, a latitude difference in degrees for a latitude circle.
    if curve == "great circle":
        deviation_from_curve = spherical_angle
    elif curve == "latitude circle":
        deviation_from_curve = _latitude_abs_difference
    else:
        raise ValueError(
            f"infer_grid_path takes curve='great circle' or 'latitude circle'; got {curve!r}. "
            "For 'latitude and great circle', use infer_grid_path_from_geo, which picks one per segment."
        )

    # iterate through the grid path steps until we reach end of section
    ct = 0 # grid path step counter

    # Grid-agnostic algorithm:
    # First, find all four neighbors (subject to grid topology)
    # Second, throw away any that are further from the destination than the current point
    # Third, go to the valid neighbor that is closest to the desired curve between the
    # start and end points.
    j_prev, i_prev = j,i
    while (i%nx != i2) or (j != j2):
                
        # On the fold, the end point may have been reached from the other side of the fold, i.e. at its twin.
        # Finish on the end point's own index so that consecutive segments join up.
        if fold and same_point(j, i, j2, i2):
            i_c_seg.append(i2)
            j_c_seg.append(j2)
            break

        # safety precaution: exit after taking enough steps to have crossed the entire model grid
        if ct > (nx+ny+1):
            raise RuntimeError(f"Should have reached the endpoint by now.")

        d_to_end_current = distance_on_unit_sphere(
                gridlon[j,i],
                gridlat[j,i],
                lon2,
                lat2
            )
        
        if d_to_end_current < 1.e-12:
            break
        
        if boundary["X"] == "periodic":
            right = (j, (i+1)%nx)
            left = (j, (i-1)%nx)
        else:
            right = (j, np.clip(i+1, 0, nx-1))
            left = (j, np.clip(i-1, 0, nx-1))
        down = (np.clip(j-1, 0, ny-1), i)
        
        if fold:
            if j!=ny-1:
                up = (j+1, i)
            else:
                # across the fold: one row further down from this point's twin on the other side
                j_twin, i_twin = twin(i)
                up = (j_twin-1, i_twin)
        else:
            # "latlon" or "cartesian": the top row is an edge of the grid
            up = (np.clip(j+1, 0, ny-1), i)
        
        neighbors = [right, left, down, up]

        j_next, i_next = None, None
        min_d_to_curve = np.inf
        d_list = []
        for (_j, _i) in neighbors:
            d = distance_on_unit_sphere(
                gridlon[_j,_i],
                gridlat[_j,_i],
                lon2,
                lat2
            )
            d_list.append(d)
            if d < d_to_end_current:
                if d==0.: # We're done!
                    j_next, i_next = _j, _i
                    min_d_to_curve = 0.
                    break
                else:
                    # Instead of simply moving to the point that gets us closest to the target,
                    # a more robust approach is to pick, among the points that do get us closer,
                    # the one that most closely follows the desired curve between the start and
                    # end points of the section. For a great circle, the deviation is measured
                    # in both directions, so that the path is unique and does not depend on which
                    # way the section is traveled (for a latitude circle, both terms are equal).
                    d_to_curve = (
                          deviation_from_curve(lon1, lat1, lon2, lat2, gridlon[_j,_i], gridlat[_j,_i])
                        + deviation_from_curve(lon2, lat2, lon1, lat1, gridlon[_j,_i], gridlat[_j,_i])
                        )
                    if d_to_curve < min_d_to_curve:
                        j_next, i_next = _j, _i
                        min_d_to_curve = d_to_curve
        
        # There can be some strange edge cases in which none of the neighboring points
        # actually get us closer to the target (e.g. when closing folds in the grid).
        # In these cases, simply pick the adjacent point that gets us closest, as long as
        # it was not our previous point (to avoid endless loops). This algorithm should be
        # guaranteed to always get us to the target point.
        if (min_d_to_curve == np.inf) or (j_next, i_next) == (j_prev, i_prev):
            if (j_prev, i_prev) in neighbors:
                idx = neighbors.index((j_prev, i_prev))
                del neighbors[idx]
                del d_list[idx]
            
            (j_next, i_next) = neighbors[np.argmin(d_list)]

        j_prev, i_prev = j,i
        
        # Crossing the fold: the next point is adjacent to this point's twin on the other side of the fold,
        # not to (j, i) itself. Record the twin first, so that every step of the path joins adjacent indices.
        if fold and (j == ny-1) and ((j_next, i_next) == up) and (twin(i) != (j, i)):
            j_twin, i_twin = twin(i)
            i_c_seg.append(i_twin)
            j_c_seg.append(j_twin)
            j_prev, i_prev = j_twin, i_twin

        j = j_next
        i = i_next

        i_c_seg.append(i)
        j_c_seg.append(j)
        
        ct+=1

    # Convert lists to np arrays and create lat/lon arrays from i,j pairs
    i_c_seg = np.array(i_c_seg)
    j_c_seg = np.array(j_c_seg)
    lons_c_seg = gridlon[j_c_seg, i_c_seg]
    lats_c_seg = gridlat[j_c_seg, i_c_seg]
    return i_c_seg, j_c_seg, lons_c_seg, lats_c_seg


def fold_partner_offset(gridlon, gridlat, topology="MOM-tripolar"):
    """
    Find how the top row of a tripolar grid folds: the offset `s` such that the top-row point (ny-1, i)
    is the same geographic point as (ny-1-r, (s - i) % nx), where r = `TRIPOLAR_FOLD_ROWS[topology]` is
    0 when the poles sit on vorticity points (the top row folds onto itself) and 1 when they sit on tracer
    points (the top row repeats the row below it).

    The offset depends on where the vorticity points sit relative to the fold, so it is read from the
    coordinates rather than assumed. With poles on vorticity points 0 and nx/2 (MOM6), `s = 0` for a
    symmetric grid (as passed here, without its repeated periodic column) and `s = -2` for a non-symmetric
    grid (MOM6 non-symmetric, MOM5). With poles on tracer points (NEMO ORCA2, eORCA025), `s = -1` for a non-symmetric grid
    and `s = 1` for a symmetric one.

    PARAMETERS:
    -----------
    gridlon: np.ndarray
        2d array of vorticity-point longitude, in degrees
    gridlat: np.ndarray
        2d array of vorticity-point latitude, in degrees
    topology: str
        One of the tripolar topologies: "MOM-tripolar" (the default), "tripolar-Fpivot" or "tripolar-Tpivot".

    RETURNS:
    --------
    s : int
    """
    if topology not in TRIPOLAR_FOLD_ROWS:
        raise ValueError(f"topology must be one of {tuple(TRIPOLAR_FOLD_ROWS)}; got {topology!r}.")
    r = TRIPOLAR_FOLD_ROWS[topology]
    lon, lat = np.asarray(gridlon)[-1], np.asarray(gridlat)[-1]
    lon_mirror, lat_mirror = np.asarray(gridlon)[-1-r], np.asarray(gridlat)[-1-r]
    nx = lon.size
    i = np.arange(nx)
    spacing = np.median(distance_on_unit_sphere(lon, lat, np.roll(lon, -1), np.roll(lat, -1)))
    offsets = (0, -2, -1, 1)
    for s in offsets:
        twin = (s - i) % nx
        if np.max(distance_on_unit_sphere(lon, lat, lon_mirror[twin], lat_mirror[twin])) < 1.e-3 * spacing:
            return s
    folds_onto = "itself" if r == 0 else "the row below it"
    raise ValueError(
        f"topology={topology!r}, but the top row of vorticity points does not fold onto {folds_onto} "
        f"((ny-1, i) coincides with none of (ny-1-{r}, (s - i) % nx) for s in {offsets}). "
        "A grid whose poles sit on tracer points (NEMO's ORCA2 and eORCA025) needs topology='tripolar-Tpivot'; "
        "one whose poles sit on vorticity points (MOM5, MOM6, eORCA1) needs 'MOM-tripolar' or 'tripolar-Fpivot'. "
        "Grids without a tripolar fold should use topology='latlon' or topology='cartesian'. "
        "Note that regionate passes topology='MOM-tripolar' by default: if this error was reached "
        "through regionate, pass topology='latlon' (or 'cartesian') to GriddedRegion, which needs "
        "regionate >= 0.5.8 (regionate <= 0.5.7 always uses 'MOM-tripolar')."
    )


def find_closest_grid_point(lon, lat, gridlon, gridlat):
    """
    Find integer indices of closest grid point in grid of coordinates
    (gridlon, gridlat), for a given point (lon, at).

    PARAMETERS:
    -----------
        lon (float): longitude of point to find, in degrees
        lat (float): latitude of point to find, in degrees
        gridlon (numpy.ndarray): grid longitudes, in degrees
        gridlat (numpy.ndarray): grid latitudes, in degrees

    RETURNS:
    --------

    iclose, jclose: integer
        grid indices for geographical point of interest
    """

    if isinstance(gridlon, xr.core.dataarray.DataArray):
        gridlon = gridlon.values
    if isinstance(gridlat, xr.core.dataarray.DataArray):
        gridlat = gridlat.values
    dist = distance_on_unit_sphere(lon, lat, gridlon, gridlat)
    jclose, iclose = np.unravel_index(np.nanargmin(dist), gridlon.shape)
    return iclose, jclose

def distance_on_unit_sphere(lon1, lat1, lon2, lat2, R=6.371e6, method="vincenty"):
    """
    Calculate geodesic arc distance between points (lon1, lat1) and (lon2, lat2).

    PARAMETERS:
    -----------
        lon1 : float
            Start longitude(s), in degrees
        lat1 : float
            Start latitude(s), in degrees
        lon2 : float
            End longitude(s), in degrees
        lat2 : float
            End latitude(s), in degrees
        R : float
            Radius of sphere. Default: 6.371e6 (realistic Earth value). Set to 1 for
            arc distance in radius.
        method : str
            Name of method. Supported methods: ["vincenty", "haversine", "law of cosines"].
            Default: "vincenty", which is the most robust. Note, however, that it still can result in
            vanishingly small (but crucially non-zero) errors; such as that the distance between (0., 0.)
            and (360., 0.) is 1.e-16 meters when it should be identically zero.

    RETURNS:
    --------

    dist : float
        Geodesic distance between points (lon1, lat1) and (lon2, lat2).
    """
    
    phi1 = np.deg2rad(lat1)
    phi2 = np.deg2rad(lat2)
    dphi = np.abs(phi2-phi1)
    
    lam1 = np.deg2rad(lon1)
    lam2 = np.deg2rad(lon2)
    dlam = np.abs(lam2-lam1)
    
    if method=="vincenty":
        numerator = np.sqrt(
            (np.cos(phi2)*np.sin(dlam))**2 +
            (np.cos(phi1)*np.sin(phi2) - np.sin(phi1)*np.cos(phi2)*np.cos(dlam))**2
        )
        denominator = np.sin(phi1)*np.sin(phi2) + np.cos(phi1)*np.cos(phi2)*np.cos(dlam)
        arc = np.arctan2(numerator, denominator)
        
    elif method=="haversine":
        arc = 2*np.arcsin(np.sqrt(
            np.sin(dphi/2.)**2 + (1. - np.sin(dphi/2.)**2 - np.sin((phi1+phi2)/2.)**2)*np.sin(dlam/2.)**2
        ))
    
        
    elif method=="law of cosines":
        arc = np.arccos(
            np.sin(phi1)*np.sin(phi2) + np.cos(phi1)*np.cos(phi2)*np.cos(dlam)
        )

    return R * arc

def spherical_angle(lonA, latA, lonB, latB, lonC, latC):
    """
    Calculate the spherical triangle angle alpha between geodesic arcs AB and AC defined by
    [(lonA, latA), (lonB, latB)] and [(lonA, latA), (lonC, latC)], respectively.

    PARAMETERS:
    -----------
        lonA : float
            Longitude of point A, in degrees
        latA : float
            Latitude of point A, in degrees
        lonB : float
            Longitude of point B, in degrees
        latB : float
            Latitude of point B, in degrees
        lonC : float
            Longitude of point C, in degrees
        latC : float
            Latitude of point C, in degrees

    RETURNS:
    --------

    angle : float
        Spherical absolute value of triangle angle alpha, in radians.
    """
    a = distance_on_unit_sphere(lonB, latB, lonC, latC, R=1.)
    b = distance_on_unit_sphere(lonC, latC, lonA, latA, R=1.)
    c = distance_on_unit_sphere(lonA, latA, lonB, latB, R=1.)
        
    return np.arccos(np.clip((np.cos(a) - np.cos(b)*np.cos(c))/(np.sin(b)*np.sin(c)), -1., 1.))

def signed_longitude_difference(lon1, lon2):
    """The longitude of `lon2` east of `lon1`, in degrees, wrapped into [-180, 180): negative means west."""
    return (lon2 - lon1 + 180.) % 360. - 180.


def check_latitude_circle_direction(lonstart, lonend, path_lons, tolerance=1.e-6):
    """
    Raise a ValueError unless a traced latitude-circle segment goes around the globe the way that was asked.

    A segment from `lonstart` to `lonend` is meant to go the shorter way around in longitude, so it must span
    clearly less than 180 degrees. The traced path, with longitudes `path_lons`, must then wind the same way
    and also by less than 180 degrees. It may not: snapping the ends to the nearest grid points can move them
    180 degrees apart, and in the curvilinear northern cap of a tripolar grid, where grid rows are not
    latitude circles, the path can come out the other way around for long segments.
    """
    if lonstart == lonend:
        return
    asked = signed_longitude_difference(lonstart, lonend)
    path_lons = np.asarray(path_lons, dtype=float)
    traced = np.sum(signed_longitude_difference(path_lons[:-1], path_lons[1:]))
    if (
        abs(asked) < tolerance
        or abs(asked) > 180. - tolerance
        or abs(traced) > 180. - tolerance
        or (traced != 0. and np.sign(traced) != np.sign(asked))
    ):
        raise ValueError(
            f"The latitude-circle segment from longitude {lonstart} to {lonend} does not have one clear "
            f"direction on this grid (asked: {asked:.1f} degrees east, traced: {traced:.1f}). "
            "Add waypoints in between: segments of at most 90 degrees are safe, also near a tripolar fold."
        )


def _latitude_abs_difference(lonA, latA, lonB, latB, lonC, latC):
    """
    How far point C is, in degrees of latitude, from the latitude circle between points A and B:
    |latC - (latA + latB)/2|. The longitudes are unused; they are arguments so that this function can be
    swapped for `spherical_angle`, which has the same signature.
    """
    return abs(0.5 * (latA + latB) - latC)

def align_coords(coords1, coords2, extend=False):
    """Align coords1 and coords2 by minimizing distance between coords[-1] and coords[0]

    Arguments
    ---------
    coords1 [list of (lon,lat) tuples]
    coords2 [list of (lon,lat) tuples]

    Keyword Arguments
    -----------------
    extend [bool (Default : False)] -- extends coords1 so that its starting point is 
        equal to the end point of coords2 and its end point is the starting point of
        coords2.

    Returns
    -------
    (coords1, coords2)

    Examples
    --------
    >>> coords1 = [(-100, 0), (-50, 0)]
    >>> coords2 = [(   0, 0), (-40, 0)]
    >>> sec.align_coords(coords1, coords2)
    
    """
    coords_options = [
        [coords1      , coords2      ],
        [coords1[::-1], coords2      ],
        [coords1      , coords2[::-1]],
        [coords1[::-1], coords2[::-1]]
    ]
    dists = np.array([
        coord_distance(c1[-1], c2[0])
        for (c1,c2) in coords_options
    ])
    coords1, coords2 = coords_options[np.argmin(dists)]
    if extend:
        coords1 = [coords2[-1]] + coords1 + [coords2[0]]
    return coords1, coords2

def coord_distance(coord1, coord2):
    """Spherical distance between coord1 and coord2"""
    return distance_on_unit_sphere(
        coord1[0],
        coord1[1],
        coord2[0],
        coord2[1]
    )

def lonlat_from_coords(coords):
    """Turns list of coordinate pairs into arrays of longitudes and latitudes"""
    return (
            np.array([lon for (lon, lat) in coords]),
            np.array([lat for (lon, lat) in coords])
        )

def coords_from_lonlat(lons, lats):
    """Turns iterable longitudes and latitudes into a list of coordinate pairs"""
    return [(lon, lat) for (lon, lat) in zip(lons, lats)]
