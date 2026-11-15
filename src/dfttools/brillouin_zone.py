import sys
import itertools
from scipy.spatial import Voronoi, HalfspaceIntersection
from scipy.optimize import linprog
import plotly.graph_objects as go
import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d

# KIMI.AI
def rotate_k_fs(xk, nks, nsym, s, time_reversal, t_rev, nspin,
                at, ef, ef_up, ef_dw, two_fermi_energies,
                k1, k2, k3, nk1, nk2, nk3, nbnd, et, stdout=None):
    """
    Python equivalent of QE/PP/src/fermisurfer_common.f90::rotate_k_fs
    
    Finds the equivalent k-point in the irreducible BZ for the whole BZ
    and computes the min/max band indices containing Fermi surfaces.
    
    Parameters
    ----------
    xk : ndarray, shape (3, nks)
        K-points in Cartesian coordinates (units of 2π/alat).
    nks : int
        Total number of k-points (times spin if nspin==2).
    nsym : int
        Number of symmetries.
    s : ndarray, shape (3, 3, nsym)
        Symmetry matrices in crystal coordinates (integer).
    time_reversal : bool
        Global time-reversal flag.
    t_rev : ndarray, shape (nsym,)
        Time-reversal flag per symmetry (1 if includes time reversal).
    nspin : int
        1 or 2.
    at : ndarray, shape (3, 3)
        Direct lattice vectors (in alat units).
    ef, ef_up, ef_dw : float
        Fermi energies.
    two_fermi_energies : bool
        Whether spin-polarized calculation has two Fermi levels.
    k1, k2, k3 : int
        K-point grid offsets.
    nk1, nk2, nk3 : int
        K-point grid dimensions.
    nbnd : int
        Number of bands.
    et : ndarray, shape (nbnd, nks)
        Eigenvalues.
    stdout : file-like, optional
        Output stream for logging (default: sys.stdout).
    
    Returns
    -------
    equiv : ndarray, shape (nk1, nk2, nk3)
        Maps each grid point (0-based indices) to the irreducible k-point
        index (0-based).  NOTE: Fortran original uses 1-based indices.
    b_low : int
        Lowest band containing Fermi surface (0-based band index).
    b_high : int
        Highest band containing Fermi surface (0-based band index).
    """
    import sys
    if stdout is None:
        stdout = sys.stdout

    # --- Band range containing Fermi level ---
    if two_fermi_energies:
        ef1 = ef_up
        ef2 = ef_dw
    else:
        ef1 = ef
        ef2 = ef

    # Initialize with safe defaults (0-based in Python)
    b_low = nbnd - 1
    b_high = 0

    for ibnd in range(nbnd):
        # ibnd is 0-based here; et shape is (nbnd, nks)
        if np.min(et[ibnd, :nks]) < max(ef1, ef2):
            b_high = ibnd
        if np.max(et[nbnd - 1 - ibnd, :nks]) > min(ef1, ef2):
            b_low = nbnd - 1 - ibnd

    print("", file=stdout)
    print(f"     Number of bands : {nbnd}", file=stdout)
    print(f"     Number of k times spin : {nks}", file=stdout)
    print(f"     Number of symmetries : {nsym}", file=stdout)
    print(f"     Lowest band which contains FS : {b_low + 1}", file=stdout)
    print(f"     Highest band which contains FS : {b_high + 1}", file=stdout)

    # --- Build equivalence map ---
    equiv = np.zeros((nk1, nk2, nk3), dtype=int)
    ldone = np.zeros((nk1, nk2, nk3), dtype=bool)

    if nspin == 2:
        nk = nks // 2
    else:
        nk = nks

    grid_size = np.array([nk1, nk2, nk3], dtype=int)
    print("grid_size ", grid_size)
    k_offset = np.array([k1, k2, k3], dtype=float)
    half_offset = 0.5 * k_offset

    if xk.shape[0] != 3:
        xk = xk.T
        pass

    for ik in range(nk):
        # Convert Cartesian k-point to fractional/crystal coordinates
        # Fortran: matmul(xk(1:3,ik), at(1:3,1:3))
        xk_frac = xk[:, ik] @ at  # shape (3,)
        if ik == 4:
            break
        for isym in range(nsym):
            # Apply symmetry in crystal coords, then scale to grid
            # Fortran: MATMUL(REAL(s(1:3,1:3,isym), DP), xk_frac(1:3)) * (/nk1, nk2, nk3/)
            mat = s[:, :, isym].astype(np.float64)
            print("mat ", mat)
            kv = (mat @ xk_frac) * grid_size.astype(np.float64)

            # Time reversal for this symmetry
            if t_rev[isym] == 1:
                kv = -kv

            # Shift by offset
            print("kv ", kv)
            kv = kv - half_offset
            print("kv ", kv)

            # Round to nearest grid point

            ikv = np.rint(kv).astype(int)

            # Check if this maps exactly to a grid point
            threshold = 1e-8
            if np.any(np.abs(kv - ikv.astype(np.float64)) > threshold):
                continue
            print("passed threshold ", threshold)

            # Wrap to grid (Fortran MODULO -> Python % for positive modulus)
            print("ikv ", ikv)
            ikv = ikv % grid_size  # gives 0 .. nk-1
            print(ikv)

            equiv[ikv[0], ikv[1], ikv[2]] = ik
            ldone[ikv[0], ikv[1], ikv[2]] = True

            # Global time-reversal
            if time_reversal:
                # Fortran: ikv = -(ikv - 1) - (/k1, k2, k3/)
                # In 0-based: ikv_new = -(ikv) - k_offset
                ikv_tr = -(ikv) - k_offset.astype(int)
                ikv_tr = ikv_tr % grid_size

                equiv[ikv_tr[0], ikv_tr[1], ikv_tr[2]] = ik
                ldone[ikv_tr[0], ikv_tr[1], ikv_tr[2]] = True

    # --- Check coverage ---
    not_done = np.count_nonzero(~ldone)
    if not_done != 0:
        print(f"  # of elements that are not done : {not_done}", file=stdout)

    return equiv, b_low, b_high



# ChatGPT


# def rotate_k_fs(
#     xk,
#     at,
#     s,
#     t_rev,
#     time_reversal,
#     nk1,
#     nk2,
#     nk3,
#     k1,
#     k2,
#     k3,
#     et,
#     ef,
#     *,
#     ef_up=None,
#     ef_dw=None,
#     two_fermi_energies=False,
#     nspin=1,
# ):
#     """
#     Python equivalent of Quantum ESPRESSO's rotate_k_fs().

#     Parameters
#     ----------
#     xk : ndarray, shape (3, nks)
#         k-points in Cartesian coordinates, as in QE's xk.
#     at : ndarray, shape (3, 3)
#         Direct-lattice matrix, as in QE.
#     s : ndarray, shape (3, 3, nsym)
#         Symmetry matrices.
#     t_rev : ndarray, shape (nsym,)
#         1 if the corresponding symmetry operation includes
#         time reversal, otherwise 0.
#     time_reversal : bool
#         QE's global time_reversal flag.
#     nk1, nk2, nk3 : int
#         Dimensions of the full k-point grid.
#     k1, k2, k3 : int
#         Monkhorst-Pack offsets used by QE.
#     et : ndarray, shape (nbnd, nks)
#         Band energies.
#     ef : float
#         Fermi energy.
#     ef_up, ef_dw : float, optional
#         Spin-up/down Fermi energies when two_fermi_energies=True.
#     two_fermi_energies : bool
#         Corresponds to QE's two_fermi_energies.
#     nspin : int
#         Number of spin channels.

#     Returns
#     -------
#     equiv : ndarray, shape (nk1, nk2, nk3), dtype=int
#         Fortran-style k-point index (1-based), matching QE's equiv.
#         Entries therefore range from 1 through nk.
#     b_low : int
#         Lowest band containing a Fermi surface.
#     b_high : int
#         Highest band containing a Fermi surface.
#     """

#     xk = np.asarray(xk)
#     at = np.asarray(at)
#     s = np.asarray(s)
#     t_rev = np.asarray(t_rev)
#     et = np.asarray(et)

#     nbnd, nks = et.shape
#     nsym = s.shape[2]

#     # ------------------------------------------------------------
#     # Which bands contain the Fermi level?
#     #
#     # Direct translation of:
#     #
#     # IF(MINVAL(et(ibnd,1:nks)) < MAX(ef1,ef2)) b_high = ibnd
#     # IF(MAXVAL(et(nbnd-ibnd+1,1:nks)) > MIN(ef1,ef2))
#     #                                      b_low = nbnd-ibnd+1
#     # ------------------------------------------------------------

#     if two_fermi_energies:
#         if ef_up is None or ef_dw is None:
#             raise ValueError(
#                 "ef_up and ef_dw are required when "
#                 "two_fermi_energies=True"
#             )
#         ef1 = ef_up
#         ef2 = ef_dw
#     else:
#         ef1 = ef
#         ef2 = ef

#     b_low = None
#     b_high = None

#     for ibnd0 in range(nbnd):
#         # Fortran ibnd = ibnd0 + 1
#         if np.min(et[ibnd0, :]) < max(ef1, ef2):
#             b_high = ibnd0 + 1

#         # Fortran: nbnd - ibnd + 1
#         # Python zero-based:
#         band = nbnd - ibnd0 - 1

#         if np.max(et[band, :]) > min(ef1, ef2):
#             b_low = band + 1

#     if b_low is None or b_high is None:
#         raise RuntimeError(
#             "Could not identify bands containing the Fermi surface."
#         )

#     # Number of unique k-points before spin duplication.
#     if nspin == 2:
#         nk = nks // 2
#     else:
#         nk = nks

#     # Fortran:
#     #   equiv(nk1,nk2,nk3)
#     #   ldone(nk1,nk2,nk3)
#     #
#     # Use zero-based Python indexing internally.
#     equiv = np.full((nk1, nk2, nk3), -1, dtype=np.int64)
#     ldone = np.zeros((nk1, nk2, nk3), dtype=bool)

#     grid = np.array([nk1, nk2, nk3], dtype=float)
#     kshift = np.array([k1, k2, k3], dtype=float)

#     # ------------------------------------------------------------
#     # Main mapping
#     # ------------------------------------------------------------

#     for ik0 in range(nk):
#         # Fortran:
#         #
#         # xk_frac = matmul(xk(:,ik), at)
#         #
#         # IMPORTANT:
#         # NumPy's row-vector operation x @ at is the same
#         # index contraction as the Fortran MATMUL here.
#         xk_frac = xk[:, ik0] @ at

#         for isym in range(nsym):

#             # Fortran:
#             #
#             # kv = MATMUL(REAL(s(:,:,isym),DP), xk_frac)
#             #      * (/nk1,nk2,nk3/)
#             #
#             # With NumPy column-vector convention:
#             kv = s[:, :, isym].astype(float) @ xk_frac
#             kv *= grid

#             # Symmetry operation may itself contain time reversal.
#             if t_rev[isym] == 1:
#                 kv = -kv

#             # Fortran:
#             #
#             # kv = kv - 0.5 * (/k1,k2,k3/)
#             kv -= 0.5 * kshift

#             # NINT in QE/Fortran is nearest integer.
#             # np.rint uses round-to-even at exact half integers,
#             # so use an explicit implementation if exact boundary
#             # behavior matters.
#             ikv = np.floor(kv + 0.5).astype(np.int64)

#             # Fortran:
#             #
#             # IF(ANY(ABS(kv - REAL(ikv)) > 1d-8)) CYCLE
#             if np.any(np.abs(kv - ikv) > 1.0e-8):
#                 continue

#             # Fortran:
#             #
#             # ikv = MODULO(ikv, (/nk1,nk2,nk3/)) + 1
#             #
#             # Convert immediately to zero-based Python indices.
#             ikv = np.mod(ikv, [nk1, nk2, nk3])

#             # Fortran equiv stores the 1-based irreducible k-point.
#             equiv[ikv[0], ikv[1], ikv[2]] = ik0 + 1
#             ldone[ikv[0], ikv[1], ikv[2]] = True

#             # ----------------------------------------------------
#             # Global time reversal
#             # ----------------------------------------------------

#             if time_reversal:
#                 # Fortran:
#                 #
#                 # ikv = - (ikv - 1) - (/k1,k2,k3/)
#                 #
#                 # Here ikv is already zero-based.
#                 ikv = -ikv - np.array([k1, k2, k3])

#                 ikv = np.mod(ikv, [nk1, nk2, nk3])

#                 equiv[ikv[0], ikv[1], ikv[2]] = ik0 + 1
#                 ldone[ikv[0], ikv[1], ikv[2]] = True

#     # Equivalent of:
#     #
#     # COUNT(.NOT. ldone)
#     #
#     missing = np.count_nonzero(~ldone)

#     if missing:
#         print(f" # of elements that are not done : {missing}")

#     return equiv, b_low, b_high



# Free version of Claude wrote initial code and I have checked and restructured it later

def bz_geometry_test_2D(nmax=2, B=np.array([
                                        [0.3, 0.6],
                                        [-0.3, 0.2]
                                    ])
    ):
    """
    if B is identity or None then this method plots everything in square grid
    """

    points = np.array(list(itertools.product(range(-nmax,  nmax+1), repeat=2)))

    if B:
        points = points @ B # comment this to get rectangular shape

    origin = int(np.where((points == 0).all(axis=1))[0][0])
    # Compute Voronoi diagram
    vor = Voronoi(points)

    # print(vor.ridge_points)
    # print(vor.ridge_vertices)
    # Plot diagram
    fig = voronoi_plot_2d(vor)

    other_pts = []
    faces = []
    for (p, q), ridge in zip(vor.ridge_points, vor.ridge_vertices):
        print(p, q)
        print(ridge)
        if origin not in (p, q):
            continue
        if -1 in ridge:
            continue
        other = q if p == origin else p
        print(other)
        n = points[other] / np.linalg.norm(points[other])
        other_pts.append(points[other])
        faces.append(vor.vertices[ridge])
        # break
    other_pts = np.array(other_pts)
    plt.scatter(other_pts[:,0], other_pts[:,1], color='green', marker='s')
    for i in range(len(faces)):
        plt.plot(faces[i][:,0], faces[i][:,1], label=f"{i}")
        pass
    plt.legend()
    plt.show()
    pass




def bz_geometry(B, nmax=2):
    """Return (faces, G_neighbors): list of (N,3) face polygons and the
    reciprocal lattice vectors G whose bisecting planes bound the BZ."""
    # Generate 3D grid coordinates (n1,n2,n3)
    idx = np.array(list(itertools.product(range(-nmax, nmax + 1), repeat=3)))
    # generate lattice points, n1*b1 + n2*b2 + n3*b3
    pts = idx @ B
    # find the origin or gamma point in `idx`, because we want the brillouin zone around gamma
    origin = int(np.where((idx == 0).all(axis=1))[0][0])
    # Voronoi builds the cell around every point. but we only want the faces around gamma.
    vor = Voronoi(pts)
    faces, Gs = [], []
    for (p, q), ridge in zip(vor.ridge_points, vor.ridge_vertices):
        if origin not in (p, q) or -1 in ridge:
            # The faces of the cell around gamma are the Voronoi “ridges” if involve the origin point.
            #  which is what the if origin not in (p, q) test keeps.
            # if -1 in ridge, means that ridge is incomplete, we don't want that
            continue
        other = q if p == origin else p
        pointPvec = pts[other]
        Gs.append(pointPvec)
        v = vor.vertices[ridge] # faces around `pointPvec`
        c = v.mean(axis=0) # average of face vectors. Reference direction for angle calculations
        # vector n is normal to the surface and e1, e2 are on the surface
        n = pointPvec / np.linalg.norm(pointPvec)
        e1 = np.cross(n, [1, 0, 0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(n, [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        # calculate angles for the faces and sort it by angles
        ang = np.arctan2((v - c) @ e2, (v - c) @ e1)
        faces.append(v[np.argsort(ang)])
    return faces, np.array(Gs)


def fold_into_bz(k, B, Gs):
    """
    Translate k by reciprocal lattice vectors until it is in the 1st BZ.

    The zone is the set of points k satisfying 
    k.G <= |G|**2/2 
    for every neighbor G. 
    If a point violates one of these, the function subtracts the most-violated G and
      repeats until the point is inside. This moves b1/2 and similar points onto 
      the cell actually drawn. 
      That is why X is plotted at (0.256, 0, 0.060) even if you give (-1/2, 0, 0).
    
    """
    k = np.array(k, float)
    for _ in range(20):
        viol = (Gs @ k) - 0.5 * (Gs ** 2).sum(axis=1)
        if viol.max() <= 1e-9:
            break
        j = int(np.argmax(viol))
        k = k - Gs[j]
    return k


def plane_section(n, d, Gs):
    """Polygon (M,3) where the plane n.k = d cuts the BZ (n need not be unit)."""
    n = n / np.linalg.norm(n)
    e1 = np.cross(n, [0, 1, 0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [1, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    p0 = d * n
    # constraints in (s,t): (G.e1) s + (G.e2) t <= |G|^2/2 - G.p0
    Amat = np.c_[Gs @ e1, Gs @ e2]
    b = 0.5 * (Gs ** 2).sum(axis=1) - Gs @ p0
    # Chebyshev centre = interior point
    norms = np.linalg.norm(Amat, axis=1)
    res = linprog([0, 0, -1], A_ub=np.c_[Amat, norms], b_ub=b,
                  bounds=[(None, None), (None, None), (0, None)])
    if not res.success or res.x[2] <= 1e-9:
        return None
    hs = HalfspaceIntersection(np.c_[Amat, -b], res.x[:2])
    st = hs.intersections
    c = st.mean(axis=0)
    order = np.argsort(np.arctan2(st[:, 1] - c[1], st[:, 0] - c[0]))
    st = st[order]
    return p0 + np.outer(st[:, 0], e1) + np.outer(st[:, 1], e2)


# ---- high-symmetry points (folded into the 1st BZ) ----
def bz_show_kpoints(traces, B, Gs, kpoints):
    frac = {k: np.array(v) for k, v in kpoints.items()}
    cart = {k: fold_into_bz(v @ B, B, Gs) for k, v in frac.items()} # folding
    names = ["\u0393" if k == "G" else k for k in cart]
    P = np.array(list(cart.values()))
    hover = [f"{n}<br>frac = {tuple(frac[k])}<br>cart = ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})"
                for n, k, p in zip(names, cart, P)]

    traces.append(go.Scatter3d(
        x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers+text",
        marker=dict(size=5, color="crimson"), text=names,
        textposition="top center", textfont=dict(size=14, color="crimson"),
        hovertext=hover, hoverinfo="text", name="k-points"))

    return traces


# ---- section plane through chosen points ----
def plot_section_plane(traces, B, Gs, kpoints, plane_points):
    frac = {k: np.array(v) for k, v in kpoints.items()}
    k1, k2, k3 = (frac[p] @ B for p in plane_points)   # unfolded Cartesian
    n = np.cross(k2 - k1, k3 - k1)
    n /= np.linalg.norm(n)
    d = n @ k1
    poly = plane_section(n, d, Gs)
    if poly is not None:
        m = len(poly)
        traces.append(go.Mesh3d(
            x=poly[:, 0], y=poly[:, 1], z=poly[:, 2],
            i=[0] * (m - 2), j=list(range(1, m - 1)), k=list(range(2, m)),
            color="gold", opacity=0.5, name="section plane",
            hoverinfo="skip"))
        loop = np.vstack([poly, poly[:1]])
        traces.append(go.Scatter3d(
            x=loop[:, 0], y=loop[:, 1], z=loop[:, 2], mode="lines",
            line=dict(color="darkorange", width=4), hoverinfo="skip",
            showlegend=False))
    # Miller index: normal expressed in b-basis  (n = h b1 + k b2 + l b3)
    hkl = np.linalg.solve(B.T, n)
    hkl = hkl / np.abs(hkl[np.abs(hkl) > 1e-8]).min()
    print(f"Plane through {plane_points}:")
    print(f"  normal (Cartesian) = {n}")
    print(f"  Miller index (h k l) = {np.round(hkl, 4)}   (sign is arbitrary)")
    print(f"  offset from Gamma  = {d:.6f}  (Cartesian, along the normal)")
    return traces


def plot_bz(traces, B, Gs, faces):
    # ---- BZ faces (fan-triangulated Mesh3d) + black edges ----
    X, Y, Z, I, J, K = [], [], [], [], [], []
    ex, ey, ez = [], [], []
    for f in faces:
        n0 = len(X)
        X += list(f[:, 0]); Y += list(f[:, 1]); Z += list(f[:, 2])
        for t in range(1, len(f) - 1):
            I.append(n0); J.append(n0 + t); K.append(n0 + t + 1)
        loop = np.vstack([f, f[:1]])
        ex += list(loop[:, 0]) + [None]
        ey += list(loop[:, 1]) + [None]
        ez += list(loop[:, 2]) + [None]
    traces.append(go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=K, color="royalblue",
                            opacity=0.15, name="1st BZ", hoverinfo="skip",
                            flatshading=True))
    traces.append(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
                                line=dict(color="black", width=3),
                                name="BZ edges", hoverinfo="skip"))

    # ---- reciprocal axes b1, b2, b3 ----
    for i, (vec, col) in enumerate(zip(B, ("red", "green", "orange"))):
        traces.append(go.Scatter3d(
            x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]], mode="lines+text",
            line=dict(color=col, width=5), text=["", f"b{i+1}"],
            textposition="top center", name=f"b{i+1}", showlegend=False))
        traces.append(go.Cone(
            x=[vec[0]], y=[vec[1]], z=[vec[2]], u=[vec[0]], v=[vec[1]],
            w=[vec[2]], anchor="tip", sizemode="absolute", sizeref=0.08,
            showscale=False, colorscale=[[0, col], [1, col]],
            hoverinfo="skip", showlegend=False))
        pass
    return traces



def example_1():
    from dfttools import brillouin_zone

    # For Nb3S4, hexagonal
    a1 = (1.810546600003950E+001,  0.000000000000000E+000,  0.000000000000000E+000)
    a2 =(-9.052733000019751E+000,  1.567979350339075E+001,  0.000000000000000E+000)
    a3 =(0.000000000000000E+000,  0.000000000000000E+000,  6.379715396736600E+000)

    A=np.column_stack([a1, a2, a3]) # so that, columns are the lattice vectors
    B=np.linalg.inv(A)*np.pi*2

    KPOINTS = {
        "G": (0.0,  0.0,   0.0),
        "M": (0.5,  0.0,   0.0),
        "K": (1/3., 1/3.,  0.0),
        "A": (0.0,  0.0,   0.5), 
        "L": (0.5,  0.0,   0.5),
        "H": (1/3., 1/3., 0.5),
    }

    PLANE_POINTS = ("G", "M", "K")

    traces = []
    faces, Gs = brillouin_zone.bz_geometry(B)
    traces = brillouin_zone.plot_bz(traces, B, Gs, faces)
    traces = brillouin_zone.bz_show_kpoints(traces, B, Gs, KPOINTS)
    traces = brillouin_zone.plot_section_plane(traces, B, Gs, KPOINTS, PLANE_POINTS)

    fig = go.Figure(traces)
    fig.update_layout(
        width=900,
        height=700,
        title="First Brillouin zone",
        scene=dict(xaxis_title="kx", yaxis_title="ky", zaxis_title="kz",
                    aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )


def example_2():
    from dfttools import brillouin_zone

    # Monoclinic Nb2Se3
    a1=[1.228510953619213E+001,  0.000000000000000E+000,  0.000000000000000E+000]
    a2=[0.000000000000000E+000,  6.489319511964895E+000,  0.000000000000000E+000]
    a3=[-3.998470977972351E+000,  0.000000000000000E+000,  1.695438145183248E+001]


    A=np.column_stack([a1, a2, a3]) # so that, columns are the lattice vectors
    B=np.linalg.inv(A)*np.pi*2

    KPOINTS = {
        "G": (0.0, 0.0, 0.0),
        "Y": (0.0, 0.0, 0.5),
        "X": (-0.5, 0.0, 0.0),
        "Z": (0.0, 0.5, 0.0),
        "A": (-0.5, 0.5, 0.0),
        "D": (0.0, 0.5, 0.5),
        "M1": (-0.442366, 0.5, 0.643978),
        "H1": (-0.442366,  0.000000,  0.643978),
        # "E": (-0.5, 0.5, 0.5),
        # "C": (-0.5, 0.0, 0.5),
    }

    PLANE_POINTS = ("G", "X", "Y")
    # PLANE_POINTS = ("Z", "D", "M1") # does not work

    # PLANE_POINTS = ("G", "Z", "X")
    # PLANE_POINTS = ("Y", "D", "M1")
    # PLANE_POINTS = ("G", "Z", "M1")
    # PLANE_POINTS = ("G", "Z", "D")
    # PLANE_POINTS = ("G", "Z", "C")

    # PLANE_POINTS = ("H1", "C", "E")

    PLANE_POINTS = ("A", "E", "C")

    PLANE_POINTS = ("A", "M1", "H1")


    traces = []
    faces, Gs = brillouin_zone.bz_geometry(B)
    traces = brillouin_zone.plot_bz(traces, B, Gs, faces)
    traces = brillouin_zone.bz_show_kpoints(traces, B, Gs, KPOINTS)
    traces = brillouin_zone.plot_section_plane(traces, B, Gs, KPOINTS, PLANE_POINTS)

    fig = go.Figure(traces)
    fig.update_layout(
        width=900,
        height=700,
        title="First Brillouin zone",
        scene=dict(xaxis_title="kx", yaxis_title="ky", zaxis_title="kz",
                    aspectmode="data"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
