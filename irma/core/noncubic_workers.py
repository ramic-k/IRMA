"""Worker kernels and process-pool plumbing for the noncubic inelastic engine.

- WORKER_STATE and set_worker_state: the compute state of the current stage.
  Workers are spawned once per run; per stage the engine stages the state in
  shared memory (share_worker_state) and every task carries only a small
  reference, which _dispatch_block attaches on first use. The serial path
  (ncpu = 1) reads WORKER_STATE directly.
- Thread pinning (limit_native_threads_to_one, _pool_worker_init).
- The star-averaged projections and the directional multiphonon precompute.
- The three accumulate_*_block kernels the engine maps over the pool.
"""
from __future__ import annotations

import math
import os

# One BLAS/OpenMP thread per process: the engine parallelizes across worker
# processes (Card 6f ncpu), and threaded BLAS in every worker oversubscribes the
# cores. IRMA_WORKER_THREADS overrides the count for tuning. The variables only
# bind if set before numpy loads.
NATIVE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _worker_thread_limit() -> int:
    """Per-process native-thread limit: IRMA_WORKER_THREADS, default 1."""
    try:
        return max(1, int(os.environ.get("IRMA_WORKER_THREADS", "1")))
    except ValueError:
        return 1


for _name in NATIVE_THREAD_ENV_VARS:
    os.environ.setdefault(_name, str(_worker_thread_limit()))

import numpy as np

from irma.core.constants import (
    BK as _BK_EV_PER_K,
    THZ_TO_EV as THzToEv,
)
from irma.core.noncubic_numerics import bincount_add

THz = 1000000000000.0


WORKER_STATE: dict = {}
BARN_PER_M2 = 1e28



def limit_native_threads_to_one() -> None:
    """Pin native thread pools to IRMA_WORKER_THREADS threads (default 1).

    Sets the environment variables (setdefault, so a caller's choice wins) and
    clamps, through threadpoolctl (a required dependency), pools an earlier
    numpy import already started.
    """
    limit = _worker_thread_limit()
    for name in NATIVE_THREAD_ENV_VARS:
        os.environ.setdefault(name, str(limit))
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=limit)
    except Exception:
        pass


def _pool_worker_init() -> None:
    """Initializer of each spawned worker: force the thread limit.

    Unlike the parent, the worker overrides inherited values, so a large
    OMP_NUM_THREADS in the environment cannot oversubscribe the machine. The
    compute state arrives per task through _dispatch_block.
    """
    limit = _worker_thread_limit()
    for name in NATIVE_THREAD_ENV_VARS:
        os.environ[name] = str(limit)
    limit_native_threads_to_one()


def contract_real_symmetric_projection_components(
    projection_components: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    """Evaluate ``u^T G u`` from stored real-symmetric projection components.

    ``projection_components`` stores ``(xx, yy, zz, xy, xz, yz)`` for each
    mode/atom pair, where ``G`` is the star-averaged real-symmetric tensor
    corresponding to ``|u . e|^2``.
    """
    dx, dy, dz = np.asarray(direction, dtype=float)
    return (
        projection_components[..., 0] * (dx * dx)
        + projection_components[..., 1] * (dy * dy)
        + projection_components[..., 2] * (dz * dz)
        + 2.0 * projection_components[..., 3] * (dx * dy)
        + 2.0 * projection_components[..., 4] * (dx * dz)
        + 2.0 * projection_components[..., 5] * (dy * dz)
    )


def build_star_averaged_projection_components(
    full_mesh_eigvecs: np.ndarray,
    reduced_mesh,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact star-averaged ``|u.e|^2`` tensors for an irreducible mesh.

    The returned tensor has shape ``(n_ir, n_branches, n_atoms, 6)`` storing the
    real-symmetric components ``(xx, yy, zz, xy, xz, yz)`` of the star-averaged
    outer product ``<e^* e^T>_star`` for each irreducible mode. Contracting that
    tensor with a real unit vector ``u`` reproduces the exact full-mesh star
    average of ``|u.e|^2`` without revisiting all symmetry-equivalent q-points.
    """
    mapping = np.asarray(reduced_mesh.grid_mapping_table, dtype=np.intp)
    ir_grid_points = np.asarray(reduced_mesh.ir_grid_points, dtype=np.intp)
    if full_mesh_eigvecs.shape[0] != len(mapping):
        raise ValueError(
            "Full-mesh eigenvector count does not match reduced-mesh mapping table length."
        )

    rep_to_ir = np.full(len(mapping), -1, dtype=np.intp)
    rep_to_ir[ir_grid_points] = np.arange(len(ir_grid_points), dtype=np.intp)
    ir_index_for_full = rep_to_ir[mapping]
    if np.any(ir_index_for_full < 0):
        raise ValueError("Failed to map all full-mesh q-points onto irreducible representatives.")

    n_ir = len(ir_grid_points)
    n_branches = full_mesh_eigvecs.shape[1]
    n_atoms = full_mesh_eigvecs.shape[2]
    projection_components = np.zeros((n_ir, n_branches, n_atoms, 6), dtype=float)

    chunk_size = 256
    for start in range(0, full_mesh_eigvecs.shape[0], chunk_size):
        stop = min(full_mesh_eigvecs.shape[0], start + chunk_size)
        eig_block = np.asarray(full_mesh_eigvecs[start:stop], dtype=np.complex128)
        ex = eig_block[..., 0]
        ey = eig_block[..., 1]
        ez = eig_block[..., 2]
        block_components = np.empty((stop - start, n_branches, n_atoms, 6), dtype=float)
        block_components[..., 0] = np.abs(ex) ** 2
        block_components[..., 1] = np.abs(ey) ** 2
        block_components[..., 2] = np.abs(ez) ** 2
        block_components[..., 3] = np.real(np.conjugate(ex) * ey)
        block_components[..., 4] = np.real(np.conjugate(ex) * ez)
        block_components[..., 5] = np.real(np.conjugate(ey) * ez)
        np.add.at(projection_components, ir_index_for_full[start:stop], block_components)

    star_counts = np.bincount(ir_index_for_full, minlength=n_ir).astype(float)
    if np.any(star_counts <= 0.0):
        raise ValueError("Encountered an irreducible q-point with zero star multiplicity.")
    projection_components /= star_counts[:, None, None, None]
    return projection_components, star_counts


# End trimming is relative to each order's peak. Interior bins are never dropped.
MULTIPHONON_TRIM = 1.0e-300

# How the multiphonon orders are computed (Card 6h): "fft" (the default) or "direct" (exact_multiphonon_orders).
MULTIPHONON_CONVOLUTIONS = ("fft", "direct")


class _DirectConvolver:
    """Full linear convolution by a fixed FP64 seed, one order at a time.

    For B successive outputs we need B + len(seed) - 1 successive input
    samples. Column j of the coefficient matrix is the reversed seed
    starting at offset j, zero elsewhere. Each dot product therefore sums
    the same nonnegative terms as np.convolve. Only the addition order
    can change. The matrix and staging space belong to one row. The
    result is valid until the next call, which may reuse its buffer.
    """

    # Trade the overlap in successive input rows against zero padding in
    # the coefficient matrix. Keep the packed row workspace bounded even
    # when a fine energy grid or a high order makes the support very wide.
    _BLOCK = 128
    _WORK_BYTES = 8 * 1024**2

    def __init__(self, seed):
        self.seed = seed
        self.coefficients = None
        self.capacity = 0
        width = self._BLOCK + len(seed) - 1
        # Count doubles for the coefficients, padded signal, packed
        # windows and output buffer. A longer result is tiled below.
        available = self._WORK_BYTES // 8 - self._BLOCK * width - (len(seed) - 1)
        self.limit = available // (width + 2 * self._BLOCK)

    def __call__(self, previous):
        block = self._BLOCK
        pad = len(self.seed) - 1
        size = len(previous) + pad
        count = (size + block - 1) // block
        width = block + pad
        # Short dots or just a few blocks do not amortize the packing.
        # Bound extra memory independently of the order and work grid.
        if len(self.seed) < block or count < 16 or self.limit < 16:
            return np.convolve(previous, self.seed)

        windows = np.lib.stride_tricks.sliding_window_view
        if self.coefficients is None:
            padded = np.pad(self.seed, block - 1)
            self.coefficients = windows(padded, width)[:, ::-1].T.copy()
        if min(count, self.limit) > self.capacity:
            self.capacity = min(self.limit, count + count // 2)
            self.signal = np.zeros(self.capacity * block + pad)
            self.windows = windows(self.signal, width)[::block]
            self.packed = np.empty((self.capacity, width))
            self.output = np.empty((self.capacity, block))

        # For a long order, tile the output to bound the packed workspace.
        # Use a separate destination in this case: previous can still be
        # a view of self.output while we read the later tiles.
        if count <= self.capacity:
            result = self.output[:count]
        else:
            result = np.empty((count, block))
        for i in range(0, count, self.capacity):
            target = result[i:i + self.capacity]
            n = len(target)
            # Outputs [start, stop) need inputs [start - pad, stop).
            # Zero both ends, including the partial final block.
            start = i * block
            left = max(0, pad - start)
            values = previous[max(0, start - pad):start + n * block]
            self.signal[:left] = 0.0
            self.signal[left:left + len(values)] = values
            self.signal[left + len(values):n * block + pad] = 0.0
            self.packed[:n] = self.windows[:n]
            np.matmul(self.packed[:n], self.coefficients, out=target)
        return result.reshape(-1)[:size]


def exact_multiphonon_orders(row, de_mev, horizon, write):
    """The multiphonon orders T_n = T_1 * T_(n-1), n = 2 .. ``horizon``, of one unit-area one-phonon seed ``row``
    (a density on a signed grid with zero at its centre), by direct convolution: the "direct" method of Card 6h.

    Every term is nonnegative, so the tail does not suffer cancellation against the peak as in an FFT.
    Floating-point underflow and the relative end trimming below still limit the smallest values.

    Each order is an exact linear convolution: it is kept on the window widened by the reach of the orders still to
    come (``horizon - n`` one-phonon steps), which is all the remaining orders on the window draw from; values below
    MULTIPHONON_TRIM of an order's largest value are dropped from its ends. ``write(n, start, values)`` receives order
    n on window bins start .. start + len(values) - 1 (as densities); bins not written are zero.
    """
    n_points = len(row)
    zero = n_points // 2
    support = np.flatnonzero(row)
    if not len(support) or horizon < 2:
        return
    first, last = int(support[0]), int(support[-1]) + 1
    seed = row[first:last] * de_mev                          # one-phonon masses
    convolve = _DirectConvolver(seed)
    # A one-sided seed cannot return from the far side, but this order
    # still contributes on the window even if the next one leaves it.
    below, above = max(0, zero - first), max(0, last - 1 - zero)
    prev = row[first:last] / row[first:last].max()
    low = first - zero                                       # energy bin of prev[0], counted from zero
    log_scale = math.log(row[first:last].max())              # the order is prev * exp(log_scale)
    for order in range(2, horizon + 1):
        prev = convolve(prev)
        low += first - zero
        remaining = horizon - order
        keep_low = max(low, -zero - remaining * above)
        keep_high = min(low + len(prev) - 1, zero + remaining * below)
        if keep_low > keep_high:
            return
        prev = prev[keep_low - low:keep_high - low + 1]
        low = keep_low
        top = prev.max()
        if not top > 0.0:
            return
        prev /= top
        log_scale += math.log(top)
        # Only the endpoints matter. The peak is one, so at least one
        # sample survives, even when there are interior zero bins.
        if prev[0] < MULTIPHONON_TRIM or prev[-1] < MULTIPHONON_TRIM:
            kept = prev >= MULTIPHONON_TRIM
            start = int(kept.argmax())
            prev = prev[start:len(prev) - int(kept[::-1].argmax())]
            low += start
        a, b = max(0, -zero - low), min(len(prev), zero - low + 1)
        if a < b:
            with np.errstate(under="ignore"):
                write(order, low + a + zero, prev[a:b] * math.exp(log_scale))


def precompute_directional_multiphonon_orders(
    directions: np.ndarray,
    base_prefactors: np.ndarray,
    mesh_mode_energies_mev: np.ndarray,
    mesh_mode_emission_prefactors: np.ndarray,
    mesh_mode_absorption_prefactors: np.ndarray,
    mesh_mode_eigvecs: np.ndarray,
    mesh_mode_projection_components: np.ndarray | None,
    e_signed_grid_mev: np.ndarray,
    de_mev: float,
    max_order: int,
    positive_slice: slice,
    sigma0_emission_lookup: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma0_absorption_lookup: tuple[np.ndarray, np.ndarray, np.ndarray],
    emit_gain_side: bool = False,
    q2_max: float | None = None,
    row_threads: int = 1,
    convolution: str = "fft",
    include_first: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Precompute per-direction, per-atom signed self orders at unit Q^2.

    The unit-Q signed ``p=1`` kernel is normalized so that integrating it over
    signed energy returns the directional mean-square displacement
    ``u_hat . U_d . u_hat``. This is the fixed-direction self object that is
    convolved before the Debye-Waller and cross-section factors are applied.

    Returns:
        order_tables: shape ``(n_dirs, n_atoms, n_orders, n_e)`` unit-area
            signed self orders sliced to the positive-energy support.
            By default this holds orders 1 through max_order. With
            include_first=False only orders 2 through max_order are stored.
        order_tables_gain: ``None`` unless ``emit_gain_side``; then the same
            orders sliced to the ENERGY-GAIN window ``signed[0:start+1] =
            -e_work[::-1]`` (the negative half of the SAME signed convolution,
            for free) -- shape matches ``order_tables`` because the gain window
            length ``start+1`` equals the positive length ``n_e``.

    ``convolution`` is one of MULTIPHONON_CONVOLUTIONS (see the comment above the orders below).
    """
    if convolution not in MULTIPHONON_CONVOLUTIONS:
        raise ValueError(f"multiphonon convolution must be one of {MULTIPHONON_CONVOLUTIONS}, got {convolution!r}")
    n_dirs = len(directions)
    n_atoms = len(base_prefactors)
    first_order = 1 if include_first else 2
    n_orders = max_order - first_order + 1
    n_e = positive_slice.stop - positive_slice.start
    # Gain window = the mirror (negative + zero) half of the signed grid:
    # signed[0:start+1] = -e_work[::-1]; same length as the positive window.
    gain_slice = slice(0, positive_slice.start + 1)
    n_e_signed = len(e_signed_grid_mev)
    order_tables = np.zeros((n_dirs, n_atoms, n_orders, n_e), dtype=float)
    order_tables_gain = (np.zeros((n_dirs, n_atoms, n_orders, n_e), dtype=float)
                         if emit_gain_side else None)
    # Discrete signed area of each p=1 kernel (= u_hat . U_d . u_hat by construction).
    # The kernels are stored *unit-area* (normalized by this), so that the per-order
    # weighting can be applied as a bounded Poisson(2W) factor downstream instead of the
    # over/underflow-prone (Q^2)^n/n! * (u^2)^n split. Returned for a consistency check
    # against the analytic directional MSD.
    kernel_areas = np.zeros((n_dirs, n_atoms), dtype=float)

    # Valid (direction, atom) kernels are collected, then convolved after the loops (all rows at once by FFT, or
    # row by row by direct convolution).
    pending_rows: list[np.ndarray] = []
    pending_dirs: list[int] = []
    pending_atoms: list[int] = []

    for idir, direction in enumerate(directions):
        if mesh_mode_projection_components is not None:
            mode_weights_by_atom = contract_real_symmetric_projection_components(
                mesh_mode_projection_components,
                direction,
            )
        else:
            projections = np.einsum(
                "mai,i->ma",
                mesh_mode_eigvecs,
                direction,
                optimize=True,
            )
            mode_weights_by_atom = np.abs(projections) ** 2
        mode_weights_by_atom *= base_prefactors[None, :]
        emission_weights_by_atom = mesh_mode_emission_prefactors[:, None] * mode_weights_by_atom
        absorption_weights_by_atom = mesh_mode_absorption_prefactors[:, None] * mode_weights_by_atom

        for atom_index in range(n_atoms):
            row = np.zeros(n_e_signed, dtype=float)
            emission_weights = emission_weights_by_atom[:, atom_index]
            absorption_weights = absorption_weights_by_atom[:, atom_index]

            emission_valid, emission_bins, emission_inv_widths = sigma0_emission_lookup
            absorption_valid, absorption_bins, absorption_inv_widths = sigma0_absorption_lookup
            bincount_add(row, emission_bins, emission_weights[emission_valid],
                         emission_inv_widths)
            bincount_add(row, absorption_bins, absorption_weights[absorption_valid],
                         absorption_inv_widths)

            # Normalize the p=1 kernel to unit signed area BEFORE self-convolving, so
            # every order S_hat_n = (T1/area)^{*n} stays unit-area (never under/overflows).
            # The physical (Q^2)^n/n! * e^{-Q^2 a} * (u^2)^n weighting is reconstructed
            # downstream as the bounded Poisson(2W = Q^2 a) factor with these unit shapes.
            area = float(np.sum(row)) * de_mev
            kernel_areas[idir, atom_index] = area
            if not np.isfinite(area) or area <= 1.0e-30:
                # Stiff/zero-displacement direction for this atom: no multiphonon support.
                continue
            row_hat = row / area
            if include_first:
                order_tables[idir, atom_index, 0] = row_hat[positive_slice]
                if order_tables_gain is not None:
                    order_tables_gain[idir, atom_index, 0] = row_hat[gain_slice]
            pending_rows.append(row_hat)
            pending_dirs.append(idir)
            pending_atoms.append(atom_index)

    # Orders 2 .. horizon of every row. Each row stops at its own order horizon: the last order whose Poisson
    # weight at Q_max stays above float64 underflow (log weight >= -760, below exp's ~-745.8 zero line); later
    # orders have weight exactly 0.0, so their tables stay zero.
    #   "fft" (default): T1**n for all rows at once, one batched rfft/irfft per order, each order cut to the energy
    #     window before the next is built from it. Values more than about 16 decades below an order's peak are FFT
    #     rounding noise; the writer stores negative values as zero.
    #   "direct": exact_multiphonon_orders, row by row, using nonnegative sums even in the tails. Rows are
    #     independent and run on row_threads threads (spare cores of the run, see the engine) or
    #     IRMA_WORKER_THREADS, whichever is larger; the convolution releases the interpreter lock, and the result
    #     does not depend on the thread count.
    if pending_rows and max_order >= 2:
        dir_idx = np.asarray(pending_dirs, dtype=np.intp)
        atom_idx = np.asarray(pending_atoms, dtype=np.intp)
        if q2_max is not None and q2_max > 0.0:
            order_vec = np.arange(2, max_order + 1, dtype=float)
            log_fact = np.array(
                [math.lgamma(int(n) + 1) for n in order_vec], dtype=float)
            w_rows = q2_max * kernel_areas[dir_idx, atom_idx]    # 2W at Q_max
            w_best = np.minimum(order_vec[None, :], w_rows[:, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                f_best = (order_vec[None, :] * np.log(w_best)
                          - log_fact[None, :] - w_best)
            alive = f_best >= -760.0                             # (rows, orders)
            row_horizon = np.where(
                alive.any(axis=1),
                2 + alive.shape[1] - 1 - np.argmax(alive[:, ::-1], axis=1),
                1,
            )
        else:
            row_horizon = np.full(len(dir_idx), max_order, dtype=int)
        if convolution == "fft":
            rows_hat = np.array(pending_rows, dtype=float)        # (n_rows, n_e)
            horizon_order = np.argsort(-row_horizon, kind="stable")
            rows_hat = rows_hat[horizon_order]
            dir_idx = dir_idx[horizon_order]
            atom_idx = atom_idx[horizon_order]
            row_horizon = row_horizon[horizon_order]
            n_rows, n_points = rows_hat.shape
            n_full = 2 * n_points - 1
            start = (n_full - n_points) // 2
            n_fft = 1 << (n_full - 1).bit_length()
            base_fft = np.fft.rfft(rows_hat, n=n_fft, axis=-1)
            prev = rows_hat
            active = n_rows
            for order_index in range(2, max_order + 1):
                new_active = int(np.searchsorted(
                    -row_horizon, -order_index, side="right"))
                if new_active == 0:
                    break
                if new_active < active:
                    prev = prev[:new_active]
                    base_fft = base_fft[:new_active]
                    active = new_active
                prev_fft = np.fft.rfft(prev, n=n_fft, axis=-1)
                full = np.fft.irfft(base_fft * prev_fft, n=n_fft, axis=-1)[:, :n_full]
                full *= de_mev
                prev = full[:, start:start + n_points]
                order_tables[dir_idx[:active], atom_idx[:active], order_index - first_order] = (
                    prev[:, positive_slice])
                if order_tables_gain is not None:
                    order_tables_gain[dir_idx[:active], atom_idx[:active],
                                      order_index - first_order] = prev[:, gain_slice]
            return order_tables, order_tables_gain

        positive_start, positive_stop = positive_slice.start, positive_slice.stop

        def one_row(k):
            idir, iatom = dir_idx[k], atom_idx[k]

            def write(order, start, values):
                stop = start + len(values)
                lo, hi = max(start, positive_start), min(stop, positive_stop)
                if lo < hi:
                    order_tables[idir, iatom, order - first_order, lo - positive_start:hi - positive_start] = \
                        values[lo - start:hi - start]
                if order_tables_gain is not None:
                    lo, hi = max(start, gain_slice.start), min(stop, gain_slice.stop)
                    if lo < hi:
                        order_tables_gain[idir, iatom, order - first_order, lo - gain_slice.start:hi - gain_slice.start] = \
                            values[lo - start:hi - start]
            exact_multiphonon_orders(pending_rows[k], de_mev, int(row_horizon[k]), write)

        threads = min(max(row_threads, _worker_thread_limit()), len(pending_rows))
        if threads > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(one_row, range(len(pending_rows))))
        else:
            for k in range(len(pending_rows)):
                one_row(k)

    return order_tables, order_tables_gain


def multiphonon_seed_area_deficit(base_prefactors, mode_eigvecs, emission_prefactors,
                                  absorption_prefactors, emission_valid, absorption_valid,
                                  thermal_mats, mode_projection_components=None) -> float:
    """Largest relative difference, over atoms, between the direction-averaged
    area of the multiphonon one-phonon seed and Tr(U_a)/3.

    The two agree to rounding when every mode lands inside the signed work grid
    and the seed uses the same modes as the Debye-Waller tensors; a gap means
    the multiphonon background loses area and cannot reach the free-atom limit.

    On a symmetry-reduced mesh the seed is built from the star-averaged
    projection tensors (``mode_projection_components``, (modes, atoms, 6)), and
    the area is taken from them: an irreducible point's own eigenvector gives
    one atom the weight that the star shares among its equivalent atoms.
    """
    weights = np.zeros(len(emission_prefactors), dtype=float)
    weights[emission_valid] += emission_prefactors[emission_valid]
    weights[absorption_valid] += absorption_prefactors[absorption_valid]
    if mode_projection_components is not None:
        e2 = np.asarray(mode_projection_components, dtype=float)[..., :3].sum(axis=2)
    else:
        e2 = np.sum(np.abs(mode_eigvecs) ** 2, axis=2)          # (modes, atoms)
    area = np.asarray(base_prefactors, dtype=float) * (weights @ e2) / 3.0
    msd = np.trace(np.asarray(thermal_mats, dtype=float), axis1=1, axis2=2) / 3.0
    mask = msd > 1.0e-12
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(area[mask] - msd[mask]) / msd[mask]))


def set_worker_state(state: dict) -> None:
    """Set the worker state in the parent before each compute stage.

    The serial path reads it directly; pool workers receive it through
    share_worker_state and _dispatch_block.
    """
    global WORKER_STATE
    WORKER_STATE = state


_STATE_GENERATION = 0


def share_worker_state(state: dict):
    """Stage a worker-state dict in shared memory for the spawn pool.

    Each non-empty, non-object ndarray gets its own shared-memory block; the
    rest (scalars, small containers, the phonopy dynamical matrix) is pickled
    into one more block. Tasks carry only the returned ``state_ref``
    (generation, array manifest, pickle block name and length), and
    _dispatch_block re-attaches when the generation changes, so one pool
    serves every compute stage.

    Returns (state_ref, shm_handles). The caller keeps the handles alive
    during the stage and then passes them to release_shared_state. The parent
    unlinks the blocks; workers keep their own mappings until the next
    generation.
    """
    import pickle
    from multiprocessing import shared_memory

    global _STATE_GENERATION
    _STATE_GENERATION += 1
    shared_meta = {}
    small_state = {}
    shm_handles = []
    for key, value in state.items():
        if (isinstance(value, np.ndarray) and value.nbytes > 0
                and not value.dtype.hasobject):
            shm = shared_memory.SharedMemory(create=True, size=value.nbytes)
            staged = np.ndarray(value.shape, dtype=value.dtype, buffer=shm.buf)
            staged[...] = value
            shared_meta[key] = (shm.name, value.shape, value.dtype.str)
            shm_handles.append(shm)
        else:
            small_state[key] = value
    payload = pickle.dumps(small_state, protocol=pickle.HIGHEST_PROTOCOL)
    small_shm = shared_memory.SharedMemory(create=True, size=max(1, len(payload)))
    small_shm.buf[:len(payload)] = payload
    shm_handles.append(small_shm)
    state_ref = (_STATE_GENERATION, shared_meta, small_shm.name, len(payload))
    return state_ref, shm_handles


def release_shared_state(shm_handles) -> None:
    """Close and unlink the parent's shared-memory blocks of one stage.

    Called after every stage (run_blocks' finally block) while the pool stays
    alive; the workers re-attach on the next stage's new generation.

    unlink() marks the segment for removal on POSIX; on Windows it is a
    no-op and the segment disappears when the last handle closes. Errors are
    swallowed: a failed unlink leaks a name until interpreter exit, which is
    preferable to masking the computation result with a cleanup exception.
    """
    for shm in shm_handles:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass


# Attached segments in a worker process, replaced wholesale on each state
# generation swap. numpy views into a SharedMemory buffer do not keep the
# SharedMemory object alive; if it were garbage collected the buffer would be
# unmapped under the arrays' feet, so the handles live here for exactly as
# long as WORKER_STATE points into them.
_ATTACHED_SHM: list = []
_WORKER_GENERATION: int | None = None


def _attach_ro(name: str):
    """Attach a shared-memory block without resource tracking.

    The PARENT owns unlink. On Python >= 3.13 that is the track= keyword; on
    3.11/3.12 attaching registers with the resource tracker unconditionally,
    and since all pool workers share ONE tracker process, per-worker
    register/unregister pairs on the same name race (a KeyError inside the
    tracker) and leftovers draw spurious leak warnings — so there the
    registration call is suppressed around the attach instead, which is the
    same semantics track=False provides natively.
    """
    from multiprocessing import shared_memory

    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:
        from multiprocessing import resource_tracker

        orig_register = resource_tracker.register
        resource_tracker.register = lambda *a, **k: None
        try:
            return shared_memory.SharedMemory(name=name)
        finally:
            resource_tracker.register = orig_register


def _ensure_worker_state(state_ref) -> None:
    """Bind this worker's WORKER_STATE to the referenced state generation.

    Same generation as the last task: nothing to do (the common case — every
    task of a phase shares one generation). New generation: drop the previous
    phase's attachments, attach the new manifest as read-only views (the
    kernels only read state; a stray write would otherwise silently corrupt
    every other worker, so it raises instead), and unpickle the small
    remainder out of its shared block (pickle.loads copies, so that block is
    closed again immediately).
    """
    import pickle

    global _WORKER_GENERATION, WORKER_STATE
    generation, shared_meta, small_name, small_len = state_ref
    if generation == _WORKER_GENERATION:
        return
    WORKER_STATE = {}
    while _ATTACHED_SHM:
        try:
            _ATTACHED_SHM.pop().close()
        except Exception:
            pass
    small_shm = _attach_ro(small_name)
    try:
        state = pickle.loads(bytes(small_shm.buf[:small_len]))
    finally:
        small_shm.close()
    for key, (name, shape, dtype_str) in shared_meta.items():
        shm = _attach_ro(name)
        _ATTACHED_SHM.append(shm)
        view = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf)
        view.flags.writeable = False
        state[key] = view
    WORKER_STATE = state
    _WORKER_GENERATION = generation


def _dispatch_block(state_ref, kernel, block):
    """Pool task entry: bind the phase's state, then run the block kernel.

    This is what the engine maps over the long-lived pool —
    ``partial(_dispatch_block, state_ref, kernel)`` pickles per task as just
    the tiny state_ref tuple plus the kernel's qualified name.
    """
    _ensure_worker_state(state_ref)
    return kernel(block)


# Modes at one q whose frequencies differ by less than this (THz) count as
# one degenerate set in principal_share_coherent_partition.
_DEGENERATE_THZ = 1.0e-7


def principal_share_coherent_partition(
    group_amplitudes: np.ndarray,
    principal_group_index: int,
    frequencies: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A principal's share of the exact coherent one-phonon total.

    ``group_amplitudes`` is ``(n_qsamples, n_groups, n_modes)`` or
    ``(n_groups, n_modes)``; ``frequencies`` (THz) has the same shape without
    the group axis, ascending along the modes as phonopy returns them.
    Principal ``p`` gets ``|F_p|^2 / sum_g |F_g|^2 * |sum_g F_g|^2``. Every
    share is non-negative and the shares of all principals add up to the
    exact total. The eigenvectors of a degenerate set of modes are an
    arbitrary basis of that set, so both self-term sums are taken over the
    whole set before dividing, which makes the result independent of the
    basis the eigensolver returns.

    Returns the share, the principal self term ``|F_p|^2`` and their
    difference, the principal's part of the interference.
    """
    principal_amplitude = np.take(group_amplitudes, principal_group_index, axis=-2)
    principal_self = np.abs(principal_amplitude) ** 2
    if group_amplitudes.shape[-2] <= 1:
        return principal_self, principal_self, np.zeros_like(principal_self)

    total = np.abs(group_amplitudes.sum(axis=-2)) ** 2
    self_sum = (np.abs(group_amplitudes) ** 2).sum(axis=-2)
    numerator = _sum_over_degenerate_modes(principal_self, frequencies)
    denominator = _sum_over_degenerate_modes(self_sum, frequencies)
    # A zero denominator means every amplitude of the set is zero, so its
    # total is zero too.
    ratio = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                      where=denominator > 0.0)
    share = ratio * total
    return share, principal_self, share - principal_self


def _sum_over_degenerate_modes(values: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """``values`` summed over each run of equal frequencies along the last
    axis, with the run's sum given to every mode in it."""
    n_modes = frequencies.shape[-1]
    freqs = frequencies.reshape(-1, n_modes)
    starts = np.ones(freqs.shape, dtype=bool)
    starts[:, 1:] = np.abs(np.diff(freqs, axis=1)) > _DEGENERATE_THZ
    first = np.maximum.accumulate(np.where(starts, np.arange(n_modes), 0), axis=1)
    ids = (first + n_modes * np.arange(len(freqs))[:, None]).ravel()
    sums = np.bincount(ids, weights=values.reshape(-1), minlength=ids.size)
    return sums[ids].reshape(values.shape)


def _batched_qpoints_eigh(dynamical_matrix, qpoints, factor_to_thz):
    """Frequencies (THz) and eigenvectors for a batch of q-points.

    ``factor_to_thz`` is the model's own ``Phonopy.unit_conversion_factor``.
    It is required: the eigenvalue-to-THz factor depends on the calculator the
    force constants came from (vasp and qe differ, for example).
    """
    from phonopy.phonon.qpoints import QpointsPhonon
    qp = QpointsPhonon(qpoints, dynamical_matrix, with_eigenvectors=True,
                       factor=factor_to_thz)
    return qp.frequencies, qp.eigenvectors


def accumulate_coherent_block(indices: np.ndarray) -> np.ndarray:
    """Accumulate coherent one-phonon S(Q,E) and its diagonal/interference split.

    The harmonic coherent ``n=1`` term: atom amplitudes are summed first and
    squared afterward. With ``coherent_partition_mode='exact-total'`` the total
    is the whole-cell term, the diagonal the per-site sum of ``|A_d|^2`` and
    the interference the rest. In the principal-share mode the total is the
    principal's share (``principal_share_coherent_partition``): the diagonal
    is the principal group's ``|F_p|^2``, which includes the interference
    between sites of that group, and the interference is the share minus
    that self term.
    """

    state = WORKER_STATE
    q_grid = state["q_grid_ang_inv"]
    directions = state["directions"]
    direction_red_basis = state["direction_red_basis"]
    dynamical_matrix = state["dynamical_matrix"]
    frequency_factor_to_thz = state["frequency_factor_to_thz"]
    min_phonon_energy_mev = float(state.get("min_phonon_energy_mev", 0.0))
    thermal_mats = state["thermal_mats"]
    positions_t = state["positions_t"]
    coherent_atom_prefactors = state["coherent_atom_prefactors"]
    unit_conversion = state["unit_conversion"]
    temperature = state["temperature"]
    mev_to_joule = state["mev_to_joule"]
    one_phonon_creation_scale = state["one_phonon_creation_scale"]
    coherent_partition_mode = state["coherent_partition_mode"]
    coherent_group_site_indices = state["coherent_group_site_indices"]
    principal_group_index = state["principal_group_index"]

    # Sample index = Q shell * n_dirs + direction; each direction has weight
    # 1/n_dirs in the powder average.
    n_dirs = len(directions)
    block_q_bins = indices // n_dirs
    direction_index = indices % n_dirs
    q_mags_block = q_grid[block_q_bins]
    q_red = q_mags_block[:, None] * direction_red_basis[direction_index]
    q_cart_block = q_mags_block[:, None] * directions[direction_index]
    unit_dirs_block = directions[direction_index]
    # Fold to [-1/2, 1/2)^3 in reduced coordinates. This differs from
    # phonopy's Wigner-Seitz fold only by an integer G, which the
    # exp(2*pi*i G.r) phase below compensates.
    q_folded = np.ascontiguousarray(q_red - np.rint(q_red))
    frequencies, eigvecs = _batched_qpoints_eigh(dynamical_matrix, q_folded,
                                                 frequency_factor_to_thz)

    g_vectors = q_red - q_folded
    projected_u2_block = np.einsum("di,aij,dj->da", unit_dirs_block, thermal_mats, unit_dirs_block)
    debye_waller_block = np.exp(-0.5 * (q_mags_block[:, None] ** 2) * projected_u2_block)
    phase_block = np.exp(2j * np.pi * (g_vectors @ positions_t))
    qpoints_num_bands = eigvecs.shape[2]
    # unit_conversion is phonopy's DSF unit factor 1/(AMU (2 pi THz)^2);
    # one_phonon_creation_scale carries meV per THz, which with mev_to_joule
    # gives h * 1 THz (the hbar that factor leaves out), and the
    # per-principal-site MT4 normalization.
    creation_prefactor_scale = (
        unit_conversion * mev_to_joule * BARN_PER_M2 * one_phonon_creation_scale
    )

    # The block is computed as one (samples x modes) array. Invalid modes and
    # |q| < 1e-12 samples carry zero weight instead of being skipped.
    n_atoms_coh = eigvecs.shape[1] // 3
    # Same mode floors and cutoff as the mesh mode sums, Gamma-aware on the folded q.
    from irma.core.phonopy_io import coherent_mode_mask
    valid_modes = coherent_mode_mask(frequencies * THzToEv * 1000.0, q_folded,
                                     min_phonon_energy_mev)          # (M, B)
    # 1/sqrt(freq) with invalid modes -> 0 (zeros their amplitude exactly)
    inv_sqrt_freq = np.zeros_like(frequencies)
    np.divide(1.0, np.sqrt(frequencies, where=valid_modes,
                           out=np.ones_like(frequencies)),
              out=inv_sqrt_freq, where=valid_modes)

    eig = eigvecs.reshape(len(indices), n_atoms_coh, 3, qpoints_num_bands)
    # q . conj(e):  (M, atoms, bands); one path-find for the whole block
    q_dot_e = np.einsum("dc,dacb->dab", q_cart_block, np.conj(eig),
                        optimize=True)
    atom_amplitudes = (
        coherent_atom_prefactors[None, :, None]
        * debye_waller_block[:, :, None]
        * phase_block[:, :, None]
        * q_dot_e
        * inv_sqrt_freq[:, None, :]
    )                                                                # (M,A,B)

    if coherent_partition_mode == "exact-total":
        summed = atom_amplitudes.sum(axis=1)                         # (M, B)
        total_w = np.abs(summed) ** 2
        diagonal_w = (np.abs(atom_amplitudes) ** 2).sum(axis=1)
        interference_w = total_w - diagonal_w
    else:
        group_amplitudes = np.stack(
            [atom_amplitudes[:, group_indices, :].sum(axis=1)
             for group_indices in coherent_group_site_indices],
            axis=1,
        )                                                            # (M,G,B)
        total_w, diagonal_w, interference_w = (
            principal_share_coherent_partition(
                group_amplitudes, principal_group_index, frequencies,
            )
        )

    # Bose(+1) on valid modes only (invalid stay 0): evaluating the full
    # grid would divide by zero at the freq=0 Goldstone modes — a spurious
    # warning under default numpy, a hard error under seterr(divide="raise").
    bose_plus_one = np.zeros_like(frequencies)
    exponent = np.clip(
        frequencies[valid_modes] * THzToEv / (_BK_EV_PER_K * temperature),
        0.0, 700.0)
    bose_plus_one[valid_modes] = 1.0 / (-np.expm1(-exponent))

    energy_mev = frequencies * THzToEv * 1000.0
    direction_ok = q_mags_block >= 1e-12                            # (M,)

    # Energy loss deposits the n+1 (emission) lines at +E; the optional gain
    # side deposits the n (absorption) lines of the same structure factors at -E.
    sides = [(energy_mev, bose_plus_one, state["e_edges_mev"], state["e_bin_widths_mev"])]
    if state.get("emit_gain_side", False):
        bose_n = np.zeros_like(frequencies)
        bose_n[valid_modes] = 1.0 / np.expm1(exponent)
        sides.append((-energy_mev, bose_n, state["e_gain_edges_mev"],
                      state["e_gain_bin_widths_mev"]))
    stack = []
    for energies, occupancy, edges, widths in sides:
        bins = np.searchsorted(edges, energies, side="right").astype(np.intp) - 1
        bins[energies == edges[-1]] = len(widths) - 1
        good = (valid_modes & direction_ok[:, None]
                & (energies >= edges[0]) & (energies <= edges[-1]))
        rows = np.broadcast_to(block_q_bins[:, None], energies.shape)[good]
        cols = bins[good]
        density = (1.0 / n_dirs) / widths[cols]
        for weight in (total_w, diagonal_w, interference_w):
            acc = np.zeros((state["num_q"], len(widths)), dtype=float)
            line_weights = weight * occupancy * creation_prefactor_scale
            np.add.at(acc, (rows, cols), line_weights[good] * density)
            stack.append(acc)
    return np.stack(stack, axis=0)


def accumulate_incoherent_shell_block(shell_indices: np.ndarray) -> np.ndarray:
    """Accumulate the exact incoherent one-phonon self term over powder shells."""
    state = WORKER_STATE
    sqe_incoherent = np.zeros((state["num_q"], state["num_e"]), dtype=float)

    directions = state["directions"]
    q_grid = state["q_grid_ang_inv"]
    thermal_mats = state["thermal_mats"]
    physical_q_prefactors = state["incoherent_prefactors"]
    mesh_mode_energies_mev = state["mesh_mode_energies_mev"]
    mesh_mode_bose_prefactors = state["mesh_mode_bose_prefactors"]
    mesh_mode_eigvecs = state["mesh_mode_eigvecs"]
    hist_valid = state["hist_valid_indices"]
    hist_bins = state["hist_bin_indices"]
    hist_inv_widths = state["hist_inv_bin_widths"]

    # Energy-gain (annihilation) deposition, gated and byte-isolated from loss.
    emit_gain = state.get("emit_gain_side", False)
    if emit_gain:
        mesh_mode_absorption_prefactors = state["mesh_mode_absorption_prefactors"]
        e_gain_grid_mev = state["e_gain_grid_mev"]
        hist_gain_valid = state["hist_gain_valid_indices"]
        hist_gain_bins = state["hist_gain_bin_indices"]
        hist_gain_inv_widths = state["hist_gain_inv_bin_widths"]
        sqe_incoherent_gain = np.zeros((state["num_q"], len(e_gain_grid_mev)),
                                       dtype=float)

    projected_u2 = np.einsum("di,aij,dj->da", directions, thermal_mats, directions)

    for q_bin in shell_indices:
        q_mag = q_grid[q_bin]
        if q_mag < 1e-12:
            continue

        debye_waller_sq = np.exp(-(q_mag**2) * projected_u2)
        orientation_tensors = np.einsum(
            "da,di,dj->aij",
            debye_waller_sq,
            directions,
            directions,
        ) / len(directions)

        mode_weights = np.zeros(len(mesh_mode_energies_mev), dtype=float)
        for atom_index, atom_prefactor in enumerate(physical_q_prefactors):
            weighted_tensor = (q_mag**2) * atom_prefactor * orientation_tensors[atom_index]
            mode_weights += np.einsum(
                "mi,ij,mj->m",
                np.conjugate(mesh_mode_eigvecs[:, atom_index, :]),
                weighted_tensor,
                mesh_mode_eigvecs[:, atom_index, :],
                optimize=True,
            ).real
        line_weights = mesh_mode_bose_prefactors * mode_weights
        if emit_gain:
            line_weights_gain = mesh_mode_absorption_prefactors * mode_weights

        if len(hist_bins) == 0:
            continue
        bincount_add(sqe_incoherent[q_bin], hist_bins, line_weights[hist_valid],
                     hist_inv_widths)
        if emit_gain and len(hist_gain_bins):
            bincount_add(sqe_incoherent_gain[q_bin], hist_gain_bins,
                         line_weights_gain[hist_gain_valid], hist_gain_inv_widths)

    if emit_gain:
        return np.stack((sqe_incoherent, sqe_incoherent_gain), axis=0)
    return sqe_incoherent


def accumulate_incoherent_multiphonon_direction_block(direction_indices: np.ndarray) -> np.ndarray:
    """Accumulate a direction block of the sigma_total multiphonon background."""
    state = WORKER_STATE
    emit_gain = state.get("emit_gain_side", False)
    directions = state["directions"][direction_indices]
    # The one-phonon term was computed separately. Store only n >= 2
    # so the contraction below can reshape the tables without copying.
    orders_c, gain_orders_c = precompute_directional_multiphonon_orders(
        directions,
        state["base_prefactors"],
        state["mesh_mode_energies_mev"],
        state["mesh_mode_emission_prefactors"],
        state["mesh_mode_absorption_prefactors"],
        state["mesh_mode_eigvecs"],
        state.get("mesh_mode_projection_components"),
        state["e_signed_grid_mev"],
        state["de_mev"],
        state["max_order"],
        state["positive_slice"],
        sigma0_emission_lookup=state["sigma0_emission_lookup"],
        sigma0_absorption_lookup=state["sigma0_absorption_lookup"],
        emit_gain_side=emit_gain,
        q2_max=float(np.max(state["q_grid_ang_inv"])) ** 2,
        row_threads=int(state.get("multiphonon_row_threads", 1)),
        convolution=state.get("multiphonon_convolution", "fft"),
        include_first=False,
    )
    sqe_multiphonon_approx = np.zeros((state["num_q"], state["num_e"]), dtype=float)
    sqe_multiphonon_gain = np.zeros_like(sqe_multiphonon_approx) if emit_gain else None

    q_grid = state["q_grid_ang_inv"]
    thermal_mats = state["thermal_mats"]
    projected_u2 = np.einsum("di,aij,dj->da", directions, thermal_mats, directions, optimize=True)
    sigma_total_scale = state["multiphonon_sigma_total_scale"]
    total_num_dirs = state["num_total_dirs"]
    # Order n >= 2 is weighted by Poisson(2W; n) = (2W)^n/n! e^{-2W}, with
    # 2W = Q^2 (u_hat . U . u_hat), times the unit-area shapes from the
    # precompute. This equals (Q^2)^n/n! e^{-Q^2 u^2} (u^2)^n, but the log
    # weight is <= 0, so nothing overflows at high Q.
    n_orders = orders_c.shape[2]
    order_numbers = np.arange(2, 2 + n_orders, dtype=float)
    log_factorials = np.array(
        [math.lgamma(int(n) + 1) for n in order_numbers], dtype=float
    )

    # A chunk of Q rows is deposited as one (rows x d*a*o) @ (d*a*o x e)
    # matrix product. Rows with q ~ 0 have zero row_scale.
    n_e_out = orders_c.shape[3]
    kernel_matrix = orders_c.reshape(-1, n_e_out)
    # The gain side reuses the same weights with the gain-window orders.
    gain_kernel_matrix = (
        gain_orders_c.reshape(-1, n_e_out)
        if gain_orders_c is not None
        else None
    )
    num_q_bins = len(q_grid)
    row_scale = np.where(q_grid >= 1.0e-12, 1.0 / total_num_dirs, 0.0)
    dao = kernel_matrix.shape[0]
    chunk_bins = max(1, 20_000_000 // max(1, dao))
    for q_start in range(0, num_q_bins, chunk_bins):
        q_stop = min(num_q_bins, q_start + chunk_bins)
        rows = slice(q_start, q_stop)
        q2 = q_grid[rows] ** 2                                   # (r,)
        two_w = q2[:, None, None] * projected_u2[None, :, :]     # (r,d,a)
        positive_2w = two_w > 0.0
        # Order window: orders whose Poisson weight is exactly 0.0 for every
        # row of the chunk are left out of the matmul, which changes no sum.
        # Per order, the log weight is largest at w = clamp(n, w_min, w_max).
        w_pos = two_w[positive_2w]
        if w_pos.size == 0:
            continue
        w_best = np.clip(order_numbers, float(w_pos.min()), float(w_pos.max()))
        keep = np.nonzero(
            order_numbers * np.log(w_best) - log_factorials - w_best
            >= -760.0)[0]
        if keep.size == 0:
            continue
        o_lo, o_hi = int(keep[0]), int(keep[-1])
        if o_lo == 0 and o_hi == n_orders - 1:
            osl = slice(None)
            k_mat = kernel_matrix
            k_gain = gain_kernel_matrix
        else:
            osl = slice(o_lo, o_hi + 1)
            k_mat = orders_c[:, :, osl, :].reshape(-1, n_e_out)
            k_gain = (gain_orders_c[:, :, osl, :].reshape(-1, n_e_out)
                      if gain_orders_c is not None else None)
        ln_2w = np.log(np.where(positive_2w, two_w, 1.0))
        log_term = (
            order_numbers[None, None, None, osl] * ln_2w[..., None]
            - log_factorials[None, None, None, osl]
            - two_w[..., None]
        )
        # Poisson log is bounded above by 0; no clip needed. Mask
        # stiff/zero-MSD pairs to zero (no multiphonon support, not a floor).
        term = np.where(positive_2w[..., None], np.exp(log_term), 0.0)
        term *= sigma_total_scale[None, None, :, None]
        term *= row_scale[rows][:, None, None, None]             # (r,d,a,o)
        n_rows = term.shape[0]
        contrib = term.reshape(n_rows, -1) @ k_mat
        sqe_multiphonon_approx[q_start:q_stop] += contrib
        if sqe_multiphonon_gain is not None:
            gain_contrib = term.reshape(n_rows, -1) @ k_gain
            sqe_multiphonon_gain[q_start:q_stop] += gain_contrib

    if sqe_multiphonon_gain is not None:
        return np.stack((sqe_multiphonon_approx, sqe_multiphonon_gain), axis=0)
    return sqe_multiphonon_approx
