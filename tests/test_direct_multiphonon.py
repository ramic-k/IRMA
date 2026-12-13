"""Card 6h direct orders compared with full, uncropped signed convolutions."""
import numpy as np
import pytest

from irma.core.noncubic_workers import (
    _DirectConvolver, exact_multiphonon_orders, precompute_directional_multiphonon_orders,
)


def _orders(seed, spacing, horizon):
    result = np.zeros((horizon, len(seed)))
    result[0] = seed

    def collect(order, start, values):
        assert 0 <= start < start + len(values) <= len(seed)
        result[order - 1, start:start + len(values)] = values

    exact_multiphonon_orders(seed, spacing, horizon, collect)
    return result


def _reference(seed, spacing, horizon):
    """Only slice for output. Feed the whole preceding order into the next."""
    zero = len(seed) // 2
    previous = seed
    rows = [seed]
    for n in range(2, horizon + 1):
        previous = np.convolve(previous, seed * spacing)
        start = (n - 1) * zero
        rows.append(previous[start:start + len(seed)])
    return np.array(rows)


@pytest.mark.parametrize("position", [0, 1, 2, 3, 4])
def test_one_sided_seed_keeps_the_last_order_inside_the_window(position):
    seed = np.zeros(5)
    seed[position] = 1.0
    for horizon in (1, 2, 3, 4, 9):
        np.testing.assert_array_equal(_orders(seed, 1.0, horizon), _reference(seed, 1.0, horizon))


def test_mass_can_leave_and_return():
    # Two jumps of +2 followed by -2 contribute 1/8 in the last bin.
    seed = np.array([0.5, 0.0, 0.0, 0.0, 0.5])
    got = _orders(seed, 1.0, 3)
    assert got[2, -1] == pytest.approx(3 / 8)
    np.testing.assert_allclose(got, _reference(seed, 1.0, 3), rtol=1e-14, atol=0)


def test_direct_orders_match_signed_reference_including_rare_tails():
    # Long enough to switch to matrix multiplication. The spacing differs
    # from unity, the support is asymmetric and there are structural zeros.
    seed = np.zeros(2601)
    seed[1000:1441:2] = np.geomspace(1e-20, 1.0, 221)
    spacing = 0.37
    seed /= spacing * seed.sum()
    reference = _reference(seed, spacing, 12)
    got = _orders(seed, spacing, 12)
    assert np.any((reference > 0) & (reference < 1e-100))
    np.testing.assert_allclose(got, reference, rtol=2e-13, atol=0)


def test_packing_handles_partial_blocks_and_shrinking_support(monkeypatch):
    rng = np.random.default_rng(113)
    seed = rng.random(601)
    seed[::7] = 0
    convolve = _DirectConvolver(seed)
    for length in (3600, 6100, 2401, 2400, 2399, 3):
        previous = rng.random(length)
        np.testing.assert_allclose(convolve(previous), np.convolve(previous, seed),
                                   rtol=5e-14, atol=0)
    assert convolve.coefficients is not None
    monkeypatch.setattr(_DirectConvolver, "_WORK_BYTES", 1024)
    small = _DirectConvolver(seed)
    previous = rng.random(3000)
    np.testing.assert_array_equal(small(previous), np.convolve(previous, seed))
    assert small.coefficients is None


def test_nonnegative_dot_products_keep_tiny_values_and_zero_gaps():
    # With one large peak elsewhere, these positive products are hundreds
    # of orders below it. An absolute error tolerance would hide their loss.
    seed = np.zeros(301)
    seed[[0, 30, 300]] = [1e-145, 0.25, 0.75]
    previous = np.zeros(3841)
    previous[[0, 1730, -1]] = [1e-145, 1.0, 0.25]
    got = _DirectConvolver(seed)(previous)
    assert got[0] > 0
    np.testing.assert_allclose(got, np.convolve(previous, seed), rtol=5e-15, atol=0)


def test_tiled_orders_can_read_the_preceding_buffer_and_shrink_again(monkeypatch):
    # Restrict packing to a few blocks. The first product fits, then the
    # next order grows beyond that buffer. Its tail still needs the first.
    rng = np.random.default_rng(627)
    seed = rng.random(601)
    seed /= seed.sum()
    monkeypatch.setattr(_DirectConvolver, "_WORK_BYTES", 960_000)
    convolve = _DirectConvolver(seed)
    initial = rng.random(2600)
    result = convolve(initial)
    assert convolve.capacity * convolve._BLOCK >= len(result)
    expected = np.convolve(initial, seed)
    for _ in range(7):
        result = convolve(result)
        expected = np.convolve(expected, seed)
        np.testing.assert_allclose(result, expected, rtol=5e-14, atol=0)
    assert len(result) > 2 * convolve.capacity * convolve._BLOCK
    np.testing.assert_allclose(convolve(initial), np.convolve(initial, seed), rtol=5e-14, atol=0)


@pytest.mark.parametrize("method", ["fft", "direct"])
def test_contiguous_deposition_tables_match_full_gain_and_loss(method):
    zero = 1250
    grid = np.arange(-zero, zero + 1, dtype=float)
    bins = np.arange(1, 301)
    ones = np.ones(len(bins))
    directions = np.eye(3)
    vectors = np.random.default_rng(123).random((len(bins), 1, 3))

    def run(threads, include_first=True):
        return precompute_directional_multiphonon_orders(
            directions, np.ones(1), bins, ones, 0.2 * ones, vectors, None,
            grid, 1.0, 9, slice(zero, len(grid)), (bins - 1, zero + bins, ones),
            (bins - 1, zero - bins, ones), emit_gain_side=True,
            row_threads=threads, convolution=method, include_first=include_first)

    loss, gain = run(1)
    packed_loss, packed_gain = run(3, include_first=False)
    for full, packed in ((loss, packed_loss), (gain, packed_gain)):
        assert packed.flags.c_contiguous
        np.testing.assert_array_equal(full[:, :, 1:], packed)
    if method == "fft":
        return  # FFT crops each intermediate order. Only direct matches the full reference.
    for i in range(len(directions)):
        signed = np.r_[gain[i, 0, 0, :-1], loss[i, 0, 0]]
        ref = _reference(signed, 1.0, 9)
        np.testing.assert_allclose(loss[i, 0], ref[:, zero:], rtol=2e-13, atol=0)
        np.testing.assert_allclose(gain[i, 0], ref[:, :zero + 1], rtol=2e-13, atol=0)
