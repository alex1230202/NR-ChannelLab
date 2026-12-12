"""SISO normal-CP PUSCH subset. Symbol and subcarrier indices start at zero."""
from functools import lru_cache
import numpy as np
from scipy.special import j0
from scipy.linalg import solve

N, L, K = 128, 14, 72
FS = 15000 * N
CP = np.array(([10] + [9] * 6) * 2)
TIME = (np.cumsum(N + CP) - N / 2) / FS
F = np.arange(-36, 36)
DELAY = np.array([0, 1, 3, 7])
POWER = 10. ** (np.array([0., -3., -7., -12.]) / 10)
POWER /= POWER.sum()
BASIS = np.exp(-2j * np.pi * DELAY[:, None] * F / N)
POSITIONS = {1: [2], 2: [2, 11], 4: [2, 5, 8, 11]}


def gold(init, length):
    """TS 38.211 §5.2.1, output starts at Nc=1600."""
    x, y = 1, init
    out = []
    for n in range(1600 + length):
        if n >= 1600:
            out.append((x ^ y) & 1)
        x = (x >> 1) | (((x ^ (x >> 3)) & 1) << 30)
        y = (y >> 1) | (((y & 15).bit_count() & 1) << 30)
    return np.array(out)


@lru_cache(None)
def dmrs(symbol, slot=0, nid=42):
    # Port 0, lambda=0, n_SCID=0, no transform precoding, allocation starts at CRB 0.
    init = ((1 << 17) * (14 * slot + symbol + 1) * (2 * nid + 1) + 2 * nid) % (1 << 31)
    b = 1 - 2 * gold(init, K)
    return (b[::2] + 1j * b[1::2]) / np.sqrt(2)


def masks(count):
    pilot = np.zeros((L, K), bool)
    pilot[POSITIONS[count], ::2] = True
    data = np.ones_like(pilot)
    data[POSITIONS[count], :] = False  # mute unused comb
    return pilot, data


def qam(bits):
    signs = 1 - 2 * bits.astype(int)
    return ((signs[..., 0] + 1j * signs[..., 1]) * 2
            - signs[..., 0] * signs[..., 2] - 1j * signs[..., 1] * signs[..., 3]) / np.sqrt(10)


def demap(x):
    return np.stack([x.real < 0, x.imag < 0, abs(x.real) > 2/np.sqrt(10),
                     abs(x.imag) > 2/np.sqrt(10)], axis=-1)


def grid(bits, count):
    x = qam(bits)
    for l in POSITIONS[count]:
        x[:, l, ::2] = dmrs(l)
        x[:, l, 1::2] = 0
    return x


def time_cov(kmh):
    fd = kmh / 3.6 * 3.5e9 / 299792458
    return j0(2 * np.pi * fd * (TIME[:, None] - TIME))


def inputs(seed, kmh):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (L, K, 4), dtype=np.uint8)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    eig, u = np.linalg.eigh(time_cov(kmh))
    root = (u * np.sqrt(eig.clip(0))) @ u.T
    taps = (root @ cn((L, len(DELAY)))) * np.sqrt(POWER)
    return bits, taps, cn((L, K))


def waveform(x, taps):
    """Independent time-domain signal path with symbol-wise constant tap gains."""
    bins = np.zeros((*x.shape[:2], N), complex)
    bins[:, :, F] = x
    tx = np.fft.ifft(bins, norm='ortho')
    rx = np.empty_like(tx)
    for l, cp in enumerate(CP):
        padded = np.concatenate((tx[:, l, -cp:], tx[:, l]), axis=1)
        rx[:, l] = sum(taps[:, l, i, None] * padded[:, cp-d:cp-d+N]
                       for i, d in enumerate(DELAY))
    return np.fft.fft(rx, norm='ortho')[:, :, F]


def interpolate(ls, count):
    def weights(n, idx):
        return np.array([np.interp(np.arange(n), idx, row) for row in np.eye(len(idx))]).T
    freq = weights(K, np.arange(0, K, 2))
    time = weights(L, POSITIONS[count])
    return time @ ls.reshape(-1, count, K//2) @ freq.T


def frequency_cov(broad=False):
    if broad:
        # Uniform power across all integer delays strictly shorter than shortest CP.
        u = np.exp(-2j*np.pi*np.arange(CP.min())[:,None]*F/N)
        return u.T @ u.conj() / len(u)
    return (BASIS.T * POWER) @ BASIS.conj()


def wiener(count, prior_kmh, variance, broad=False):
    """Full two-dimensional Wiener filter. Return W and model posterior variance."""
    pilot, _ = masks(count)
    idx = np.flatnonzero(pilot)
    rt = time_cov(prior_kmh)
    rf = frequency_cov(broad)
    l, k = np.where(pilot)
    cross = (rt[:, None, l] * rf[None, :, k]).reshape(L*K, -1)
    gram = cross[idx] + variance * np.eye(len(idx))
    w = solve(gram, cross.conj().T, assume_a='pos').conj().T
    post = 1 - (w * cross.conj()).sum(1).real
    return w, post.reshape(L, K)


def quant(x, width, frac):
    return np.clip(np.rint(x * 2**frac), -2**(width-1), 2**(width-1)-1).astype(np.int64)


def fixed(ls, w, width):
    """Signed IQ MAC. Full-width accumulation, round to nearest, ties to even."""
    def pair(x, frac):
        return quant(x.real, width, frac), quant(x.imag, width, frac)
    fa, fb = width-3, width-1
    a, b = pair(ls, fa)
    c, d = pair(np.ascontiguousarray(w.T), fb)

    def output(acc):
        # All supported accumulators fit exactly into float64 before final rounding.
        return quant(acc / 2**(fa+fb), width, fa) / 2**fa
    return output(a @ c - b @ d) + 1j * output(a @ d + b @ c)


def select_prior(ls, count, variance, broad=False):
    """Gaussian negative log likelihood on pilots only, no data or true speed."""
    candidates = [0] if count == 1 else [0, 60, 150, 250, 400]
    pilot, data = masks(count)
    rf = frequency_cov(broad)
    scores, filters = [], []
    for prior in candidates:
        rt = time_cov(prior)[np.ix_(POSITIONS[count], POSITIONS[count])]
        cov = np.kron(rt, rf[::2, ::2]) + variance * np.eye(pilot.sum())
        lower = np.linalg.cholesky(cov)
        white = solve(lower, ls.T, lower=True, assume_a='lower triangular')
        scores.append((abs(white)**2).sum(0) + 2*np.log(lower.diagonal().real).sum())
        filters.append(wiener(count, prior, variance, broad)[0][data.ravel()])
    best = np.argmin(scores, axis=0)
    out = np.empty((len(ls), data.sum()), complex)
    for i, filt in enumerate(filters):
        mask = best == i
        out[mask] = ls[mask] @ filt.T
    return out, np.array(candidates)[best]
