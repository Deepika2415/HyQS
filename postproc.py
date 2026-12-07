"""Reference software QKD post-processing: sifting, parameter estimation,
Cascade error correction (4 passes, Martinez-Mateo style block sizes) and
Toeplitz-hashing privacy amplification via FFT. Measures CPU time and the
actual error-correction leakage f_EC = leak / (n h2(Q)).
This is a straightforward NumPy implementation, not an optimised one."""
import time
import numpy as np


def h2(x):
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def sift(n_raw, rng):
    a_bits = rng.integers(0, 2, n_raw, dtype=np.uint8)
    a_basis = rng.integers(0, 2, n_raw, dtype=np.uint8)
    b_basis = rng.integers(0, 2, n_raw, dtype=np.uint8)
    keep = a_basis == b_basis
    return a_bits[keep]


def cascade(a, b, q, rng, passes=4):
    """Returns corrected b and number of leaked parity bits."""
    n = len(a)
    b = b.copy()
    leak = 0
    k1 = max(4, int(0.73 / q))
    perms, blocks = [], []
    for p in range(passes):
        perm = np.arange(n) if p == 0 else rng.permutation(n)
        k = k1 * (2 ** p)
        perms.append((perm, k))
    pos_in = [np.empty(n, dtype=np.int64) for _ in range(passes)]
    for p, (perm, k) in enumerate(perms):
        pos_in[p][perm] = np.arange(n)

    def binary(p, blk):
        nonlocal leak
        perm, k = perms[p]
        lo, hi = blk * k, min((blk + 1) * k, n)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            idx = perm[lo:mid]
            leak += 1
            if (a[idx].sum() ^ b[idx].sum()) & 1:
                hi = mid
            else:
                lo = mid
        return perm[lo]

    for p, (perm, k) in enumerate(perms):
        nb = (n + k - 1) // k
        pa = np.add.reduceat(a[perm], np.arange(0, n, k)) & 1
        pb = np.add.reduceat(b[perm], np.arange(0, n, k)) & 1
        leak += nb
        stack = [(p, blk) for blk in np.nonzero(pa != pb)[0]]
        while stack:
            pp, blk = stack.pop()
            permp, kp = perms[pp]
            lo, hi = blk * kp, min((blk + 1) * kp, n)
            idx = permp[lo:hi]
            if not ((a[idx].sum() ^ b[idx].sum()) & 1):
                continue
            j = binary(pp, blk)
            b[j] ^= 1
            for q2 in range(p + 1):  # cascade back into earlier passes
                if q2 == pp:
                    continue
                stack.append((q2, pos_in[q2][j] // perms[q2][1]))
    return b, leak


def toeplitz_pa(key, m, rng):
    n = len(key)
    seed = rng.integers(0, 2, n + m - 1).astype(np.float64)
    L = 1 << int(np.ceil(np.log2(n + m)))
    conv = np.fft.irfft(np.fft.rfft(seed, L) * np.fft.rfft(key[::-1].astype(np.float64), L), L)
    out = np.rint(conv[n - 1:n - 1 + m]).astype(np.int64) & 1
    return out.astype(np.uint8)


def run_block(n_sifted, q, seed=0, pe_frac=0.1):
    rng = np.random.default_rng(seed)
    t = {}
    t0 = time.process_time()
    a = sift(2 * n_sifted, rng)[:n_sifted]
    err = (rng.random(len(a)) < q).astype(np.uint8)
    b = a ^ err
    t['sift'] = time.process_time() - t0
    t0 = time.process_time()
    n_pe = int(pe_frac * len(a))
    idx = rng.choice(len(a), n_pe, replace=False)
    q_est = (a[idx] != b[idx]).mean()
    mask = np.ones(len(a), bool); mask[idx] = False
    a, b = a[mask], b[mask]
    t['pe'] = time.process_time() - t0
    t0 = time.process_time()
    b2, leak = cascade(a, b, max(q_est, 1e-3), rng)
    t['ec'] = time.process_time() - t0
    residual = int((a != b2).sum())
    n = len(a)
    m = max(0, int(n * (1 - h2(min(q_est, 0.5) + 1e-9)) - leak - 100))
    t0 = time.process_time()
    k_a = toeplitz_pa(a, m, np.random.default_rng(seed + 1)) if m > 0 else np.array([])
    t['pa'] = time.process_time() - t0
    return dict(n=n, q=q, q_est=float(q_est), leak=int(leak), f_ec=leak / (n * h2(q)), residual_errors=residual,
                final_bits=m, times=t, total=sum(t.values()))


if __name__ == '__main__':
    import json, sys
    out = []
    for n in (2 ** 16, 2 ** 18, 2 ** 20):
        for q in (0.02, 0.04):
            r = run_block(n, q, seed=n % 97 + int(q * 1000))
            out.append(r)
            print(n, q, round(r['f_ec'], 3), r['residual_errors'], {k: round(v, 3) for k, v in r['times'].items()}, flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'postproc.json', 'w'), indent=1)
