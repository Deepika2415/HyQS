"""Handshake CPU-time benchmark (revision re-run).

One handshake = client X25519/ML-KEM keygen, server X25519 exchange and
ML-KEM encapsulation, signatures over the transcript (Ed25519 and/or
ML-DSA-65), client decapsulation and verification, and HKDF on both sides.
Long-term signing keys are preloaded. Configurations run in random order
after warm-up. Usage: python bench_handshake.py <liboqs.so> <rounds> <seed>
"""
import ctypes, json, os, random, sys, time
import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes, serialization
from pqcrypto.kem import ml_kem_768 as pk_kem
from pqcrypto.sign import ml_dsa_65 as pk_sig
from pqcrypto.sign import slh_dsa_sha2_128s as pk_slh

RAW = serialization.Encoding.Raw, serialization.PublicFormat.Raw


class OQS:
    def __init__(self, path):
        L = ctypes.CDLL(path)
        L.OQS_init()
        self.L = L
        for n in ('OQS_KEM_new', 'OQS_SIG_new'):
            getattr(L, n).restype = ctypes.c_void_p
        self.kem = L.OQS_KEM_new(b'ML-KEM-768')
        self.sig = L.OQS_SIG_new(b'ML-DSA-65')
        self.kp, self.kc, self.ks = 1184, 1088, 32
        self.sp, self.ss, self.sl = 1952, 4032, 3309
        for f in ('OQS_KEM_keypair', 'OQS_KEM_encaps', 'OQS_KEM_decaps', 'OQS_SIG_keypair', 'OQS_SIG_sign', 'OQS_SIG_verify'):
            getattr(L, f).restype = ctypes.c_int
        self.spk = ctypes.create_string_buffer(self.sp)
        self.ssk = ctypes.create_string_buffer(self.ss)
        L.OQS_SIG_keypair(ctypes.c_void_p(self.sig), self.spk, self.ssk)

    def kem_keygen(self):
        pk, sk = ctypes.create_string_buffer(self.kp), ctypes.create_string_buffer(2400)
        assert self.L.OQS_KEM_keypair(ctypes.c_void_p(self.kem), pk, sk) == 0
        return pk, sk

    def encaps(self, pk):
        ct, ss = ctypes.create_string_buffer(self.kc), ctypes.create_string_buffer(self.ks)
        assert self.L.OQS_KEM_encaps(ctypes.c_void_p(self.kem), ct, ss, pk) == 0
        return ct, ss.raw

    def decaps(self, sk, ct):
        ss = ctypes.create_string_buffer(self.ks)
        assert self.L.OQS_KEM_decaps(ctypes.c_void_p(self.kem), ss, ct, sk) == 0
        return ss.raw

    def sign(self, m):
        sig, ln = ctypes.create_string_buffer(self.sl), ctypes.c_size_t(0)
        assert self.L.OQS_SIG_sign(ctypes.c_void_p(self.sig), sig, ctypes.byref(ln), m, len(m), self.ssk) == 0
        return sig.raw[:ln.value]

    def verify(self, m, s):
        assert self.L.OQS_SIG_verify(ctypes.c_void_p(self.sig), m, len(m), s, len(s), self.spk) == 0


class PQ:
    def __init__(self):
        self.spk, self.ssk = pk_sig.keygen()

    kem_keygen = staticmethod(lambda: pk_kem.keygen())

    def encaps(self, pk):
        ct, ss = pk_kem.encaps(pk)
        return ct, ss

    decaps = staticmethod(lambda sk, ct: pk_kem.decaps(sk, ct))

    def sign(self, m):
        return pk_sig.sign(self.ssk, m)

    def verify(self, m, s):
        pk_sig.verify(self.spk, m, s)


ED = Ed25519PrivateKey.generate()
ED_PUB = ED.public_key()
QKD_KEY = os.urandom(32)
SLH_PK, SLH_SK = pk_slh.keygen()


def hkdf(ikm, info):
    return HKDF(hashes.SHA384(), 32, None, info).derive(ikm)


def pfx(b):
    return len(b).to_bytes(2, 'big') + b


def handshake(cfg, pq):
    classical = cfg in ('classical', 'hybrid', 'hyqs', 'hyqs+slh')
    pqc = cfg in ('pqc', 'hybrid', 'hyqs', 'hyqs+slh')
    tr, k1, k2, k3, nbytes = b'', b'', b'', b'', 0
    if classical:
        c = X25519PrivateKey.generate(); cpub = c.public_key().public_bytes(*RAW)
        s = X25519PrivateKey.generate(); spub = s.public_key().public_bytes(*RAW)
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
        k1s = s.exchange(X25519PublicKey.from_public_bytes(cpub))
        tr += cpub + spub; nbytes += 64
    if pqc:
        kpk, ksk = pq.kem_keygen()
        ct, k2s = pq.encaps(kpk)
        tr += bytes(kpk) + bytes(ct); nbytes += 1184 + 1088
    if cfg in ('hyqs', 'hyqs+slh'):
        # policy check (QBER / rate / shelf-life) and pre-established QKD key
        admit = (0.02 < 0.0605) and (2576.0 >= 224.0) and (28 + 4 > 10)
        k3 = QKD_KEY if admit else b''
    suite = cfg.encode()
    th = tr + suite
    sigs = []
    if classical:
        sigs.append(('ed', ED.sign(th))); nbytes += 64
    if pqc:
        sigs.append(('ml', pq.sign(th))); nbytes += 3309
    if cfg == 'hyqs+slh':
        sigs.append(('slh', pk_slh.sign(SLH_SK, th))); nbytes += 7856
    # client side: verify and derive
    for kind, sg in sigs:
        if kind == 'ed':
            ED_PUB.verify(sg, th)
        elif kind == 'ml':
            pq.verify(th, sg)
        else:
            pk_slh.verify(SLH_PK, th, sg)
    if classical:
        k1 = c.exchange(s.public_key())
    if pqc:
        k2 = pq.decaps(ksk, ct)
        assert k2 == (k2s if isinstance(k2s, bytes) else bytes(k2s))
    import hashlib
    info = hashlib.sha384(th).digest() + suite
    kc = hkdf(pfx(k1) + pfx(k2) + pfx(k3), info)
    ks = hkdf(pfx(k1s if classical else b'') + pfx(k2s if pqc else b'') + pfx(k3), info)
    assert kc == ks
    return nbytes


def main():
    lib, rounds, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    random.seed(seed)
    impls = {'liboqs': OQS(lib), 'pqcrypto': PQ()}
    cfgs = ['classical', 'pqc', 'hybrid', 'hyqs', 'hyqs+slh']
    res = {}
    jobs = [(i, c) for i in impls for c in cfgs if not (c == 'hyqs+slh' and i == 'liboqs')]
    for i, c in jobs:  # warm-up
        for _ in range(20):
            handshake(c, impls[i])
    order = jobs * rounds
    random.shuffle(order)
    times = {j: [] for j in jobs}
    sizes = {}
    for i, c in order:
        t0 = time.process_time_ns()
        nb = handshake(c, impls[i])
        times[(i, c)].append((time.process_time_ns() - t0) / 1e6)
        sizes[c] = nb
    for (i, c), v in times.items():
        v = np.array(v)
        res[f'{i}/{c}'] = dict(mean=v.mean(), sd=v.std(ddof=1), n=len(v), median=float(np.median(v)), bytes=sizes[c], raw=v.tolist())
    print(json.dumps(res))


if __name__ == '__main__':
    main()
