# HyQS – revision experiments (Paper ID 360)

This folder reproduces every number, table and figure added in the revised
manuscript *Layered Defence Against Quantum Threats: Combining Classical,
Post-Quantum and Quantum Key Distribution Layers*. All randomness uses fixed seeds.

The original script `hyqs_experiments.py` (Fig. 1, the intercept-resend BB84 simulation,
the PLOB and Mosca numbers, and run 1 of the benchmark) belongs in this folder as well.

## Files

| File | Purpose |
|---|---|
| `hyqs_revision_experiments.py` | Main driver; one section per analysis (see below) |
| `qkd_model.py` | Decoy-state BB84 key rate (vacuum + weak decoy), approximate finite-key correction, no-decoy GLLP (PNS) rate |
| `policy_sim.py` | Discrete-event simulation of the five admission policies on one QKD link |
| `bench_handshake.py` | Handshake CPU-time benchmark (liboqs via ctypes, pqcrypto, cryptography) |
| `postproc.py` | Sifting, parameter estimation, Cascade and Toeplitz-hash privacy amplification (NumPy) |
| `gen_tex.py` | Turns `out/results_*.json` into LaTeX macros and table rows used by the manuscript |
| `out/` | Raw results: per-handshake timings (`bench_session*.json`), all aggregated results (`results_*.json`) and figures |

## Sections of `hyqs_revision_experiments.py`

| Section | Manuscript (14-page version) |
|---|---|
| `failure` | Sect. 5.3, Eqs. (6)–(9), Fig. 2, Monte-Carlo check |
| `auth` | Table 3 |
| `qkd` | Sect. 5.4, Fig. 3, thresholds and maximum distances |
| `policy` | Sect. 6.3, Tables 5–6, Fig. 4, reserve sweep (≈10 min) |
| `network` | Sect. 6.5, network and radio cost |
| `bench` | Table 7 (summarises `out/bench_session*.json`) |
| `postproc` | Sect. 6.5, QKD post-processing |

## How to reproduce

```bash
pip install numpy scipy matplotlib cryptography pqcrypto==1.0.0
# liboqs 0.16.0, Release build, shared library
git clone --depth 1 --branch 0.16.0 https://github.com/open-quantum-safe/liboqs.git
cmake -S liboqs -B liboqs/b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DOQS_BUILD_ONLY_LIB=ON \
      -DOQS_MINIMAL_BUILD="KEM_ml_kem_768;SIG_ml_dsa_65"
cmake --build liboqs/b -j
# three independent benchmark sessions, 300 rounds each
for s in 1 2 3; do python bench_handshake.py liboqs/b/lib/liboqs.so 300 $s > out/bench_session$s.json; done
python hyqs_revision_experiments.py failure auth qkd network
python hyqs_revision_experiments.py policy
python hyqs_revision_experiments.py bench postproc
python gen_tex.py out ../paper/gen      # regenerate the numbers used in the LaTeX source
```

## Environment used for the reported runs

Intel(R) Xeon(R) Processor @ 2.10 GHz (cloud VM), Python 3.13, NumPy 2.5, SciPy 1.18,
cryptography 50.0.1, pqcrypto 1.0.0, liboqs 0.16.0 (release tag). Run 1 in the paper
(Python 3.12.3, cryptography 46.0.6, liboqs commit be7ecb9) was produced by
`hyqs_experiments.py`.

## Statistics

CPU times: mean with a two-sided 95 % Student-t interval over individual handshakes
(n = 900 = 3 sessions × 300), plus median, 95th percentile and between-session
coefficient of variation. Policy results: mean and 95 % t-interval over 10
independent 12-hour runs (seeds 1–10 for QBER traces, 1001–1010 for sessions).

## Scope

The QKD, policy and failure results are model outputs. The finite-key correction
is an approximation for comparison, not a tight composable proof. Energy and
802.15.4 airtime are calculated from frame counts, not measured.
