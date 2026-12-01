"""
simplex.py -- checks the results on the simplex X = (V, J - 1): it is simple, real, undirected,
without loops and completely positive, regular of valence N - 1 (section 2), it has
Laplacian N - J and Kirchhoff number N^(N-2) (section 8), and a rank one projection p of
a block M_n satisfies p (J-1)(p) p = (n-1) p, so p is not independent for n >= 2 (section 9).
It also checks the complement statement of section 2: for d simple, real and without loops,
J - 1 - d is simple, real and without loops, with random such d constructed via the isomorphism
(M_N(C), o, #) = C(V) x C(V)^op, while for the nonreal d = (J-1) + 1 o y o (J-1) over M_2, which
is simple and without loops, the complement is o-nilpotent. Results are written to simplex.log.
"""
import numpy as np
from qspace import QSpace, Logger, close, to_tensor, from_tensor

log = Logger("simplex.log")

for blocks in [[1, 1, 1], [2], [3], [2, 1], [2, 1, 1], [2, 2], [3, 1], [3, 2, 1]]:
    qs = QSpace(blocks)
    N, I, S, one = qs.N, qs.identity(), qs.simplex(), qs.one()
    log(f"=== V with blocks {blocks}, N = {N}")
    log(f"  S.S = S {close(qs.schur_fast(S, S), S)}, S# = S {close(qs.sharp(S), S)}, "
        f"S* = S {close(qs.adjoint(S), S)}, S.1 = 0 {close(qs.schur_fast(S, I), 0 * I)}")
    log(f"  degree = (N-1)1 : {close(qs.degree(S), (N - 1) * one)}")
    # complete positivity, via the Choi matrices of the block maps M_{n_r} -> M_{n_s}
    ok = True
    for r, nr in enumerate(blocks):
        for s, ns in enumerate(blocks):
            C = np.zeros((nr * ns, nr * ns), dtype=complex)
            for a in range(nr):
                for b in range(nr):
                    e = np.zeros(N, dtype=complex)
                    e[qs.pos[(r, a, b)]] = 1
                    E = np.zeros((nr, nr))
                    E[a, b] = 1
                    C += np.kron(E, qs.to_blocks(S @ e)[s])
            if np.min(np.linalg.eigvalsh((C + C.conj().T) / 2)) < -1e-9:
                ok = False
    log(f"  completely positive : {ok}")
    L = qs.laplacian(S)
    log(f"  Laplacian = N - J : {close(L, N * I - qs.J())}")
    ev = np.sort(np.linalg.eigvals(L).real)
    tau = np.prod(ev[1:]) / N
    log(f"  Kirchhoff number = {round(tau)}, N^(N-2) = {N ** (N - 2)}, equal {abs(tau - N ** (N - 2)) < 1e-6 * N ** (N - 2)}")



rng = np.random.default_rng(7)
log("=== complements: the isomorphism (M_N(C), o, #) = C(V) x C(V)^op, and simple real loopless d")
for blocks in [[2], [3], [2, 1], [2, 2]]:
    qs = QSpace(blocks)
    I, S = qs.identity(), qs.simplex()
    A, B = rng.normal(size=(qs.N, qs.N)) + 1j * rng.normal(size=(qs.N, qs.N)), \
        rng.normal(size=(qs.N, qs.N)) + 1j * rng.normal(size=(qs.N, qs.N))
    TA, TB, TAB = to_tensor(qs, A), to_tensor(qs, B), to_tensor(qs, qs.schur_fast(A, B))
    iso = all(close(TA[k] @ TB[k], TAB[k]) for k in TA) and \
        all(close(to_tensor(qs, qs.sharp(A))[k], TA[k].conj().T) for k in TA)
    # a random projection below the complement of the projection T(1), block by block
    T1 = to_tensor(qs, I)
    P = {}
    for k, M in T1.items():
        D = M.shape[0]
        Q = np.eye(D) - M
        X = Q @ (rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))) @ Q
        H = (X + X.conj().T) / 2
        w, v = np.linalg.eigh(H)
        v = v[:, np.abs(w) > 1e-9]
        w = w[np.abs(w) > 1e-9]
        cols = v[:, w > 0]
        P[k] = cols @ cols.conj().T
    d = from_tensor(qs, P)
    simple = close(qs.schur_fast(d, d), d) and close(qs.sharp(d), d) and close(qs.schur_fast(d, I), 0 * I)
    c = S - d
    comp = close(qs.schur_fast(c, c), c) and close(qs.sharp(c), c) and close(qs.schur_fast(c, I), 0 * I)
    log(f"  blocks {blocks}: isomorphism for o and # {iso}, random d simple, real, without loops "
        f"{simple}, also 1 o d = 0 {close(qs.schur_fast(I, d), 0 * I)}, complement simple, real, "
        f"without loops {comp}")
qs = QSpace([2])
I, S = qs.identity(), qs.simplex()
y = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
d = S + qs.schur_fast(qs.schur_fast(I, y), S)
c = S - d
log(f"  M_2, d = (J-1) + 1 o y o (J-1), y random: d o d = d {close(qs.schur_fast(d, d), d)}, d o 1 = 0 "
    f"{close(qs.schur_fast(d, I), 0 * I)}, d real {close(qs.sharp(d), d)}, 1 o d = 0 "
    f"{close(qs.schur_fast(I, d), 0 * I)}, complement c o c = c {close(qs.schur_fast(c, c), c)}, "
    f"c o c = 0 {close(qs.schur_fast(c, c), 0 * I)}")

for n in [2, 3, 4]:
    qs = QSpace([n])
    p = np.zeros((n, n), dtype=complex)
    p[0, 0] = 1
    pv = qs.to_vec([p])
    val = qs.product(qs.product(pv, qs.simplex() @ pv), pv)
    log(f"=== M_{n}: p (J-1)(p) p = {qs.to_blocks(val)[0][0, 0].real:g} p, for p = e_11 (expected n-1 = {n - 1})")
log.save()
