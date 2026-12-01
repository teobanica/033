"""
planar.py -- checks the planar algebra facts on 2-boxes from section 3. The cap psi.mu and
the cup mu^*.eta satisfy the snake relation, the 180 degree rotation rho(A) satisfies
psi(rho(A)(x) y) = psi(x A(y)), rho(A) = (A^*)^# = (A^#)^*, and A^# = rho(A)^*. Also
J = eta.eta^*, J^2 = NJ, the Jones projection J/N is the orthogonal projection onto C1,
mu.mu^* = 1, and the Temperley-Lieb span{1,J} is stable under the 4 basic operations.
Results are written to planar.log.
"""
import numpy as np
from qspace import QSpace, Logger, close, random_matrix

log = Logger("planar.log")
rng = np.random.default_rng(2026)

for blocks in [[1, 1, 1], [2], [1, 2], [3], [2, 2], [1, 1, 3]]:
    qs = QSpace(blocks)
    N, I, one = qs.N, qs.identity(), qs.one()
    mu, mus = qs.mu(), qs.mu_star()
    eta = one.reshape(N, 1)
    etas = np.array([qs.psi(e) for e in np.eye(N)]).reshape(1, N)
    cap, cup = etas @ mu, mus @ eta
    log(f"=== V with blocks {blocks}, N = {N}")
    log(f"  eta^* = psi, adjoint of eta : {close(qs.adjoint(eta @ etas), eta @ etas)}")
    log(f"  snake (cap x 1)(1 x cup) = 1 : {close(np.kron(cap, I) @ np.kron(I, cup), I)}, "
        f"(1 x cap)(cup x 1) = 1 : {close(np.kron(I, cap) @ np.kron(cup, I), I)}")
    log(f"  mu mu^* = 1 : {close(mu @ mus, I)}")
    J = qs.J()
    log(f"  J = eta eta^* : {close(J, eta @ etas)}, J^2 = NJ : {close(J @ J, N * J)}")
    e = J / N
    log(f"  e = J/N is a projection : {close(e @ e, e) and close(qs.adjoint(e), e)}, "
        f"rank {np.linalg.matrix_rank(e)}, e(1) = 1 : {close(e @ one, one)}")
    ok = True
    for t in range(5):
        A, B = random_matrix(qs, rng), random_matrix(qs, rng)
        rho = np.kron(cap, I) @ np.kron(np.kron(I, A), I) @ np.kron(I, cup)
        x, y = rng.normal(size=N) + 1j * rng.normal(size=N), rng.normal(size=N) + 1j * rng.normal(size=N)
        ok &= np.isclose(qs.psi(qs.product(rho @ x, y)), qs.psi(qs.product(x, A @ y)))
        ok &= close(rho, qs.sharp(qs.adjoint(A))) and close(rho, qs.adjoint(qs.sharp(A)))
        ok &= close(qs.sharp(A), qs.adjoint(rho))
        ok &= close(mu @ np.kron(A, B) @ mus, qs.schur(A, B))
    log(f"  rotation identities and Hadamard = mu(A x B)mu^*, on random A, B : {ok}")
    TL = [I, J]
    def in_TL(M):
        X = np.array([T.flatten() for T in TL]).T
        c = np.linalg.lstsq(X, M.flatten(), rcond=None)[0]
        return close(X @ c, M.flatten())
    st = all(in_TL(A @ B) and in_TL(qs.schur_fast(A, B)) for A in TL for B in TL)
    st &= all(in_TL(qs.adjoint(A)) and in_TL(qs.sharp(A)) for A in TL)
    log(f"  span(1,J) stable under the 4 operations : {st}, "
        f"1.1 = 1 {close(qs.schur_fast(I, I), I)}, J.A = A {close(qs.schur_fast(J, I), I)}")

log.save()
