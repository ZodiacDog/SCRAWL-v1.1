"""SCRAWL v1.6 VecMatrix Linear Algebra (pure Python matching Rust src/linalg.rs)."""

import cmath
import math
from typing import Optional

from .opcodes import ComplexMatrixOp
from .registers import Tensor

DEFAULT_TOL = 1e-10


def _eye(n: int) -> list[float]:
    m = [0.0] * (n * n)
    for i in range(n):
        m[i * n + i] = 1.0
    return m


def _matmul(m: int, n: int, k: int, a: list[float], b: list[float]) -> list[float]:
    c = [0.0] * (m * n)
    for i in range(m):
        for p in range(k):
            aip = a[i * k + p]
            if aip == 0.0:
                continue
            for j in range(n):
                c[i * n + j] += aip * b[p * n + j]
    return c


def _lu_factor(n: int, a: list[float]) -> tuple[list[float], list[int], float]:
    lu = list(a)
    perm = list(range(n))
    sign = 1.0
    for k in range(n):
        pivot_row = k
        max_val = abs(lu[k * n + k])
        for i in range(k + 1, n):
            v = abs(lu[i * n + k])
            if v > max_val:
                max_val = v
                pivot_row = i
        if max_val < 1e-14:
            raise ValueError("matrix is singular")
        if pivot_row != k:
            for j in range(n):
                lu[k * n + j], lu[pivot_row * n + j] = lu[pivot_row * n + j], lu[k * n + j]
            perm[k], perm[pivot_row] = perm[pivot_row], perm[k]
            sign = -sign
        diag = lu[k * n + k]
        for i in range(k + 1, n):
            lu[i * n + k] /= diag
            f = lu[i * n + k]
            for j in range(k + 1, n):
                lu[i * n + j] -= f * lu[k * n + j]
    return lu, perm, sign


def _lu_solve_vec(n: int, lu: list[float], perm: list[int], b: list[float]) -> list[float]:
    y = [0.0] * n
    for i in range(n):
        s = b[perm[i]]
        for j in range(i):
            s -= lu[i * n + j] * y[j]
        y[i] = s
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= lu[i * n + j] * x[j]
        x[i] = s / lu[i * n + i]
    return x


def svd_2d(data: list[float], m: int, n: int) -> tuple[list[float], list[float], list[float]]:
    """One-sided Jacobi SVD matching Rust src/tensor_ops.rs::decompose_svd."""
    if m < n:
        at = [data[i * n + j] for j in range(n) for i in range(m)]
        u_t, s, vt_t = svd_2d(at, n, m)
        u = [vt_t[j * m + i] for i in range(m) for j in range(m)]
        vt = [u_t[j * m + i] for i in range(m) for j in range(n)]
        return u, s, vt

    # Tall/square m >= n
    u = list(data)
    v = _eye(n)
    for _ in range(80):
        converged = True
        for p in range(n):
            for q in range(p + 1, n):
                app = sum(u[i * n + p] * u[i * n + p] for i in range(m))
                aqq = sum(u[i * n + q] * u[i * n + q] for i in range(m))
                apq = sum(u[i * n + p] * u[i * n + q] for i in range(m))
                if abs(apq) <= 1e-14 * math.sqrt(app * aqq + 1e-30):
                    continue
                converged = False
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s_val = t * c
                for i in range(m):
                    up, uq = u[i * n + p], u[i * n + q]
                    u[i * n + p] = c * up - s_val * uq
                    u[i * n + q] = s_val * up + c * uq
                for i in range(n):
                    vp, vq = v[i * n + p], v[i * n + q]
                    v[i * n + p] = c * vp - s_val * vq
                    v[i * n + q] = s_val * vp + c * vq
        if converged:
            break

    s_vals = []
    for j in range(n):
        norm = math.sqrt(sum(u[i * n + j] ** 2 for i in range(m)))
        s_vals.append(norm)
        if norm > 1e-15:
            for i in range(m):
                u[i * n + j] /= norm

    order = sorted(range(n), key=lambda j: s_vals[j], reverse=True)
    s_sorted = [s_vals[j] for j in order]
    u_sorted = [u[i * n + j] for i in range(m) for j in order]
    vt_sorted = [v[i * n + j] for j in order for i in range(n)]
    return u_sorted, s_sorted, vt_sorted


def linalg_solve(a: Tensor, b: Tensor) -> Tensor:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("linalg.solve: A must be square 2D")
    n = a.shape[0]
    lu, perm, _ = _lu_factor(n, a.data)
    if b.ndim == 1:
        if b.shape[0] != n:
            raise ValueError("linalg.solve: b length mismatch")
        return Tensor(_lu_solve_vec(n, lu, perm, b.data), [n])
    if b.ndim == 2:
        if b.shape[0] != n:
            raise ValueError("linalg.solve: B rows mismatch")
        cols = b.shape[1]
        out = [0.0] * (n * cols)
        for col in range(cols):
            rhs = [b.data[r * cols + col] for r in range(n)]
            sol = _lu_solve_vec(n, lu, perm, rhs)
            for r in range(n):
                out[r * cols + col] = sol[r]
        return Tensor(out, [n, cols])
    raise ValueError("linalg.solve: b must be 1D or 2D")


def linalg_inv(a: Tensor) -> Tensor:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("linalg.inv: A must be square 2D")
    n = a.shape[0]
    lu, perm, _ = _lu_factor(n, a.data)
    inv = [0.0] * (n * n)
    for col in range(n):
        e = [1.0 if i == col else 0.0 for i in range(n)]
        x = _lu_solve_vec(n, lu, perm, e)
        for row in range(n):
            inv[row * n + col] = x[row]
    return Tensor(inv, [n, n])


def linalg_pinv(a: Tensor) -> Tensor:
    if a.ndim != 2:
        raise ValueError("linalg.pinv: expected 2D tensor")
    m, n = a.shape
    u, s, vt = svd_2d(a.data, m, n)
    k = len(s)
    max_s = max(s, default=0.0)
    tol = max(m, n) * 2.220446049250313e-16 * max(max_s, 1.0) * 100.0
    pinv = [0.0] * (n * m)
    for r in range(k):
        if s[r] > tol:
            inv_s = 1.0 / s[r]
            for i in range(n):
                v_ir = vt[r * n + i] * inv_s
                for j in range(m):
                    pinv[i * m + j] += v_ir * u[j * k + r]
    return Tensor(pinv, [n, m])


def linalg_lstsq(a: Tensor, b: Tensor) -> Tensor:
    if a.ndim != 2:
        raise ValueError("linalg.lstsq: expected 2D tensor")
    m, n = a.shape
    pinv = linalg_pinv(a)
    if b.ndim == 1:
        x = [sum(pinv.data[i * m + j] * b.data[j] for j in range(m)) for i in range(n)]
        return Tensor(x, [n])
    cols = b.shape[1]
    return Tensor(_matmul(n, cols, m, pinv.data, b.data), [n, cols])


def linalg_det(a: Tensor) -> float:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("linalg.det: expected square 2D tensor")
    n = a.shape[0]
    try:
        lu, _, sign = _lu_factor(n, a.data)
    except ValueError:
        return 0.0
    prod = sign
    for i in range(n):
        prod *= lu[i * n + i]
    return prod


def linalg_trace(a: Tensor) -> float:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("linalg.trace: expected square 2D tensor")
    n = a.shape[0]
    return sum(a.data[i * n + i] for i in range(n))


def linalg_rref(a: Tensor, tol: float = DEFAULT_TOL) -> tuple[Tensor, list[int]]:
    if a.ndim != 2:
        raise ValueError("linalg.rref: expected 2D tensor")
    m, n = a.shape
    mat = list(a.data)
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        pivot_row = row
        max_val = abs(mat[row * n + col])
        for r in range(row + 1, m):
            v = abs(mat[r * n + col])
            if v > max_val:
                max_val = v
                pivot_row = r
        if max_val <= tol:
            continue
        if pivot_row != row:
            for c in range(n):
                mat[row * n + c], mat[pivot_row * n + c] = mat[pivot_row * n + c], mat[row * n + c]
        piv = mat[row * n + col]
        for c in range(col, n):
            mat[row * n + c] /= piv
        for r in range(m):
            if r != row:
                f = mat[r * n + col]
                if abs(f) > 0.0:
                    for c in range(col, n):
                        mat[r * n + c] -= f * mat[row * n + c]
        pivots.append(col)
        row += 1
    mat = [0.0 if abs(v) <= tol else v for v in mat]
    return Tensor(mat, [m, n]), pivots


def linalg_rank(a: Tensor, tol: float = DEFAULT_TOL) -> int:
    if a.ndim != 2:
        raise ValueError("linalg.rank: expected 2D tensor")
    m, n = a.shape
    _, s, _ = svd_2d(a.data, m, n)
    max_s = max(s, default=0.0)
    thresh = max(tol, max(m, n) * 2.220446049250313e-16 * max_s)
    return sum(1 for v in s if v > thresh)


def linalg_nullspace(a: Tensor) -> Tensor:
    _, n = a.shape
    rref, pivots = linalg_rref(a)
    free_cols = [c for c in range(n) if c not in pivots]
    if not free_cols:
        return Tensor([0.0] * n, [1, n])
    basis: list[float] = []
    for fc in free_cols:
        vec = [0.0] * n
        vec[fc] = 1.0
        for row_idx, pc in enumerate(pivots):
            vec[pc] = -rref.data[row_idx * n + fc]
        basis.extend(vec)
    return Tensor(basis, [len(free_cols), n])


def linalg_colspace(a: Tensor) -> Tensor:
    m, n = a.shape
    _, pivots = linalg_rref(a)
    if not pivots:
        return Tensor([0.0] * m, [m, 1])
    r = len(pivots)
    out = [a.data[row * n + pc] for row in range(m) for pc in pivots]
    return Tensor(out, [m, r])


def linalg_rowspace(a: Tensor) -> Tensor:
    _, n = a.shape
    rref, pivots = linalg_rref(a)
    if not pivots:
        return Tensor([0.0] * n, [1, n])
    r = len(pivots)
    return Tensor(rref.data[: r * n], [r, n])


def linalg_gram_schmidt(a: Tensor) -> Tensor:
    m, n = a.shape
    ortho: list[list[float]] = []
    for i in range(m):
        v = a.data[i * n : (i + 1) * n]
        for q in ortho:
            dot = sum(x * y for x, y in zip(v, q))
            v = [v[j] - dot * q[j] for j in range(n)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > DEFAULT_TOL:
            ortho.append([x / norm for x in v])
    if not ortho:
        return Tensor([0.0] * n, [1, n])
    return Tensor([x for row in ortho for x in row], [len(ortho), n])


def linalg_mat_pow(a: Tensor, exp: int) -> Tensor:
    n = a.shape[0]
    if exp == 0:
        return Tensor(_eye(n), [n, n])
    if exp < 0:
        base = linalg_inv(a).data
        power = -exp
    else:
        base = list(a.data)
        power = exp
    res = _eye(n)
    while power > 0:
        if power & 1:
            res = _matmul(n, n, n, res, base)
        power >>= 1
        if power > 0:
            base = _matmul(n, n, n, base, base)
    return Tensor(res, [n, n])


def _mat_inf_norm(n: int, a: list[float]) -> float:
    return max((sum(abs(a[i * n + j]) for j in range(n)) for i in range(n)), default=0.0)


def linalg_mat_exp(a: Tensor) -> Tensor:
    n = a.shape[0]
    norm = _mat_inf_norm(n, a.data)
    s = max(0, math.ceil(math.log2(norm / 0.5))) if norm > 0.5 else 0
    scale = 2.0 ** (-s)
    a_s = [v * scale for v in a.data]
    id_m = _eye(n)
    a2 = _matmul(n, n, n, a_s, a_s)
    a4 = _matmul(n, n, n, a2, a2)
    a6 = _matmul(n, n, n, a4, a2)
    b = [1.0, 0.5, 5.0 / 44.0, 1.0 / 66.0, 1.0 / 792.0, 1.0 / 15840.0, 1.0 / 665280.0]
    u_inner = [b[1] * id_m[i] + b[3] * a2[i] + b[5] * a4[i] for i in range(n * n)]
    v_mat = [b[0] * id_m[i] + b[2] * a2[i] + b[4] * a4[i] + b[6] * a6[i] for i in range(n * n)]
    u_mat = _matmul(n, n, n, a_s, u_inner)
    num = Tensor([v_mat[i] + u_mat[i] for i in range(n * n)], [n, n])
    den = Tensor([v_mat[i] - u_mat[i] for i in range(n * n)], [n, n])
    res = linalg_solve(den, num).data
    for _ in range(s):
        res = _matmul(n, n, n, res, res)
    return Tensor(res, [n, n])


def linalg_mat_log(a: Tensor) -> Tensor:
    n = a.shape[0]
    id_m = _eye(n)
    m = list(a.data)
    k_sq = 0
    while k_sq < 20:
        if _mat_inf_norm(n, [m[i] - id_m[i] for i in range(n * n)]) < 0.25:
            break
        # Denman-Beavers sqrt
        y = list(m)
        z = _eye(n)
        for _ in range(50):
            y_inv = linalg_inv(Tensor(y, [n, n])).data
            z_inv = linalg_inv(Tensor(z, [n, n])).data
            y_next = [0.5 * (y[i] + z_inv[i]) for i in range(n * n)]
            z_next = [0.5 * (z[i] + y_inv[i]) for i in range(n * n)]
            diff = max(abs(y_next[i] - y[i]) for i in range(n * n))
            y, z = y_next, z_next
            if diff < 1e-12:
                break
        m = y
        k_sq += 1
    x = [m[i] - id_m[i] for i in range(n * n)]
    x_pow = list(x)
    acc = [0.0] * (n * n)
    for term in range(1, 33):
        coeff = (1.0 if term % 2 == 1 else -1.0) / term
        max_t = 0.0
        for i in range(n * n):
            d = coeff * x_pow[i]
            acc[i] += d
            max_t = max(max_t, abs(d))
        if max_t < 1e-14:
            break
        x_pow = _matmul(n, n, n, x_pow, x)
    factor = 2.0 ** k_sq
    return Tensor([v * factor for v in acc], [n, n])


def linalg_complex_op(a: Tensor, b: Optional[Tensor], op: int) -> Tensor:
    if not a.shape or a.shape[-1] != 2:
        raise ValueError("linalg.complex: expected last dim == 2")
    sa = a.shape[:-1]
    ca = [complex(a.data[2 * i], a.data[2 * i + 1]) for i in range(len(a.data) // 2)]

    def pack(shape: list[int], vals: list[complex]) -> Tensor:
        flat: list[float] = []
        for c in vals:
            flat.extend([c.real, c.imag])
        return Tensor(flat, shape + [2])

    if op == ComplexMatrixOp.CONJ:
        return pack(sa, [c.conjugate() for c in ca])
    if op == ComplexMatrixOp.ABS:
        return Tensor([abs(c) for c in ca], sa if sa else [1])
    if op == ComplexMatrixOp.EXP:
        return pack(sa, [cmath.exp(c) for c in ca])
    if op in (ComplexMatrixOp.ADD, ComplexMatrixOp.SUB, ComplexMatrixOp.MUL):
        assert b is not None
        cb = [complex(b.data[2 * i], b.data[2 * i + 1]) for i in range(len(b.data) // 2)]
        if op == ComplexMatrixOp.ADD:
            return pack(sa, [x + y for x, y in zip(ca, cb)])
        if op == ComplexMatrixOp.SUB:
            return pack(sa, [x - y for x, y in zip(ca, cb)])
        return pack(sa, [x * y for x, y in zip(ca, cb)])
    if op == ComplexMatrixOp.MATMUL:
        assert b is not None
        sb = b.shape[:-1]
        cb = [complex(b.data[2 * i], b.data[2 * i + 1]) for i in range(len(b.data) // 2)]
        m, k, n = sa[0], sa[1], sb[1]
        out = [0j] * (m * n)
        for i in range(m):
            for p in range(k):
                for j in range(n):
                    out[i * n + j] += ca[i * k + p] * cb[p * n + j]
        return pack([m, n], out)
    if op in (ComplexMatrixOp.INV, ComplexMatrixOp.SOLVE):
        n = sa[0]
        if op == ComplexMatrixOp.INV:
            rhs = [1 + 0j if i == j else 0j for i in range(n) for j in range(n)]
            rhs_cols = n
            out_shape = [n, n]
        else:
            assert b is not None
            sb = b.shape[:-1]
            rhs = [complex(b.data[2 * i], b.data[2 * i + 1]) for i in range(len(b.data) // 2)]
            rhs_cols = 1 if len(sb) == 1 else sb[1]
            out_shape = sb
        lu = list(ca)
        perm = list(range(n))
        for k in range(n):
            piv = max(range(k, n), key=lambda r: abs(lu[r * n + k]))
            if abs(lu[piv * n + k]) < 1e-14:
                raise ValueError("singular complex matrix")
            if piv != k:
                for j in range(n):
                    lu[k * n + j], lu[piv * n + j] = lu[piv * n + j], lu[k * n + j]
                perm[k], perm[piv] = perm[piv], perm[k]
            for i in range(k + 1, n):
                lu[i * n + k] /= lu[k * n + k]
                for j in range(k + 1, n):
                    lu[i * n + j] -= lu[i * n + k] * lu[k * n + j]
        out = [0j] * (n * rhs_cols)
        for col in range(rhs_cols):
            y = [0j] * n
            for i in range(n):
                s = rhs[perm[i] * rhs_cols + col]
                for j in range(i):
                    s -= lu[i * n + j] * y[j]
                y[i] = s
            x = [0j] * n
            for i in range(n - 1, -1, -1):
                s = y[i]
                for j in range(i + 1, n):
                    s -= lu[i * n + j] * x[j]
                x[i] = s / lu[i * n + i]
            for i in range(n):
                out[i * rhs_cols + col] = x[i]
        return pack(out_shape, out)
    raise ValueError(f"Unknown complex op {op}")
