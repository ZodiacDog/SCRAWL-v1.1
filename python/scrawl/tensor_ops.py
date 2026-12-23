"""SCRAWL v1.6 Tensor & Attention Operations (pure Python matching Rust)."""

import math
from .registers import DType, Tensor


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return z, state


def tensor_random(shape: list[int], dist: int, rng_state: int) -> tuple[Tensor, int]:
    size = 1
    for d in shape:
        size *= d
    st = (dist & 0xFFFFFFFFFFFFFFFF) if dist >= 3 else rng_state
    data: list[float] = []
    if dist == 1:
        while len(data) < size:
            r1, st = splitmix64_next(st)
            r2, st = splitmix64_next(st)
            u1 = max((r1 >> 11) * (1.0 / (1 << 53)), 1e-15)
            u2 = (r2 >> 11) * (1.0 / (1 << 53))
            rad = math.sqrt(-2.0 * math.log(u1))
            theta = 2.0 * math.pi * u2
            data.append(rad * math.cos(theta))
            if len(data) < size:
                data.append(rad * math.sin(theta))
    elif dist == 2:
        for _ in range(size):
            r, st = splitmix64_next(st)
            data.append(((r >> 11) * (1.0 / (1 << 53))) * 2.0 - 1.0)
    else:
        for _ in range(size):
            r, st = splitmix64_next(st)
            data.append((r >> 11) * (1.0 / (1 << 53)))
    return Tensor(data, shape), (rng_state if dist >= 3 else st)


def tensor_quantize(src: Tensor, bits: int, scheme: int) -> Tensor:
    bits = max(1, min(16, bits))
    if not src.data:
        return src.clone()
    if bits == 8 and scheme == 0:
        return src.convert_dtype(DType.INT8)
    min_v, max_v = min(src.data), max(src.data)
    if scheme == 1:
        qmin, qmax = 0.0, float((1 << bits) - 1)
        scale = max(max_v - min_v, 1e-12) / qmax
        zp = max(qmin, min(qmax, round(-min_v / scale)))
    else:
        qmax = 1.0 if bits == 1 else float((1 << (bits - 1)) - 1)
        qmin = -qmax
        scale = max(abs(min_v), abs(max_v), 1e-12) / qmax
        zp = 0.0
    data = [(max(qmin, min(qmax, round(x / scale + zp))) - zp) * scale for x in src.data]
    out = Tensor(data, list(src.shape))
    if bits == 8:
        out.dtype = DType.INT8
        out.quant_scale = scale
        out.quant_zero_point = int(zp)
    return out


def tensor_broadcast(src: Tensor, target_shape: list[int]) -> Tensor:
    ndim_t = len(target_shape)
    ndim_s = len(src.shape)
    if ndim_s > ndim_t:
        raise ValueError(f"T_BROADCAST: cannot broadcast {src.shape} to {target_shape}")
    padded = [1] * (ndim_t - ndim_s) + list(src.shape)
    for i in range(ndim_t):
        if padded[i] != target_shape[i] and padded[i] != 1:
            raise ValueError(f"T_BROADCAST: incompatible dim {i}")
    strides = [0] * ndim_t
    stride = 1
    for i in range(ndim_t - 1, -1, -1):
        strides[i] = 0 if padded[i] == 1 else stride
        stride *= padded[i]
    total = 1
    for d in target_shape:
        total *= d
    out = []
    coords = [0] * ndim_t
    for _ in range(total):
        idx = sum(coords[d] * strides[d] for d in range(ndim_t))
        out.append(src.data[idx])
        for d in range(ndim_t - 1, -1, -1):
            coords[d] += 1
            if coords[d] < target_shape[d]:
                break
            coords[d] = 0
    return Tensor(out, list(target_shape))


def row_softmax(data: list[float], rows: int, cols: int) -> None:
    for i in range(rows):
        off = i * cols
        m = max(data[off : off + cols])
        exps = [math.exp(data[off + j] - m) for j in range(cols)]
        s = sum(exps)
        if s > 0.0:
            for j in range(cols):
                data[off + j] = exps[j] / s


def scaled_dot_product_attn(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    seq_q, d_k = q.shape
    seq_k, d_v = k.shape[0], v.shape[1]
    scale = 1.0 / math.sqrt(d_k)
    scores = [
        sum(q.data[i * d_k + c] * k.data[j * d_k + c] for c in range(d_k)) * scale
        for i in range(seq_q)
        for j in range(seq_k)
    ]
    row_softmax(scores, seq_q, seq_k)
    out = [
        sum(scores[i * seq_k + j] * v.data[j * d_v + c] for j in range(seq_k))
        for i in range(seq_q)
        for c in range(d_v)
    ]
    return Tensor(out, [seq_q, d_v])


def attn_mask(src: Tensor, mode: int) -> Tensor:
    data = list(src.data)
    if src.ndim == 2:
        rows, cols = src.shape
        for i in range(rows):
            for j in range(cols):
                mask_out = (j > i) if mode == 0 else ((data[i * cols + j] == 0.0) if mode == 1 else (i != j))
                if mask_out:
                    data[i * cols + j] = -1e9
    return Tensor(data, list(src.shape))


def attn_focus(target: Tensor, indices: Tensor, weight: float) -> Tensor:
    data = list(target.data)
    if len(indices.data) == len(data):
        for i, m in enumerate(indices.data):
            if m != 0.0:
                data[i] *= weight
    else:
        for idx_f in indices.data:
            idx = int(idx_f)
            if 0 <= idx < len(data):
                data[idx] *= weight
    return Tensor(data, list(target.shape))


def attn_multi_head(src: Tensor, heads: int) -> Tensor:
    seq, d_model = src.shape
    if heads <= 0 or d_model % heads != 0:
        raise ValueError("A_MULTI: invalid heads")
    d_head = d_model // heads
    out = [0.0] * (seq * d_model)
    for h in range(heads):
        sl = [src.data[i * d_model + h * d_head + j] for i in range(seq) for j in range(d_head)]
        ht = Tensor(sl, [seq, d_head])
        ho = scaled_dot_product_attn(ht, ht, ht)
        for i in range(seq):
            for j in range(d_head):
                out[i * d_model + h * d_head + j] = ho.data[i * d_head + j]
    return Tensor(out, [seq, d_model])


def attn_sparse(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    seq_q, d_k = q.shape
    seq_k, d_v = k.shape[0], v.shape[1]
    scale = 1.0 / math.sqrt(d_k)
    keep = (seq_k + 1) // 2
    scores = [0.0] * (seq_q * seq_k)
    for i in range(seq_q):
        row = [sum(q.data[i * d_k + c] * k.data[j * d_k + c] for c in range(d_k)) * scale for j in range(seq_k)]
        thresh = sorted(row, reverse=True)[min(keep - 1, seq_k - 1)]
        for j in range(seq_k):
            scores[i * seq_k + j] = row[j] if row[j] >= thresh else -1e9
    row_softmax(scores, seq_q, seq_k)
    out = [
        sum(scores[i * seq_k + j] * v.data[j * d_v + c] for j in range(seq_k))
        for i in range(seq_q)
        for c in range(d_v)
    ]
    return Tensor(out, [seq_q, d_v])


def attn_linear(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    seq_q, d_k = q.shape
    seq_k, d_v = k.shape[0], v.shape[1]
    phi = lambda x: (x + 1.0) if x >= 0.0 else math.exp(x)
    pq = [phi(x) for x in q.data]
    pk = [phi(x) for x in k.data]
    kv = [0.0] * (d_k * d_v)
    ks = [0.0] * d_k
    for t in range(seq_k):
        for j in range(d_k):
            val = pk[t * d_k + j]
            ks[j] += val
            for c in range(d_v):
                kv[j * d_v + c] += val * v.data[t * d_v + c]
    out = [0.0] * (seq_q * d_v)
    for i in range(seq_q):
        denom = sum(pq[i * d_k + j] * ks[j] for j in range(d_k))
        inv_d = (1.0 / denom) if abs(denom) > 1e-12 else 0.0
        for c in range(d_v):
            out[i * d_v + c] = sum(pq[i * d_k + j] * kv[j * d_v + c] for j in range(d_k)) * inv_d
    return Tensor(out, [seq_q, d_v])


def attn_flash(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    seq_q, d_k = q.shape
    seq_k, d_v = k.shape[0], v.shape[1]
    scale = 1.0 / math.sqrt(d_k)
    block_c = 16
    out = [0.0] * (seq_q * d_v)
    for i in range(seq_q):
        m_i = float("-inf")
        l_i = 0.0
        acc = [0.0] * d_v
        for j0 in range(0, seq_k, block_c):
            j1 = min(j0 + block_c, seq_k)
            bs = [
                sum(q.data[i * d_k + c] * k.data[j * d_k + c] for c in range(d_k)) * scale
                for j in range(j0, j1)
            ]
            m_new = max(m_i, max(bs))
            alpha = math.exp(m_i - m_new)
            acc = [a * alpha for a in acc]
            l_block = 0.0
            for off, s in enumerate(bs):
                p = math.exp(s - m_new)
                l_block += p
                v_off = (j0 + off) * d_v
                for c in range(d_v):
                    acc[c] += p * v.data[v_off + c]
            l_i = l_i * alpha + l_block
            m_i = m_new
        if l_i > 0.0:
            for c in range(d_v):
                out[i * d_v + c] = acc[c] / l_i
    return Tensor(out, [seq_q, d_v])


def attn_window(src: Tensor, size: int) -> Tensor:
    seq, d = src.shape
    scale = 1.0 / math.sqrt(d)
    scores = [-1e9] * (seq * seq)
    for i in range(seq):
        for j in range(max(0, i - size), min(seq, i + size + 1)):
            scores[i * seq + j] = sum(src.data[i * d + c] * src.data[j * d + c] for c in range(d)) * scale
    row_softmax(scores, seq, seq)
    out = [
        sum(scores[i * seq + j] * src.data[j * d + c] for j in range(seq))
        for i in range(seq)
        for c in range(d)
    ]
    return Tensor(out, [seq, d])


def attn_pool(src: Tensor, mode: int) -> Tensor:
    if src.ndim == 1:
        v = max(src.data) if mode == 1 else sum(src.data) / max(1, len(src.data))
        return Tensor([v], [1])
    rows, cols = src.shape
    if mode == 1:
        return Tensor([max(src.data[r * cols + c] for r in range(rows)) for c in range(cols)], [cols])
    if mode == 2:
        w = [math.sqrt(sum(src.data[r * cols + c] ** 2 for c in range(cols))) for r in range(rows)]
        row_softmax(w, 1, rows)
        return Tensor([sum(w[r] * src.data[r * cols + c] for r in range(rows)) for c in range(cols)], [cols])
    return Tensor([sum(src.data[r * cols + c] for r in range(rows)) / max(1, rows) for c in range(cols)], [cols])


def attn_topk(src: Tensor, k: int) -> Tensor:
    if src.ndim == 2:
        rows, cols = src.shape
        kk = min(k, cols)
        out: list[float] = []
        for r in range(rows):
            out.extend(sorted(src.data[r * cols : (r + 1) * cols], reverse=True)[:kk])
        return Tensor(out, [rows, kk])
    kk = min(k, len(src.data))
    return Tensor(sorted(src.data, reverse=True)[:kk], [kk])


def tensor_transform(src: Tensor, op: int) -> Tensor:
    if op == 0 and src.ndim == 2:  # Transpose
        r, c = src.shape
        return Tensor([src.data[i * c + j] for j in range(c) for i in range(r)], [c, r])
    if op == 1:  # ReLU
        return Tensor([max(0.0, x) for x in src.data], list(src.shape))
    if op == 2:  # Sigmoid
        return Tensor([1.0 / (1.0 + math.exp(-x)) for x in src.data], list(src.shape))
    if op == 3:  # Tanh
        return Tensor([math.tanh(x) for x in src.data], list(src.shape))
    if op == 4:  # GELU
        return Tensor([0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))) for x in src.data], list(src.shape))
    if op == 5:  # Softmax
        data = list(src.data)
        if src.ndim == 2:
            row_softmax(data, src.shape[0], src.shape[1])
        else:
            row_softmax(data, 1, len(data))
        return Tensor(data, list(src.shape))
    if op == 6:
        return Tensor([math.exp(x) for x in src.data], list(src.shape))
    if op == 7:
        return Tensor([math.log(max(x, 1e-15)) for x in src.data], list(src.shape))
    if op == 8:
        return Tensor([math.sqrt(max(x, 0.0)) for x in src.data], list(src.shape))
    if op == 9:
        return Tensor([abs(x) for x in src.data], list(src.shape))
    if op == 10:
        return Tensor([-x for x in src.data], list(src.shape))
    return src.clone()
