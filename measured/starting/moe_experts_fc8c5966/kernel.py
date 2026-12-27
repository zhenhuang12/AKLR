"""Expert-major fused MoE for decode and verify batches: bf16 tokens x MXFP4 experts, clamped SwiGLU.

Every expert a step touches has its weights read from HBM once a pick tile: the tokens of an expert
are MFMA rows of the same weight tiles (16 a tile), weights on MMA-M. Three launches, no host sync:

1. plan: block 0 rebuilds the routing from topk_ids in LDS (each expert's token bitmask, counts,
   16-pick tiles, the pick order, the live expert count); blocks 1..M quantize their token row to
   MXFP8 and zero its bf16 output row.
2. ug: persistent; a task is (pick tile, GB groups of 32 intermediate columns). The 4 waves split K,
   each holding its K quarter of the tile's rows and streaming the gate and up weight tiles with a
   register prefetch; clamped SwiGLU, then MXFP8 per row into Y8.
3. down: persistent; a task is (pick tile, HB groups of 64 hidden rows); each wave streams its w2
   tiles and adds its weighted rows into out as packed bf16 pairs (no combine launch).

Intermediate columns that are zero padding (inter 576 padded to 640) are found once per weight scale
tensor and skipped. When the tiles outnumber the live experts by 1/8 or more (hot experts: a shared
expert in every row, skewed routing), tasks run column-group-major on XCD-contiguous blocks, so the
tiles of an expert that read the same weights run together on one XCD and share its L2.

Weights and scales are aiter's gate_up_interleaved preshuffle, addressed as the committed per-route
kernel addresses them.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

_FP8_MAX = 448.0
_AMAX_FLOOR = 1e-10
_LOG2E = math.log2(math.e)
_NONTEMPORAL = 3
_THREADS = 256


def _p(p, dtype):
    return fx.recast_iter(dtype, p)


def _vec4(p, offset, cache=0):
    # 4 int32 at int32 offset ``offset`` (a multiple of 4)
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((4, 268435456), (1, 4)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache), fx.Int32)
    fx.copy(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def _vec4n(p, offset, n4, cache=0):
    # as _vec4 over a buffer of n4 16-byte words: an offset at or past it reads zeros, from no memory
    view = fx.make_view(_p(p, fx.Int32), fx.make_layout((4, n4), (1, 4)))
    buf = fx.rocdl.make_buffer_tensor(view)
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache), fx.Int32)
    fx.copy(atom, fx.slice(buf, (None, offset >> 2)), reg)
    return fx.Vector(reg.load())


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, x))


_DBG = 0  # dev: 1 no live detection, 2 no ug task skip
_LAST = {}
_LIVE_TILES = {}  # (w1_scale storage, version, E, I, D) -> each expert's live 16-column tiles
_NOA = 0  # dev: no activation loads
_NOMMA = 0  # dev: loads only


def _mfma_mx(a, b, acc, sa, sb, opb):
    # MXFP8 A x MXFP4 B: A's e8m0 scale is the low byte of sa, B's the byte of sb that opb picks.
    if const_expr(_NOMMA):
        x = (b[0] ^ b[1] ^ b[2] ^ b[3] ^ sb).bitcast(fx.Float32)
        return fx.Vector.from_elements([acc[0] + x, acc[1], acc[2], acc[3]], fx.Float32)
    return fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(T.f32x4, [a, b, acc, 0, 4, 0, sa, opb, sb]))


def _amax_bits(vals):
    m = fx.Float32(_AMAX_FLOOR).bitcast(fx.Int32)
    for x in vals:
        ax = x.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)
        m = (ax > m).select(ax, m)
    return m


def _e8m0_scale(m):
    u = (m.bitcast(fx.Float32) * fx.Float32(1.0 / _FP8_MAX)).bitcast(fx.Int32)
    ex = (u >> 23) & 255
    ex = ((ex < 255) & ((u & 0x7FFFFF) != 0)).select(ex + 1, ex)
    return ex, fx.Float32(rocdl.rcp(T.f32, (ex << 23).bitcast(fx.Float32)))


def _fp8x4(v, inv):
    lo = rocdl.cvt_pk_fp8_f32(T.i32, v[0] * inv, v[1] * inv, 0, False)
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, v[2] * inv, v[3] * inv, lo, True))


def _mxfp8(xv):
    vals = []
    for v in xv:
        for h in range_constexpr(4):
            vals.append((v[h] << 16).bitcast(fx.Float32))
            vals.append((v[h] & fx.Int32(-65536)).bitcast(fx.Float32))
    ex, inv = _e8m0_scale(_amax_bits(vals))
    return ex, [_fp8x4(vals[4 * i : 4 * i + 4], inv) for i in range_constexpr(len(vals) // 4)]


def _swiglu(g, u, lim):
    neg = fx.Float32(0.0) - lim
    g = (g > lim).select(lim, g)
    u = (u > lim).select(lim, u)
    u = (u < neg).select(neg, u)
    ep = fx.Float32(rocdl.exp2(T.f32, (g * fx.Float32(-_LOG2E)).ir_value()))
    return g * fx.Float32(rocdl.rcp(T.f32, fx.Float32(1.0) + ep)) * u


def _popc(x):
    return fx.Int32(fx.ctpop(x))


def _lane_gather(v, src):
    return fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(src) * 4, fx.Int32(v)))


def _lane_prefix(v, lane):
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = _lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


def _fmax_xor(m, offs):
    for o in offs:
        other = fx.Int32(fx.gpu.shuffle_xor(m, o, 64))
        m = (other > m).select(other, m)
    return m


def _stage(src, base, n, dst, tid, NT):
    # n int32 from ``src`` at ``base`` (16-byte aligned) into LDS ``dst``: 16 bytes a thread a round;
    # a partial round's spare threads rewrite its last 16 bytes
    for r0 in range_constexpr(0, n, 4 * _THREADS):
        i = tid * 4 + r0
        if const_expr(r0 + 4 * _THREADS > n):
            i = fx.min(i, n - 4)
        v = _vec4(src, base + i, NT)
        for k in range_constexpr(4):
            fx.ptr_store(v[k], dst + (i + k))


def _stage_ld(src, base, n, tid, NT):
    # _stage's loads alone: issued ahead of a task's weight loads, so waiting for them waits for no weights
    out = []
    for r0 in range_constexpr(0, n, 4 * _THREADS):
        i = tid * 4 + r0
        if const_expr(r0 + 4 * _THREADS > n):
            i = fx.min(i, n - 4)
        out.append((i, _vec4(src, base + i, NT)))
    return out


def _stage_st(staged, dst):
    for i, v in staged:
        for k in range_constexpr(4):
            fx.ptr_store(v[k], dst + (i + k))


def _plan_struct(E, MW):
    @fx.struct
    class PlanLds:
        mask: fx.Array[fx.Int32, E * MW, 16]
        base: fx.Array[fx.Int32, E, 16]
        sums: fx.Array[fx.Int32, 32, 16]

    return PlanLds


@flyc.kernel
def _plan(
    IDS: fx.Pointer,
    X: fx.Pointer,
    X8: fx.Pointer,
    X8S: fx.Pointer,
    ORD: fx.Pointer,
    INV: fx.Pointer,
    TIL: fx.Pointer,
    NTL: fx.Pointer,
    ACC: fx.Pointer,
    M: fx.Constexpr[int],
    D: fx.Constexpr[int],
    E: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
    MW: fx.Constexpr[int],
    ATOM: fx.Constexpr[int],
):
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wave = _uniform(tid // 64)
    bid = fx.Int32(fx.gpu.block_idx.x)
    R = M * TOP
    lds = fx.SharedAllocator().allocate(_plan_struct(E, MW))
    mask = fx.recast_iter(fx.Int32, lds.mask._ptr)
    base = fx.recast_iter(fx.Int32, lds.base._ptr)
    sums = fx.recast_iter(fx.Int32, lds.sums._ptr)
    if True:
        if bid > 0:
            # token bid - 1 to MXFP8: a 32-group a thread
            t = bid - 1
            G = D // 32
            for g0 in range_constexpr(0, G, _THREADS):
                g = tid + g0
                if g < G:
                    xv = [_vec4(X, t * (D // 2) + g * 16 + 4 * q) for q in range_constexpr(4)]
                    ex, words = _mxfp8(xv)
                    for q in range_constexpr(8):
                        _p(X8, fx.Int32)[t * (D // 4) + g * 8 + q] = words[q]
                    _p(X8S, fx.Int32)[t * G + g] = ex
            if const_expr(ATOM == 2):
                # the token's bf16 output row, which down adds its weighted rows into
                for c0 in range_constexpr(0, D // 2, _THREADS):
                    if tid + c0 < D // 2:
                        _p(ACC, fx.Int32)[t * (D // 2) + c0 + tid] = fx.Int32(0)
            elif const_expr(ATOM):
                # the token's output accumulator, which down adds its weighted rows into
                for c0 in range_constexpr(0, D, _THREADS):
                    if tid + c0 < D:
                        _p(ACC, fx.Float32)[t * D + c0 + tid] = fx.Float32(0.0)
        else:
            # the thread's ids, loaded once up front: their latency overlaps the mask clear
            idv = {}
            for p0 in range_constexpr(0, R, _THREADS):
                pi = fx.min(tid + p0, R - 1)
                # the last column is the shared expert E - 1 whatever topk_ids holds there: not read
                idv[p0] = ((pi % TOP) == TOP - 1).select(fx.Int32(E - 1), _p(IDS, fx.Int32)[pi])
            for i0 in range_constexpr(0, E * MW, _THREADS):
                if tid + i0 < E * MW:
                    fx.ptr_store(fx.Int32(0), mask + (tid + i0))
            fx.gpu.barrier()
            for p0 in range_constexpr(0, R, _THREADS):
                p = tid + p0
                if p < R:
                    t = p // TOP
                    e = idv[p0]
                    fx.llvm.atomic_or(
                        mask + (e * MW + t // 32), fx.Int32(1) << (t % 32), syncscope="workgroup"
                    )
            fx.gpu.barrier()
            # 64 experts a wave per round: counts, pick tiles, their prefixes
            NC = (E + 63) // 64
            MT = (M + 15) // 16
            for r0 in range_constexpr(0, NC, _THREADS // 64):
                ch = wave + r0
                e = lane + 64 * ch
                ev = e < E
                es = ev.select(e, fx.Int32(0))
                count = fx.Int32(0)
                for w in range_constexpr(MW):
                    count = count + _popc(fx.ptr_load(mask + (es * MW + w)))
                count = ev.select(count, fx.Int32(0))
                ntile = (count + 15) >> 4
                incl = _lane_prefix(count, lane)
                tincl = _lane_prefix(ntile, lane)
                aincl = _lane_prefix((count > 0).select(fx.Int32(1), fx.Int32(0)), lane)
                if (ch < NC) & (lane == 63):
                    fx.ptr_store(incl, sums + 2 * ch)
                    fx.ptr_store(tincl, sums + 2 * ch + 1)
                    fx.ptr_store(aincl, sums + 16 + ch)
            fx.gpu.barrier()
            for r0 in range_constexpr(0, NC, _THREADS // 64):
                ch = wave + r0
                e = lane + 64 * ch
                ev = e < E
                es = ev.select(e, fx.Int32(0))
                count = fx.Int32(0)
                for w in range_constexpr(MW):
                    count = count + _popc(fx.ptr_load(mask + (es * MW + w)))
                count = ev.select(count, fx.Int32(0))
                ntile = (count + 15) >> 4
                incl = _lane_prefix(count, lane)
                tincl = _lane_prefix(ntile, lane)
                first = fx.Int32(0)
                tile0 = fx.Int32(0)
                for j in range_constexpr(NC):
                    if const_expr(j < NC - 1):
                        first = first + (j < ch).select(fx.ptr_load(sums + 2 * j), fx.Int32(0))
                        tile0 = tile0 + (j < ch).select(fx.ptr_load(sums + 2 * j + 1), fx.Int32(0))
                pos0 = first + incl - count
                tf = tile0 + tincl - ntile
                if ev:
                    fx.ptr_store(pos0, base + e)
                for j in range_constexpr(MT):
                    if ev & (j < ntile):
                        rem = count - 16 * j
                        _p(TIL, fx.Int32)[(tf + j) * 4] = e
                        _p(TIL, fx.Int32)[(tf + j) * 4 + 1] = pos0 + 16 * j
                        _p(TIL, fx.Int32)[(tf + j) * 4 + 2] = (rem > 16).select(fx.Int32(16), rem)
                if (ch == NC - 1) & (lane == 63):
                    _p(NTL, fx.Int32)[0] = tile0 + tincl
                    nact = fx.Int32(0)
                    for j in range_constexpr(NC):
                        nact = nact + fx.ptr_load(sums + 16 + j)
                    _p(NTL, fx.Int32)[1] = nact
            fx.gpu.barrier()
            for p0 in range_constexpr(0, R, _THREADS):
                p = tid + p0
                if p < R:
                    t = p // TOP
                    e = idv[p0]
                    rank = fx.Int32(0)
                    for w in range_constexpr(MW):
                        word = fx.ptr_load(mask + (e * MW + w))
                        lo = t - 32 * w
                        keep = (lo >= 32).select(
                            fx.Int32(-1), (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0))
                        )
                        rank = rank + _popc(word & keep)
                    pos = fx.ptr_load(base + e) + rank
                    _p(ORD, fx.Int32)[pos] = p
                    _p(INV, fx.Int32)[p] = pos


@flyc.kernel
def _live(
    WS1: fx.Pointer,
    LIVE: fx.Pointer,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    ND: fx.Constexpr[int],
):
    # block e: expert e's 16-column tiles up to the last one with a nonzero w1 scale. A tile past it
    # (the zero padding of a sharded intermediate size) scales its weights by 2^-127: its SwiGLU
    # output is zero in fp32, and the stages skip it.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    bid = fx.Int32(fx.gpu.block_idx.x)
    lds = fx.SharedAllocator().allocate(_plan_struct(1, 1))
    sums = fx.recast_iter(fx.Int32, lds.sums._ptr)
    if True:
        e = bid
        NT16 = I // 16
        SCT = D // 256 * 64  # scale int32 of a 16-column tile
        if tid == 0:
            fx.ptr_store(fx.Int32(0), sums)
        sb = (e * (2 * I * (D // 32)) >> 2) + (NT16 - ND) * SCT
        bits = fx.Int32(0)  # bit t: tile NT16 - ND + t has a nonzero scale
        for r0 in range_constexpr(0, ND * SCT, 4 * _THREADS):
            i = tid * 4 + r0
            if const_expr(r0 + 4 * _THREADS > ND * SCT):
                i = fx.min(i, ND * SCT - 4)
            v = _vec4(WS1, sb + i)
            nz = (v[0] | v[1] | v[2] | v[3]) != 0
            bits = bits | nz.select(fx.Int32(1) << (i // SCT), fx.Int32(0))
        for o in (1, 2, 4, 8, 16, 32):
            bits = bits | fx.Int32(fx.gpu.shuffle_xor(bits, o, 64))
        fx.gpu.barrier()
        if lane == 0:
            fx.llvm.atomic_or(sums, bits, syncscope="workgroup")
        fx.gpu.barrier()
        if tid == 0:
            word = fx.ptr_load(sums)
            live = fx.Int32(NT16 - ND)
            for t in range_constexpr(ND):
                live = (((word >> t) & 1) != 0).select(fx.Int32(NT16 - ND + t + 1), live)
            if const_expr(_DBG == 1):
                live = fx.Int32(NT16)
            _p(LIVE, fx.Int32)[e] = live


def _ug_struct(nsc):
    @fx.struct
    class UgLds:
        red: fx.Array[fx.Float32, 4 * 4 * 4 * 64, 16]
        yl: fx.Array[fx.Float32, 16 * 33, 16]
        sc: fx.Array[fx.Int32, nsc, 16]

    return UgLds


@flyc.kernel
def _ug(
    TIL: fx.Pointer,
    NTL: fx.Pointer,
    ORD: fx.Pointer,
    X8: fx.Pointer,
    X8S: fx.Pointer,
    W1: fx.Pointer,
    WS1: fx.Pointer,
    Y8: fx.Pointer,
    Y8S: fx.Pointer,
    LIVE: fx.Pointer,
    LIM: fx.Float32,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
    GB: fx.Constexpr[int],
    PF: fx.Constexpr[int],
    NT: fx.Constexpr[int],
    NB: fx.Constexpr[int],
    SB: fx.Constexpr[int],
    MAP: fx.Constexpr[int],
):
    # persistent: block bid runs tasks bid, bid + NB, ..; a task: pick tile x GB groups of 32
    # intermediate columns. The 4 waves split K; a wave holds its K quarter of the tile's rows and
    # streams the groups' gate and up tiles, prefetching PF chunks ahead across group boundaries.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    kw = _uniform(tid // 64)
    bid = fx.Int32(fx.gpu.block_idx.x)
    SCT = D // 256 * 64  # scale int32 of a 16-column tile
    lds = fx.SharedAllocator().allocate(_ug_struct(2 * GB * SCT))
    red = fx.recast_iter(fx.Float32, lds.red._ptr)
    yl = fx.recast_iter(fx.Float32, lds.yl._ptr)
    scl = fx.recast_iter(fx.Int32, lds.sc._ptr)
    ntl = _uniform(_p(NTL, fx.Int32)[0])
    r = lane % 16
    lg = lane // 16
    CK = D // 128
    NK = CK // 4
    NGB = I // 32 // GB
    c0 = kw * NK
    # MAP: blocks numbered XCD-contiguously (the hardware deals block ids to the 8 XCDs in turn) and
    # tasks column-group-major, so a hot expert's tiles with the same weight columns run together on
    # one XCD and share its L2
    # (chosen at run time: when the tiles outnumber the live experts by 1/8 or more)
    hot = fx.Int32(0) != 0
    if const_expr(MAP):
        nact = _uniform(_p(NTL, fx.Int32)[1])
        hot = (ntl - nact) * 8 >= nact
    lb = hot.select((bid % 8) * (NB // 8) + bid // 8, bid)
    for lin in range(lb, ntl * NGB, NB):
        tile = fx.Int32(fx.Uint32(lin) // fx.Uint32(NGB))
        gb = lin - tile * NGB
        if const_expr(MAP):
            gbh = fx.Int32(fx.Uint32(lin) // fx.Uint32(ntl))
            tile = hot.select(lin - gbh * ntl, tile)
            gb = hot.select(gbh, gb)
        e = _uniform(_p(TIL, fx.Int32)[tile * 4])
        f = _uniform(_p(TIL, fx.Int32)[tile * 4 + 1])
        c = _uniform(_p(TIL, fx.Int32)[tile * 4 + 2])
        # a task past the expert's last live 16-column tile: nothing to compute, and down skips its columns
        live = _uniform(_p(LIVE, fx.Int32)[e])
        if const_expr(_DBG == 2):
            live = fx.Int32(I // 16)
        if gb * (2 * GB) < live:
            wb0 = e * (I * D // 4) + lane * 4
            # the task's weight scales (its 2 GB tiles, contiguous) staged in LDS
            # (the previous task's scale reads finished before its epilogue's barriers)
            stg = _stage_ld(WS1, (e * (2 * I * (D // 32)) >> 2) + gb * (2 * GB * SCT), 2 * GB * SCT, tid, NT)

            def wloads(step, gb=gb, wb0=wb0):
                gi, i = step // NK, step % NK
                g = gb * GB + gi
                ck = c0 + i
                ws = []
                for h in range_constexpr(2):
                    wb = wb0 + (2 * g + h) * (2 * CK * 256)
                    ws.append(_vec4(W1, wb + ck * 256, NT))
                    ws.append(_vec4(W1, wb + (CK + ck) * 256, NT))
                return ws

            NS = GB * NK
            q = {}
            for st in range_constexpr(min(PF, NS)):
                q[st] = wloads(st)
            pos = f + fx.min(r, c - 1)
            tok = fx.Int32(fx.Uint32(_p(ORD, fx.Int32)[pos]) // fx.Uint32(TOP))
            xb = tok * (D // 4) + lg * 4 + c0 * 32
            xsb = tok * (D // 32) + lg + c0 * 4
            a8 = []
            sa = []
            for i in range_constexpr(NK):
                if const_expr(_NOA):
                    x0 = fx.Vector.from_elements([xb + i, xb, xb, xb], fx.Int32)
                    x1 = x0
                else:
                    x0 = _vec4(X8, xb + i * 32)
                    x1 = _vec4(X8, xb + i * 32 + 16)
                a8.append(
                    fx.Vector.from_elements(
                        [x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]], fx.Int32
                    )
                )
                sa.append(_p(X8S, fx.Int32)[xsb + i * 4])
            _stage_st(stg, scl)
            fx.gpu.barrier()  # the staged scales
            for gi in range_constexpr(GB):
                g = gb * GB + gi
                accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(4)]
                for i in range_constexpr(NK):
                    st = gi * NK + i
                    if const_expr(st + PF < NS):
                        q[st + PF] = wloads(st + PF)
                    if const_expr(SB):
                        rocdl.sched_barrier(0)
                    ws = q.pop(st)
                    sc = [
                        fx.ptr_load(scl + ((2 * gi + h) * SCT + ((c0 + i) >> 1) * 64 + lg * 16 + r))
                        for h in range_constexpr(2)
                    ]
                    ob = (i % 2) * 2  # c0 is even (NK even)
                    for h in range_constexpr(2):
                        accs[2 * h] = _mfma_mx(a8[i], ws[2 * h], accs[2 * h], sa[i], sc[h], ob)
                        accs[2 * h + 1] = _mfma_mx(
                            a8[i], ws[2 * h + 1], accs[2 * h + 1], sa[i], sc[h], ob + 1
                        )
                for a in range_constexpr(4):
                    for j in range_constexpr(4):
                        fx.ptr_store(accs[a][j], red + (((kw * 4 + a) * 4 + j) * 64 + lane))
                fx.gpu.barrier()
                # wave kw sums MFMA row j = kw of every lane group, in wave order
                s = [fx.Float32(0.0) for _ in range_constexpr(4)]
                for a in range_constexpr(4):
                    for w in range_constexpr(4):
                        s[a] = s[a] + fx.ptr_load(red + (((w * 4 + a) * 4 + kw) * 64 + lane))
                row = lg * 4 + kw
                for h in range_constexpr(2):
                    y = fx.Float32(fx.BFloat16(_swiglu(s[2 * h], s[2 * h + 1], LIM)))
                    fx.ptr_store(y, yl + (row * 33 + h * 16 + r))
                fx.gpu.barrier()
                if kw == 0:
                    # lane: row lane // 4, 8 columns (lane % 4) * 8 ..
                    rr = lane // 4
                    qq = lane % 4
                    vals = [fx.ptr_load(yl + (rr * 33 + qq * 8 + k)) for k in range_constexpr(8)]
                    m = _fmax_xor(_amax_bits(vals), (1, 2))
                    ex, inv = _e8m0_scale(m)
                    w0 = _fp8x4(vals[0:4], inv)
                    w1 = _fp8x4(vals[4:8], inv)
                    if rr < c:
                        prow = f + rr
                        _p(Y8, fx.Int32)[prow * (I // 4) + g * 8 + qq * 2] = w0
                        _p(Y8, fx.Int32)[prow * (I // 4) + g * 8 + qq * 2 + 1] = w1
                        if qq == 0:
                            _p(Y8S, fx.Int32)[prow * (I // 32) + g] = ex
                if const_expr(gi + 1 < GB):
                    fx.gpu.barrier()  # yl is rewritten by the next group


def _down_struct(nsc):
    @fx.struct
    class DownLds:
        sc: fx.Array[fx.Int32, nsc, 16]

    return DownLds


@flyc.kernel
def _down(
    TIL: fx.Pointer,
    NTL: fx.Pointer,
    Y8: fx.Pointer,
    Y8S: fx.Pointer,
    W2: fx.Pointer,
    WS2: fx.Pointer,
    Z: fx.Pointer,
    LIVE: fx.Pointer,
    ORD: fx.Pointer,
    RW: fx.Pointer,
    D: fx.Constexpr[int],
    I: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
    ATOM: fx.Constexpr[int],
    HB: fx.Constexpr[int],
    PF: fx.Constexpr[int],
    NT: fx.Constexpr[int],
    NB: fx.Constexpr[int],
    SB: fx.Constexpr[int],
    NE: fx.Constexpr[int],
    MAP: fx.Constexpr[int],
):
    # persistent: block bid runs tasks bid, bid + NB, ..; a task: pick tile x HB groups of 64 hidden
    # rows; wave w the 16-row w2 tile 4 * group + w of each. A wave holds the tile's rows (all of K)
    # and streams its w2 tiles, prefetching PF tiles ahead.
    tid = fx.Int32(fx.gpu.thread_idx.x)
    lane = tid % 64
    wv = _uniform(tid // 64)
    bid = fx.Int32(fx.gpu.block_idx.x)
    NHB = D // 64 // HB
    SC2_ = (I // 32 + 7) // 8 * 8
    SCP = 32 * SC2_ // 4  # scale int32 of a pair of 16-row tiles
    lds = fx.SharedAllocator().allocate(_down_struct(2 * HB * SCP))
    scl = fx.recast_iter(fx.Int32, lds.sc._ptr)
    ntl = _uniform(_p(NTL, fx.Int32)[0])
    CK = I // 128
    SC2 = (I // 32 + 7) // 8 * 8
    r = lane % 16
    lg = lane // 16
    hot = fx.Int32(0) != 0  # as in _ug
    if const_expr(MAP):
        nact = _uniform(_p(NTL, fx.Int32)[1])
        hot = (ntl - nact) * 8 >= nact
    lb = hot.select((bid % 8) * (NB // 8) + bid // 8, bid)
    for lin in range(lb, ntl * NHB, NB):
        tile = fx.Int32(fx.Uint32(lin) // fx.Uint32(NHB))
        hb = lin - tile * NHB
        if const_expr(MAP):
            hbh = fx.Int32(fx.Uint32(lin) // fx.Uint32(ntl))
            tile = hot.select(lin - hbh * ntl, tile)
            hb = hot.select(hbh, hb)
        e = _uniform(_p(TIL, fx.Int32)[tile * 4])
        f = _uniform(_p(TIL, fx.Int32)[tile * 4 + 1])
        c = _uniform(_p(TIL, fx.Int32)[tile * 4 + 2])
        # K lanes past the expert's live columns: zero rows, their weights read as zeros from no memory
        kl = _uniform(_p(LIVE, fx.Int32)[e]) * 16
        # an fp4 w2 lane holds K lg * 32 .. of a 128 chunk; an fp8 row lane K lg * 16 .. and 64 + lg * 16 ..
        dead = [(ck * 128 + lg * 32) >= kl for ck in range_constexpr(CK)]
        dead0 = [(ck * 128 + lg * 16) >= kl for ck in range_constexpr(CK)]
        dead1 = [(ck * 128 + 64 + lg * 16) >= kl for ck in range_constexpr(CK)]
        stg = _stage_ld(WS2, ((e * (D * SC2)) >> 2) + hb * (2 * HB * SCP), 2 * HB * SCP, tid, NT)

        def wloads(hi, hb=hb, e=e, dead=dead):
            n16 = (hb * HB + hi) * 4 + wv
            wb = e * (D * I // 8) + n16 * (CK * 256) + lane * 4
            W2N = (D * I // 8) * NE // 4
            ws = [
                _vec4n(W2, dead[ck].select(fx.Int32(W2N * 4), wb + ck * 256), W2N, NT)
                for ck in range_constexpr(CK)
            ]
            return ws

        q = {}
        for hi in range_constexpr(min(PF, HB)):
            q[hi] = wloads(hi)
        pos = f + fx.min(r, c - 1)
        ab = pos * (I // 4) + lg * 4
        av = []
        for ck in range_constexpr(CK):
            x0 = _vec4(Y8, ab + ck * 32)
            x1 = _vec4(Y8, ab + ck * 32 + 16)
            z = fx.Int32(0)
            av.append(
                fx.Vector.from_elements(
                    [dead0[ck].select(z, w) for w in (x0[0], x0[1], x0[2], x0[3])]
                    + [dead1[ck].select(z, w) for w in (x1[0], x1[1], x1[2], x1[3])],
                    fx.Int32,
                )
            )
        sa = [
            dead[ck].select(fx.Int32(127), _p(Y8S, fx.Int32)[pos * (I // 32) + ck * 4 + lg])
            for ck in range_constexpr(CK)
        ]
        fx.gpu.barrier()  # the previous task's scale reads are done
        _stage_st(stg, scl)
        fx.gpu.barrier()  # the staged scales
        if const_expr(ATOM):
            # the lane's 4 output rows: their token and routing weight
            pj = [_p(ORD, fx.Int32)[f + fx.min(lg * 4 + j, c - 1)] for j in range_constexpr(4)]
            tokj = [fx.Int32(fx.Uint32(p) // fx.Uint32(TOP)) for p in pj]
            wj = [_p(RW, fx.Float32)[p] for p in pj]
        for hi in range_constexpr(HB):
            if const_expr(hi + PF < HB):
                q[hi + PF] = wloads(hi + PF)
            if const_expr(SB):
                rocdl.sched_barrier(0)
            ws = q.pop(hi)
            n16 = (hb * HB + hi) * 4 + wv
            # the odd tile of a scale pair: its bytes moved down, so the byte select stays static
            sh = (n16 & 1) * 8
            s4 = (2 * hi + wv // 2) * SCP + lg * 16 + r
            sw = [fx.ptr_load(scl + (s4 + j * 64)) >> sh for j in range_constexpr((CK + 1) // 2)]
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for ck in range_constexpr(CK):
                acc = _mfma_mx(av[ck], ws[ck], acc, sa[ck], sw[ck // 2], (ck % 2) * 2)
            if const_expr(ATOM == 2):
                # bf16 pairs: an even lane adds rows 0, 1 of its column and the next, an odd lane rows 2, 3
                v = [acc[j] * wj[j] for j in range_constexpr(4)]
                ev = (r & 1) == 0
                g0 = _lane_gather(ev.select(v[2], v[0]).bitcast(fx.Int32), lane ^ 1).bitcast(fx.Float32)
                g1 = _lane_gather(ev.select(v[3], v[1]).bitcast(fx.Int32), lane ^ 1).bitcast(fx.Float32)
                col = n16 * 16 + r - (r & 1)
                for h in range_constexpr(2):
                    row = lg * 4 + ev.select(fx.Int32(h), fx.Int32(2 + h))
                    gh = (g0, g1)[h]
                    lo = ev.select(v[h], gh)
                    hi = ev.select(gh, v[2 + h])
                    tk = ev.select(tokj[h], tokj[2 + h])
                    if row < c:
                        pv = fx.Vector.from_elements([fx.BFloat16(lo), fx.BFloat16(hi)], fx.BFloat16)
                        fx.llvm.atomic_add(_rawp(_p(Z, fx.BFloat16) + (tk * D + col)), pv, syncscope="agent")
            for j in range_constexpr(4 if ATOM != 2 else 0):
                row = lg * 4 + j
                if row < c:
                    if const_expr(ATOM):
                        fx.llvm.atomic_add(
                            _p(Z, fx.Float32) + (tokj[j] * D + n16 * 16 + r),
                            acc[j] * wj[j],
                            syncscope="agent",
                        )
                    else:
                        _p(Z, fx.Float32)[(f + row) * D + n16 * 16 + r] = acc[j]


@flyc.kernel
def _combine(
    Z: fx.Pointer,
    INV: fx.Pointer,
    RW: fx.Pointer,
    OUT: fx.Pointer,
    D: fx.Constexpr[int],
    TOP: fx.Constexpr[int],
):
    tid = fx.Int32(fx.gpu.thread_idx.x)
    t = fx.Int32(fx.gpu.block_idx.x)
    pos = [_uniform(_p(INV, fx.Int32)[t * TOP + k]) for k in range_constexpr(TOP)]
    w = [_p(RW, fx.Float32)[t * TOP + k] for k in range_constexpr(TOP)]
    for c0 in range_constexpr(0, D // 4, _THREADS):
        cv = tid + c0
        if cv < D // 4:
            zs = [_vec4(Z, pos[k] * D + cv * 4).bitcast(fx.Float32) for k in range_constexpr(TOP)]
            for h in range_constexpr(4):
                acc = fx.Float32(0.0)
                for k in range_constexpr(TOP):
                    acc = acc + zs[k][h] * w[k]
                _p(OUT, fx.BFloat16)[t * D + cv * 4 + h] = fx.BFloat16(acc)


@flyc.kernel
def _cast(ACC: fx.Pointer, OUT: fx.Pointer, D: fx.Constexpr[int]):
    tid = fx.Int32(fx.gpu.thread_idx.x)
    t = fx.Int32(fx.gpu.block_idx.x)
    for c0 in range_constexpr(0, D // 4, _THREADS):
        cv = tid + c0
        if cv < D // 4:
            z = _vec4(ACC, t * D + cv * 4).bitcast(fx.Float32)
            for h in range_constexpr(4):
                _p(OUT, fx.BFloat16)[t * D + cv * 4 + h] = fx.BFloat16(z[h])


def _rawp(p):
    from flydsl.expr.llvm import _normalize_to_llvm_ptr

    return _normalize_to_llvm_ptr(p)


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr(), assumed_align=16)


@functools.cache
def _build(x_shape, ids_shape, w1_shape, device):
    M, D = x_shape
    TOP = ids_shape[1]
    E = w1_shape[0]
    I = w1_shape[1] // 2
    R = M * TOP
    MW = (M + 31) // 32
    assert D % 1024 == 0 and I % 128 == 0 and M <= 1024 and E <= 512 and (D // 128 // 4) % 2 == 0
    MAXT = min(R, R // 16 + min(E, R))
    NG = I // 32
    PF = 4
    PF2 = 2
    # small batches: more, shorter tasks to fill the CUs; few intermediate groups: longer tasks
    GB = 1 if R <= 256 else (2 if NG >= 16 else NG // 2)
    HB = 8
    NT = _NONTEMPORAL
    NT2 = _NONTEMPORAL
    SB = 1
    NBU = 512
    NBD = 768  # 3 blocks a CU fit down's registers
    if R >= 768 and NG >= 16 and NG % 4 == 0:
        # large batches (hot experts: many tiles of one expert): longer tasks over fewer blocks
        GB, NBU, NBD = (10 if NG % 10 == 0 else 4), 256, 512
        HB = 10 if (D // 64) % 10 == 0 else HB
        NT2 = 0  # hot experts' tiles reread the same w2 tiles on one XCD: keep them in L2
    ATOM = 2  # 2: down adds bf16 pairs into out (zeroed by the plan)
    NBU = min(MAXT * (NG // GB), NBU)
    NBD = min(MAXT * (D // 64 // HB), NBD)
    assert NG % GB == 0 and (D // 64) % HB == 0
    # hot experts (many tiles of one expert, a run-time test): group tiles sharing weights on one XCD;
    # not for few intermediate groups (inter 384: measured slower)
    MAP = 1 if NG >= 16 else 0
    MAPU = MAP if NBU % 8 == 0 else 0
    MAPD = MAP if NBD % 8 == 0 else 0
    ND = min(8, I // 16)  # trailing 16-column tiles the plan checks for zero padding

    @flyc.jit
    def dispatch(
        X: fx.Pointer,
        W1: fx.Pointer,
        W2: fx.Pointer,
        RW: fx.Pointer,
        IDS: fx.Pointer,
        WS1: fx.Pointer,
        WS2: fx.Pointer,
        OUT: fx.Pointer,
        X8: fx.Pointer,
        X8S: fx.Pointer,
        ORD: fx.Pointer,
        INV: fx.Pointer,
        TIL: fx.Pointer,
        NTL: fx.Pointer,
        Y8: fx.Pointer,
        Y8S: fx.Pointer,
        Z: fx.Pointer,
        LIVE: fx.Pointer,
        LIM: fx.Float32,
        execute: fx.Int32,
        stream: fx.Stream,
    ):
        if execute != 0:
            _plan(
                IDS, X, X8, X8S, ORD, INV, TIL, NTL, (OUT, Z)[0 if ATOM == 2 else 1], M, D, E, TOP, MW, ATOM
            ).launch(grid=(1 + M,), block=(_THREADS,), stream=stream)
            _ug(
                TIL, NTL, ORD, X8, X8S, W1, WS1, Y8, Y8S, LIVE, LIM, D, I, TOP, GB, PF, NT, NBU, SB, MAPU
            ).launch(grid=(NBU,), block=(_THREADS,), stream=stream)
            _down(
                TIL,
                NTL,
                Y8,
                Y8S,
                W2,
                WS2,
                (OUT, Z)[0 if ATOM == 2 else 1],
                LIVE,
                ORD,
                RW,
                D,
                I,
                TOP,
                ATOM,
                HB,
                PF2,
                NT2,
                NBD,
                SB,
                E,
                MAPD,
            ).launch(grid=(NBD,), block=(_THREADS,), stream=stream)
            if const_expr(ATOM == 2):
                pass
            elif const_expr(ATOM):
                _cast(Z, OUT, D).launch(grid=(M,), block=(_THREADS,), stream=stream)
            else:
                _combine(Z, INV, RW, OUT, D, TOP).launch(grid=(M,), block=(_THREADS,), stream=stream)

    null = flyc.from_c_void_p(fx.Uint8, 0, assumed_align=16)
    options = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}
    compiled = flyc.compile[options](dispatch, *([null] * 18), 10.0, 0, fx.Stream(None))

    sizes = {
        "x8": (M * D // 4, torch.int32),
        "x8s": (M * D // 32, torch.int32),
        "ord": (R, torch.int32),
        "inv": (R, torch.int32),
        "til": (MAXT * 4, torch.int32),
        "ntl": (4, torch.int32),
        "y8": (R * I // 4, torch.int32),
        "y8s": (R * I // 32, torch.int32),
        "z": ((0 if ATOM == 2 else M if ATOM else R) * D + 4, torch.float32),
    }

    @flyc.jit
    def detect(WS1: fx.Pointer, LIVE: fx.Pointer, execute: fx.Int32, stream: fx.Stream):
        if execute != 0:
            _live(WS1, LIVE, D, I, ND).launch(grid=(E,), block=(_THREADS,), stream=stream)

    detect_compiled = flyc.compile[options](detect, null, null, 0, fx.Stream(None))

    def live_tiles(w1_scale, stream):
        # each expert's live 16-column tiles: a function of the weights alone, found once per scale
        # tensor (its storage and version: an in-place write finds them again); no host sync, so a
        # first call inside a graph capture records the search with the step
        key = (w1_scale.data_ptr(), w1_scale._version, E, I, D)
        live = _LIVE_TILES.get(key)
        if live is None:
            live = torch.empty((E,), dtype=torch.int32, device=w1_scale.device)
            detect_compiled(_ptr(w1_scale), _ptr(live), 1, stream)
            _LIVE_TILES[key] = live
        return live

    def launch(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit, out):
        limit = float("inf") if swiglu_limit is None else swiglu_limit
        stream = fx.Stream(torch.cuda.current_stream(hidden_states.device))
        dev = hidden_states.device
        zk = {3: sizes.keys(), 4: ("y8s",), 5: ("y8",)}.get(_DBG, ())
        s = {
            k: (torch.zeros if k in zk else torch.empty)((n,), dtype=dt, device=dev)
            for k, (n, dt) in sizes.items()
        }
        s["live"] = live_tiles(w1_scale, stream)
        inputs = (hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, out)
        scratch = tuple(s[k] for k in ("x8", "x8s", "ord", "inv", "til", "ntl", "y8", "y8s", "z", "live"))
        compiled(*(_ptr(t) for t in inputs + scratch), limit, 1, stream)
        if _DBG:
            _LAST.update(s)

    return launch


def run(*, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit, out):
    launch = _build(hidden_states.shape, topk_ids.shape, w1.shape, hidden_states.device)
    launch(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit, out)
