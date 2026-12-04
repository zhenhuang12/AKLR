"""Starting point for gemm_a8w8_blockscale_fnuz: aiter's Triton block-scaled fp8 GEMM
(aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8_blockscale.py, MIT) without its split-K, with the
launch aiter gives it on gfx942 at a prefill's M (128 x 128 x 128 tiles, 4 warps, 2 stages). Each program
computes one BLOCK_M x BLOCK_N tile of out = (a * a_scale) @ (b * b_scale)^T: per 128-wide K block an fp8
dot of a's rows with b's rows, times the 1 x 128 scale of a's rows and the 128 x 128 scale of b's block. The
operands are read in the e4m3fnuz format the call holds them in, which gfx942's fp8 MFMA reads."""

import torch
import triton
import triton.language as tl

GROUP_K = 128
GROUP_N = 128


@triton.jit
def _gemm_a8w8_blockscale_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_ascale_m,
    stride_ascale_k,
    stride_bscale_n,
    stride_bscale_k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SCALE_GROUP_N: tl.constexpr,
):
    # grouped ordering of the tiles, for L2 reuse of b
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_k = tl.arange(0, BLOCK_K)
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    a_scale_ptrs = a_scale_ptr + offs_am * stride_ascale_m
    b_scale_ptrs = b_scale_ptr + (offs_bn // SCALE_GROUP_N) * stride_bscale_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # K is a multiple of 128 by the contract, and BLOCK_K is one scale block
    for _ in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=2):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        a_s = tl.load(a_scale_ptrs)
        b_s = tl.load(b_scale_ptrs)
        acc += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        a_scale_ptrs += stride_ascale_k
        b_scale_ptrs += stride_bscale_k

    c = acc.to(c_ptr.type.element_ty)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def run(*, a, b, a_scale, b_scale, out_dtype=None, out=None):
    m, k = a.shape
    n = b.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype or torch.bfloat16, device=a.device)
    block_m, block_n, block_k = 128, 128, GROUP_K
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _gemm_a8w8_blockscale_kernel[grid](
        a,
        b,
        out,
        a_scale,
        b_scale,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(0),
        b_scale.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_SIZE_M=8,
        SCALE_GROUP_N=GROUP_N,
        num_warps=4,
        num_stages=2,
        waves_per_eu=2,
        matrix_instr_nonkdim=16,
    )
