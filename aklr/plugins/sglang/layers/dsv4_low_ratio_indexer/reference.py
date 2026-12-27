# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""dsv4_low_ratio_indexer_decode_topk from its arithmetic.

A 64-slot page of the pool holds, for slot s and dims [32 c, 32 c + 32) (chunk c), 16 bytes of E2M1 codes (the lower
nibble the even dim) and one E8M0 scale. Their byte offsets in the page's flat payload (4096 bytes) and scales
(256 bytes):

- page-64 (``page8`` False, sglang's split FlyDSL layout): payload ``c * 1024 + s * 16``, scale
  ``c * 64 + (s % 16) * 4 + s // 16`` (the slot axis a 16 x 4 tile transposed);
- page8 (aiter's row-group layout, eight 8-slot pages; q = s // 8, t = s % 8): payload
  ``q * 512 + ((t % 4) * 4 + c) * 32 + (t // 4) * 16``, scale ``q * 32 + c * 8 + t``.

A dim's value is its E2M1 code times 2 ** (scale - 127); the query's alike, its scale of head h and chunk c at
``q_scale[row, 0, c, h % 16, h // 16]``. Row r's score of key j < seq_lens[r] is
sum_h weights[r, h] * relu(q[r, h] . k_j), each dot product in float64 (exact for these codes and scales), the sum
then rounded to float32. The row selects every visible key when seq_lens[r] <= topk, else its topk highest; out
holds their slots page_table[r, j // 64] * 64 + j % 64, then -1.
"""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["GUARD_COLUMNS", "HEAD_DIM", "PAGE_SLOTS", "Dsv4LowRatioIndexerDecodeTopkReference"]

HEAD_DIM = 128
PAGE_SLOTS = 64
GUARD_COLUMNS = 4  # the row-group kernel's lookahead past a row's padded pages
_CHUNKS = HEAD_DIM // 32
_PAGE_BYTES = PAGE_SLOTS * HEAD_DIM // 2
_PAGE_SCALES = PAGE_SLOTS * _CHUNKS
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# pages whose keys are decoded at once: 256 x 64 keys x 128 float64 dims, 16 MiB
_PAGES_A_STEP = 256
# a selection is right where its scores tie with the reference's within this share of the row's largest score:
# two right kernels sum the 32 heads' weighted products in different orders, and aiter's in float32
_TIE = 2.0**-14


def _e2m1(codes: torch.Tensor) -> torch.Tensor:
    """Bytes [..., n] -> float64 [..., 2 n], the lower nibble first."""
    table = torch.tensor(_E2M1, dtype=torch.float64, device=codes.device)
    codes = codes.long()
    return table[torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)]


def _e8m0(codes: torch.Tensor) -> torch.Tensor:
    return torch.exp2(codes.to(torch.float64) - 127.0)


def _keys(k_payload, k_scale, pages, page8):
    """The pages' keys, [pages * 64, 128] float64, slot by slot."""
    n_pages = k_payload.shape[0]
    payload = k_payload.view(torch.uint8).reshape(n_pages, _PAGE_BYTES)[pages]
    scales = k_scale.view(torch.uint8).reshape(n_pages, _PAGE_SCALES)[pages]
    n = pages.numel()
    if page8:
        # [page, q, t % 4, c, t // 4, byte] -> [page, q, t // 4, t % 4, c, byte]
        payload = payload.view(n, 8, 4, _CHUNKS, 2, 16).permute(0, 1, 4, 2, 3, 5)
        scales = scales.view(n, 8, _CHUNKS, 8).permute(0, 1, 3, 2)
    else:
        payload = payload.view(n, _CHUNKS, PAGE_SLOTS, 16).transpose(1, 2)
        # [page, c, s % 16, s // 16] -> [page, s // 16, s % 16, c]
        scales = scales.view(n, _CHUNKS, 16, 4).permute(0, 3, 2, 1)
    values = _e2m1(payload.reshape(n * PAGE_SLOTS, _CHUNKS, 16))  # [keys, c, 32]
    values = values * _e8m0(scales.reshape(n * PAGE_SLOTS, _CHUNKS))[..., None]
    return values.reshape(n * PAGE_SLOTS, HEAD_DIM)


def _queries(q_fp4, q_scale):
    """[rows, heads, 128] float64."""
    rows, heads = q_fp4.shape[:2]
    values = _e2m1(q_fp4.view(torch.uint8)).view(rows, heads, _CHUNKS, 32)
    h = torch.arange(heads, device=q_fp4.device)
    scales = _e8m0(
        q_scale.view(torch.uint8).reshape(rows, _CHUNKS, 16, 4)[:, :, h % 16, h // 16]
    )  # [rows, c, h]
    return (values * scales.transpose(1, 2)[..., None]).view(rows, heads, HEAD_DIM)


def _scores(q, weights, k_payload, k_scale, table_row, length, page8):
    """[rows, length] float32 scores of a request's rows against its first ``length`` keys."""
    out = torch.empty((q.shape[0], length), dtype=torch.float32, device=q.device)
    pages = -(-length // PAGE_SLOTS)
    for first in range(0, pages, _PAGES_A_STEP):
        last = min(first + _PAGES_A_STEP, pages)
        keys = _keys(k_payload, k_scale, table_row[first:last].long(), page8)
        lo, hi = first * PAGE_SLOTS, min(last * PAGE_SLOTS, length)
        dots = torch.einsum("rhd,kd->rhk", q, keys[: hi - lo]).clamp_min_(0.0)
        out[:, lo:hi] = torch.einsum("rh,rhk->rk", weights, dots).float()
    return out


class Dsv4LowRatioIndexerDecodeTopkReference(OpReference):
    def reference(
        self, *, q_fp4, q_scale, weights, k_payload, k_scale, page_table, seq_lens, out, page8=False, **_
    ):
        """The right selection, from the math, never writing the call's tensors. Returns ``out`` (every row's
        selected slots ascending, then -1) and, for check, each row's scores ``out_scores`` and the slot of each
        position ``out_slots`` ([rows, longest row], -inf and -1 past a row's keys)."""
        rows, topk = out.shape
        q = _queries(q_fp4, q_scale)
        w = weights.to(torch.float64)
        lens = [int(v) for v in seq_lens.tolist()]
        width = max(lens, default=0)
        scores = torch.full((rows, width), float("-inf"), dtype=torch.float32, device=out.device)
        slots = torch.full((rows, width), -1, dtype=torch.int64, device=out.device)
        selected = torch.full((rows, topk), -1, dtype=torch.int64, device=out.device)
        positions = torch.arange(width, device=out.device)
        for r, length in enumerate(lens):
            if length == 0:
                continue
            row_scores = _scores(
                q[r : r + 1], w[r : r + 1], k_payload, k_scale, page_table[r], length, page8
            )[0]
            scores[r, :length] = row_scores
            j = positions[:length]
            slots[r, :length] = page_table[r, j // PAGE_SLOTS].long() * PAGE_SLOTS + j % PAGE_SLOTS
            if length <= topk:
                chosen = j
            else:
                # float32 ranks as stored; a tie goes to the earlier position
                chosen = row_scores.argsort(descending=True, stable=True)[:topk]
            picked = slots[r, chosen].sort().values
            selected[r, : picked.numel()] = picked
        return {"out": selected.to(out.dtype), "out_scores": scores, "out_slots": slots}

    def check(self, outputs, expected, schema):
        """Each row's selection read through the reference's scores: as many distinct slots as the reference's,
        each a slot of a visible key, -1 in the rest; a row with every key selected holds exactly them, a longer
        row only keys scoring at least its topk-th best less a tie (``_TIE`` of the row's largest score)."""
        got, want = outputs["out"].long(), expected["out"].long()
        scores, slots = expected["out_scores"], expected["out_slots"]
        if got.shape != want.shape:
            return {"out": f"shape {tuple(got.shape)}, expected {tuple(want.shape)}"}
        topk = got.shape[1]
        for r in range(got.shape[0]):
            row, ref = got[r], want[r]
            picked, n = row[row >= 0], int((ref >= 0).sum())
            if picked.numel() != n or bool((row < -1).any()):
                return {"out": f"row {r}: {picked.numel()} slots and -1 in the rest, expected {n}"}
            if picked.unique().numel() != n:
                return {"out": f"row {r}: a slot selected twice"}
            if n == 0:
                continue
            length = int((slots[r] >= 0).sum())
            ordered, order = slots[r, :length].sort()
            at = torch.searchsorted(ordered, picked).clamp_max(length - 1)
            if not bool((ordered[at] == picked).all()):
                return {"out": f"row {r}: a slot of no key the row sees"}
            if length <= topk:
                continue  # every visible key, each once
            row_scores = scores[r, order[at]]
            kth = scores[r, :length].topk(topk).values[-1]
            tie = scores[r, :length].abs().max() * _TIE
            if bool((row_scores < kth - tie).any()):
                worst = float(row_scores.min())
                return {
                    "out": f"row {r}: a key scoring {worst:g} below its top-{topk}'s {float(kth):g} past a tie"
                }
        return {}
