"""A name pattern of an AKLR schema claims a kernel by the kernel's own function name, never another library's."""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))
import inputs  # noqa: E402

META = {"path": "aklr/x.json", "contract": "relay_gather"}
# what a hip schema whose source writes `__global__ void copy_kernel(` gives
TREE = {"exact": {}, "writers": {}, "defined": {}, "shapes": [], "patterns": [("*copy_kernel*", META)]}
TORCH = (
    "void at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::"
    "direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}> >(int, at::native::direct_copy_kernel_cuda) "
    "[clone .kd]"
)


@pytest.mark.parametrize(
    "kernel",
    [
        TORCH,
        "void at::native::copy_kernel<float>(float*, long)",
        "void aiter::copy_kernel<c10::BFloat16>(c10::BFloat16*, long)",
        "_ZN2at6native11copy_kernelEPfl",
        # torch's, in an anonymous namespace: the name is only in what it was instantiated with
        "void (anonymous namespace)::elementwise_kernel<at::native::bfloat16_copy_kernel_cuda>(int)",
    ],
)
def test_another_librarys_copy_kernel_is_not_aklrs(kernel):
    assert inputs.aklr_of(TREE, kernel) == ([], None)


@pytest.mark.parametrize(
    "kernel",
    [
        "copy_kernel",
        "(anonymous namespace)::copy_kernel((anonymous namespace)::Params)",
        "void (anonymous namespace)::copy_kernel<4>((anonymous namespace)::Params) [clone .kd]",
        "_ZN12_GLOBAL__N_111copy_kernelENS_6ParamsE",
        "dspark::copy_kernel(dspark::Params)",
    ],
)
def test_aklrs_own_copy_kernel_still_is(kernel):
    assert inputs.aklr_of(TREE, kernel) == ([META], "name pattern")
