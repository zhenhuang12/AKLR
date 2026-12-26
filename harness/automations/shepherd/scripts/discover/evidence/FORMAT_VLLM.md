
## vLLM samples: items[].origin

SGLang is judged as above. Where a vLLM sample would end as `unknown`, three more steps are tried, and `basis` names
the step used:

1. several sources define a function of the name (such as `_fwd_kernel`): if every launch comes from a file of one of
   them, it is that one's (`framework` or `aiter`);
2. NCCL / RCCL collective kernels, or names no source writes whose launches are all under an `aten::` operator
   (MIOpen convolution, rocBLAS, runtime copies): `torch`. What can be replaced is the call at `launched_from`;
3. else `unknown`, with which case it is in `basis`: judge by the call at `launched_from`, and do not assume it is
   torch's or AITER's.
