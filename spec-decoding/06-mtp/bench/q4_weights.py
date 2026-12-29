"""Apply the K3 W4G32 weight selection to the Qwen4 text and MTP modules."""

from concurrent.futures import ThreadPoolExecutor

from buddy.compiler.graph.transform.k3_w4 import (
    NB,
    G,
    dequantize_q4,
    quantize_q4,
)


def storage(name, weight):
    if "ngram_embedding" in name:
        return "checkpoint_ngram"
    if ".self_attn.indexer." in name:
        return "indexer_unused_on_k3"
    if name.endswith(".mlp.gate.weight"):
        return "router_bf16"
    if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
        return "expert_int4"
    if ".shared_expert." in name and weight.ndim == 2:
        return "shared_expert_int4"
    if (
        name.endswith(".weight")
        and "embed_tokens" not in name
        and weight.ndim == 2
        and weight.shape[0] % NB == 0
        and weight.shape[1] % G == 0
    ):
        return "linear_int4"
    return "f32"


def replace_tile(tile):
    # Independent output columns have independent scales. W is [N, K] in
    # Transformers, and the quantizer takes [K, N].
    tile[:] = dequantize_q4(*quantize_q4(tile.T)).T


def quantize_in_place(parameter, pool):
    weights = parameter.detach().numpy()
    weights = weights.reshape(-1, *weights.shape[-2:])
    tiles = (
        matrix[start : start + 512]
        for matrix in weights
        for start in range(0, len(matrix), 512)
    )
    list(pool.map(replace_tile, tiles))


def replace_selected(named_parameters, threads):
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for name, weight in named_parameters:
            if storage(name, weight).endswith("_int4"):
                quantize_in_place(weight, pool)
