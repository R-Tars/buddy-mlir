"""Compare recorded runtime drafts with the dequantized PyTorch MTP."""

import argparse
import json
import struct
import sys
from pathlib import Path

import torch
from q4_weights import replace_selected
from transformers import AutoConfig

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "02-screening/scripts")
)
from accept import Checkpoint, Mtp  # noqa: E402

HEADER = struct.Struct("=iii")


def records(path, streams, shape):
    size = 4 * (streams + 2 * shape[1] * shape[2] * shape[3])
    with path.open("rb") as file:
        while raw := file.read(HEADER.size):
            pos, token, steps = HEADER.unpack(raw)
            if not 0 <= pos < shape[2] or not 0 < steps <= 3:
                raise ValueError("invalid draft trace header")
            data = torch.frombuffer(
                bytearray(file.read(size)), dtype=torch.float32
            )
            hidden, cache = data.split((streams, size // 4 - streams))
            key, value = cache.reshape(2, *shape)
            ids = struct.unpack(f"={steps}i", file.read(4 * steps))
            yield pos, token, ids, hidden[None], key, value


def reference(model, threads):
    config = AutoConfig.from_pretrained(
        model, local_files_only=True
    ).get_text_config()
    config._experts_implementation = "grouped_mm"
    load = Checkpoint(model)
    mtp = Mtp(config, load)
    embed, head = load("embed_tokens.weight"), load("lm_head.weight")
    params = [
        *(
            (f"mtp.layers.0.{name}", tensor)
            for name, tensor in mtp.layer.named_parameters()
        ),
        *(
            (f"mtp.hyper_connection_mixer.{name}", tensor)
            for name, tensor in mtp.mixer.named_parameters()
        ),
        *(
            (f"mtp.fc_{name}.weight", tensor)
            for name, tensor in mtp.fcs.items()
        ),
        ("lm_head.weight", head),
    ]
    replace_selected(params, threads)
    return mtp, embed, head


@torch.inference_mode()
def compare(model, trace, artifact, threads):
    abi = json.loads((artifact / "qwen4_abi.json").read_text())["mtp"]
    prefix = json.loads((artifact / "config.json").read_text())["mtp_vocab"]
    mtp, embed, head = reference(model, threads)
    count = 0
    disagreements = []
    for row, (pos, token, ids, hidden, key, value) in enumerate(
        records(trace, abi["streams_size"], abi["kv_shape"])
    ):
        keys, values = key[:, :, :pos], value[:, :, :pos]
        for index, actual in enumerate(ids):
            past = [(keys, values)] if pos else []
            visible = torch.ones((1, max(pos, 1)), dtype=torch.bool)
            hidden, mixed, own = mtp.step(
                hidden, embed[token][None], torch.tensor([pos]), past, visible
            )
            logits = mixed[0] @ head[:prefix].T
            top = logits.topk(2)
            expected = logits.argmax().item()
            if expected != actual:
                disagreements.append(
                    {
                        "trace_row": row,
                        "position": pos,
                        "draft_index": index,
                        "expected": expected,
                        "actual": actual,
                        "top_two_gap": (top.values[0] - top.values[1]).item(),
                        "actual_gap": (
                            logits[expected] - logits[actual]
                        ).item(),
                    }
                )
            count += 1
            keys = torch.cat((keys, own[0]), dim=2)
            values = torch.cat((values, own[1]), dim=2)
            # Evaluate draft two on the same token the runtime fed to it.
            token, pos = actual, pos + 1
    if not count:
        raise ValueError("runtime recorded no drafts")
    return {
        "drafts": count,
        "matches": count - len(disagreements),
        "mismatches": disagreements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    result = compare(args.model, args.trace, args.artifact, args.threads)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Runtime draft IDs matching PyTorch: {result['matches']}/{result['drafts']}"
    )


if __name__ == "__main__":
    main()
