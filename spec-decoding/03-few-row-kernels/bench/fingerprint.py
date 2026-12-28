"""Hash the existing kernel modules without building or loading a model."""

from hashlib import sha256

from buddy.compiler.graph.transform import k3_w4


def baseline_specs():
    for width in (1, 2, 3, 4, 8, 512):
        spec = k3_w4.moe_spec(
            width, 2048, 512, 256, 8, 8, shared=True, ime=True
        )
        spec.update(router_bf16=True, name=spec["name"] + "_rb")
        yield spec
    for width in (1, 4, 8, 512):
        yield k3_w4.kernel_spec(
            "multi", width, 2048, [8192, 4096], False, 8, ime=width == 512
        )
    for inner, columns in ((2048, 256), (4096, 2048)):
        for width in (1, 4):
            yield k3_w4.kernel_spec("plain", width, inner, [columns], False, 8)


def main():
    for spec in baseline_specs():
        for part in ("main", "ime"):
            module = k3_w4.gen_kernels([spec], part)
            digest = sha256(module.encode("utf-8")).hexdigest()
            print(f"{digest}  {spec['name']} {part}")


if __name__ == "__main__":
    main()
