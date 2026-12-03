import os
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl

from common import inputs, validate


@triton.jit
def vector_add(lhs, rhs, output, length: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    mask = offset < length
    a = tl.load(lhs + offset, mask=mask, other=0)
    b = tl.load(rhs + offset, mask=mask, other=0)
    tl.store(output + offset, a + b, mask=mask)


def main():
    artifacts = Path(os.environ["VALIDATION_ARTIFACTS"])
    torch_npu.npu.set_device(0)
    print(f"triton={triton.__version__} torch={torch.__version__} torch_npu={torch_npu.__version__}")
    target = triton.runtime.driver.active.get_current_target()
    print(f"target={target}")
    assert target.backend == "npu", target
    block = 256
    for length in (4096,):
        lhs, rhs = inputs(length)
        dev_lhs, dev_rhs = lhs.to("npu:0"), rhs.to("npu:0")
        output = torch.empty_like(dev_lhs)
        compiled = vector_add[(triton.cdiv(length, block),)](
            dev_lhs, dev_rhs, output, length, block, debug=True, sync_solver=True
        )
        for name, data in compiled.asm.items():
            path = artifacts / f"vector_add-{length}.{name}"
            if isinstance(data, bytes):
                path.write_bytes(data)
            elif isinstance(data, str):
                path.write_text(data)
        validate("triton-ascend", lhs, rhs, output, artifacts)


if __name__ == "__main__":
    main()
