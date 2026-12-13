# Copyright (C) 2023, Tri Dao.

import math

import torch
import torch.nn.functional as F
import pytest

from einops import rearrange, repeat

from fast_hadamard_transform.fast_hadamard_transform_interface import hadamard_transform, hadamard_transform_ref
from fast_hadamard_transform.fast_hadamard_transform_interface import (
    hadamard_transform_12N,
    hadamard_transform_20N,
    hadamard_transform_28N,
    hadamard_transform_40N,
)

# (transform, base) where the transform supports dim = base * 2^k for 2 <= k <= 10
BASE_TRANSFORMS = [
    (hadamard_transform_12N, 12),
    (hadamard_transform_20N, 20),
    (hadamard_transform_28N, 28),
    (hadamard_transform_40N, 40),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('dtype', [torch.float16])
@pytest.mark.parametrize("dim", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 137, 1024, 2048, 4096, 8192, 16384, 32768])
# @pytest.mark.parametrize("dim", [256])
def test_fast_hadamard_transform(dim, dtype):
    device = "cuda"
    rtol, atol = (3e-4, 3e-3) if dtype == torch.float32 else (3e-3, 5e-3)
    if dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    # set seed
    torch.random.manual_seed(0)
    batch_size = 15
    # batch_size = 1
    x = torch.randn(batch_size, dim, device=device, dtype=dtype).requires_grad_()
    x_ref = x.detach().clone().requires_grad_()
    x_pt = x.detach().clone().requires_grad_()
    scale = 1 / math.sqrt(dim)
    out = hadamard_transform(x, scale=scale)
    out_ref = hadamard_transform_ref(x_ref.float(), scale=scale)
    out_pt = hadamard_transform_ref(x_pt, scale=scale)

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Output Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    print(f"Output Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
    assert (out - out_ref).abs().max().item() < 2 * (out_pt - out_ref).abs().max() + atol

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    out_pt.backward(g)

    print(f"dx max diff: {(x.grad - x_ref.grad).abs().max().item()}")
    print(f"dx Pytorch max diff: {(x_pt.grad - x_ref.grad).abs().max().item()}")
    assert (x.grad - x_ref.grad).abs().max().item() < 2 * (x_pt.grad - x_ref.grad).abs().max() + atol


@pytest.mark.parametrize("log_n", [2, 3, 4])
@pytest.mark.parametrize("fn,base", BASE_TRANSFORMS)
def test_fast_hadamard_transform_base_matrix(fn, base, log_n):
    # The transform is linear, out = x @ A. Recover A from the identity, check that it is
    # orthogonal and that the backward pass multiplies by A^T (A is not symmetric in general).
    # Reference products are computed in float64.
    device = "cuda"
    torch.random.manual_seed(0)
    dim = base * 2**log_n
    scale = 1 / math.sqrt(dim)
    A = fn(torch.eye(dim, device=device), scale=scale).double()
    assert torch.allclose(A @ A.T, torch.eye(dim, device=device, dtype=torch.float64), atol=1e-5)

    batch_size = 15
    x = torch.randn(batch_size, dim, device=device).requires_grad_()
    out = fn(x, scale=scale)
    assert torch.allclose(out.double(), x.detach().double() @ A, atol=1e-5)
    g = torch.randn_like(out)
    out.backward(g)
    assert torch.allclose(x.grad.double(), g.double() @ A.T, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("log_n", [2, 3, 4, 5, 6, 7, 8, 9, 10])
@pytest.mark.parametrize("fn,base", BASE_TRANSFORMS)
def test_fast_hadamard_transform_base_backward(fn, base, log_n, dtype):
    # With out = x @ A, the forward of the basis vector e_i is row i of A, and the backward of
    # the upstream gradient e_j is column j of A. Compare the two on a random subset of entries,
    # which avoids materializing A for large dimensions.
    device = "cuda"
    torch.random.manual_seed(0)
    n_probes = 64
    full_dim = base * 2**log_n
    # Also test dimensions that need padding: the first is padded to full_dim before the kernel
    # is called, the second (a multiple of 4 * base) is padded inside the kernel.
    dims = [full_dim, full_dim - 5]
    if log_n >= 4:
        dims.append(full_dim * 3 // 4)
    for dim in dims:
        scale = 1 / math.sqrt(dim)
        rows = torch.randperm(dim, device=device)[:n_probes]
        cols = torch.randperm(dim, device=device)[:n_probes]
        e_rows = F.one_hot(rows, dim).to(dtype)
        e_cols = F.one_hot(cols, dim).to(dtype)

        A_rows = fn(e_rows, scale=scale)  # A[rows, :]
        x = torch.zeros(len(cols), dim, device=device, dtype=dtype).requires_grad_()
        fn(x, scale=scale).backward(e_cols)
        A_cols = x.grad  # row k is A[:, cols[k]]

        expected = A_rows[:, cols].float()  # A[rows, cols]
        actual = A_cols[:, rows].T.float()
        print(f"dim {dim}: max diff {(actual - expected).abs().max().item()}")
        # Entries are +-scale (or 0 if padded), up to rounding in dtype
        assert torch.allclose(actual, expected, rtol=0, atol=1e-2 * scale)
