"""Create an exact bilaterally mirrored 61D->14D ONNX policy (e.g., kick-right -> kick-left).

Uses the exact left-right sagittal reflection tables from `margot_duck.contract`
(`OBS_SYM_PERM`, `OBS_SYM_SIGN`, `JOINT_SYM_PERM`, `JOINT_SYM_SIGN`), folding the
reflection algebraically into the baked normalizer (`obs_mean`, `obs_std`) and the
first and last linear layers so the resulting ONNX keeps the exact standard
`61 -> 512 -> 256 -> 128 -> 14` graph with zero extra ops and < 1e-5 parity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from margot_duck.contract import (
    JOINT_SYM_PERM,
    JOINT_SYM_SIGN,
    OBS_DIM,
    OBS_SYM_PERM,
    OBS_SYM_SIGN,
    mirror_action,
    mirror_obs,
)


def mirror_onnx_policy(src_path: Path, dst_path: Path) -> float:
    """Fold exact L/R sagittal symmetry into a baked-normalizer 61D->14D ONNX MLP."""
    model = onnx.load(str(src_path))
    graph = model.graph
    inits_by_name = {init.name: init for init in graph.initializer}

    mean_name: str | None = None
    std_name: str | None = None
    gemm_nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        if node.op_type == "Sub" and len(node.input) >= 2 and node.input[1] in inits_by_name:
            mean_name = node.input[1]
        elif node.op_type == "Div" and len(node.input) >= 2 and node.input[1] in inits_by_name:
            std_name = node.input[1]
        elif node.op_type == "Gemm":
            gemm_nodes.append(node)

    if mean_name is None or std_name is None or len(gemm_nodes) < 2:
        raise ValueError(
            f"Unsupported ONNX graph in {src_path}: expected baked Sub/Div normalizer + Gemm MLP."
        )

    # OBS_SYM_PERM is an involution (P^2 = I): y_i = s_i * x_{p(i)}
    # ((y_i - mu_i) / std_i) = s_i * ((x_{p(i)} - s_i * mu_i) / std_i)
    # Re-indexing by j = p(i) (so i = p(j)):
    #   mu'_j  = s_{p(j)} * mu_{p(j)}
    #   std'_j = std_{p(j)}
    #   W1'[:, j] = s_{p(j)} * W1[:, p(j)]
    mu = numpy_helper.to_array(inits_by_name[mean_name]).copy()
    std = numpy_helper.to_array(inits_by_name[std_name]).copy()
    mu_shape = mu.shape
    std_shape = std.shape
    mu_1d = mu.reshape(-1)
    std_1d = std.reshape(-1)

    mu_new = (OBS_SYM_SIGN[OBS_SYM_PERM] * mu_1d[OBS_SYM_PERM]).astype(mu.dtype).reshape(mu_shape)
    std_new = std_1d[OBS_SYM_PERM].astype(std.dtype).reshape(std_shape)
    inits_by_name[mean_name].CopyFrom(numpy_helper.from_array(mu_new, name=mean_name))
    inits_by_name[std_name].CopyFrom(numpy_helper.from_array(std_new, name=std_name))

    # First Gemm: reflect input columns
    first = gemm_nodes[0]
    w1_name = first.input[1]
    w1 = numpy_helper.to_array(inits_by_name[w1_name]).copy()
    attrs1 = {a.name: onnx.helper.get_attribute_value(a) for a in first.attribute}
    trans_b1 = bool(attrs1.get("transB", 0))
    # If transB=1, W1 has shape (out, in); else (in, out)
    if trans_b1:
        w1_new = (w1[:, OBS_SYM_PERM] * OBS_SYM_SIGN[OBS_SYM_PERM][None, :]).astype(w1.dtype)
    else:
        w1_new = (w1[OBS_SYM_PERM, :] * OBS_SYM_SIGN[OBS_SYM_PERM][:, None]).astype(w1.dtype)
    inits_by_name[w1_name].CopyFrom(numpy_helper.from_array(w1_new, name=w1_name))

    # Final Gemm: reflect output rows and bias using JOINT_SYM_PERM / JOINT_SYM_SIGN
    last = gemm_nodes[-1]
    w_last_name = last.input[1]
    b_last_name = last.input[2]
    wl = numpy_helper.to_array(inits_by_name[w_last_name]).copy()
    bl = numpy_helper.to_array(inits_by_name[b_last_name]).copy()
    attrs_l = {a.name: onnx.helper.get_attribute_value(a) for a in last.attribute}
    trans_bl = bool(attrs_l.get("transB", 0))
    if trans_bl:
        wl_new = (wl[JOINT_SYM_PERM, :] * JOINT_SYM_SIGN[:, None]).astype(wl.dtype)
    else:
        wl_new = (wl[:, JOINT_SYM_PERM] * JOINT_SYM_SIGN[None, :]).astype(wl.dtype)
    bl_new = (bl[JOINT_SYM_PERM] * JOINT_SYM_SIGN).astype(bl.dtype)
    inits_by_name[w_last_name].CopyFrom(numpy_helper.from_array(wl_new, name=w_last_name))
    inits_by_name[b_last_name].CopyFrom(numpy_helper.from_array(bl_new, name=b_last_name))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))

    # Verify exact numerical parity against reflect_action(f_src(reflect_obs(x)))
    src_sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    dst_sess = ort.InferenceSession(str(dst_path), providers=["CPUExecutionProvider"])
    in_name = src_sess.get_inputs()[0].name
    rng = np.random.default_rng(123)
    xs = rng.standard_normal((64, OBS_DIM)).astype(np.float32) * 0.5
    max_err = 0.0
    for i in range(xs.shape[0]):
        x = xs[i]
        expected = mirror_action(
            src_sess.run(None, {in_name: mirror_obs(x)[None, :].astype(np.float32)})[0][0]
        )
        got = dst_sess.run(None, {in_name: x[None, :]})[0][0]
        max_err = max(max_err, float(np.max(np.abs(expected - got))))

    if max_err >= 1e-4:
        raise RuntimeError(f"Mirrored ONNX parity failed: max_err={max_err:.3e}")
    return max_err


def main() -> None:
    ap = argparse.ArgumentParser(description="Create an exact L/R mirrored 61D->14D ONNX policy.")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()
    err = mirror_onnx_policy(args.src, args.dst)
    print(f"Mirrored {args.src} -> {args.dst} (exact L/R parity max_err={err:.2e})")


if __name__ == "__main__":
    main()
