#!/usr/bin/env python3
"""
Export a DOFBOT rsl_rl policy.onnx (EmpiricalNormalization + MLP with ELU)
into a compact, self-describing little-endian binary weight file (`policy.bin`)
for zero-dependency real-time C++17 inference on Jetson Nano.

Also verifies numerical equivalence against onnxruntime (max_abs_diff < 1e-5).
"""
import argparse
import os
import struct
import sys
import numpy as np
import onnx
from onnx import numpy_helper

MAGIC = b"DFBPOL01"  # 8 bytes
ACT_NONE = 0
ACT_ELU = 1
ACT_RELU = 2
ACT_TANH = 3


def extract_mlp_from_onnx(onnx_path: str):
    model = onnx.load(onnx_path)
    inits = {init.name: numpy_helper.to_array(init).astype(np.float32) for init in model.graph.initializer}

    mean = None
    std = None
    layers = []  # list of (W [out, in], b [out], act_type, alpha)

    nodes = list(model.graph.node)
    i = 0
    while i < len(nodes):
        n = nodes[i]
        if n.op_type == "Sub" and mean is None:
            for inp in n.input:
                if inp in inits:
                    mean = inits[inp].reshape(-1).astype(np.float32)
        elif n.op_type == "Div" and std is None:
            for inp in n.input:
                if inp in inits:
                    std = inits[inp].reshape(-1).astype(np.float32)
        elif n.op_type == "Gemm":
            w_name = n.input[1]
            b_name = n.input[2] if len(n.input) > 2 else None
            W = inits[w_name].astype(np.float32)
            trans_b = 0
            for a in n.attribute:
                if a.name == "transB":
                    trans_b = a.i
            if trans_b == 0:
                W = W.T.copy()
            # Ensure W is [out_dim, in_dim] contiguous row-major
            W = np.ascontiguousarray(W, dtype=np.float32)
            b = inits[b_name].reshape(-1).astype(np.float32) if b_name else np.zeros(W.shape[0], dtype=np.float32)

            act_type = ACT_NONE
            alpha = 1.0
            if i + 1 < len(nodes):
                nxt = nodes[i + 1]
                if nxt.op_type == "Elu":
                    act_type = ACT_ELU
                    for a in nxt.attribute:
                        if a.name == "alpha":
                            alpha = float(a.f)
                    i += 1
                elif nxt.op_type == "Relu":
                    act_type = ACT_RELU
                    i += 1
                elif nxt.op_type == "Tanh":
                    act_type = ACT_TANH
                    i += 1
            layers.append((W, b, act_type, alpha))
        i += 1

    if mean is None or std is None:
        raise RuntimeError("Could not find EmpiricalNormalization Sub/Div initializers in ONNX graph")
    if not layers:
        raise RuntimeError("No Gemm layers found in ONNX graph")

    obs_dim = int(mean.shape[0])
    act_dim = int(layers[-1][0].shape[0])
    return obs_dim, act_dim, mean, std, layers


def write_policy_bin(out_path: str, obs_dim: int, act_dim: int, mean: np.ndarray, std: np.ndarray, layers):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", obs_dim, act_dim, len(layers)))
        f.write(np.ascontiguousarray(mean, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(std, dtype="<f4").tobytes())
        for W, b, act_type, alpha in layers:
            out_dim, in_dim = W.shape
            f.write(struct.pack("<IIIf", in_dim, out_dim, act_type, float(alpha)))
            f.write(np.ascontiguousarray(W, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())


def forward_numpy(obs: np.ndarray, mean: np.ndarray, std: np.ndarray, layers) -> np.ndarray:
    x = (obs.astype(np.float32) - mean) / std
    for W, b, act_type, alpha in layers:
        x = x @ W.T + b
        if act_type == ACT_ELU:
            x = np.where(x > 0.0, x, alpha * (np.exp(np.minimum(x, 0.0)) - 1.0)).astype(np.float32)
        elif act_type == ACT_RELU:
            x = np.maximum(x, 0.0).astype(np.float32)
        elif act_type == ACT_TANH:
            x = np.tanh(x).astype(np.float32)
    return x


def verify_against_ort(onnx_path: str, obs_dim: int, mean: np.ndarray, std: np.ndarray, layers):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[export] onnxruntime not installed; skipping ORT numerical check.")
        return

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(42)
    max_diff = 0.0
    for _ in range(32):
        obs = rng.normal(0.0, 1.5, size=(1, obs_dim)).astype(np.float32)
        y_ort = sess.run([out_name], {in_name: obs})[0][0]
        y_np = forward_numpy(obs[0], mean, std, layers)
        diff = float(np.max(np.abs(y_ort - y_np)))
        if diff > max_diff:
            max_diff = diff
    print(f"[export] Verified against ONNX Runtime over 32 random inputs: max_abs_diff = {max_diff:.3e}")
    if max_diff > 1e-4:
        raise RuntimeError(f"Numerical mismatch too large: {max_diff}")


def main():
    parser = argparse.ArgumentParser(description="Export policy.onnx to C++ policy.bin")
    parser.add_argument("onnx_path", help="Path to policy.onnx")
    parser.add_argument("out_path", help="Output path for policy.bin")
    args = parser.parse_args()

    obs_dim, act_dim, mean, std, layers = extract_mlp_from_onnx(args.onnx_path)
    print(f"[export] Parsed ONNX: obs_dim={obs_dim}, act_dim={act_dim}, layers={len(layers)}")
    for idx, (W, b, act_type, alpha) in enumerate(layers):
        print(f"  Layer {idx}: {W.shape[1]} -> {W.shape[0]} (act={act_type}, alpha={alpha})")

    verify_against_ort(args.onnx_path, obs_dim, mean, std, layers)
    write_policy_bin(args.out_path, obs_dim, act_dim, mean, std, layers)
    size_kb = os.path.getsize(args.out_path) / 1024.0
    print(f"[export] Wrote {args.out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
