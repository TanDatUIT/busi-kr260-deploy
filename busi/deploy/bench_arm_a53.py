#!/usr/bin/env python3
"""
bench_arm_a53.py — Baseline CPU benchmark (ARM Cortex-A53 PS on KV260 / host PC)
for the 14-stage BUSI pipeline: Conv-AE (6 stages) -> U-Net (8 stages) @ 112x112x1.

Supports ONNX Runtime, TFLite, and pure NumPy (FP32 / integer Q16.16 x Q1.8),
explicit thread control (--threads 1 / 4), percentile latency stats, and
INA260 Idle/Active power & mJ/img telemetry via run_kv260 helpers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="ARM Cortex-A53 CPU baseline benchmark for AE (6) -> U-Net (8) @ 112x112x1"
    )
    ap.add_argument("--backend", choices=("auto", "onnx", "tflite", "numpy"), default="auto")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for ORT/TFLite/BLAS (e.g. 1 or 4)")
    ap.add_argument("--iters", type=int, default=20, help="Measured inference iterations (default: 20)")
    ap.add_argument("--warmup", type=int, default=3, help="Warmup iterations before measurement (default: 3)")
    ap.add_argument("--dtype", choices=("fp32", "q16"), default="fp32", help="Precision for NumPy backend")
    ap.add_argument("--model", default=None, help="Combined AE->UNet .onnx or .tflite model path")
    ap.add_argument("--ae-model", default=None, help="Separate AE .onnx or .tflite model path")
    ap.add_argument("--unet-model", default=None, help="Separate U-Net .onnx or .tflite model path")
    ap.add_argument("--json-out", default=None, help="Optional path to save JSON benchmark summary")
    ap.add_argument("--dry-run", action="store_true", help="Fast verification mode on PC (skip 1s INA260 idle wait)")
    return ap.parse_args()


_EARLY_ARGS = _parse_args()
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_var] = str(_EARLY_ARGS.threads)

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from run_kv260 import PowerSampler, list_hwmon_names, measure_idle_power, read_ina260_power  # noqa: E402

# Layer geometries matching busi/model/ae_int_ref_busi.py & busi/model/unet_hw.py
AE_LAYERS = [
    ("enc1", "conv", 1, 8, 8, True),
    ("enc2", "conv", 8, 16, 9, True),
    ("enc3", "conv", 16, 8, 9, True),
    ("dec1", "deconv", 8, 16, 9, True),
    ("dec2", "deconv", 16, 8, 9, True),
    ("dec3", "deconv", 8, 1, 9, False),
]

UNET_LAYERS = [
    ("e1", "conv", 1, 16, None, True),
    ("e2", "conv", 16, 32, None, True),
    ("e3", "conv", 32, 64, None, True),
    ("bn", "conv", 64, 128, None, True),
    ("d3", "deconv", 128, 64, None, True),
    ("d2", "deconv", 128, 32, "e3", True),
    ("d1", "deconv", 64, 16, "e2", True),
    ("hd", "deconv", 32, 1, "e1", False),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _conv5_s2_same_fp32(x: np.ndarray, w_flat: np.ndarray, b: np.ndarray, relu: bool) -> np.ndarray:
    """Optimized 5x5 stride-2 'same' Conv2D via zero-copy as_strided (NumPy 1.16+) + BLAS SGEMM."""
    h, w, cin = x.shape
    hout, wout = (h + 1) // 2, (w + 1) // 2
    pt = max((hout - 1) * 2 + 5 - h, 0)
    pl = max((wout - 1) * 2 + 5 - w, 0)
    pad_t, pad_b = pt // 2, pt - pt // 2
    pad_l, pad_r = pl // 2, pl - pl // 2
    xp = np.ascontiguousarray(np.pad(x, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant"))
    s0, s1, s2 = xp.strides
    win = np.lib.stride_tricks.as_strided(
        xp,
        shape=(hout, wout, 5, 5, cin),
        strides=(s0 * 2, s1 * 2, s0, s1, s2),
    )
    cols = np.ascontiguousarray(win.reshape(hout * wout, 25 * cin))
    out = (cols @ w_flat).reshape(hout, wout, -1) + b[None, None, :]
    if relu:
        np.maximum(out, 0.0, out=out)
    return out


def _deconv5_s2_same_fp32(x: np.ndarray, w: np.ndarray, b: np.ndarray, relu: bool) -> np.ndarray:
    """5x5 stride-2 'same' Transposed Conv2D matching Keras/RTL gather geometry."""
    h, w_in, _ = x.shape
    _, _, _, cout = w.shape
    hout, wout = h * 2, w_in * 2
    pad_t = ((h - 1) * 2 + 5 - hout) // 2
    pad_l = ((w_in - 1) * 2 + 5 - wout) // 2
    acc = np.zeros((hout, wout, cout), dtype=np.float32)
    ii = np.arange(h)
    jj = np.arange(w_in)
    for dy in range(5):
        ys = ii * 2 + dy - pad_t
        vy = (ys >= 0) & (ys < hout)
        if not vy.any():
            continue
        ys_v = ys[vy]
        x_y = x[ii[vy]]
        for dx in range(5):
            xs = jj * 2 + dx - pad_l
            vx = (xs >= 0) & (xs < wout)
            if not vx.any():
                continue
            acc[np.ix_(ys_v, xs[vx])] += x_y[:, jj[vx], :] @ w[dy, dx]
    acc += b[None, None, :]
    if relu:
        np.maximum(acc, 0.0, out=acc)
    return acc


def _conv5_s2_same_q16(xq: np.ndarray, w9: np.ndarray, b9: np.ndarray, shift: int, relu: bool) -> np.ndarray:
    h, w_in, cin = xq.shape
    hout, wout = (h + 1) // 2, (w_in + 1) // 2
    pt = max((hout - 1) * 2 + 5 - h, 0)
    pl = max((wout - 1) * 2 + 5 - w_in, 0)
    pad_t, pad_b = pt // 2, pt - pt // 2
    pad_l, pad_r = pl // 2, pl - pl // 2
    xp = np.pad(xq, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant")
    acc = np.zeros((hout, wout, w9.shape[-1]), dtype=np.int64)
    for ky in range(5):
        ys = slice(ky, ky + 2 * (hout - 1) + 1, 2)
        for kx in range(5):
            xs = slice(kx, kx + 2 * (wout - 1) + 1, 2)
            acc += xp[ys, xs, :] @ w9[ky, kx]
    acc += (b9 << 16)[None, None, :]
    out = (acc + (1 << (shift - 1))) >> shift if shift > 0 else (acc << (-shift))
    np.clip(out, -(1 << 31), (1 << 31) - 1, out=out)
    if relu:
        np.maximum(out, 0, out=out)
    return out


def _deconv5_s2_same_q16(xq: np.ndarray, w9: np.ndarray, b9: np.ndarray, shift: int, relu: bool) -> np.ndarray:
    h, w_in, _ = xq.shape
    cout = w9.shape[-1]
    hout, wout = h * 2, w_in * 2
    pad_t = ((h - 1) * 2 + 5 - hout) // 2
    pad_l = ((w_in - 1) * 2 + 5 - wout) // 2
    acc = np.zeros((hout, wout, cout), dtype=np.int64)
    ii, jj = np.arange(h), np.arange(w_in)
    for dy in range(5):
        ys = ii * 2 + dy - pad_t
        vy = (ys >= 0) & (ys < hout)
        if not vy.any():
            continue
        ys_v = ys[vy]
        x_y = xq[ii[vy]]
        for dx in range(5):
            xs = jj * 2 + dx - pad_l
            vx = (xs >= 0) & (xs < wout)
            if not vx.any():
                continue
            acc[np.ix_(ys_v, xs[vx])] += x_y[:, jj[vx], :] @ w9[dy, dx]
    acc += (b9 << 16)[None, None, :]
    out = (acc + (1 << (shift - 1))) >> shift if shift > 0 else (acc << (-shift))
    np.clip(out, -(1 << 31), (1 << 31) - 1, out=out)
    if relu:
        np.maximum(out, 0, out=out)
    return out


class NumpyPipelineRunner:
    """Reference 14-stage AE->U-Net CPU runner using NumPy/BLAS (+ ARM NEON via OpenBLAS)."""

    def __init__(self, dtype: str = "fp32"):
        self.dtype = dtype
        rng = np.random.default_rng(42)
        self.ae_w = {}
        self.unet_w = {}

        for name, kind, cin, cout, shift, _ in AE_LAYERS:
            w = (rng.standard_normal((5, 5, cin, cout)) * 0.05).astype(np.float32)
            b = np.zeros((cout,), dtype=np.float32)
            if dtype == "q16":
                scale = float(1 << (shift or 9))
                w9 = np.clip(np.round(w * scale), -256, 255).astype(np.int64)
                b9 = np.zeros((cout,), dtype=np.int64)
                self.ae_w[name] = (w9, b9)
            else:
                w_use = np.ascontiguousarray(w.reshape(25 * cin, cout)) if kind == "conv" else w
                self.ae_w[name] = (w_use, b)

        for name, kind, cin, cout, _, _ in UNET_LAYERS:
            w = (rng.standard_normal((5, 5, cin, cout)) * 0.05).astype(np.float32)
            b = np.zeros((cout,), dtype=np.float32)
            if dtype == "q16":
                w9 = np.clip(np.round(w * 256.0), -256, 255).astype(np.int64)
                b9 = np.zeros((cout,), dtype=np.int64)
                self.unet_w[name] = (w9, b9)
            else:
                w_use = np.ascontiguousarray(w.reshape(25 * cin, cout)) if kind == "conv" else w
                self.unet_w[name] = (w_use, b)

        base_img = rng.uniform(0.0, 1.0, size=(112, 112, 1)).astype(np.float32)
        self.inp = np.round(base_img * (1 << 16)).astype(np.int64) if dtype == "q16" else base_img

    def run_once(self) -> tuple[float, float, float, tuple[int, ...]]:
        t0 = time.perf_counter()
        x = self.inp
        for name, kind, _, _, shift, relu in AE_LAYERS:
            w, b = self.ae_w[name]
            if self.dtype == "q16":
                x = (
                    _conv5_s2_same_q16(x, w, b, shift, relu)
                    if kind == "conv"
                    else _deconv5_s2_same_q16(x, w, b, shift, relu)
                )
            else:
                x = _conv5_s2_same_fp32(x, w, b, relu) if kind == "conv" else _deconv5_s2_same_fp32(x, w, b, relu)
        t1 = time.perf_counter()

        skips = {}
        u = x
        for name, kind, _, _, skip_key, relu in UNET_LAYERS:
            w, b = self.unet_w[name]
            if skip_key is not None:
                u = np.concatenate([u, skips[skip_key]], axis=-1)
            if self.dtype == "q16":
                u = _conv5_s2_same_q16(u, w, b, 9, relu) if kind == "conv" else _deconv5_s2_same_q16(u, w, b, 9, relu)
            else:
                u = _conv5_s2_same_fp32(u, w, b, relu) if kind == "conv" else _deconv5_s2_same_fp32(u, w, b, relu)
            if name in ("e1", "e2", "e3"):
                skips[name] = u
        if self.dtype == "fp32":
            u = _sigmoid(u)
        else:
            # Piecewise linear/LUT stand-in for Q16.16 sigmoid threshold latency parity
            u = (u > 0).astype(np.int64) << 16
        t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3, tuple(u.shape)


class OnnxPipelineRunner:
    """ONNX Runtime CPUExecutionProvider runner for combined or 2-stage models."""

    def __init__(self, threads: int, model: str | None, ae_model: str | None, unet_model: str | None):
        import onnxruntime as ort

        self.so = ort.SessionOptions()
        self.so.intra_op_num_threads = threads
        self.so.inter_op_num_threads = 1
        self.so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        def _load(path: str):
            sess = ort.InferenceSession(path, sess_options=self.so, providers=["CPUExecutionProvider"])
            inp_meta = sess.get_inputs()[0]
            shape = inp_meta.shape
            nchw = len(shape) == 4 and shape[1] == 1
            x_shape = (1, 1, 112, 112) if nchw else (1, 112, 112, 1)
            return sess, inp_meta.name, x_shape

        self.combined = _load(model) if model else None
        self.ae = _load(ae_model) if ae_model else None
        self.unet = _load(unet_model) if unet_model else None
        rng = np.random.default_rng(42)
        base_shape = self.combined[2] if self.combined else self.ae[2]
        self.inp = rng.uniform(0.0, 1.0, size=base_shape).astype(np.float32)

    def run_once(self) -> tuple[float | None, float | None, float, tuple[int, ...]]:
        if self.combined is not None:
            sess, in_name, _ = self.combined
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: self.inp})[0]
            t1 = time.perf_counter()
            return None, None, (t1 - t0) * 1e3, tuple(out.shape)
        ae_sess, ae_in, _ = self.ae
        un_sess, un_in, _ = self.unet
        t0 = time.perf_counter()
        ae_out = ae_sess.run(None, {ae_in: self.inp})[0]
        t1 = time.perf_counter()
        un_out = un_sess.run(None, {un_in: ae_out})[0]
        t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3, tuple(un_out.shape)


class TflitePipelineRunner:
    """TFLite Interpreter CPU runner for combined or 2-stage .tflite models."""

    def __init__(self, threads: int, model: str | None, ae_model: str | None, unet_model: str | None):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter

        def _load(path: str):
            interp = Interpreter(model_path=path, num_threads=threads)
            interp.allocate_tensors()
            in_det = interp.get_input_details()[0]
            out_det = interp.get_output_details()[0]
            return interp, in_det, out_det

        self.combined = _load(model) if model else None
        self.ae = _load(ae_model) if ae_model else None
        self.unet = _load(unet_model) if unet_model else None
        in_det = self.combined[1] if self.combined else self.ae[1]
        rng = np.random.default_rng(42)
        self.inp = rng.uniform(0.0, 1.0, size=tuple(in_det["shape"])).astype(in_det["dtype"])

    @staticmethod
    def _invoke(bundle, x: np.ndarray) -> np.ndarray:
        interp, in_det, out_det = bundle
        interp.set_tensor(in_det["index"], x)
        interp.invoke()
        return interp.get_tensor(out_det["index"])

    def run_once(self) -> tuple[float | None, float | None, float, tuple[int, ...]]:
        if self.combined is not None:
            t0 = time.perf_counter()
            out = self._invoke(self.combined, self.inp)
            t1 = time.perf_counter()
            return None, None, (t1 - t0) * 1e3, tuple(out.shape)
        t0 = time.perf_counter()
        ae_out = self._invoke(self.ae, self.inp)
        t1 = time.perf_counter()
        un_out = self._invoke(self.unet, ae_out)
        t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3, tuple(un_out.shape)


def _resolve_backend(args: argparse.Namespace):
    has_split = bool(args.ae_model or args.unet_model)
    if has_split and not (args.ae_model and args.unet_model):
        raise ValueError("Specify both --ae-model and --unet-model when splitting models")

    mode = args.backend
    if mode == "auto":
        ref = args.model or args.ae_model
        if ref and ref.endswith(".onnx"):
            mode = "onnx"
        elif ref and ref.endswith(".tflite"):
            mode = "tflite"
        else:
            mode = "numpy"

    if mode == "onnx":
        if not args.model and not has_split:
            raise ValueError("ONNX backend requires --model or (--ae-model and --unet-model)")
        return mode, OnnxPipelineRunner(args.threads, args.model, args.ae_model, args.unet_model)
    if mode == "tflite":
        if not args.model and not has_split:
            raise ValueError("TFLite backend requires --model or (--ae-model and --unet-model)")
        return mode, TflitePipelineRunner(args.threads, args.model, args.ae_model, args.unet_model)
    return "numpy", NumpyPipelineRunner(dtype=args.dtype)


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def main() -> int:
    args = _EARLY_ARGS
    if args.threads < 1 or args.iters < 1:
        raise ValueError("--threads and --iters must be >= 1")

    iters = min(args.iters, 3) if args.dry_run else args.iters
    warmup = 1 if args.dry_run else args.warmup
    mode, runner = _resolve_backend(args)

    out_shape = ()
    for _ in range(warmup):
        _, _, _, out_shape = runner.run_once()

    if args.dry_run:
        snap = read_ina260_power()
        idle_pwr = (
            {
                "hwmon": snap["hwmon"],
                "n": 1,
                "mean": snap["watts"],
                "min": snap["watts"],
                "max": snap["watts"],
            }
            if snap is not None
            else None
        )
    else:
        idle_pwr = measure_idle_power(samples=10, interval_s=0.1)

    sampler = PowerSampler(interval_s=0.02)
    ae_times: list[float] = []
    unet_times: list[float] = []
    tot_times: list[float] = []

    sampler.start()
    t_all0 = time.perf_counter()
    try:
        for _ in range(iters):
            ae_ms, unet_ms, tot_ms, out_shape = runner.run_once()
            if ae_ms is not None:
                ae_times.append(ae_ms)
            if unet_ms is not None:
                unet_times.append(unet_ms)
            tot_times.append(tot_ms)
    finally:
        active_pwr = sampler.stop()
    dt_total_s = time.perf_counter() - t_all0

    tot_st = _stats(tot_times)
    fps = 1000.0 / tot_st["mean_ms"]
    print(
        f"[arm-a53] backend={mode} dtype={args.dtype} threads={args.threads} "
        f"iters={iters} out_shape={out_shape} dry_run={args.dry_run}"
    )
    print(
        f"[latency] total: mean={tot_st['mean_ms']:.2f} ms, std={tot_st['std_ms']:.2f} ms, "
        f"p50={tot_st['p50_ms']:.2f} ms, p95={tot_st['p95_ms']:.2f} ms, "
        f"min/max={tot_st['min_ms']:.2f}/{tot_st['max_ms']:.2f} ms ({fps:.2f} FPS)"
    )
    if ae_times and unet_times:
        ae_st = _stats(ae_times)
        un_st = _stats(unet_times)
        ae_fps = 1000.0 / ae_st["mean_ms"]
        un_fps = 1000.0 / un_st["mean_ms"]
        print(
            f"[stages]  AE={ae_st['mean_ms']:.2f} +/- {ae_st['std_ms']:.2f} ms ({ae_fps:.2f} FPS) | "
            f"U-Net={un_st['mean_ms']:.2f} +/- {un_st['std_ms']:.2f} ms ({un_fps:.2f} FPS)"
        )
    else:
        ae_st = None
        un_st = None

    pwr_summary: dict = {"hwmon_list": list_hwmon_names()}
    pwr_ok = (
        idle_pwr is not None
        and active_pwr is not None
        and idle_pwr["mean"] > 0.0
        and active_pwr["mean"] > 0.0
    )
    dt_per_img = dt_total_s / iters
    if pwr_ok:
        p_idle = idle_pwr["mean"]
        p_act = active_pwr["mean"]
        p_peak = active_pwr["peak"]
        dp = p_act - p_idle
        mj_total = p_act * dt_per_img * 1e3
        mj_delta = dp * dt_per_img * 1e3
        print(
            f"[power]   INA260 ({active_pwr['hwmon'] or idle_pwr['hwmon']}): "
            f"Idle={p_idle:.3f} W, Active mean={p_act:.3f} W / peak={p_peak:.3f} W, "
            f"dP={dp:+.3f} W | Energy: SOM_total={mj_total:.2f} mJ/img, dP={mj_delta:+.2f} mJ/img"
        )
        pwr_summary.update(
            {
                "idle_w": p_idle,
                "active_mean_w": p_act,
                "active_peak_w": p_peak,
                "delta_p_w": dp,
                "mj_total": mj_total,
                "mj_delta": mj_delta,
            }
        )
    else:
        print(f"[power]   INA260 unavailable or 0 W; hwmon list: {pwr_summary['hwmon_list']}")

    if args.json_out:
        payload = {
            "backend": mode,
            "dtype": args.dtype,
            "threads": args.threads,
            "iters": iters,
            "warmup": warmup,
            "dry_run": args.dry_run,
            "out_shape": list(out_shape),
            "fps": fps,
            "total": tot_st,
            "ae": ae_st,
            "unet": un_st,
            "power": pwr_summary,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[saved]   {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
