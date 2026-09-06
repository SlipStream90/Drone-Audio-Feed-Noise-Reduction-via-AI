"""One-time export: finetuned DPDFNet .pth (PyTorch) -> dpdfnet_finetuned.onnx.

STATUS (Sep 2026): export is BLOCKED on torch 2.13 for this DPDFNet snapshot.
Tried: dynamo exporter (fails: no ONNX function for aten.mul.Scalar),
legacy exporter opset 17 dynamic + static shapes (fails: allowzero Reshape
mismatch in the custom Stft/Istft modules), legacy opset 14 (aten::stft
needs opset >= 17). The app therefore runs the finetuned weights via the
torch backend in ai_postfilter.py (verified working). Revisit this script
with an older torch (2.0/2.1 era) or an upstream DPDFNet fix if a smaller
torch-free exe is ever needed.

Run this ONCE on your dev machine (needs torch + git + internet):

    python export_finetuned_to_onnx.py

It clones the DPDFNet repo (for the model definition), loads
DFN2_finetune/dpdfnet_finetuned (1).pth, and writes dpdfnet_finetuned.onnx
next to this script. The desktop app / exe then uses ONLY onnxruntime for
the AI stage - no torch needed at runtime, which keeps the exe small and
failsafe.

Usage:
    python export_finetuned_to_onnx.py [--pth PATH] [--out PATH]
                                       [--verify]
"""

import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(HERE, "dpdfnet_repo")
REPO_URL = "https://github.com/ceva-ip/DPDFNet"
SR = 16000


def ensure_repo():
    model_dir = os.path.join(REPO_DIR, "model")
    if os.path.isfile(os.path.join(model_dir, "dpdfnet.py")):
        print(f"DPDFNet repo already present: {REPO_DIR}")
        return model_dir
    print(f"Cloning DPDFNet repo -> {REPO_DIR} ...")
    r = subprocess.run(["git", "clone", "--quiet", "--depth=1",
                        REPO_URL, REPO_DIR],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit("git clone failed:\n" + (r.stderr or "")[-1000:])
    print("Clone OK.")
    return model_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", default=os.path.join(
        HERE, "DFN2_finetune", "dpdfnet_finetuned (1).pth"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "dpdfnet_finetuned.onnx"))
    ap.add_argument("--verify", action="store_true",
                    help="compare torch vs onnx output on noise")
    args = ap.parse_args()

    if not os.path.isfile(args.pth):
        raise SystemExit(f".pth not found: {args.pth}")
    model_dir = ensure_repo()
    sys.path.insert(0, model_dir)
    import torch
    from dpdfnet import DPDFNet

    print("Loading finetuned weights ...")
    model = DPDFNet(dprnn_num_blocks=2, samplerate=SR)
    sd = torch.load(args.pth, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    dummy = torch.randn(1, SR * 4)  # 4 s @16k, dynamic axes cover any length

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            enh, _ = self.m(x)
            return enh

    wrapped = Wrap(model)
    print(f"Exporting ONNX -> {args.out} ...")
    torch.onnx.export(
        wrapped, dummy, args.out,
        input_names=["noisy"], output_names=["enhanced"],
        dynamic_axes={"noisy": {1: "samples"},
                      "enhanced": {1: "samples"}},
        opset_version=17, dynamo=False)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"Wrote {args.out} ({size_mb:.1f} MB)")

    if args.verify:
        import onnxruntime as ort
        rng = np.random.default_rng(0).standard_normal(SR * 4).astype(
            np.float32)
        with torch.no_grad():
            ref = wrapped(torch.tensor(rng).unsqueeze(0)).squeeze(0).numpy()
        sess = ort.InferenceSession(args.out,
                                    providers=["CPUExecutionProvider"])
        got = sess.run(None, {"noisy": rng[None, :]})[0].reshape(-1)
        n = min(len(ref), len(got))
        err = float(np.mean((ref[:n] - got[:n]) ** 2))
        print(f"Verify MSE torch-vs-onnx: {err:.3e} "
              f"({'OK' if err < 1e-6 else 'CHECK MANUALLY'})")


if __name__ == "__main__":
    main()
