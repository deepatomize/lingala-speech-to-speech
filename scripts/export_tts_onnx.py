#!/usr/bin/env python3
"""Exporte un modèle HuggingFace VITS/MMS (ex. UBC-NLP/Simba-TTS-lin) vers ONNX Runtime.

Exemples :
  python3 scripts/export_tts_onnx.py --src models/simba-tts-lin --dst models/simba-tts-lin-onnx
  python3 scripts/export_tts_onnx.py --src models/simba-tts-lin --dst models/simba-tts-lin-onnx --quantize-int8
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch


COPY_FILES = [
    "config.json",
    "vocab.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
]


class _VitsWaveformWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return out.waveform


def export_vits_to_onnx(
    src_dir: Path,
    dst_dir: Path,
    opset: int = 17,
    deterministic_duration: bool = False,
    quantize_int8: bool = False,
) -> dict[str, str]:
    from transformers import AutoTokenizer, VitsModel

    if not src_dir.exists():
        raise FileNotFoundError(f"Modèle VITS source introuvable : {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ONNX] Chargement du modèle PyTorch depuis {src_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    model = VitsModel.from_pretrained(str(src_dir), local_files_only=True).to("cpu")
    model.eval()

    if deterministic_duration:
        model.config.noise_scale_duration = 0.0
        print("[ONNX] Mode durée déterministe activé (noise_scale_duration=0.0).")

    # Remplace torch.randn par un bruit fixe uniquement si nécessaire ? Non : opset>=17 supporte RandomNormalLike.
    wrapper = _VitsWaveformWrapper(model)
    sample_text = "Mbote ndeko, ndingisa ya mosala ezali mokanda ya Leta."
    inputs = tokenizer(sample_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(torch.int64)
    attention_mask = inputs["attention_mask"].to(torch.int64)

    # Référence PyTorch
    torch.manual_seed(42)
    with torch.inference_mode():
        ref_wave = wrapper(input_ids, attention_mask).squeeze().cpu().numpy()

    fp32_path = dst_dir / "model.onnx"
    print(f"[ONNX] Export vers {fp32_path} (opset={opset})...")
    t0 = time.perf_counter()
    export_kwargs = dict(
        f=str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["waveform"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "waveform": {0: "batch_size", 1: "audio_length"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.x : utilise le traceur TorchScript (dynamo=False) beaucoup plus fiable sur VITS dynamique.
    try:
        with torch.inference_mode():
            torch.onnx.export(wrapper, (input_ids, attention_mask), dynamo=False, **export_kwargs)
    except TypeError:
        with torch.inference_mode():
            torch.onnx.export(wrapper, (input_ids, attention_mask), **export_kwargs)

    print(f"[ONNX] Export FP32 terminé en {time.perf_counter() - t0:.1f}s ({fp32_path.stat().st_size / 1e6:.1f} Mo)")

    # Copie les fichiers tokenizer/config pour rendre le dossier autonome
    for fname in COPY_FILES:
        src_f = src_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, dst_dir / fname)

    outputs = {"fp32": str(fp32_path)}

    # Vérification immédiate avec ONNX Runtime sur 2 phrases de longueurs différentes (valide les axes dynamiques)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    for idx, probe in enumerate(
        [
            "Mbote ndeko.",
            "Ndingisa ya mosala ezali mokanda oyo epesi nzela na moto asala mosala na mibeko.",
        ],
        start=1,
    ):
        np_in = tokenizer(probe, return_tensors="np")
        t1 = time.perf_counter()
        wave = sess.run(
            ["waveform"],
            {
                "input_ids": np_in["input_ids"].astype(np.int64),
                "attention_mask": np_in["attention_mask"].astype(np.int64),
            },
        )[0].squeeze()
        ms = (time.perf_counter() - t1) * 1000.0
        rms = float(np.sqrt(np.mean(np.square(wave))))
        sr = int(getattr(model.config, "sampling_rate", 16000))
        dur = len(wave) / sr
        print(
            f"[VERIFY FP32 #{idx}] len={len(wave)} ({dur:.2f}s) | lat={ms:.1f}ms | rtf={ms/1000/max(dur,1e-6):.3f} | "
            f"rms={rms:.4f} | max={float(np.max(np.abs(wave))):.4f} | nan={bool(np.isnan(wave).any())}"
        )
        if np.isnan(wave).any() or rms < 1e-4:
            raise RuntimeError(f"Sortie audio ONNX invalide sur la phrase #{idx} (rms={rms}, nan={np.isnan(wave).any()})")

    ref_rms = float(np.sqrt(np.mean(np.square(ref_wave))))
    print(f"[REF PyTorch] len={len(ref_wave)} ({len(ref_wave)/16000:.2f}s) | rms={ref_rms:.4f}")

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = dst_dir / "model_int8.onnx"
        print(f"[ONNX] Quantification dynamique INT8 (MatMul/Gemm) -> {int8_path}...")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        print(f"[ONNX] Modèle INT8 créé ({int8_path.stat().st_size / 1e6:.1f} Mo)")
        outputs["int8"] = str(int8_path)

    meta = {
        "source": str(src_dir),
        "opset": opset,
        "deterministic_duration": deterministic_duration,
        "sampling_rate": int(getattr(model.config, "sampling_rate", 16000)),
        "artifacts": outputs,
    }
    (dst_dir / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Export VITS/MMS TTS vers ONNX Runtime")
    parser.add_argument("--src", default="models/simba-tts-lin", help="Dossier VITS HuggingFace")
    parser.add_argument("--dst", default="models/simba-tts-lin-onnx", help="Dossier ONNX cible")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Désactive use_stochastic_duration_prediction pour un graphe 100%% déterministe",
    )
    parser.add_argument("--quantize-int8", action="store_true", help="Génère aussi model_int8.onnx")
    args = parser.parse_args()

    export_vits_to_onnx(
        src_dir=Path(args.src),
        dst_dir=Path(args.dst),
        opset=args.opset,
        deterministic_duration=args.deterministic,
        quantize_int8=args.quantize_int8,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
