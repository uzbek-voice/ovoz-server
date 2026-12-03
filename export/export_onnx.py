"""GigaAM-Multilingual-v2 ni ONNX'ga eksport qiladi (Docker build'ning birinchi bosqichi).

    python export_onnx.py --out models/            # hammasi
    python export_onnx.py --out models/ --steps meta,prune

Modelning o'z eksport kodi ishlatiladi (``to_onnx(streaming=True, dynamic_context=True)``).
Server ``stream_step`` grafini ikki xil ishlatadi: realtime uchun 160/320/640 ms chunk bilan,
fayl uchun bitta to'liq chunk bilan (``context_frames=-1``). Shuning uchun ``whole`` encoder va
``advance`` grafi kerak emas (``prune``): encoder og'irliklari image'da bir marta turadi.
``trust_remote_code`` faqat mahkamlangan revision bilan.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

MODEL = "ai-sage/GigaAM-Multilingual-v2"
REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
STEPS = ("model", "vad", "meta", "prune")


def load_model(revision: str):
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        MODEL, revision=revision, trust_remote_code=True, device="cpu", language="auto"
    ).eval()


def export_model(model, out: Path) -> str:
    return model.to_onnx(str(out), streaming=True, dynamic_context=True)


def export_vad(model, out: Path, revision: str) -> None:
    """Modelning VAD'i (uzun audioni bo'laklash uchun). Tayyor eksporti yo'q: modelning o'z
    yuklovchisi bilan ochib, (mel, uzunlik) -> logit grafini eksport qilamiz."""
    import torch
    from huggingface_hub import hf_hub_download

    weights, config = (hf_hub_download(MODEL, n, revision=revision) for n in ("vad.safetensors", "vad_config.json"))
    shutil.copyfile(config, out / "vad_config.json")
    remote = sys.modules[type(model.model).__module__]
    vad = remote._load_vad_from_assets(weights, config, torch.device("cpu"))
    features = torch.randn(2, vad.cfg.encoder.feat_in, 1000)
    with torch.no_grad():
        torch.onnx.export(
            vad,
            (features, torch.tensor([1000, 640])),
            str(out / "vad.onnx"),
            input_names=["features", "lengths"],
            output_names=["logits"],
            dynamic_axes={
                "features": {0: "batch", 2: "frames"},
                "lengths": {0: "batch"},
                "logits": {0: "batch", 1: "steps"},
            },
            opset_version=17,
            dynamo=False,
        )


def write_meta(out: Path, revision: str) -> None:
    """Rust server o'qiydigan yagona sozlama fayli: ``ovoz.json``."""
    import omegaconf
    import sentencepiece

    manifest = json.loads((out / "streaming.json").read_text())
    prefix = manifest["model_name"]
    cfg = omegaconf.OmegaConf.to_container(omegaconf.OmegaConf.load(out / f"{prefix}.yaml"), resolve=True)
    pre = cfg["preprocessor"]
    assert pre.get("center") is False and pre.get("mel_scale", "htk") == "htk" and pre.get("mel_norm") is None
    heads = {}
    for name, head in cfg["heads"].items():
        decoding = cfg["decodings"][name]
        tokenizer = Path(decoding["model_path"]).name
        size = len(sentencepiece.SentencePieceProcessor(model_file=str(out / tokenizer)))
        blank = head["decoder"]["num_classes"] - 1
        assert size == blank, f"{name}: tokenizer {size} != blank {blank}"
        heads[name] = {
            "blank": blank,
            "pred_hidden": head["decoder"]["pred_hidden"],
            "pred_layers": head["decoder"]["pred_rnn_layers"],
            "max_symbols": decoding["max_symbols_per_step"],
            "tokenizer": tokenizer,
            "decoder": f"{prefix}_{name}_decoder.onnx",
            "joint": f"{prefix}_{name}_joint.onnx",
        }
    vad_cfg = json.loads((out / "vad_config.json").read_text())
    lang = cfg["language_conditioning"]
    meta = {
        "model": MODEL,
        "revision": revision,
        "prefix": prefix,
        "sample_rate": pre["sample_rate"],
        "n_fft": pre["n_fft"],
        "win_length": pre["win_length"],
        "hop_length": pre["hop_length"],
        "n_mels": pre["features"],
        "subsampling_factor": manifest["subsampling_factor"],
        "frame_shift_ms": manifest["frame_shift_ms"],
        "encoder_dim": manifest["encoder_dim"],
        "contexts": cfg["streaming"]["contexts"],
        "languages": lang["languages"],
        "language_slots": lang["num_slots"],
        "heads": heads,
        "frontend": manifest["frontend"],
        "step": {"file": manifest["step"]["file"], "states": manifest["states"]},
        "vad": {
            "file": "vad.onnx",
            "window_sec": vad_cfg["vad"]["window_sec"],
            "subsampling_factor": vad_cfg["encoder"]["subsampling_factor"],
        },
    }
    (out / "ovoz.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def prune(out: Path) -> None:
    """Server ishlatmaydigan fayllarni o'chiradi va step grafining og'irliklarini bitta faylga yig'adi."""
    import onnx
    from onnx.external_data_helper import _get_all_tensors

    def locations(model) -> set[str]:
        # initializer'lar ham, Constant tugunlar atributlari ham
        return {
            entry.value
            for tensor in _get_all_tensors(model)
            for entry in tensor.external_data
            if entry.key == "location"
        }

    meta = json.loads((out / "ovoz.json").read_text())
    prefix = meta["prefix"]
    for path in out.iterdir():
        name = path.name
        if name.startswith((f"{prefix}_encoder", f"{prefix}_advance")) or name == "vad.safetensors":
            path.unlink()
    step = out / meta["step"]["file"]
    data = step.name + ".data"
    # onnx.load tashqi fayllarni yuklagach ularning nomini o'chiradi: nomlar oldindan yig'iladi
    old = locations(onnx.load(str(step), load_external_data=False))
    if old != {data}:
        model = onnx.load(str(step))
        onnx.save_model(model, str(step), save_as_external_data=True, all_tensors_to_one_file=True, location=data)
        del model
        keep = locations(onnx.load(str(step), load_external_data=False))
        assert keep == {data}, keep
        for name in old - keep:
            (out / name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--steps", default=",".join(STEPS), help=f"vergul bilan: {', '.join(STEPS)}")
    args = parser.parse_args()
    steps = set(args.steps.split(","))
    if steps - set(STEPS):
        parser.error(f"noma'lum qadam: {', '.join(steps - set(STEPS))}")

    import torch

    torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.revision) if steps & {"model", "vad"} else None
    if "model" in steps:
        export_model(model, args.out)
    if "vad" in steps:
        export_vad(model, args.out, args.revision)
    del model
    if "meta" in steps:
        write_meta(args.out, args.revision)
    if "prune" in steps:
        prune(args.out)
    # onnx og'irliklar faylini 0600 bilan yozadi: server boshqa foydalanuvchidan ishlasa o'qiy olmaydi
    for path in args.out.iterdir():
        if path.is_file():
            path.chmod(0o644)
    print(f"tayyor: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
