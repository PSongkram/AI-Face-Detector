"""Standing validation harness.

Runs the whole pipeline end-to-end on a tiny synthetic dataset (random noise
images), so it needs no download and finishes in seconds on CPU. It will not
tell you the model is *accurate* — only that every module still imports, wires
together, and produces tensors of the right shape and range.

    python -m tests.test_smoke          # human-readable report
    pytest tests/test_smoke.py          # also works

Re-run this after every edit to any file in src/ or app.py.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.data import (  # noqa: E402
    build_flat_loader,
    Downscale,
    JPEGDegrade,
    RandomDownscale,
    RandomJPEG,
    build_degraded_loader,
    build_loader,
    build_transforms,
)
from src.gradcam import GradCAM, overlay_heatmap  
from src.inference import Predictor  
from src.model import build_model, gradcam_target_layer, param_groups 

sys.path.insert(0, str(ROOT / "scripts"))
import get_data  
import gradcam_audit  
import evaluate_ood  
import ood_manifest 
import stress_test 

IMG_SIZE = 64  

def make_fake_dataset(root: Path, per_class: int = 6) -> Path:
    """Build a train/valid/test ImageFolder tree of random-noise JPEGs."""
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        for cls in ("fake", "real"):
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                arr = rng.integers(0, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{i:03d}.jpg", quality=92)
    return root


def make_config(root: Path) -> Config:
    cfg = Config()
    cfg.data_root = root
    cfg.img_size = IMG_SIZE
    cfg.batch_size = 4
    cfg.num_workers = 0
    cfg.pretrained = False 
    return cfg


def test_config():
    cfg = Config()
    assert cfg.ckpt_path.name == "best.pt"
    assert isinstance(cfg.to_dict()["data_root"], str), "Paths must serialise to str"
    return "Config loads; ckpt_path and to_dict() behave"


def test_model_factory():
    net = build_model("resnet18", num_classes=2, pretrained=False)
    out = net(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
    assert out.shape == (2, 2), f"expected (2,2), got {tuple(out.shape)}"
    groups = param_groups(net, "resnet18", lr=1e-3, backbone_lr_mult=0.1)
    assert len(groups) == 2 and groups[1]["lr"] == 1e-4
    frozen = build_model("resnet18", 2, pretrained=False, freeze_backbone=True)
    trainable = sum(p.numel() for p in frozen.parameters() if p.requires_grad)
    total = sum(p.numel() for p in frozen.parameters())
    assert 0 < trainable < total * 0.05, "freeze_backbone should leave only the head trainable"
    return f"resnet18 forward OK; 2 LR groups; freeze leaves {trainable:,}/{total:,} params"


def test_effnet_and_target_layers():
    for arch in ("resnet18", "efficientnet_b0"):
        net = build_model(arch, 2, pretrained=False)
        assert net(torch.randn(1, 3, IMG_SIZE, IMG_SIZE)).shape == (1, 2)
        layer = gradcam_target_layer(net, arch)
        assert isinstance(layer, torch.nn.Module)
    return "resnet18 + efficientnet_b0 build and expose a Grad-CAM layer"


def test_augmentations():
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (48, 48, 3), dtype=np.uint8))
    assert RandomJPEG(prob=1.0)(img).size == img.size
    assert RandomJPEG(prob=0.0)(img) is img
    assert RandomDownscale(prob=1.0)(img).size == img.size
    return "RandomJPEG / RandomDownscale preserve size and respect prob"


def test_transforms_and_loader(root: Path):
    cfg = make_config(root)
    for train in (True, False):
        t = build_transforms(cfg, train=train)
        x = t(Image.fromarray(np.zeros((80, 80, 3), dtype=np.uint8)))
        assert x.shape == (3, IMG_SIZE, IMG_SIZE), f"bad transform output {tuple(x.shape)}"
    loader, classes = build_loader(cfg, "train")
    assert classes == ["fake", "real"], f"unexpected class order {classes}"
    xb, yb = next(iter(loader))
    assert xb.shape == (cfg.batch_size, 3, IMG_SIZE, IMG_SIZE)
    assert set(yb.tolist()) <= {0, 1}
    return f"loaders yield {tuple(xb.shape)} batches; classes={classes}"


def test_subsample(root: Path):
    cfg = make_config(root)
    cfg.max_per_class = 2
    cfg.batch_size = 2
    loader, _ = build_loader(cfg, "test")
    n = sum(y.numel() for _, y in loader)
    assert n == 4, f"max_per_class=2 over 2 classes should give 4 images, got {n}"
    return "max_per_class subsampling caps images per class correctly"


def test_gradcam_shapes():
    net = build_model("resnet18", 2, pretrained=False)
    layer = gradcam_target_layer(net, "resnet18")
    x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with GradCAM(net, layer) as cam_fn:
        cam = cam_fn(x, class_idx=1, upsample_to=(IMG_SIZE, IMG_SIZE))
    assert cam.shape == (2, IMG_SIZE, IMG_SIZE), f"bad cam shape {tuple(cam.shape)}"
    assert cam.min() >= -1e-6 and cam.max() <= 1 + 1e-6, "cam must be normalised to [0,1]"
    assert torch.isfinite(cam).all()
    return f"Grad-CAM returns {tuple(cam.shape)} in [{cam.min():.2f}, {cam.max():.2f}]"


def test_gradcam_hooks_released():
    net = build_model("resnet18", 2, pretrained=False)
    layer = gradcam_target_layer(net, "resnet18")
    before = len(layer._forward_hooks)
    with GradCAM(net, layer) as cam_fn:
        cam_fn(torch.randn(1, 3, IMG_SIZE, IMG_SIZE))
        during = len(layer._forward_hooks)
    after = len(layer._forward_hooks)
    assert during == before + 1 and after == before, "hooks leaked after context exit"
    return "Grad-CAM hooks are registered and cleanly removed (no memory leak)"


def test_gradcam_differs_by_class():
    torch.manual_seed(0)
    net = build_model("resnet18", 2, pretrained=False)
    layer = gradcam_target_layer(net, "resnet18")
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with GradCAM(net, layer) as cam_fn:
        c0 = cam_fn(x, class_idx=0).clone()
        c1 = cam_fn(x, class_idx=1).clone()
    assert not torch.allclose(c0, c1), "CAMs identical across classes — gradients not flowing"
    return "Grad-CAM is class-discriminative (maps differ for class 0 vs 1)"


def test_overlay():
    img = Image.fromarray(np.zeros((70, 50, 3), dtype=np.uint8))
    cam = np.linspace(0, 1, 16 * 16).reshape(16, 16).astype(np.float32)
    out = overlay_heatmap(img, cam, alpha=0.5)
    assert out.size == img.size and out.mode == "RGB"
    assert np.asarray(out).max() > 0, "overlay produced a black image"
    return f"overlay_heatmap resizes CAM {cam.shape} -> image {out.size}"


def test_train_one_epoch(root: Path, tmp: Path):
    from src.train import main as train_main

    cfg = make_config(root)
    cfg.epochs = 2
    cfg.artifacts_dir = tmp / "artifacts"
    out = train_main(cfg)
    assert len(out["history"]) == 2
    assert cfg.ckpt_path.exists(), "training did not write a checkpoint"
    assert (cfg.artifacts_dir / "history.json").exists()
    for row in out["history"]:
        assert np.isfinite(row["train"]["loss"]), "loss went NaN"
    return f"2 epochs ran; checkpoint written ({cfg.ckpt_path.stat().st_size / 1e6:.1f} MB)"


def test_evaluate(root: Path, tmp: Path):
    from src.evaluate import evaluate

    cfg = make_config(root)
    cfg.artifacts_dir = tmp / "artifacts"
    report = evaluate(cfg, cfg.ckpt_path, split="test")
    assert 0.0 <= report["accuracy"] <= 1.0
    assert np.array(report["confusion_matrix"]).shape == (2, 2)
    assert (cfg.artifacts_dir / "metrics.json").exists()
    assert (cfg.artifacts_dir / "confusion_matrix.png").exists()
    return f"eval wrote metrics.json + plots (acc={report['accuracy']:.2f} on noise, as expected)"


def test_predictor_roundtrip(tmp: Path):
    ckpt = tmp / "artifacts" / "best.pt"
    p = Predictor(ckpt, device="cpu")
    assert p.class_names == ["fake", "real"]
    assert p.fake_index == 0, "fake_index must find the AI-generated class"
    img = Image.fromarray(
        np.random.default_rng(2).integers(0, 255, (120, 90, 3), dtype=np.uint8)
    )
    res = p.predict_and_explain(img)
    assert abs(sum(res["scores"].values()) - 1.0) < 1e-5, "softmax must sum to 1"
    assert 0.0 <= res["fake_score"] <= 1.0
    assert res["overlay"].size == img.size, "overlay must match the original image size"
    return f"Predictor: label={res['label']} conf={res['confidence']:.2f}, overlay {res['overlay'].size}"


def test_app_imports():
    import importlib

    mod = importlib.import_module("app")
    assert hasattr(mod, "build_ui") and hasattr(mod, "analyze")
    empty, cam, msg = mod.analyze(None, 0.45)
    assert cam is None and isinstance(msg, str)
    return "app.py imports, lazy-loads the model, handles empty input"


def test_credential_discovery(tmp: Path):
    saved = {k: os.environ.get(k) for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR")}
    try:
        for k in saved:
            os.environ.pop(k, None)

        os.environ["KAGGLE_USERNAME"] = "alice"
        os.environ["KAGGLE_KEY"] = "secret"
        creds, source = get_data.find_credentials()
        assert creds == {"username": "alice", "key": "secret"}
        assert "environment" in source
        del os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"]

        cfg_dir = tmp / "kagglecfg"
        cfg_dir.mkdir(exist_ok=True)
        os.environ["KAGGLE_CONFIG_DIR"] = str(cfg_dir)

        (cfg_dir / "kaggle.json").write_text('{"user": "bob"}')
        creds, source = get_data.find_credentials()
        assert creds is None and "username" in source

        (cfg_dir / "kaggle.json").write_text(
            '{"username": "bob", "key": "k123"}', encoding="utf-8-sig"
        )
        creds, source = get_data.find_credentials()
        assert creds == {"username": "bob", "key": "k123"}, "BOM-prefixed JSON must parse"
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    return "env vars > kaggle.json; malformed and BOM-prefixed files both handled"


def test_dataset_root_discovery(root: Path, tmp: Path):
    assert get_data.is_valid_root(root), "fixture tree should be recognised"
    counts = get_data.count_images(root)
    assert counts["train"]["real"] == 6, f"unexpected counts {counts}"

    nested = tmp / "nested" / "a" / "b" / "real-vs-fake"
    nested.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        for cls in ("real", "fake"):
            (nested / split / cls).mkdir(parents=True, exist_ok=True)
    found = get_data.find_dataset_root(tmp / "nested")
    assert found == nested, f"expected {nested}, got {found}"

    assert get_data.find_dataset_root(tmp / "does_not_exist") is None
    incomplete = tmp / "partial"
    (incomplete / "train" / "real").mkdir(parents=True, exist_ok=True)
    assert get_data.find_dataset_root(incomplete) is None, "partial tree must not validate"
    return "layout search finds nested roots, rejects partial trees"


def test_credentials_help_mentions_windows():
    text = get_data.credentials_help()
    assert "kaggle.json" in text and "USERPROFILE" in text
    assert "kaggle.com/settings" in text
    return "credential help gives Windows-specific, actionable instructions"


ID_RE = re.compile(r"\b([ALRDF])-(\d{2})\b")
VALID_STATUS = {"OPEN", "CONFIRMED", "RESOLVED", "FALSIFIED", "ACCEPTED", "MEASURED", "OBSERVED", "QUANTIFIED"}


def test_docs_present():
    for name in ("README.md", "PLAN.md", "TRACKING.md"):
        path = ROOT / name
        assert path.is_file(), f"{name} is missing"
        assert len(path.read_text(encoding="utf-8")) > 500, f"{name} looks like a stub"
    return "README.md, PLAN.md, TRACKING.md all present and non-trivial"


def test_tracking_ids_wellformed():
    text = (ROOT / "TRACKING.md").read_text(encoding="utf-8")
    body = text.split("## Changelog")[0]

    defined: list[str] = []
    for line in body.splitlines():
        if not line.startswith("| "):
            continue
        first = line.split("|")[1].strip()
        m = ID_RE.fullmatch(first)
        if m:
            defined.append(first)
            if first[0] != "D":  
                statuses = [s for s in VALID_STATUS if s in line]
                assert statuses, f"row {first} has no recognised status"

    assert len(defined) == len(set(defined)), (
        f"duplicate IDs: {sorted({i for i in defined if defined.count(i) > 1})}"
    )
    for prefix in ("A", "L", "R", "D", "F"):
        assert any(i.startswith(prefix) for i in defined), f"no {prefix}- entries defined"
    return f"{len(defined)} unique IDs, all statuses valid"


def test_plan_references_resolve():
    plan = (ROOT / "PLAN.md").read_text(encoding="utf-8")
    tracking = (ROOT / "TRACKING.md").read_text(encoding="utf-8")

    defined = set()
    for line in tracking.split("## Changelog")[0].splitlines():
        if line.startswith("| "):
            first = line.split("|")[1].strip()
            if ID_RE.fullmatch(first):
                defined.add(first)

    cited = {f"{a}-{b}" for a, b in ID_RE.findall(plan)}
    dangling = cited - defined
    assert not dangling, f"PLAN.md cites undefined IDs: {sorted(dangling)}"

    phases = [ln for ln in plan.splitlines() if ln.startswith("## Phase ")]
    assert len(phases) >= 8, f"expected >=8 phases, found {len(phases)}"
    assert plan.count("**Exit test") >= len(phases), "every phase needs an exit test"
    return f"{len(phases)} phases, each with an exit test; {len(cited)} ID refs all resolve"


def test_deterministic_degradations():
    rng = np.random.default_rng(3)
    img = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))

    j = JPEGDegrade(30)
    a, b = j(img), j(img)
    assert a.size == img.size
    assert np.array_equal(np.asarray(a), np.asarray(b)), "JPEGDegrade must be deterministic"
    assert not np.array_equal(np.asarray(a), np.asarray(img)), "q=30 should visibly alter pixels"

    hi, lo = JPEGDegrade(95)(img), JPEGDegrade(25)(img)
    d_hi = np.abs(np.asarray(hi, float) - np.asarray(img, float)).mean()
    d_lo = np.abs(np.asarray(lo, float) - np.asarray(img, float)).mean()
    assert d_lo > d_hi, f"lower quality must distort more (q25 {d_lo:.2f} vs q95 {d_hi:.2f})"

    d = Downscale(0.25)
    assert d(img).size == img.size
    assert np.array_equal(np.asarray(d(img)), np.asarray(d(img))), "Downscale must be deterministic"
    return f"JPEG q25 distorts {d_lo:.1f} vs q95 {d_hi:.1f} mean abs; both deterministic"


def test_degraded_loader(root: Path):
    cfg = make_config(root)
    clean, classes = build_degraded_loader(cfg, "test", None)
    degraded, _ = build_degraded_loader(cfg, "test", JPEGDegrade(25))
    assert classes == ["fake", "real"]
    xc, yc = next(iter(clean))
    xd, yd = next(iter(degraded))
    assert xc.shape == xd.shape == (cfg.batch_size, 3, IMG_SIZE, IMG_SIZE)
    assert torch.equal(yc, yd), "shuffle=False, so label order must match across conditions"
    assert not torch.allclose(xc, xd), "degradation had no effect on the tensors"
    return f"degraded loader aligns with clean loader; tensors differ as expected"


def test_stress_test_end_to_end(root: Path, tmp: Path):
    ckpt = tmp / "artifacts" / "best.pt"
    assert ckpt.exists(), "train-loop check must run before this one"
    out_dir = tmp / "stress"
    rc = stress_test.main([
        "--ckpt", f"modelA={ckpt}",
        "--ckpt", f"modelB={ckpt}",
        "--data-root", str(root),
        "--split", "test",
        "--batch-size", "4",
        "--num-workers", "0",
        "--max-per-class", "3",
        "--artifacts-dir", str(out_dir),
    ])
    assert rc == 0, f"stress_test returned {rc}"
    data = json.loads((out_dir / "robustness.json").read_text())
    assert set(data) == {"modelA", "modelB", "comparison"}
    expected = (
        1
        + len(stress_test.JPEG_QUALITIES)
        + len(stress_test.DOWNSCALE_FACTORS)
        + len(stress_test.COMPOUND_CONDITIONS)
    )
    assert len(data["modelA"]["results"]) == expected, "missing sweep points"
    for name, m in data["modelA"]["results"].items():
        assert 0.0 <= m["accuracy"] <= 1.0, f"{name} accuracy out of range"
        assert m["axis"] in {"clean", "jpeg", "downscale", "compound"}
    axes_seen = {m["axis"] for m in data["modelA"]["results"].values()}
    assert "compound" in axes_seen, "compound conditions missing from the sweep"
    s = data["modelA"]["summary"]
    assert set(s) >= {"clean_accuracy", "mean_jpeg_accuracy", "worst_case_drop_pp"}
    png = out_dir / "robustness.png"
    assert png.exists() and png.stat().st_size > 5000, "plot missing or empty"
    return f"{expected} sweep points x 2 models; json + {png.stat().st_size // 1024} KB plot written"


def test_stress_test_ood_mode(root: Path, tmp: Path):
    ckpt = tmp / "artifacts" / "best.pt"
    assert ckpt.exists(), "train-loop check must run before this one"
    ood = tmp / "ood4b"
    rng = np.random.default_rng(31)
    for cls in ("fake", "real"):
        (ood / cls).mkdir(parents=True, exist_ok=True)
        for i in range(3):
            arr = rng.integers(0, 255, (IMG_SIZE * 2, IMG_SIZE * 2, 3), dtype=np.uint8)
            Image.fromarray(arr).save(ood / cls / f"{cls}_{i}.png")

    out_dir = tmp / "stress4b"
    rc = stress_test.main([
        "--ckpt", f"m={ckpt}", "--ood-dir", str(ood), "--batch-size", "4",
        "--num-workers", "0", "--artifacts-dir", str(out_dir),
    ])
    assert rc == 0
    data = json.loads((out_dir / "robustness.json").read_text())
    res = data["m"]["results"]
    expected = (1 + len(stress_test.JPEG_QUALITIES) + len(stress_test.DOWNSCALE_FACTORS)
                + len(stress_test.COMPOUND_CONDITIONS))
    assert len(res) == expected
    for name, m in res.items():
        assert m["n"] == 6, f"{name} saw {m['n']} images, expected all 6"
        assert m["n_class0"] == 3
        for k in ("recall_class0", "recall_class1"):
            assert 0.0 <= m[k] <= 1.0, f"{name}.{k} out of range"
    summ = data["m"]["summary"]
    for k in ("clean_detection_rate", "best_detection_rate", "any_detection_under_degradation"):
        assert k in summ, k
    assert isinstance(summ["any_detection_under_degradation"], bool)
    return f"OOD sweep: {expected} conditions x 6 images, per-class recall reported"


def test_stress_test_arg_parsing():
    assert stress_test.parse_ckpt_arg("aug=artifacts/best.pt") == ("aug", Path("artifacts/best.pt"))
    label, path = stress_test.parse_ckpt_arg("artifacts/no_aug.pt")
    assert label == "no_aug" and path == Path("artifacts/no_aug.pt")
    rc = stress_test.main(["--ckpt", "missing=/nope/absent.pt"])
    assert rc == 1, "a missing checkpoint must exit non-zero, not crash"
    return "LABEL=PATH and bare-PATH both parse; missing ckpt exits 1"


def test_train_ablation_flags():
    from src.train import parse_args

    a = parse_args(["--no-robustness-aug", "--ckpt-name", "no_aug.pt"])
    assert a.aug_jpeg_prob == 0.0 and a.aug_downscale_prob == 0.0
    assert a.ckpt_path.name == "no_aug.pt", "ablation must not clobber best.pt"
    d = parse_args([])
    assert d.aug_jpeg_prob > 0 and d.ckpt_name == "best.pt", "defaults changed unexpectedly"
    e = parse_args(["--jpeg-prob", "0.9"])
    assert e.aug_jpeg_prob == 0.9 and e.aug_downscale_prob == d.aug_downscale_prob
    return "--no-robustness-aug, --jpeg-prob, --ckpt-name all behave; defaults intact"


def test_model_comparison_stats():
    def fake(acc_by_cond):
        return {
            "results": {
                name: {"accuracy": a, "auc": 0.9, "n": 4000, "axis": ax, "value": 0}
                for name, (a, ax) in acc_by_cond.items()
            }
        }

    same = {"m1": fake({"clean": (0.93, "clean")}), "m2": fake({"clean": (0.93, "clean")})}
    c = stress_test.compare_models(same)["m1_vs_m2"]
    assert abs(c["conditions"]["clean"]["gap_pp"]) < 1e-9
    assert c["clean_comparable"] is True

    big = {
        "aug": fake({"clean": (0.9313, "clean"), "scale_0.25": (0.8117, "downscale")}),
        "noaug": fake({"clean": (0.9390, "clean"), "scale_0.25": (0.5825, "downscale")}),
    }
    c = stress_test.compare_models(big)["aug_vs_noaug"]
    row = c["conditions"]["scale_0.25"]
    assert 22.0 < row["gap_pp"] < 24.0, row["gap_pp"]
    assert 22.0 < row["z"] < 24.0, row["z"]
    assert row["significant"] and row["p_value"] < 1e-6
    assert c["clean_comparable"] is True, "clean gap of 0.77pp should NOT be significant"

    conf = {
        "good": fake({"clean": (0.95, "clean")}),
        "bad": fake({"clean": (0.80, "clean")}),
    }
    assert stress_test.compare_models(conf)["good_vs_bad"]["clean_comparable"] is False

    assert stress_test.compare_models({"only": fake({"clean": (0.9, "clean")})}) == {}
    return "z-test reproduces the measured 22.9pp gap (z=23); confound guard fires correctly"


def test_compound_conditions_ordered():
    from torchvision import transforms as T
    rng = np.random.default_rng(11)
    img = Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8))
    for name, f, q in stress_test.COMPOUND_CONDITIONS:
        chain = T.Compose([Downscale(f), JPEGDegrade(q)])
        out = chain(img)
        assert out.size == img.size, f"{name} changed image size"
        assert np.array_equal(np.asarray(chain(img)), np.asarray(out)), f"{name} not deterministic"
    prev_f, prev_q = 1.0, 100
    for name, f, q in stress_test.COMPOUND_CONDITIONS:
        assert f <= prev_f and q <= prev_q, f"{name} is milder than the condition before it"
        assert f < prev_f or q < prev_q, f"{name} is identical in severity to its predecessor"
        prev_f, prev_q = f, q
    worst_f, worst_q = stress_test.COMPOUND_CONDITIONS[-1][1:]
    assert worst_f <= min(stress_test.DOWNSCALE_FACTORS), (
        "the harshest compound condition must reach the sweep's worst downscale factor, "
        "otherwise the compound axis never finds the true floor"
    )
    assert worst_q <= min(stress_test.JPEG_QUALITIES), (
        "the harshest compound condition must reach the sweep's worst JPEG quality"
    )
    return f"{len(stress_test.COMPOUND_CONDITIONS)} compound conditions, deterministic, correctly ordered"


def test_attention_statistics():
    n = 64
    uniform = np.ones((n, n), dtype=np.float32)
    r_uni = gradcam_audit.cam_attention_stats(uniform)["border_ratio"]
    assert abs(r_uni - 1.0) < 0.02, f"uniform CAM should give ~1.0, got {r_uni:.3f}"

    mask = gradcam_audit.border_mask(n, n)
    border_only = mask.astype(np.float32)
    r_border = gradcam_audit.cam_attention_stats(border_only)["border_ratio"]
    assert r_border > 1.5, f"border-only CAM should be well above 1, got {r_border:.3f}"

    centre_only = (~mask).astype(np.float32)
    r_centre = gradcam_audit.cam_attention_stats(centre_only)["border_ratio"]
    assert r_centre < 0.05, f"centre-only CAM should be near 0, got {r_centre:.3f}"

    spike = np.zeros((n, n), dtype=np.float32); spike[n // 2, n // 2] = 1.0
    assert gradcam_audit.cam_attention_stats(spike)["top10_mass"] > 0.99
    assert abs(gradcam_audit.cam_attention_stats(uniform)["top10_mass"] - 0.10) < 0.02

    assert not np.isfinite(gradcam_audit.cam_attention_stats(np.zeros((8, 8)))["border_ratio"])

    return f"uniform={r_uni:.2f}, border-only={r_border:.2f}, centre-only={r_centre:.2f}"


def test_occlusion_test():
    """The occlusion sweep decides L-04, so masking, area matching and the
    selection rule all have to be right."""
    rng = np.random.default_rng(9)
    img = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))

    for area in (0.08, 0.16, 0.30, 0.50):
        areas = {
            r: gradcam_audit.OccludeRegion(r, area).mask(128, 128).mean()
            for r in ("border", "centre", "random")
        }
        for r, actual in areas.items():
            assert abs(actual - area) < 0.02, f"{r} at target {area} covered {actual:.3f}"

    ob = gradcam_audit.OccludeRegion("border", 0.30)(img)
    m = gradcam_audit.OccludeRegion("border", 0.30).mask(128, 128)
    a = np.asarray(ob)
    assert (a[m] == 128).all() and np.array_equal(a[~m], np.asarray(img)[~m])
    assert ob.size == img.size

    bm = gradcam_audit.OccludeRegion("border", 0.30).mask(128, 128)
    cm = gradcam_audit.OccludeRegion("centre", 0.30).mask(128, 128)
    assert bm[0, :].all() and bm[-1, :].all(), "border mask must reach the image edge"
    assert not cm[0, :].any(), "centre mask must not touch the edge"

    for bad in [("nonsense", 0.2), ("border", 0.0), ("border", 1.0)]:
        try:
            gradcam_audit.OccludeRegion(*bad)
            raise AssertionError(f"{bad} should raise")
        except ValueError:
            pass

    def row(area, b, c, r=0.0):
        return {
            "area": area,
            "border": {"accuracy": 1 - b / 100, "drop_pp": b},
            "centre": {"accuracy": 1 - c / 100, "drop_pp": c},
            "random": {"accuracy": 1 - r / 100, "drop_pp": r},
        }

    border_sweep = [row(0.08, 0, 0), row(0.16, 0, 0), row(0.30, 0, 0), row(0.50, 50, 0)]
    pick = gradcam_audit.pick_informative(border_sweep)
    assert pick is not None and pick["area"] == 0.50
    assert "SUPPORTED" in gradcam_audit.interpret_occlusion(pick, sweep=border_sweep)

    centre_sweep = [row(0.08, 0, 50, 5), row(0.16, 0, 50, 14), row(0.50, 0, 50, 50)]
    pick = gradcam_audit.pick_informative(centre_sweep)
    assert pick is not None, "one region collapsing while the other holds IS the finding"
    v = gradcam_audit.interpret_occlusion(pick, sweep=centre_sweep)
    assert "NOT SUPPORTED" in v, v

    flat = [row(0.08, 1, 2), row(0.30, 3, 4)]
    assert gradcam_audit.pick_informative(flat) is None
    assert "AMBIGUOUS" in gradcam_audit.interpret_occlusion(None, sweep=flat)

    dead = [row(0.30, 42, 43), row(0.50, 45, 46)]
    assert gradcam_audit.all_saturated(dead)
    assert "INDETERMINATE" in gradcam_audit.interpret_occlusion(None, sweep=dead)

    weak = [row(0.30, 40, 20, 38)]
    v = gradcam_audit.interpret_occlusion(gradcam_audit.pick_informative(weak), sweep=weak)
    assert "caution" in v, v
    return "equal-area masks verified; selection rule handles separation, flatness and saturation"


def test_gradcam_audit_end_to_end(root: Path, tmp: Path):
    ckpt = tmp / "artifacts" / "best.pt"
    assert ckpt.exists(), "train-loop check must run before this one"
    out_dir = tmp / "audit"
    rc = gradcam_audit.main([
        "--ckpt", str(ckpt),
        "--data-root", str(root),
        "--split", "test",
        "--batch-size", "4",
        "--num-workers", "0",
        "--max-per-class", "6",
        "--n-per-cell", "2",
        "--stat-samples", "8",
        "--artifacts-dir", str(out_dir),
    ])
    assert rc == 0, f"gradcam_audit returned {rc}"

    stats = json.loads((out_dir / "gradcam_stats.json").read_text())
    assert stats["attention"]["border_ratio"]["n"] > 0
    assert 0.0 <= stats["accuracy"] <= 1.0
    assert any(w in stats["verdict"] for w in ("SUPPORTED", "AMBIGUOUS", "INDETERMINATE"))
    occ = stats["occlusion"]
    assert len(occ["sweep"]) == len(gradcam_audit.OCCLUSION_AREAS)
    areas = [r["area"] for r in occ["sweep"]]
    assert areas == sorted(areas), "sweep must run smallest area first"
    assert min(areas) <= 0.02, (
        "the sweep must probe areas small enough to find where the signal stops "
        "mattering; F-22 showed 4% already collapses this model"
    )
    for r in occ["sweep"]:
        for region in ("border", "centre", "random"):
            assert 0.0 <= r[region]["accuracy"] <= 1.0, f"{region} accuracy invalid"
        assert "diff_pp" in r
    assert "descriptive only" in stats["attention_note"], (
        "the discredited attention statistic must be labelled as non-deciding"
    )
    for group, v in stats["by_group"].items():
        assert group.split("_")[-1] in {"correct", "wrong"}
        assert v["border_ratio"]["n"] > 0

    png = out_dir / "gradcam_grid.png"
    assert png.exists() and png.stat().st_size > 10000, "contact sheet missing or empty"

    assert gradcam_audit.main(["--ckpt", "/nope/absent.pt"]) == 1, "missing ckpt must exit 1"
    return f"audit ran; verdict={stats['verdict'].split(' —')[0]}; sheet {png.stat().st_size // 1024} KB"


def test_ood_manifest_parsing():
    r = ood_manifest.parse_filename("WF_GPTimage_Photorealistic_OC.png")
    assert r["demographic"] == "WF" and r["generator"] == "GPTimage"
    assert r["style"] == "Photorealistic" and r["off_centre"] is True

    r = ood_manifest.parse_filename("AM_NanoBanana2_Photorealistic.png")
    assert r["flags"] == [] and r["off_centre"] is False and r["index"] is None

    r = ood_manifest.parse_filename("AF_Flux1_Photorealistic_02.jpg")
    assert r["index"] == "02" and r["flags"] == []
    r = ood_manifest.parse_filename("BM_Midjourney_Photorealistic_03_OC.jpg")
    assert r["index"] == "03" and r["flags"] == ["OC"] and r["off_centre"] is True

    r = ood_manifest.parse_filename("WF_Real_05.jpg")
    assert r["source"] == "Real" and r["index"] == "05" and r["style_explicit"] is False
    r = ood_manifest.parse_filename("BM_Real_02_OC.jpg")
    assert r["index"] == "02" and r["off_centre"] is True
    try:
        ood_manifest.parse_filename("WF_Flux1_02.jpg", require_style=True)
        raise AssertionError("fake images must require an explicit style")
    except ood_manifest.ManifestError:
        pass
    assert (ood_manifest.cell_key(ood_manifest.parse_filename("AF_G_Photorealistic.jpg"))
            != ood_manifest.cell_key(ood_manifest.parse_filename("AF_G_Photorealistic_02.jpg")))

    for bad, expect in [
        ("BF_ImagineArt2_0_Photorealistic.jpg", "after an index"),
        ("WM_Seedream3_5_Photorealistic.jpg", "after an index"),
        ("BM_Real_OC_02.jpg", "must come before any flag"),
        ("XX_Gen_Photorealistic.png", "demographic"),
        ("WF_Gen_Painting.png", "style"),
        ("WF_Gen_Photorealistic_ZZ.png", "unrecognised"),
        ("WF_Gen_Photorealistic_01_02.png", "more than one numeric index"),
        ("WF.png", "at least"),
    ]:
        try:
            ood_manifest.parse_filename(bad)
            raise AssertionError(f"{bad!r} should not parse")
        except ood_manifest.ManifestError as e:
            assert expect in str(e), f"unhelpful message for {bad!r}: {e}"
    return "valid names parse; malformed names raise with a message naming the field"


def test_ood_manifest_warnings():
    """The validator must catch the three design faults found in the first collection."""
    sim = ood_manifest.find_similar_generators(["Dall-E3", "Dell-E3", "GPTimage"])
    assert any({a, b} == {"Dall-E3", "Dell-E3"} for a, b, _ in sim), sim
    assert not ood_manifest.find_similar_generators(["Midjourney", "GPTimage"])

    recs = [
        {"generator": "GPTimage", "flags": ["OC"], "demographic": "WM"},
        {"generator": "GPTimage", "flags": ["OC"], "demographic": "BM"},
        {"generator": "NanoBanana2", "flags": [], "demographic": "WF"},
    ]
    w = ood_manifest.find_confounded_flags(recs)
    assert w and "GPTimage" in w[0]
    recs[1]["generator"] = "NanoBanana2"
    assert not ood_manifest.find_confounded_flags(recs), "spread across generators is fine"

    single = [{"generator": "Real", "flags": ["OC"], "demographic": d} for d in ("WF", "BM")]
    single.append({"generator": "Real", "flags": [], "demographic": "WM"})
    assert not ood_manifest.find_confounded_flags(single), "one-source class must not warn"

    thin = [{"demographic": d, "generator": "g", "flags": []}
            for d in ["AM"] * 3 + ["BM"] * 3 + ["AF"]]
    assert any("AF" in x for x in ood_manifest.check_balance(thin, "fake"))

    mismatch = {
        "fake": [{"demographic": "WM", "generator": "g", "flags": []} for _ in range(5)],
        "real": [{"demographic": "AF", "generator": "g", "flags": []} for _ in range(5)],
    }
    assert len(ood_manifest.check_class_match(mismatch)) >= 2
    matched = {
        "fake": [{"demographic": "WM", "generator": "g", "flags": []}],
        "real": [{"demographic": "WM", "generator": "g", "flags": []}],
    }
    assert not ood_manifest.check_class_match(matched)
    return "catches typo-split generators, confounded flags, thin cells and class mismatch"


def test_ood_manifest_end_to_end(tmp: Path):
    ood = tmp / "ood"
    (ood / "fake").mkdir(parents=True, exist_ok=True)
    (ood / "real").mkdir(parents=True, exist_ok=True)
    for n in ["AM_GenA_Photorealistic.png", "AF_GenA_Photorealistic.png",
              "WM_GenB_Stylized.png", "BF_GenB_Photorealistic_OC.png"]:
        (ood / "fake" / n).touch()
    for n in ["AM_Phone_Photorealistic.jpg", "AF_Phone_Photorealistic.jpg",
              "WM_Phone_Photorealistic.jpg", "BF_Phone_Photorealistic.jpg"]:
        (ood / "real" / n).touch()
    (ood / "fake" / "notes.txt").touch()  

    records, errors = ood_manifest.scan(ood)
    assert not errors, errors
    assert len(records["fake"]) == 4 and len(records["real"]) == 4
    summary = ood_manifest.summarise(records)
    assert summary["by_generator"]["fake"] == {"GenA": 2, "GenB": 2}
    assert summary["flags"]["fake"] == {"OC": 1}
    assert ood_manifest.main(["--dir", str(ood)]) == 0

    (ood / "fake" / "BF_Gen_B_Photorealistic.png").touch()
    assert ood_manifest.main(["--dir", str(ood)]) == 1, "a malformed name must exit non-zero"
    (ood / "fake" / "BF_Gen_B_Photorealistic.png").unlink()

    (ood / "fake" / "AM_GenA_Photorealistic.jpg").touch()
    _, errors = ood_manifest.scan(ood)
    assert any("IDENTICAL metadata" in e for e in errors), errors
    assert ood_manifest.main(["--dir", str(ood)]) == 1
    (ood / "fake" / "AM_GenA_Photorealistic.jpg").unlink()

    (ood / "fake" / "AM_GenA_Photorealistic_02.jpg").touch()
    _, errors = ood_manifest.scan(ood)
    assert not errors, errors
    return "scan/summarise/CLI work; extension-only collisions caught; index resolves them"


def test_ood_manifest_format_and_style_checks(tmp: Path):
    """Exotic formats and an empty style axis are warnings, not silent acceptances."""
    recs = [{"file": "a.webp", "style": "Photorealistic"}, {"file": "b.png", "style": "Photorealistic"}]
    e = ood_manifest.check_loadable_by_torchvision([{"file": "WF_Flux1.avif"}], "fake")
    assert len(e) == 1 and "SILENTLY SKIPPED" in e[0] and "WF_Flux1.avif" in e[0]
    for ok in ("a.webp", "b.png", "c.jpeg", "d.tiff"):
        assert not ood_manifest.check_loadable_by_torchvision([{"file": ok}], "real"), ok
    assert ".avif" not in ood_manifest.TORCHVISION_EXTS
    assert ".avif" in ood_manifest.IMAGE_EXTS, "still parsed, but reported as unloadable"

    w = ood_manifest.check_formats([{"file": "a.webp", "style": "Photorealistic"}], "real")
    assert len(w) == 1 and "libwebp" in w[0] and "AVIF" not in w[0], (
        "the format note must match the actual extension, not always name AVIF"
    )
    assert not ood_manifest.check_formats([{"file": "x.avif", "style": "Photorealistic"}], "fake"), (
        "unloadable extensions are an error, so they must not also appear as a warning"
    )
    assert not ood_manifest.check_formats([{"file": "c.jpg", "style": "Photorealistic"}], "fake")

    only_photo = {"fake": [
        {"file": f"{i}.png", "style": "Photorealistic", "demographic": "AM",
         "generator": "g", "flags": []} for i in range(3)
    ]}
    assert any("style axis is empty" in x for x in ood_manifest.collect_warnings(only_photo))
    mixed = {"fake": only_photo["fake"] + [
        {"file": "s.png", "style": "Stylized", "demographic": "AM", "generator": "g", "flags": []}
    ]}
    assert not any("style axis is empty" in x for x in ood_manifest.collect_warnings(mixed))

    from PIL import Image as _Image
    tiny, big = tmp / "tiny.png", tmp / "big.png"
    _Image.new("RGB", (100, 300)).save(tiny)
    _Image.new("RGB", (400, 400)).save(big)
    w = ood_manifest.check_resolution([{"file": "tiny.png", "path": str(tiny)}], "fake")
    assert len(w) == 1 and "100x300" in w[0], w
    assert not ood_manifest.check_resolution([{"file": "big.png", "path": str(big)}], "fake")

    bad = tmp / "broken.png"
    bad.write_bytes(b"not an image")
    problems = ood_manifest.check_readable([{"file": "broken.png", "path": str(bad)}], "fake")
    assert len(problems) == 1 and "cannot read" in problems[0]
    return "unloadable extensions error out; exotic formats, empty style axis, small and undecodable files warn"


def test_wilson_ci():
    lo, hi = evaluate_ood.wilson_ci(5, 5)
    assert 0.0 <= lo <= 1.0 and hi <= 1.0 and lo > 0.4, (lo, hi)
    lo, hi = evaluate_ood.wilson_ci(0, 5)
    assert lo == 0.0 and 0.0 < hi < 0.6, (lo, hi)
    lo, hi = evaluate_ood.wilson_ci(50, 100)
    assert lo < 0.5 < hi and (hi - lo) < 0.25
    wide = evaluate_ood.wilson_ci(3, 5)
    narrow = evaluate_ood.wilson_ci(300, 500)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0]) * 3, "n=5 must be far wider than n=500"
    assert all(math.isnan(v) for v in evaluate_ood.wilson_ci(0, 0))
    return f"n=5 gives +/-{(wide[1]-wide[0])/2*100:.0f}pp, n=500 gives +/-{(narrow[1]-narrow[0])/2*100:.1f}pp"


def test_ood_flat_loader_and_eval(root: Path, tmp: Path):
    ood = tmp / "oodeval"
    rng = np.random.default_rng(21)
    names = {
        "fake": ["AM_GenA_Photorealistic.png", "AF_GenA_Photorealistic.png",
                 "WM_GenB_Stylized.png", "BF_GenB_Photorealistic_OC.png"],
        "real": ["AM_Real_01.png", "AF_Real_02.png", "WM_Real_03.png", "BF_Real_04_OC.png"],
    }
    for cls, files in names.items():
        (ood / cls).mkdir(parents=True, exist_ok=True)
        for fn in files:
            arr = rng.integers(0, 255, (IMG_SIZE * 2, IMG_SIZE * 2, 3), dtype=np.uint8)
            Image.fromarray(arr).save(ood / cls / fn)

    cfg = make_config(root)
    loader, classes, paths = build_flat_loader(cfg, ood)
    assert classes == ["fake", "real"], classes
    assert len(paths) == 8
    xb, yb = next(iter(loader))
    assert xb.shape[1:] == (3, IMG_SIZE, IMG_SIZE)
    assert [Path(p).name for p in paths] == sorted(names["fake"]) + sorted(names["real"])

    ckpt = tmp / "artifacts" / "best.pt"
    assert ckpt.exists(), "train-loop check must run before this one"
    out_dir = tmp / "oodout"
    rc = evaluate_ood.main([
        "--ckpt", str(ckpt), "--dir", str(ood), "--batch-size", "4",
        "--num-workers", "0", "--artifacts-dir", str(out_dir),
        "--baseline-accuracy", "0.9326",
    ])
    assert rc == 0
    rep = json.loads((out_dir / "ood_metrics.json").read_text())
    assert rep["n_samples"] == 8 and rep["class_names"] == ["fake", "real"]
    assert rep["accuracy_ci95"][0] <= rep["accuracy"] <= rep["accuracy_ci95"][1]
    assert "generalization_gap_pp" in rep and "gap_significant" in rep
    fields = {b["field"] for b in rep["breakdowns"]}
    assert fields == {"class", "source", "demographic", "style", "off_centre"}, fields
    for b in rep["breakdowns"]:
        assert sum(r["n"] for r in b["rows"]) == 8, f"{b['field']} rows must cover every image"
        assert all(r["reliable"] is False for r in b["rows"]), "n=8 must be flagged directional"
    assert not rep["untagged_files"]

    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(ood / "real" / "junk.png")
    assert evaluate_ood.main([
        "--ckpt", str(ckpt), "--dir", str(ood), "--batch-size", "4",
        "--num-workers", "0", "--artifacts-dir", str(out_dir),
    ]) == 0
    rep = json.loads((out_dir / "ood_metrics.json").read_text())
    assert rep["n_samples"] == 9 and len(rep["untagged_files"]) == 1
    assert sum(r["n"] for r in rep["breakdowns"][0]["rows"]) == 8
    return f"flat loader + OOD eval: 5 breakdowns, all rows directional at n=8, untagged handled"


def test_missing_data_error():
    cfg = Config()
    cfg.data_root = Path("/nonexistent/path/xyz")
    try:
        build_loader(cfg, "train")
    except FileNotFoundError as e:
        assert "Download the dataset" in str(e)
        return "missing dataset raises an actionable FileNotFoundError"
    raise AssertionError("expected FileNotFoundError for a missing data root")


def run_all() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="afd_smoke_"))
    data = make_fake_dataset(tmp / "data")
    torch.manual_seed(0)

    checks = [
        ("config", test_config, ()),
        ("model factory", test_model_factory, ()),
        ("architectures", test_effnet_and_target_layers, ()),
        ("augmentations", test_augmentations, ()),
        ("transforms + loader", test_transforms_and_loader, (data,)),
        ("subsampling", test_subsample, (data,)),
        ("gradcam shapes", test_gradcam_shapes, ()),
        ("gradcam hooks", test_gradcam_hooks_released, ()),
        ("gradcam class-discriminative", test_gradcam_differs_by_class, ()),
        ("overlay render", test_overlay, ()),
        ("train loop", test_train_one_epoch, (data, tmp)),
        ("evaluate", test_evaluate, (data, tmp)),
        ("predictor roundtrip", test_predictor_roundtrip, (tmp,)),
        ("gradio app", test_app_imports, ()),
        ("degradations", test_deterministic_degradations, ()),
        ("degraded loader", test_degraded_loader, (data,)),
        ("stress test sweep", test_stress_test_end_to_end, (data, tmp)),
        ("stress test args", test_stress_test_arg_parsing, ()),
        ("stress test OOD mode", test_stress_test_ood_mode, (data, tmp)),
        ("model comparison stats", test_model_comparison_stats, ()),
        ("compound conditions", test_compound_conditions_ordered, ()),
        ("attention statistics", test_attention_statistics, ()),
        ("occlusion test", test_occlusion_test, ()),
        ("gradcam audit", test_gradcam_audit_end_to_end, (data, tmp)),
        ("ood manifest parsing", test_ood_manifest_parsing, ()),
        ("ood manifest warnings", test_ood_manifest_warnings, ()),
        ("ood manifest e2e", test_ood_manifest_end_to_end, (tmp,)),
        ("ood manifest formats", test_ood_manifest_format_and_style_checks, (tmp,)),
        ("wilson intervals", test_wilson_ci, ()),
        ("ood evaluation", test_ood_flat_loader_and_eval, (data, tmp)),
        ("ablation flags", test_train_ablation_flags, ()),
        ("kaggle credentials", test_credential_discovery, (tmp,)),
        ("dataset discovery", test_dataset_root_discovery, (data, tmp)),
        ("credential help text", test_credentials_help_mentions_windows, ()),
        ("docs present", test_docs_present, ()),
        ("tracking IDs", test_tracking_ids_wellformed, ()),
        ("plan cross-refs", test_plan_references_resolve, ()),
        ("error handling", test_missing_data_error, ()),
    ]

    results, failed = [], 0
    for name, fn, args in checks:
        try:
            detail = fn(*args)
            results.append(("PASS", name, detail))
        except Exception as e:  
            failed += 1
            results.append(("FAIL", name, f"{type(e).__name__}: {e}"))
            traceback.print_exc()

    print("\n" + "=" * 78)
    print("FILE VALIDATION REPORT")
    print("=" * 78)
    for status, name, detail in results:
        print(f"[{status}] {name:<32} {detail}")
    print("-" * 78)
    print(f"{len(results) - failed}/{len(results)} checks passed")
    shutil.rmtree(tmp, ignore_errors=True)
    return 1 if failed else 0


# pytest entry points
def test_pipeline():
    assert run_all() == 0


if __name__ == "__main__":
    sys.exit(run_all())