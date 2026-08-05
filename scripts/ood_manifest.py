"""parse, validate and summarise the OOD collection.

    {DEMO}_{SOURCE}_[{STYLE}]_[{NN}]_[{FLAG}...].{ext}     -- order is strict

    DEMO       AM AF BM BF WM WF   
    SOURCE     the generator for fakes, the provenance for reals. No underscores.
    STYLE      Photorealistic | Stylized. Required for fakes, optional for reals.
    NN         numeric index, for a second image in the same cell
    FLAG       OC (off-centre crop), optional, repeatable

    fake/AM_NanoBanana2_Photorealistic.png
    fake/WF_GPTimage_Photorealistic_OC.png
    fake/AF_Flux1_Photorealistic_02.jpg
    real/WF_Real_05.jpg
    real/BM_Real_02_OC.jpg

Usage:

    python scripts/ood_manifest.py                     # scan data/ood
    python scripts/ood_manifest.py --dir path/to/ood
    python scripts/ood_manifest.py --json manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEMOGRAPHICS = ("AM", "AF", "BM", "BF", "WM", "WF")
STYLES = ("Photorealistic", "Stylized")
FLAGS = ("OC",)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".avif"}
# Formats PIL reads out of the box everywhere. Anything else may load here and fail
# on the deployment machine, so it gets a warning rather than silent acceptance.
UNIVERSAL_EXTS = {".png", ".jpg", ".jpeg"}

# What torchvision's ImageFolder will actually load. This is NOT the same as what PIL
# can decode, and the difference is silent
TORCHVISION_EXTS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}

SIMILAR_NAME_THRESHOLD = 0.80  # generator names this alike are probably a typo


class ManifestError(ValueError):
    """A filename that does not parse."""


def parse_filename(name: str, require_style: bool = False) -> dict:
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) < 2:
        raise ManifestError(
            f"{name!r}: expected at least DEMO_SOURCE, got {len(parts)} field(s)."
        )

    demo, source, *rest = parts
    if demo not in DEMOGRAPHICS:
        raise ManifestError(f"{name!r}: unknown demographic {demo!r}, expected one of {DEMOGRAPHICS}")
    if not source:
        raise ManifestError(f"{name!r}: empty source/generator field")

    style: str | None = None
    index: str | None = None
    flags: list[str] = []
    stage = 0  # 0 = style still allowed, 1 = index still allowed, 2 = flags only

    for f in rest:
        if f in STYLES:
            if stage > 0:
                raise ManifestError(
                    f"{name!r}: style {f!r} appears after an index or flag. Order must be "
                    "DEMO_SOURCE_[STYLE]_[INDEX]_[FLAGS]. A source name containing '_' "
                    "lands here — use 'Seedream3-5', not 'Seedream3_5'."
                )
            style, stage = f, 1
        elif f.isdigit():
            if index is not None:
                raise ManifestError(f"{name!r}: more than one numeric index ({index!r}, {f!r})")
            if stage > 1:
                raise ManifestError(f"{name!r}: numeric index {f!r} must come before any flag")
            index, stage = f, 2
        elif f in FLAGS:
            flags.append(f)
            stage = 2
        else:
            raise ManifestError(
                f"{name!r}: unrecognised field {f!r}. Expected a style {STYLES}, "
                f"a numeric index, or a flag {FLAGS}. A source name containing '_' lands here."
            )

    if require_style and style is None:
        raise ManifestError(
            f"{name!r}: a generated image needs an explicit style, one of {STYLES}"
        )

    return {
        "file": name,
        "demographic": demo,
        "generator": source,   
        "source": source,
        "style": style or "Photorealistic",
        "style_explicit": style is not None,
        "flags": sorted(set(flags)),
        "index": index,
        "off_centre": "OC" in flags,
    }


def cell_key(rec: dict) -> tuple:
    return (rec["demographic"], rec["generator"], rec["style"],
            tuple(rec["flags"]), rec["index"])


def scan(root: Path) -> tuple[dict[str, list[dict]], list[str]]:
    records: dict[str, list[dict]] = {}
    errors: list[str] = []
    for cls in ("fake", "real"):
        d = root / cls
        records[cls] = []
        if not d.is_dir():
            errors.append(f"missing directory: {d}")
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                rec = parse_filename(p.name, require_style=(cls == "fake"))
            except ManifestError as e:
                errors.append(str(e))
                continue
            rec["path"] = str(p)
            rec["class"] = cls
            records[cls].append(rec)

        seen: dict[tuple, str] = {}
        errors += check_loadable_by_torchvision(records[cls], cls)
        for rec in records[cls]:
            k = cell_key(rec)
            if k in seen:
                errors.append(
                    f"{cls}: {rec['file']!r} and {seen[k]!r} carry IDENTICAL metadata and "
                    "differ only by file extension. They cannot be told apart in any "
                    "breakdown — add a numeric index, e.g. "
                    f"{Path(rec['file']).stem}_02{Path(rec['file']).suffix}"
                )
            else:
                seen[k] = rec["file"]
    return records, errors


def find_similar_generators(generators: list[str]) -> list[tuple[str, str, float]]:
    out = []
    uniq = sorted(set(generators))
    for i, a in enumerate(uniq):
        for b in uniq[i + 1 :]:
            r = SequenceMatcher(None, a.lower(), b.lower()).ratio()
            if r >= SIMILAR_NAME_THRESHOLD:
                out.append((a, b, round(r, 3)))
    return out


def find_confounded_flags(records: list[dict]) -> list[str]:
    warnings = []
    all_sources = {r["generator"] for r in records}
    if len(all_sources) < 2:
        return []
    for flag in FLAGS:
        gens = {r["generator"] for r in records if flag in r["flags"]}
        if len(gens) == 1 and sum(1 for r in records if flag in r["flags"]) > 1:
            warnings.append(
                f"every {flag} image comes from {gens.pop()!r} — the {flag} effect cannot "
                f"be separated from that generator. Spread {flag} across generators."
            )
    return warnings


def check_balance(records: list[dict], label: str, tolerance: int = 1) -> list[str]:
    counts = Counter(r["demographic"] for r in records)
    if not counts:
        return []
    present = {d: counts.get(d, 0) for d in DEMOGRAPHICS}
    hi, lo = max(present.values()), min(present.values())
    if hi - lo <= tolerance:
        return []
    thin = [d for d, n in present.items() if n < hi - tolerance]
    return [
        f"{label}: demographic counts range {lo}-{hi}; under-filled: "
        + ", ".join(f"{d}({present[d]})" for d in sorted(thin))
    ]


def check_class_match(records: dict[str, list[dict]]) -> list[str]:
    if not records.get("real") or not records.get("fake"):
        return []
    warnings = []
    for demo in DEMOGRAPHICS:
        f = sum(1 for r in records["fake"] if r["demographic"] == demo)
        t = sum(1 for r in records["real"] if r["demographic"] == demo)
        if abs(f - t) > 1:
            warnings.append(f"{demo}: {f} fake vs {t} real — mismatch confounds demographics with class")
    return warnings


def summarise(records: dict[str, list[dict]]) -> dict:
    out: dict = {"counts": {}, "by_generator": {}, "by_demographic": {}, "by_style": {}, "flags": {}}
    for cls, recs in records.items():
        out["counts"][cls] = len(recs)
        out["by_generator"][cls] = dict(Counter(r["generator"] for r in recs))
        out["by_demographic"][cls] = dict(Counter(r["demographic"] for r in recs))
        out["by_style"][cls] = dict(Counter(r["style"] for r in recs))
        out["flags"][cls] = dict(Counter(f for r in recs for f in r["flags"]))
    return out


def check_loadable_by_torchvision(records: list[dict], label: str) -> list[str]:
    bad = [r["file"] for r in records if Path(r["file"]).suffix.lower() not in TORCHVISION_EXTS]
    if not bad:
        return []
    return [
        f"{label}: {len(bad)} file(s) will be SILENTLY SKIPPED by torchvision's ImageFolder "
        f"(extension not in {sorted(TORCHVISION_EXTS)}) — e.g. {bad[0]!r}. They will not "
        "appear in any evaluation and no error will be raised. Convert them to PNG."
    ]


def check_formats(records: list[dict], label: str) -> list[str]:
    exotic = Counter(
        Path(r["file"]).suffix.lower()
        for r in records
        if Path(r["file"]).suffix.lower() not in UNIVERSAL_EXTS
        and Path(r["file"]).suffix.lower() in TORCHVISION_EXTS
    )
    notes = {".webp": " (WebP needs a Pillow built with libwebp)"}
    return [
        f"{label}: {n} file(s) with extension {ext} — PIL support for this format is "
        f"build-dependent{notes.get(ext, '')}. Verify with --check-readable, or convert "
        "to PNG to be safe."
        for ext, n in exotic.items()
    ]


MIN_SHORT_SIDE = 224  # the model's input size; anything smaller must be upscaled


def check_resolution(records: list[dict], label: str, min_side: int = MIN_SHORT_SIDE) -> list[str]:
    from PIL import Image

    small = []
    for r in records:
        try:
            with Image.open(r["path"]) as im:
                if min(im.size) < min_side:
                    small.append((r["file"], im.size))
        except Exception: 
            continue 
    return [
        f"{label}: {len(small)} image(s) shorter than {min_side}px on the short side and so "
        f"upscaled at load — e.g. {small[0][0]!r} at {small[0][1][0]}x{small[0][1][1]}"
    ] if small else []


def check_readable(records: list[dict], label: str) -> list[str]:
    """Actually open each image — a file the loader cannot read is worse than a bad name."""
    from PIL import Image

    problems = []
    for r in records:
        try:
            with Image.open(r["path"]) as im:
                im.convert("RGB")
        except Exception as e:  
            problems.append(f"{label}: cannot read {r['file']!r} — {type(e).__name__}: {e}")
    return problems


def collect_warnings(records: dict[str, list[dict]]) -> list[str]:
    warnings: list[str] = []
    for cls, recs in records.items():
        if not recs:
            continue
        warnings += check_formats(recs, cls)
        styles = {r["style"] for r in recs}
        if len(STYLES) > 1 and len(styles) == 1:
            warnings.append(
                f"{cls}: every image is {styles.pop()!r} — the style axis is empty, so "
                "accuracy cannot be reported with and without stylised images (R-08)"
            )
        for a, b, r in find_similar_generators([x["generator"] for x in recs]):
            warnings.append(
                f"{cls}: generator names {a!r} and {b!r} are {r:.0%} similar — likely a typo. "
                "They will be counted as two separate generators."
            )
        warnings += [f"{cls}: {w}" for w in find_confounded_flags(recs)]
        warnings += check_balance(recs, cls)
    warnings += check_class_match(records)
    return warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=str, default=str(ROOT / "data" / "ood"))
    ap.add_argument("--json", type=str, default=None, help="write the parsed manifest here")
    ap.add_argument("--strict", action="store_true", help="exit non-zero on warnings too")
    ap.add_argument("--check-readable", action="store_true",
                    help="open every image to confirm the loader can decode it")
    a = ap.parse_args(argv)

    root = Path(a.dir)
    records, errors = scan(root)
    summary = summarise(records)
    warnings = collect_warnings(records)
    if a.check_readable:
        for cls, recs in records.items():
            errors += check_readable(recs, cls)
            warnings += check_resolution(recs, cls)

    print(f"Scanned {root}")
    for cls in ("fake", "real"):
        print(f"\n  {cls}: {summary['counts'].get(cls, 0)} images")
        for field in ("by_generator", "by_demographic", "by_style", "flags"):
            d = summary[field].get(cls) or {}
            if d:
                print(f"    {field[3:] if field.startswith('by_') else field:<14}"
                      + ", ".join(f"{k}={v}" for k, v in sorted(d.items())))

    if errors:
        print(f"\nERRORS ({len(errors)}) — these files were skipped:")
        for e in errors:
            print(f"  - {e}")
    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"  - {w}")
    if not errors and not warnings:
        print("\nNo errors or warnings.")

    if a.json:
        Path(a.json).write_text(json.dumps(
            {"records": records, "summary": summary, "errors": errors, "warnings": warnings},
            indent=2,
        ))
        print(f"\nWrote {a.json}")

    if errors:
        return 1
    return 1 if (warnings and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())