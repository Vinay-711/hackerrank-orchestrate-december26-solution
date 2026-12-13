"""Local catalog audit without inference or decision generation."""

import json
from collections import Counter
from pathlib import Path

from campaign.ai.media import audio_clip, catalog, digest, prepare
from campaign.evidence import Store, served

OUT = Path(__file__).resolve().parents[1] / "reports" / "media_processing_manifest.json"


def main():
    assets = {}
    variants = {}
    windows = {}
    placements = {}
    crops = []
    audio = []
    with Store() as db:
        for ad in db._ads.values():
            paths = db.media(ad.ad_id)
            variants[ad.ad_id] = list(ad.assets)
            for asset, path in zip(ad.assets, paths, strict=True):
                if asset in assets:
                    continue
                identity, info = catalog(path)
                assets[asset] = dict(
                    sha256=identity,
                    **{k: v for k, v in info.items() if k != "frames"},
                    frame_count=len(info["frames"]),
                )
        for sample in (False, True):
            with Store(sample=sample) as source:
                for case in source.requests:
                    b = source.bundle(case)
                    for o in b.observations + b.peers:
                        if o.key in placements:
                            continue
                        interval = served(o)
                        placements[o.key] = {
                            "ad": o.ad.ad_id,
                            "scope": o.scope.scope_id,
                            "served_ms": interval,
                        }
                        for i, path in enumerate(source.media(o.ad.ad_id), 1):
                            meta = assets[o.ad.assets[i - 1]]
                            key = meta["sha256"]
                            if "preview" not in meta:
                                meta["preview"] = prepare(path, o, i, master=True)[
                                    0
                                ].view.model_dump(mode="json")
                                if len(crops) < 3 and meta["kind"] == "image":
                                    crops.append(
                                        prepare(path, o, i, crop=(0, 0, 1, 0.76))[
                                            0
                                        ].view.model_dump(mode="json")
                                    )
                            if interval and (key, interval) not in windows:
                                views = prepare(path, o, i)
                                windows[key, interval] = [
                                    v.view.model_dump(mode="json") for v in views
                                ]
                                if not audio and meta["audio"]:
                                    wav = audio_clip(path, interval)
                                    if wav[:4] != b"RIFF":
                                        raise ValueError("audio check")
                                    audio.append(
                                        {
                                            "delivery": o.key,
                                            "window": interval,
                                            "wav_sha256": digest(wav),
                                            "bytes": len(wav),
                                        }
                                    )
    counts = Counter(
        kind for _, kind in {(m["sha256"], m["kind"]) for m in assets.values()}
    )
    stats = {
        "paths": len(assets),
        "unique": dict(counts),
        "ads": len(variants),
        "gallery_ads": sum(len(v) > 1 for v in variants.values()),
        "deliveries": len(placements),
        "distinct_windows": len(windows),
        "frames": sum(map(len, windows.values())),
        "crops": len(crops),
        "audio_checks": len(audio),
    }
    OUT.write_text(
        json.dumps(
            {
                "stats": stats,
                "assets": assets,
                "variants": variants,
                "placements": placements,
                "served_views": list(windows.values()),
                "crop_checks": crops,
                "audio_checks": audio,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(stats)


if __name__ == "__main__":
    main()
