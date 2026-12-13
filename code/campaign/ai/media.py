"""Local transforms. Frame evidence is indexed by original presentation time."""

import hashlib
import io
import json
import subprocess
from decimal import Decimal
from functools import lru_cache
from typing import NamedTuple

from PIL import Image, ImageOps

from ..domain import Record
from ..evidence import served

TRANSFORM = "rgb-exif-jpeg90-768-pts-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(program, *args):
    return subprocess.run(
        [program, "-v", "error", *map(str, args)],
        capture_output=True,
        timeout=90,
        check=True,
    ).stdout


@lru_cache(maxsize=128)
def probe(path, identity):
    if path.suffix.lower() not in (".mp4", ".mov", ".webm"):
        with Image.open(path) as im:
            im.load()
            return {
                "width": im.width,
                "height": im.height,
                "kind": "image",
                "audio": False,
                "frames": (),
            }
    info = json.loads(
        run("ffprobe", "-show_streams", "-show_format", "-of", "json", path)
    )
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    raw = json.loads(
        run(
            "ffprobe",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time,key_frame",
            "-of",
            "json",
            path,
        )
    )
    frames = tuple(
        (int(Decimal(f["best_effort_timestamp_time"]) * 1000000), bool(f["key_frame"]))
        for f in raw["frames"]
    )
    return {
        "width": video["width"],
        "height": video["height"],
        "kind": "video",
        "codec": video["codec_name"],
        "duration_us": int(Decimal(info["format"]["duration"]) * 1000000),
        "video_duration_us": int(
            Decimal(video.get("duration") or info["format"]["duration"]) * 1000000
        ),
        "audio": any(s["codec_type"] == "audio" for s in info["streams"]),
        "frames": frames,
    }


def catalog(path):
    identity = digest(path.read_bytes())
    return identity, probe(path, identity)


def audio_clip(path, window):
    _, info = catalog(path)
    if not info["audio"]:
        raise ValueError("no audio")
    lo, hi = window
    if not 0 <= lo < hi <= info["duration_us"] / 1000:
        raise ValueError("audio window")
    return run(
        "ffmpeg",
        "-nostdin",
        "-i",
        path,
        "-ss",
        lo / 1000,
        "-t",
        (hi - lo) / 1000,
        "-vn",
        "-ac",
        1,
        "-ar",
        16000,
        "-f",
        "wav",
        "pipe:1",
    )


class View(Record):
    media_id: str
    asset: str
    ad: str
    delivery: str
    placement: str
    position: int
    crop: tuple[float, float, float, float] | None
    window: tuple[int, int] | None
    timestamp_us: int | None
    size: tuple[int, int]
    transformation: str
    rendered: str

    def cache_key(self, model, version):
        return digest(json.dumps([self.stable(), model, version]).encode())


class Prepared(NamedTuple):
    view: View
    data: bytes


def frame_indices(info, window, target_ms=None):
    frames = info["frames"]
    lo, hi = (
        (window[0] * 1000, window[1] * 1000) if window else (0, info["duration_us"])
    )
    if not 0 <= lo < hi <= info["duration_us"] + 1000:
        raise ValueError("video window")
    valid = [i for i, (t, _) in enumerate(frames) if lo <= t < hi]
    if not valid:
        raise ValueError("no served frame")
    if target_ms is not None:
        if not lo <= target_ms * 1000 < hi:
            raise ValueError("timestamp outside served window")
        return [min(valid, key=lambda i: abs(frames[i][0] - target_ms * 1000))]
    mid = (lo + hi) // 2
    # Prefer a nearby intra frame as a possible shot boundary, never as proof of a cut.
    keys = [
        i for i in valid if frames[i][1] and abs(frames[i][0] - mid) < (hi - lo) / 4
    ]
    return sorted(
        {valid[0], min(keys or valid, key=lambda i: abs(frames[i][0] - mid)), valid[-1]}
    )


def prepare(path, o, position=1, crop=None, target_ms=None, *, master=False):
    if not 1 <= position <= len(o.ad.assets) or not path.as_posix().endswith(
        "/" + o.ad.assets[position - 1]
    ):
        raise ValueError("gallery or asset mismatch")
    identity, info = catalog(path)
    window = None if master else served(o)
    frames = info["frames"]
    if frames:
        indices = frame_indices(info, window, target_ms)
    elif target_ms is not None or window:
        raise ValueError("still has no video time")
    else:
        indices = [None]
    result = []
    for index in indices:
        if index is None:
            raw = path.read_bytes()
            timestamp = None
        else:
            raw = run(
                "ffmpeg",
                "-nostdin",
                "-i",
                path,
                "-map",
                "0:v:0",
                "-vf",
                f"select=eq(n\\,{index})",
                "-frames:v",
                "1",
                "-c:v",
                "png",
                "-f",
                "image2pipe",
                "pipe:1",
            )
            timestamp = frames[index][0]
        with Image.open(io.BytesIO(raw)) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        if crop is not None:
            x, y, r, b = crop
            if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
                raise ValueError("crop")
            image = image.crop(
                (
                    round(x * image.width),
                    round(y * image.height),
                    round(r * image.width),
                    round(b * image.height),
                )
            )
            if min(image.size) < 1:
                raise ValueError("empty crop")
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        image.save(stream, "JPEG", quality=90)
        data = stream.getvalue()
        view = View(
            media_id=identity,
            asset=o.ad.assets[position - 1],
            ad=o.ad.ad_id,
            delivery=o.key,
            placement=o.scope.scope_id,
            position=position,
            crop=crop,
            window=window,
            timestamp_us=timestamp,
            size=image.size,
            transformation=TRANSFORM + ("-master" if master else "-placement"),
            rendered=digest(data),
        )
        result.append(Prepared(view, data))
    return result


@lru_cache(maxsize=1)
def inspected_details():
    """Observed asset details only, indexed by original and rendered SHA-256."""
    from pathlib import Path

    return json.loads(Path(__file__).with_name("observations.json").read_text())


def local_details(store, o):
    results = []
    for position, path in enumerate(store.media(o.ad.ad_id), 1):
        digest_id = digest(path.read_bytes())
        for rendered, item in inspected_details().get(digest_id, {}).items():
            if item["position"] != position:
                continue
            time = item["timestamp_us"]
            window = served(o)
            if window and (
                time is None or not window[0] * 1000 <= time < window[1] * 1000
            ):
                continue
            target = None if time is None else time / 1000
            matched = prepare(path, o, position, item["crop"], target)[0].view
            if (
                matched.rendered != rendered.split("@")[0]
                or time != matched.timestamp_us
            ):
                continue
            results.append(
                {"feature": item["feature"], "view": matched.model_dump(mode="json")}
            )
    return results
