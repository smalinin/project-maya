"""Muse Glimmer 1.5 RGB transport. The CUDA engine owns the vision network."""
from __future__ import annotations

import io
import math
import struct
import tempfile
from pathlib import Path

PATCH, VIDEO = 200092, 200091
IMAGE_BEGIN, IMAGE_END = 200080, 200081
VIDEO_BEGIN, VIDEO_END, SEPARATOR = 200082, 200083, 200087


def grid(w, h, video=False):
    """Match the 1.5 processor's four floor/ceil candidates and aspect ratio tie-break."""
    unit, limit = (56, 256) if video else (28, 1024)
    if min(w, h) <= 0:
        raise ValueError("invalid image dimensions")
    x, y = w / unit, h / unit
    if x * y > limit:
        y = math.sqrt(limit / (x / y))
        x = y * (w / h)
    choices = [(abs(a / b - h / w), -a*b, b, a)
               for a in (math.floor(y), math.ceil(y)) for b in (math.floor(x), math.ceil(x))
               if a and b and a*b <= limit]
    if not choices:
        raise ValueError("image aspect ratio exceeds Glimmer's patch limit")
    _, _, cols, rows = min(choices)
    return cols*unit, rows*unit, cols*rows


def samples(total, fps):
    if total < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("video has no usable frames or frame rate")
    n = min(max(2, int(total * 2 / fps)), 600, total)
    n = max(2, n // 2 * 2)
    step = (total-1)/(n-1)
    return [int(i*step) for i in range(n)]


def pairs(data, container, cancel):
    try:
        import av
    except ImportError as e:
        raise ValueError("Glimmer video requires PyAV. Run Setup with a projector selected.") from e
    fmt = {"mp4": "mov", "webm": "matroska", "avi": "avi"}.get(container)
    if not fmt:
        raise ValueError("Glimmer accepts MP4, MOV, WebM, MKV or AVI")
    # Use an in-memory stream and force the demuxer. Never pass a client-supplied
    # URI or playlist to libavformat.
    def open_video():
        return av.open(io.BytesIO(data), format=fmt, options={"protocol_whitelist": "pipe"})

    def frames(source):
        for i, frame in enumerate(source.decode(video=0)):
            if (cancel and cancel.is_set()) or i >= 72000 or frame.width * frame.height > 33554432:
                raise ValueError("video decoding cancelled or input exceeds limits")
            yield frame

    try:
        with open_video() as source:
            if not source.streams.video:
                raise ValueError("no video stream")
            stream = source.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 0)
            total = stream.frames or sum(1 for _ in frames(source))
        indices = samples(total, fps)
        if total > 72000:
            raise ValueError("too many source frames")
        with open_video() as source:
            at, pair = 0, []
            for i, frame in enumerate(frames(source)):
                if i != indices[at]:
                    continue
                image = frame.to_image()
                while at < len(indices) and i == indices[at]:
                    pair.append(image)
                    at += 1
                    if len(pair) == 2:
                        yield indices[at-2]/fps, pair
                        pair = []
                if at == len(indices):
                    return
            raise ValueError("video ended before the last sampled frame")
    except av.error.FFmpegError as e:
        raise ValueError("cannot decode Glimmer video") from e


class Vision:
    owed = False

    def __init__(self, directory, load, container):
        self.dir, self.load, self.container = directory, load, container

    def close(self):
        pass  # The server owns the directory, the engine owns the tower.

    def prepare(self, ids, media, tok, limit, cancel=None, *, measure=False):
        from PIL import Image, ImageOps

        result, offset, records = [], 0, 0
        stream = None if measure else tempfile.NamedTemporaryFile(dir=self.dir, suffix=".gvi", delete=False)

        def write(images, video):
            nonlocal records
            w, h, count = grid(*images[0].size, video)
            if len(result) + count >= limit:
                raise ValueError("visual tokens exceed the model context")
            if stream:
                stream.write(struct.pack("<4i", len(result), w, h, len(images)))
                for image in images:
                    rgb = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                    stream.write(rgb.tobytes())
            records += 1
            result.extend([PATCH]*count)

        try:
            if stream:
                stream.write(b"GVI1\0\0\0\0")
            for kind, src in media:
                marker = VIDEO if kind == "video" else PATCH
                try:
                    pos = ids.index(marker, offset)
                except ValueError as e:
                    raise ValueError("Glimmer template is missing the media placeholder") from e
                result.extend(ids[offset:pos])
                offset = pos+1
                data = self.load(src)
                if kind == "image":
                    result.append(IMAGE_BEGIN)
                    with Image.open(io.BytesIO(data)) as im:
                        write([ImageOps.exif_transpose(im)], False)
                    result.append(IMAGE_END)
                else:
                    result.append(VIDEO_BEGIN)
                    for i, (stamp, frames) in enumerate(pairs(data, self.container(data), cancel)):
                        if i:
                            result.append(SEPARATOR)
                        result.extend(tok.encode(f"Time: {stamp:.1f}s", parse_special=True))
                        write(frames, True)
                    result.append(VIDEO_END)
            result.extend(ids[offset:])
            if len(result) >= limit:
                raise ValueError("Glimmer prompt with media exceeds context")
            if stream:
                stream.seek(4)
                stream.write(struct.pack("<I", records))
                stream.close()
            return result, Path(stream.name) if stream else None
        except BaseException:
            if stream:
                stream.close()
                Path(stream.name).unlink(missing_ok=True)
            raise
