"""Small host-side Glimmer tests. No GGUF or GPU needed."""
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

from serve import glimmer_vision as gv, models
from tools import glimmer_link

try:
    from PIL import Image
except ImportError:
    Image = None


class GlimmerVision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_grid(self):
        self.assertEqual(gv.grid(336, 224), (336, 224, 96))
        self.assertEqual(gv.grid(336, 224, True), (336, 224, 24))
        self.assertEqual(gv.grid(2048, 2048), (896, 896, 1024))
        self.assertEqual(gv.grid(2048, 2048, True), (896, 896, 256))
        with self.assertRaises(ValueError):
            gv.grid(0, 100)

    def test_temporal_pairs(self):
        self.assertEqual(gv.samples(1, 25), [0, 0])
        self.assertEqual(gv.samples(5, 2), [0, 1, 2, 4])
        self.assertEqual(len(gv.samples(30000, 25)), 600)
        for total, fps in [(0, 25), (2, 0), (3, float("nan"))]:
            with self.assertRaises(ValueError):
                gv.samples(total, fps)
        with self.assertRaises(ValueError):
            list(gv.pairs(b"#EXTM3U\n", "hls", None))

    @unittest.skipUnless(Image, "Pillow unavailable")
    def test_mp4_odd_frame_count(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV unavailable")
        data = io.BytesIO()
        with av.open(data, mode="w", format="mp4") as output:
            video = output.add_stream("mpeg4", rate=2)
            codec = video.codec_context
            codec.width, codec.height, codec.pix_fmt = 112, 56, "yuv420p"
            for color in ("red", "red", "blue", "blue", "blue"):
                frame = av.VideoFrame.from_image(Image.new("RGB", (112, 56), color))
                for packet in video.encode(frame):
                    output.mux(packet)
            for packet in video.encode():
                output.mux(packet)
        frames = list(gv.pairs(data.getvalue(), "mp4", None))
        self.assertEqual([stamp for stamp, _ in frames], [0., 1.])
        for (_, pair), channel in zip(frames, (0, 2)):
            self.assertEqual(len(pair), 2)
            for image in pair:
                self.assertGreater(image.getpixel((0, 0))[channel], 240)

    @unittest.skipUnless(Image, "Pillow unavailable")
    def test_media_layout_and_cleanup(self):
        data = io.BytesIO()
        red = Image.new("RGB", (56, 56), "red")
        blue = Image.new("RGB", (56, 56), "blue")
        red.save(data, format="PNG")
        view = gv.Vision(self.root, lambda src: data.getvalue(), lambda b: "mp4")
        media = [("image", "pic"), ("video", "clip")]
        tok = Mock()
        tok.encode.return_value = [20]
        prompt = [7, gv.PATCH, 8, gv.VIDEO, 9]
        pairs = [(0., [red, red]), (1., [blue, blue])]
        with patch.object(gv, "pairs", return_value=pairs):
            ids, path = view.prepare(prompt, media, tok, 100)
            self.assertEqual(ids, [7, gv.IMAGE_BEGIN] + [gv.PATCH] * 4 + [
                gv.IMAGE_END, 8, gv.VIDEO_BEGIN, 20, gv.PATCH, gv.SEPARATOR,
                20, gv.PATCH, gv.VIDEO_END, 9])
            tok.encode.assert_called_with("Time: 1.0s", parse_special=True)
            with path.open("rb") as f:
                self.assertEqual(f.read(8), struct.pack("<4sI", b"GVI1", 3))
                for start, n, pixel in [(2, 1, b"\xff\0\0"), (10, 2, b"\xff\0\0"),
                                        (13, 2, b"\0\0\xff")]:
                    self.assertEqual(struct.unpack("<4i", f.read(16)), (start, 56, 56, n))
                    self.assertEqual(f.read(n*56*56*3), pixel*(n*56*56))
                self.assertEqual(f.read(), b"")
            path.unlink()
            self.assertEqual(view.prepare(prompt, media, tok, 100, measure=True), (ids, None))
            for bad, limit in [(prompt, len(ids)), (prompt, 4), ([gv.PATCH], 100)]:
                with self.assertRaises(ValueError):
                    view.prepare(bad, media, tok, limit)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_settings_and_companions(self):
        model, draft, vision = [self.root / (name + ".gguf") for name in ("model", "d", "v")]
        for path in (model, draft, vision):
            path.touch()
        cfg = {"exe": "/build/maya-glimmer", "gpu": [0],
               "args": ["--serve", "--model", str(model), "--max-context", "8192",
                        "--mmproj", str(vision), "--dflash", str(draft), "--spec-draft-n-max", "4"]}
        off = models.apply(cfg, {"draft": "none", "images": False})
        self.assertNotIn("--mmproj", off["args"])
        self.assertNotIn("--dflash", off["args"])
        self.assertEqual(models.vision_files(off), [vision])
        on = models.apply(off, {"draft": "dflash2", "images": True})
        self.assertEqual(models.flag(on["args"], "--mmproj"), str(vision))
        self.assertEqual(models.flag(on["args"], "--dflash"), str(draft))
        with self.assertRaises(ValueError):
            models.apply(on, {"prefill_chunk": 4})
        tuned = models.apply(on, {"draft_max_tokens": 8})
        self.assertEqual(models.settings_of(tuned)["draft_max_tokens"], 8)
        with self.assertRaises(ValueError):
            models.apply(on, {"draft_max_tokens": 16})
        draft.unlink()
        with self.assertRaises(ValueError):
            models.apply(off, {"draft": "dflash2"})

    def test_parallel_contexts(self):
        cfg = {"exe": "/build/maya-glimmer", "gpu": [0],
               "args": ["--serve", "--model", "model.gguf", "--max-context", "131072"]}
        self.assertEqual(models.settings_of(cfg)["parallel"], 1)
        for count in (2, 8, 1):
            cfg = models.apply(cfg, {"parallel": count})
            self.assertEqual(cfg["args"].count("--parallel"), 1)
            self.assertEqual(models.settings_of(cfg)["parallel"], count)
            self.assertEqual(models.flag(cfg["args"], "--batch-decode"), "2" if count > 1 else None)
            self.assertEqual(models.settings_of(cfg)["context"], 131072)
        for count in (0, 9, True, None, 2.5):
            with self.assertRaises(ValueError):
                models.apply(cfg, {"parallel": count})
        self.assertEqual(glimmer_link.kv_gib(131072, 1, parallel=2), 2*glimmer_link.kv_gib(131072, 1))
        self.assertEqual(glimmer_link.kv_gib(131072, 1, parallel=2, full=True), 13.)

    def test_setup_parallel_decode(self):
        model = self.root / "glimmer.gguf"
        model.touch()
        api = Mock()
        api.parse_env.return_value = {}
        options = Mock(host=None, api_key=None, env=[])
        def extract(_, pack):
            tok = pack / "tokenizer"
            tok.mkdir(parents=True, exist_ok=True)
            (tok / "chat_template.jinja").write_text("assistant to=self")

        with patch("tools.strata_tokenizer.extract", side_effect=extract), \
                patch.object(glimmer_link.subprocess, "run", return_value=Mock(returncode=0)) as run:
            for requested, count in ((6, 6), (None, 6), (2, 2), (1, 1), (8, 8)):
                profile, _ = glimmer_link.link(model, self.root / "engine", self.root, [0], 8192, 8080,
                                               setup_api=api, options=options, parallel=requested)
                args = json.loads(profile.read_text())["args"]
                plan = run.call_args.args[0]
                self.assertIn("--plan", plan)
                for flags in (args, plan):
                    self.assertEqual(models.flag(flags, "--parallel"), str(count))
                    self.assertEqual(flags.count("--batch-decode"), int(count > 1))
                    self.assertEqual(models.flag(flags, "--batch-decode"), "2" if count > 1 else None)

    def test_setup_selection(self):
        api = Mock()
        api.review_path.side_effect = lambda path, src: path.name
        found = {r: [{"path": self.root / r, "anchor": self.root / r}]
                 for r in ("model", "drafter", "vision")}
        api.choose.return_value = 3
        self.assertIsNone(glimmer_link.review(api, self.root, found)["drafter"])
        api.choose.side_effect = [1, 2, 3]
        api.review_pick_file.side_effect = [found["drafter"][0], None]
        with patch.object(glimmer_link, "file_role", return_value="drafter"):
            got = glimmer_link.review(api, self.root, found)
        self.assertEqual(got, {"model": self.root / "model", "drafter": self.root / "drafter",
                               "vision": None})
        self.assertEqual(glimmer_link.kv_gib(131072, 1), (13*131072 + 40*2816 + 512)/2**20)
