"""python -m unittest discover tests  (ohne Modelle und ohne RAW-Dateien)"""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("KLARRAW_DATA", tempfile.mkdtemp())
from klarraw import devices, dng, engines, lens, pipeline, rawio, render, server, sharpen  # noqa: E402


class Dng(unittest.TestCase):
    def test_pixels_survive(self):
        import rawpy

        rng = np.random.default_rng(1)
        img = rng.random((700, 1030, 3), np.float32)
        img[:300] = np.linspace(0, 1, 1030, dtype=np.float32)[None, :, None]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Größe ß.dng"
            jpg = render.encode(np.zeros((70, 103, 3), np.uint8))
            dng.write(p, img, make="SONY", model="ILCE-1", xyz_cam=np.eye(3), wb=np.array([2.0, 1, 1.5]),
                      flip=6, preview=(jpg, 103, 70))  # fmt: skip
            with open(p, "rb") as f, rawpy.imread(f) as r:
                got = r.raw_image_visible if r.raw_image_visible is not None else None
                self.assertEqual((r.sizes.height, r.sizes.width, r.sizes.flip), (700, 1030, 6))
                np.testing.assert_allclose(r.camera_whitebalance[:3], [2, 1, 1.5], atol=1e-4)
                if got is not None and got.ndim == 3:
                    np.testing.assert_array_equal(got[..., :3], (img * 65535 + 0.5).astype("u2"))

    def test_names(self):
        self.assertEqual(dng.camera_name("SONY", "ILCE-7RM5"), "Sony ILCE-7RM5")
        self.assertEqual(dng.camera_name("FUJIFILM", "X-H2S"), "Fujifilm X-H2S")
        self.assertEqual(dng.camera_name("SAMSUNG", "NX2000"), "Samsung NX2000")
        self.assertEqual(dng.camera_name("NIKON CORPORATION", "NIKON D3S"), "NIKON D3S")
        self.assertEqual(dng.camera_name("Canon", "Canon EOS R5"), "Canon EOS R5")


class Crop(unittest.TestCase):
    def test_whole_picture_in_any_format(self):
        def crop(name, shape, tags, margin=(0, 0)):
            f = SimpleNamespace(path=Path(name), shape=shape, crop="LibRaw", margin=margin)
            return rawio.crop_of(f, tags)

        sony = {"DefaultCropOrigin": "32 20", "DefaultCropSize": "9504 6336"}
        fuji = {"RawImageCropTopLeft": "13 12", "RawImageCroppedSize": "6240 4160"}
        self.assertEqual(crop("a.ARW", (6376, 9568), sony), (20, 32, 6336, 9504))
        self.assertEqual(crop("a.RAF", (4176, 6264), fuji, (6, 0)), (7, 12, 4160, 6240))
        for name, shape, tags in (("a.ARW", (4000, 6000), sony), ("a.ARW", (6376, 9568), {}), ("a.dng", (6376, 9568), sony),
                                  ("a.ARW", (6376, 9568), {**sony, "DefaultCropSize": "x"})):  # fmt: skip
            self.assertEqual(crop(name, shape, tags), "LibRaw")


class Strength(unittest.TestCase):
    def test_by_iso(self):
        s = pipeline.Settings()
        got = [round(pipeline.strength(s, i)[0], 2) for i in (0, 100, 200, 800, 3200, 51200)]
        self.assertEqual(got, [0.8, 0.35, 0.35, 0.58, 0.73, 0.8])

    def test_blend_ends(self):
        rng = np.random.default_rng(2)
        a, b, wb = rng.random((300, 9, 3), np.float32), rng.random((300, 9, 3), np.float32), np.array([2, 1, 1.5])
        np.testing.assert_array_equal(pipeline.give_back(a.copy(), b - a, wb, 1, 1), a)
        np.testing.assert_allclose(pipeline.give_back(a.copy(), b - a, wb, 0, 0), b, atol=1e-5)
        full = pipeline.give_back(a.copy(), b - a, wb, 1, 1, np.ones((300, 9), np.float32))
        np.testing.assert_allclose((full * wb) @ sharpen.LUMA, (b * wb) @ sharpen.LUMA, atol=1e-5)

    def test_outliers_do_not_return_as_specks(self):
        out = np.full((600, 40, 3), 0.1, np.float32)
        noise = np.random.default_rng(3).normal(0, 0.01, out.shape).astype(np.float32)
        noise[500, 20] = 0.4
        got = pipeline.give_back(out.copy(), noise, np.ones(3), 0.7, 1, None, lambda lum: np.full_like(lum, 0.0061)) - out
        self.assertLess(np.abs(got).max(), 0.3 * 2.5 * 0.0061 + 1e-5)
        self.assertAlmostEqual(got.std() / (0.3 * noise[:500] @ sharpen.LUMA).std(), 1, delta=0.05)

    def test_highlights_lose_the_drift_but_not_gain_noise(self):
        rng = np.random.default_rng(4)
        true = np.full((900, 200, 3), 0.5, np.float32)
        true[200:600] = 0.88
        true[600:] = 1
        clean = true * np.array([1, 0.97, 1.02], np.float32)  # the drift of a model
        noisy = np.minimum(true + rng.normal(0, 0.02, true.shape).astype(np.float32), 1)
        noisy[600:] = 1
        got = pipeline.keep_highlights(clean.copy(), noisy)
        np.testing.assert_array_equal(got[:150], clean[:150])
        self.assertLess(np.abs(got[250:550].mean((0, 1)) - 0.88).max(), 0.004)
        self.assertLess(got[250:550].std((0, 1)).max(), 0.004)
        np.testing.assert_allclose(got[650:], 1, atol=1e-6)

    def test_grey_beside_white_stays_grey(self):
        rng = np.random.default_rng(5)
        true = np.full((600, 700, 3), 0.4, np.float32)
        true[:, :350] = 1
        true[:, 350:370] = np.linspace(1, 0.4, 20, dtype=np.float32)[:, None]
        true[:, 500:520] = 0.02
        noisy = np.minimum(true + rng.normal(0, 0.02, true.shape).astype(np.float32), 1)
        noisy[:, :350] = 1
        clean = true.copy()
        clean[..., 0] *= 1.2  # turns pink
        got = pipeline.keep_highlights(clean.copy(), noisy)
        grey = got[50:-50, 380:470]
        self.assertLess(abs(grey[..., 0].mean() - 0.4), 0.004)
        self.assertLess(grey.std((0, 1)).max(), 0.004)
        np.testing.assert_allclose(got[50:-50, 505:515], clean[50:-50, 505:515], atol=1e-3)  # shadows are left alone

    def test_settings_are_checked(self):
        s = pipeline.Settings.of({"luma": 900, "threads": 999, "fremd": 1})
        self.assertEqual((s.luma, s.threads), (100, os.cpu_count()))
        with self.assertRaises(ValueError):
            pipeline.Settings.of({"model": "../x"})


class Tiles(unittest.TestCase):
    def test_weights_sum_to_one(self):
        for size in (100, 512, 513, 960, 3011):
            st = engines._starts(size, 512, 448)
            total = np.zeros(max(size, 512))
            for s, w in zip(st, engines._weights(st, 512, size)):
                total[s : s + 512] += w
            np.testing.assert_allclose(total, 1, atol=1e-5)

    def test_turn_matches_upright(self):
        a = np.zeros((40, 60), np.uint8)
        a[4, 50] = 1
        for flip in (0, 3, 5, 6):
            y, x = np.argwhere(render.upright(a, flip))[0]
            h, w = render.upright(a, flip).shape
            u, v = server.turn((x + 0.5) / w, (y + 0.5) / h, flip)
            self.assertAlmostEqual(u * 60, 50.5)
            self.assertAlmostEqual(v * 40, 4.5)


class Drift(unittest.TestCase):
    def test_tinted_shadows_beside_a_bright_area(self):
        rng = np.random.default_rng(3)
        true = np.full((1024, 1024), 0.002, np.float32)
        true[:, 600:] = 0.4
        raw = true + rng.normal(0, 0.005, true.shape).astype(np.float32)
        for tint in (0.004, -0.0015):
            v = [true + np.where(true < 0.1, tint, 0).astype(np.float32), true, true]
            q = np.s_[::2, ::2]
            got = v[0] + engines._Drift(v)([(raw[q], v[0][q], q)])
            self.assertLess(np.abs(got - true)[:, :600].max(), 4e-4)  # right up to the edge
            self.assertLess(np.abs(got - true)[:, 600:].max(), 4e-4)

    def test_dark_thing_before_a_window(self):
        """Nearly the whole tile glares, and the network tints what little is dark. The steps in
        between hold hardly any samples: left out, they stood there as a glowing orange line."""
        y, x = np.mgrid[:512, :512]
        far = np.hypot(y - 256, x - 256)
        true = np.interp(far, [0, 14, 40, 60], [0.05, 0.10, 0.60, 0.80]).astype(np.float32)
        tint = np.interp(true, [0.05, 0.8], [1, 0])[None] * np.array([0.09, -0.09, -0.06])[:, None, None]
        v = list((true + tint).astype(np.float32))
        drift = engines._Drift(v)
        for c in range(3):
            at = [(true[i::2, j::2], v[c][i::2, j::2], np.s_[i::2, j::2]) for _, i, j in engines.SITES[c]]
            off = np.abs(v[c] + drift(at) - true)
            self.assertLess(off[far < 30].max(), 0.03)


class Sharpen(unittest.TestCase):
    """A slanted edge and flat noise, blurred by a known lens."""

    def frame(self, sigma, noise=1e-5):
        h, w = 1200, 1200
        y, x = np.mgrid[:h, :w]
        img = np.zeros((h, w), np.float32)
        at = np.linspace(-8, 8, 1601)
        edge = [math.erf(v / (sigma * 2**0.5)) for v in at]
        for off in range(-1000, 1300, 60):
            d = x - off - 0.03 * y
            img += np.interp(d, at, edge) * (1 if off // 60 % 2 else -1) * 0.1
        img = img - img.mean() + 0.3
        img += np.random.default_rng(4).normal(0, noise**0.5, img.shape)
        rgb = np.repeat(img[..., None], 3, 2).astype(np.float32)
        return SimpleNamespace(
            shape=(h, w), wb=np.ones(3), a=np.zeros(3), b=np.full(3, noise), blur=None, demosaic=lambda b: rgb
        )

    def test_measures_the_blur(self):
        for sigma in (0.6, 0.9):
            centre, corner, n = sharpen.measure(self.frame(sigma))
            self.assertGreater(n, 1000)
            self.assertAlmostEqual(centre, sigma, delta=0.08)
            self.assertLessEqual(corner - centre, 0.5)

    def test_steeper_edges_without_halos_or_noise(self):
        f = self.frame(0.9)
        rgb = f.demosaic(True)
        # the profile of one edge, averaged along it: the noise of single rows is no halo
        y = np.arange(100, 1100)[:, None]
        x = np.round(560 + 0.03 * y).astype(int) + np.arange(-12, 13)
        a = rgb[y, x, 1].mean(0)
        size, last = a.max() - a.min(), 1
        for level, halo in (("soft", 0.03), ("standard", 0.045), ("strong", 0.06), ("hard", 0.09)):
            out = rgb.copy()
            sharpen.apply(f, out, (0, 0, 1200, 1200), level, "gain")
            b = out[y, x, 1].mean(0)
            steeper = np.abs(np.diff(b)).max() / np.abs(np.diff(a)).max()
            self.assertGreater(steeper, last + 0.03, level)
            last = steeper
            self.assertLess(max(b.max() - a.max(), a.min() - b.min()), halo * size, level)
        flat = np.full((512, 512, 3), 0.3, np.float32)
        flat += np.random.default_rng(5).normal(0, 0.03 * 1e-5**0.5, flat.shape).astype(np.float32)
        out = flat.copy()
        sharpen.apply(f, out, (0, 0, 512, 512), "hard", "gain")
        self.assertLess(out.std(), 1.05 * flat.std())

    def test_noise_returns_to_texture_only(self):
        f = self.frame(0.8, 1e-4)
        k, noise = sharpen.noise_of(f)
        lum = np.full((600, 600), 0.2, np.float32)
        weight = np.zeros((600, 600), np.float32)
        weight[:, 100:110] = 1  # an edge
        weight[300:500, 300:500] = 1  # texture
        weight[500:, :300], lum[500:, :300] = 1, 0.001  # texture lost in the dark
        out = sharpen._areas(weight, lum, noise, 0.5)
        self.assertLess(out[:480, :250].max(), 1e-6)
        self.assertLess(out[510:, :290].max(), 1e-6)
        self.assertAlmostEqual(float(out[400, 400]), 0.5, places=4)
        self.assertEqual(np.abs(np.diff(out[320:480, 400])).max(), 0)  # across strips


class Runtime(unittest.TestCase):
    def test_nothing_is_reported(self):
        self.assertEqual(os.environ.get("ORT_DISABLE_TELEMETRY"), "1")

    def test_session_on_fewer_cores(self):
        # as in a container that is tied to some cores
        with mock.patch.object(engines.ort, "InferenceSession") as made, mock.patch.object(
            engines.models, "weights", return_value=b""
        ), mock.patch.object(engines.devices, "ov", None), mock.patch.object(engines.native, "cores", return_value=2), mock.patch("os.cpu_count", return_value=8):
            engines._sessions.clear()
            try:
                engines.session("okeinla", "bayer")
                self.assertEqual(made.call_args[0][1].intra_op_num_threads, 2)
            finally:
                engines.release()


class Devices(unittest.TestCase):
    """A device that fails, lies or breaks off later: the CPU finishes the work."""

    def session(self, run, device="npu", full=None):
        s = devices.Session.__new__(devices.Session)
        s.weights, s.device, s.threads, s.problem, s._made, s._name = b"", device, 0, "", {}, "input"
        s.made = []

        def make(device, shape, precise=False):
            s.made.append(device + " f32" * precise)
            return (lambda x: x * 2) if device == "cpu" else full if precise else run

        s._make = make
        return s

    def setUp(self):
        self.x = np.random.default_rng(1).random((1, 4, 8, 8), np.float32)

    def test_a_good_device_is_kept(self):
        s = self.session(lambda x: x * 2.0005)
        for _ in range(3):
            np.testing.assert_allclose(s.run(None, {"input": self.x})[0], self.x * 2, rtol=1e-3)
        self.assertEqual((s.device, s.problem, s.made), ("npu", "", ["cpu", "npu"]))

    def test_a_bad_one_is_replaced(self):
        def broken(x):
            raise RuntimeError("Exception from src/a.cpp:1:\nZE_RESULT_ERROR_DEVICE_LOST")

        for npu, why in ((broken, "DEVICE_LOST"), (lambda x: x * 2.2, "weicht"), (lambda x: x * np.nan, "weicht")):
            s = self.session(npu)
            for _ in range(2):
                np.testing.assert_array_equal(s.run(None, {"input": self.x})[0], self.x * 2)
            self.assertEqual(s.device, "cpu")
            self.assertIn(why, s.problem)
            self.assertEqual(devices.doing, "")

    def test_rounding_on_an_even_tile_is_no_fault(self):
        """The network adds a large offset; on an even tile its rounding outweighs what is left."""
        x = np.random.default_rng(1).normal(0.2, 0.003, (1, 4, 256, 256)).astype(np.float32)
        rounding = np.random.default_rng(2).normal(0, 0.001, x.shape).astype(np.float32)
        self.assertGreater(rounding.std() / (x * 2).std(), 0.1)
        s = self.session(lambda x: x * 2 + rounding)
        s.run(None, {"input": x})
        self.assertEqual((s.device, s.problem), ("npu", ""))

    def test_graphics_get_a_second_chance_in_full_precision(self):
        for full, device in ((lambda x: x * 2, "gpu"), (lambda x: x * 2.2, "cpu")):
            s = self.session(lambda x: x * 2.2, "gpu", full)
            np.testing.assert_allclose(s.run(None, {"input": self.x})[0], self.x * 2)
            self.assertEqual(s.device, device)
            self.assertEqual(s.made[:3], ["cpu", "gpu", "gpu f32"])

    def test_breaking_off_later(self):
        count = iter(range(9))
        s = self.session(lambda x: x * 2 if next(count) < 2 else x * np.nan)
        for _ in range(4):
            np.testing.assert_array_equal(s.run(None, {"input": self.x})[0], self.x * 2)
        self.assertEqual(s.device, "cpu")

    def test_without_openvino_only_the_cpu(self):
        with mock.patch.object(devices, "ov", None):
            self.assertEqual([d["id"] for d in devices.available()], ["cpu"])
        with self.assertRaises(ValueError):
            pipeline.Settings.of({"device": "toaster"})


class Server(unittest.TestCase):
    def test_names_from_the_internet_are_refused(self):
        with mock.patch.dict(os.environ, {"KLARRAW_HOSTS": "raw.example.com"}):
            for name in ("192.168.1.20", "fd00::1", "tower", "tower.local", "raw.example.com"):
                self.assertTrue(server.known_host(name), name)
            for name in ("evil.example.com", "192.168.1.20.example.com", "local.example.com"):
                self.assertFalse(server.known_host(name), name)

    def test_only_mounted_folders(self):
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.dict(os.environ, {"KLARRAW_ROOTS": os.pathsep.join([t, t + "/fehlt"])}):
                self.assertEqual(len(server.roots()), 1)
                self.assertRaises(server.Refused, server.allowed, "/etc")
            with mock.patch.dict(os.environ, {"KLARRAW_ROOTS": t + "/fehlt"}):
                self.assertRaises(server.Refused, server.roots)


class Lens(unittest.TestCase):
    SONY = {
        "DistortionCorrParams": "16 0 0 4 11 23 40 59 83 111 146 187 234 288 349 419 500",
        "VignettingCorrParams": "16 0 384 832 1376 1952 2592 3232 3904 4576 5248 5920 6464 7232 8384 10176 12096",
        "ChromaticAberrationCorrParams": "32 " + "-640 " * 16 + "1792 " * 16,
        "VignettingCorrection": 0,
    }
    FUJI = {
        "GeometricDistortionParams": "327 0 .1 .2 .3 .4 .5 .6 .7 .8 .9 1 0 -.3 -.6 -1 -1.6 -2.2 -2.9 -3.6 -4.2 -4.7 -4.9",
        "VignettingParams": "327 0 .1 .2 .3 .4 .5 .6 .7 .8 .9 1 100 99 98 97 95 93 91 88 80 70 60",
        "ChromaticAberrationParams": "360 .1 .2 .3 .4 .5 .6 .7 .8 .9 1 " + "0.0001 " * 10 + "0.0002 " * 10,
    }

    def test_reads_both_makers(self):
        s, f = lens.read(self.SONY, (800, 1200)), lens.read(self.FUJI, (800, 1200))
        self.assertGreater(s.gain[-1], 2.5)
        self.assertAlmostEqual(f.gain[-1], 1 / 0.6, delta=0.05)
        part = lens.read({**self.SONY, "VignettingCorrection": 2}, (800, 1200))
        self.assertAlmostEqual(math.log(part.gain[-1]) / math.log(s.gain[-1]), 0.7, places=2)
        self.assertLess(s.warp[0, 300], s.warp[1, 300])
        self.assertLess(s.warp[1, 300], s.warp[2, 300])
        # half of what the camera describes: the models do the rest
        self.assertAlmostEqual(s.warp[0, 300] / s.warp[1, 300] - 1, -640 / 2**21 / 2, delta=1e-6)
        self.assertAlmostEqual(f.warp[0, 300] / f.warp[1, 300] - 1, 0.0001 / 2, delta=1e-6)

    def test_leaves_everything_else_alone(self):
        for tags in ({}, {"DistortionCorrParams": "0 0 0"}, {**self.SONY, "VignettingCorrParams": "16 x"},
                     {**self.SONY, "DistortionCorrParams": "16" + " 30000" * 16},
                     {**self.FUJI, "VignettingParams": "1 2 3"}):  # fmt: skip
            self.assertIsNone(lens.read(tags, (800, 1200)))

    def test_moves_points_where_they_belong(self):
        fix = lens.read(self.SONY, (800, 1200))
        y, x = np.mgrid[:800, :1200].astype(np.float32)
        img = np.repeat((0.2 + 0.1 * np.sin(x / 9) * np.cos(y / 11))[..., None], 3, 2)
        out = fix.apply(img, (0, 0), (0, 0, 800, 1200))
        for v, u in ((400, 600), (100, 100), (700, 1100), (30, 900)):
            r = math.hypot(v - 399.5, u - 599.5) / math.hypot(400, 600)
            s, g = np.interp(r, lens.RADIUS, fix.warp[1]), np.interp(r, lens.RADIUS, fix.gain)
            sy, sx = 399.5 + (v - 399.5) * s, 599.5 + (u - 599.5) * s
            self.assertAlmostEqual(out[v, u, 1], g * (0.2 + 0.1 * math.sin(sx / 9) * math.cos(sy / 11)), delta=0.004)
        view = (430, 700, 300, 420)
        a, b, h, w = fix.source(view)
        part = fix.apply(img[a : a + h, b : b + w], (a, b), view)
        np.testing.assert_allclose(part, out[430:730, 700:1120], atol=1e-5)

    def test_no_false_colour_or_black_line_at_blown_lights(self):
        fix = lens.read({**self.SONY, "VignettingCorrParams": "16" + " 0" * 16}, (800, 1200))
        fix.warp[0], fix.warp[2] = fix.warp[1] * 0.997, fix.warp[1] * 0.997
        img = np.full((800, 1200, 3), 0.01, np.float32)
        img[60:120, 80:160] = 1  # a clipped light without any fringe
        out = fix.apply(img, (0, 0), (0, 0, 800, 1200))
        self.assertLess(np.abs(out - out[..., 1:2]).max(), 1e-3)
        far = img * 0.5  # the same, not clipped: the data are believed
        out = fix.apply(far, (0, 0), (0, 0, 800, 1200))
        self.assertGreater(np.abs(out - out[..., 1:2]).max(), 0.02)

    def test_white_stays_white_and_order_is_kept(self):
        fix = lens.read(self.SONY, (800, 1200))
        last = 0
        for level in (0.1, 0.3, 0.6, 0.9, 1.0):
            out = fix.apply(np.full((800, 1200, 3), level, np.float32), (0, 0), (0, 0, 800, 1200))
            self.assertLessEqual(out.max(), 1.0001)
            self.assertGreater(out[3, 3, 1], last)
            last = out[3, 3, 1]
        np.testing.assert_allclose(out, 1, atol=1e-4)
        black = np.full((800, 1200, 3), 1e-5, np.float32)
        self.assertLess(fix.apply(black, (0, 0), (0, 0, 800, 1200), dark=1e-3).max(), 1.01e-5)


class Folders(unittest.TestCase):
    def test_list_leaves_results_out(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sub").mkdir(), (d / "KlarRaw").mkdir()
            for n in ("a.ARW", "b.srw", "c.jpg", "a-KlarRaw.dng", "x.dng", "sub/d.RAF", "KlarRaw/e.dng"):
                (d / n).write_bytes(b"")
            self.assertEqual([p.name for p in server.raws_in(d)], ["a.ARW", "b.srw", "x.dng"])
            got = [p.name for p in server.raws_in(d, True, d / "KlarRaw")]
            self.assertEqual(got, ["a.ARW", "b.srw", "x.dng", "d.RAF"])

    def test_roots_hold(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["KLARRAW_ROOTS"] = d
            try:
                self.assertEqual(server.allowed(d), Path(d).resolve())
                for bad in ("/etc", d + "/../..", "relativ"):
                    with self.assertRaises(server.Refused):
                        server.allowed(bad)
            finally:
                del os.environ["KLARRAW_ROOTS"]


if __name__ == "__main__":
    unittest.main()
