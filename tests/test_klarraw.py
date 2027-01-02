"""python -m unittest discover tests  (ohne Modelle und ohne RAW-Dateien)"""

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("KLARRAW_DATA", tempfile.mkdtemp())
from klarraw import devices, dng, engines, lens, models, native, pipeline, rawio, render, report, server, sharpen, texture, upscale, watch  # noqa: E402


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


class White(unittest.TestCase):
    """Where the sensor ends: Sony states 15360."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.sun = rng.exponential(3500, (600, 900)) + rng.normal(512, 20, (600, 900))

    def end(self, v):
        return rawio.sensor_white(np.rint(v).astype(np.uint16), 15360.0, 16383.0)

    def test_the_pile_says_where(self):
        for end in (16372, 16383, 15800):
            self.assertEqual(self.end(np.minimum(self.sun, end)), end)
        v = np.minimum(self.sun, 16372)
        v[:3, :9] = 16600  # a compressed file overshoots here and there
        self.assertEqual(self.end(v), 16372)

    def test_a_sensor_that_ends_earlier_keeps_the_stated_value(self):
        self.assertEqual(self.end(np.minimum(self.sun, 15360)), 15360)
        self.assertEqual(self.end(np.minimum(self.sun, 14900)), 15360)
        spread = np.minimum(self.sun, 15000 + np.random.default_rng(4).normal(0, 60, self.sun.shape))
        self.assertEqual(self.end(spread), 15360)

    def test_pictures_without_clipping_all_get_the_same(self):
        for k in (0.05, 0.4, 0.6):
            self.assertEqual(self.end(np.minimum(self.sun * k, 15300 - self.sun % 900)), 16383)

    def test_fuji_exposes_less_for_more_dynamic_range(self):
        for bias, held in ((-1.72, 1.07), (-0.72, 0.07), (-2.72, 2.07), ("-1.72", 1.07), (0, 0), (-9, 3)):
            self.assertAlmostEqual(rawio.held_back({"RawExposureBias": bias}), held)
        self.assertEqual(rawio.held_back({}), 0)
        self.assertEqual(rawio.held_back({"RawExposureBias": "n/a"}), 0)

    def test_the_file_makes_up_for_it(self):
        with tempfile.TemporaryDirectory() as d:
            p, jpg = Path(d) / "a.dng", render.encode(np.zeros((8, 8, 3), np.uint8))
            dng.write(p, np.zeros((300, 300, 3), np.float32), make="SONY", model="ILCE-1", xyz_cam=np.eye(3),
                      wb=np.ones(3), flip=0, preview=(jpg, 8, 8), exposure=math.log2(1.0682))  # fmt: skip
            self.assertIn((952).to_bytes(4, "little") + (10000).to_bytes(4, "little"), p.read_bytes()[:4096])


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

    def test_less_grain_in_the_dark(self):
        spread, left = 0.01, []
        for bright in (0.5, 2, 5, 20):  # over the noise
            out = np.full((300, 300, 3), bright * spread, np.float32)
            noise = np.repeat(np.random.default_rng(3).normal(0, spread, (300, 300, 1)), 3, 2).astype(np.float32)
            got = pipeline.give_back(out.copy(), noise, np.ones(3), 0.71, 1, None, lambda lum: np.full_like(lum, spread)) - out
            left.append(got.std() / noise.std())
        self.assertEqual(left, sorted(left))
        np.testing.assert_allclose(left, (0.13, 0.19, 0.27, 0.29), atol=0.02)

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
            shape=(h, w), wb=np.ones(3), a=np.zeros(3), b=np.full(3, noise), blur=None, demosaic=lambda b: rgb,
            kind="xtrans",
        )  # fmt: skip

    def test_measures_the_blur(self):
        for sigma in (0.6, 0.9):
            centre, corner, n, textured = sharpen.measure(self.frame(sigma))
            self.assertFalse(textured)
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

    def test_faint_structure_only_while_noise_is_low(self):
        usual, faint = sharpen.GATE["greycard"], sharpen.FAINT["klarraw2"]
        lo, hi = sharpen.NOISY
        self.assertEqual(sharpen._faint("greycard-best", usual, lo / 9), usual)
        for noise in (0, lo / 9, lo):
            np.testing.assert_allclose(sharpen._faint("klarraw2", usual, noise), faint)
        for noise in (hi, 9 * hi):
            self.assertEqual(sharpen._faint("klarraw2", usual, noise), usual)
        steps = [sharpen._faint("klarraw2", usual, n) for n in np.geomspace(lo, hi, 9)]
        self.assertTrue(np.all(np.diff(steps, axis=0) > 0))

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


class Texture(unittest.TestCase):
    """Natural detail behind a known lens, sampled by a Bayer sensor."""

    def frame(self, sigma=0.5, shift=(0, 0, 0, 0), noise=1e-7, size=(2000, 2400)):
        h, w = size
        rng = np.random.default_rng(6)
        fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
        f = np.hypot(fy, fx)
        s = np.fft.rfft2(rng.normal(size=size)) / np.maximum(f, 0.01) * np.sinc(fy) * np.sinc(fx)
        s = s * np.exp(-2 * (np.pi * f * sigma) ** 2)
        off = (shift[:2], (0, 0), shift[2:])
        c = [np.fft.irfft2(s * np.exp(-2j * np.pi * (fy * y + fx * x)), s=size) for y, x in off]
        k = 0.06 / c[1].std()
        cfa = np.array([[0, 1], [1, 2]])
        x = np.empty(size, np.float32)
        for i in range(2):
            for j in range(2):
                x[i::2, j::2] = 0.3 + k * c[cfa[i, j]][i::2, j::2]
        x += rng.normal(0, noise**0.5, size)
        return SimpleNamespace(x=np.clip(x, 0, 0.85), shape=size, cfa=cfa, kind="bayer", wb=np.ones(3),
                               a=np.zeros(3), b=np.full(3, noise), blur=None, shift=None)  # fmt: skip

    def test_tells_a_soft_lens_from_a_sharp_one(self):
        last = 0
        for sigma in (0.3, 0.7, 1.0):
            sig, rad = texture.softness(self.frame(sigma))
            self.assertGreater(len(sig), 100)
            self.assertAlmostEqual(float(np.median(sig)), sigma, delta=0.12)
            centre, corner, _, textured = sharpen.measure(self.frame(sigma))
            self.assertTrue(textured)
            self.assertGreater(centre, last)
            self.assertLessEqual(centre, sharpen.SOFTEST)
            last = centre

    def test_noise_is_no_texture(self):
        f = self.frame(noise=0.01)
        self.assertLess(len(texture.softness(f)[0]), 25)
        self.assertEqual(sharpen._by_texture(f)[1], 0)

    def test_little_texture_counts_together_with_the_edges(self):
        n, both = 200, []
        sig, rad = np.full(n, 0.5), np.linspace(0, 1, n)
        with mock.patch.object(sharpen, "_by_edges", return_value=(1.1, 1.35, 900)):
            for left in (200, 140, 110, 80, 50, 20):
                at = np.linspace(0, n - 1, left).astype(int)
                with mock.patch.object(texture, "softness", return_value=(sig[at], rad[at])):
                    both.append(sharpen.measure(None))
        centre = [m[0] for m in both]
        self.assertAlmostEqual(centre[0], 0.975, delta=0.05)
        self.assertEqual(both[-1], (1.1, 1.35, 900, False))
        self.assertLess(np.abs(np.diff(centre)).max(), 0.07)  # no leap from one to the other

    def test_finds_colours_out_of_line(self):
        for shift in ((-0.1, 0.5, 0.2, -0.9), (0.6, 0.0, -1.3, 0.4)):
            np.testing.assert_allclose(texture.offsets(self.frame(0.7, shift)), shift, atol=0.08)
        self.assertEqual(texture.offsets(self.frame(0.7)), texture.NOTHING)
        flat = self.frame(noise=1e-3)
        flat.x = np.random.default_rng(1).normal(0.3, 0.03, flat.shape).astype(np.float32)
        self.assertEqual(texture.offsets(flat), texture.NOTHING)
        flat.kind = "xtrans"
        self.assertEqual(texture.offsets(flat), texture.NOTHING)
        self.assertEqual(texture.softness(flat)[0].size, 0)

    def test_brings_them_back(self):
        f = SimpleNamespace(shift=(0.0, 1.0, 0.0, -1.0))
        self.assertIsNone(lens.with_shift(None, SimpleNamespace(shift=texture.NOTHING), (800, 1200)))
        fix = lens.with_shift(None, f, (800, 1200))
        self.assertAlmostEqual(fix.shift[1], lens.WHOLE)
        x = np.arange(1200, dtype=np.float32)
        img = np.stack([np.tile(0.3 + 0.2 * np.sin((x - d) / 12), (800, 1)) for d in (0.7, 0, -0.7)], 2)
        img = img.astype(np.float32)
        out = fix.apply(img, (0, 0), (0, 0, 800, 1200))
        self.assertGreater(np.abs(img - img[..., 1:2])[50:-50, 50:-50].max(), 0.01)
        self.assertLess(np.abs(out - out[..., 1:2])[50:-50, 50:-50].max(), 0.002)
        part = fix.source((300, 400, 200, 300))
        cut = img[part[0] : part[0] + part[2], part[1] : part[1] + part[3]]
        np.testing.assert_allclose(fix.apply(cut, part[:2], (300, 400, 200, 300)), out[300:500, 400:700], atol=1e-5)

    def test_leaves_what_is_out_of_focus_alone(self):
        sharp, soft = self.frame(0.7, size=(1024, 1024)).x, self.frame(3.0, size=(1024, 1024)).x
        own = np.full((8, 8), 0.7, np.float32)
        self.assertGreater(sharpen.in_focus(sharp, own).mean(), 0.97)
        self.assertLess(sharpen.in_focus(soft, own).mean(), 0.15)  # in doubt, it is in focus
        both = np.where(np.arange(1024) < 512, sharp, soft).astype(np.float32)
        t = sharpen.in_focus(both, own)
        self.assertGreater(t[:, :480].mean(), 0.97)
        self.assertLess(t[:, 560:].mean(), 0.15)
        self.assertLess(np.abs(np.diff(t, axis=0)).max(), 0.5)
        odd = sharpen.in_focus(both[:1001, :1003], own)  # sizes that are no multiple of a block
        self.assertEqual(odd.shape, (1001, 1003))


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
        s._cpu, s._cpu_lock = {}, threading.Lock()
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

    def test_together_every_tile_once_and_in_order(self):
        seen = {"npu": 0, "cpu": 0}

        def slow(name, seconds):
            def run(x):
                time.sleep(seconds)
                seen[name] += 1
                return x * 2
            return run  # fmt: skip

        s = self.session(slow("npu", 0.004), "max")
        s._cpu[self.x.shape] = slow("cpu", 0.008)
        jobs = ((i, {"input": np.full(self.x.shape, i, np.float32)}) for i in range(40))
        got = [(k, float(r[0, 0, 0, 0])) for k, r in s.stream(jobs)]
        self.assertEqual([k for k, _ in got], list(range(40)))
        self.assertEqual([v for _, v in got], [2.0 * i for i in range(40)])
        self.assertEqual(sum(seen.values()), 42)  # one each for the check
        self.assertGreater(seen["cpu"], 6)
        self.assertGreater(seen["npu"], seen["cpu"])

    def test_the_cpu_keeps_out_while_it_finishes_a_picture(self):
        s = self.session(lambda x: x * 2, "max")
        count = []
        s._cpu[self.x.shape] = lambda x: count.append(1) or x * 2
        with devices.engaged():
            self.assertEqual(len(list(s.stream((i, {"input": self.x}) for i in range(20)))), 20)
        self.assertEqual(len(count), 1)

    def test_a_stream_survives_a_failing_device_and_ends_on_an_error(self):
        for device in ("npu", "max"):
            calls = iter(range(99))
            s = self.session(lambda x: x * 2 if next(calls) < 5 else x * np.nan, device)
            # slow enough to leave the device the tiles on which it fails
            s._cpu[self.x.shape] = lambda x: time.sleep(0.01) or x * 2
            for _, r in s.stream((i, {"input": self.x}) for i in range(20)):
                np.testing.assert_array_equal(r, self.x * 2)
            self.assertEqual(s.device, "cpu")
            self.assertIn("NPU ging nicht", s.problem)

            def jobs():
                yield from ((i, {"input": self.x}) for i in range(7))
                raise engines.Stopped

            before = threading.active_count()
            with self.assertRaises(engines.Stopped):
                list(self.session(lambda x: x * 2, device).stream(jobs()))
            self.assertEqual(threading.active_count(), before)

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


class Watching(unittest.TestCase):
    """What counts as new in a watched folder."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.clock, self.written = 1000.0, 0
        m = mock.patch.object(watch.time, "monotonic", lambda: self.clock)
        m.start()
        self.addCleanup(m.stop)
        self.put("Fotos_1/alt.ARW")
        self.book = watch.Ledger(self.d, None, server.new_raw)
        self.book.baseline()

    def put(self, name, data=b"x"):
        p = self.d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        # Windows' clock is too coarse to tell two quick writes apart
        self.written += 1
        os.utime(p, (1.7e9 + self.written,) * 2)
        return p

    def look(self):
        """A look, and what is ready a good minute after the last one."""
        self.clock += 61
        self.book.look()
        return [p.relative_to(self.d).as_posix() for p in self.book.ready()]

    def test_only_new_and_complete_pictures(self):
        self.put("Fotos_2/a.ARW")
        self.put("Fotos_2/tief/b.RAF")
        for n in ("Fotos_2/a.jpg", "Fotos_2/KlarRaw/x.dng", "Fotos_2/y-KlarRaw.dng", ".Trash/c.ARW"):
            self.put(n)
        self.put("Fotos_2/leer.ARW", b"")
        self.assertEqual(self.look(), [])  # seen for the first time: may still be growing
        self.put("Fotos_2/a.ARW", b"xy")
        self.assertEqual(self.look(), ["Fotos_2/tief/b.RAF"])
        self.assertEqual(self.look(), ["Fotos_2/a.ARW", "Fotos_2/tief/b.RAF"])
        for p in self.book.ready():
            self.book.done(p, "fertig")
        self.assertEqual(self.look(), [])
        again = watch.Ledger(self.d, None, server.new_raw, json.loads(json.dumps(self.book.known)))
        again.look()
        self.assertNotIn("Fotos_2/a.ARW", again.pending)  # after a restart

    def test_a_picture_in_the_middle_of_being_copied(self):
        self.look()
        self.assertIsNone(self.book.due())
        p = self.put("Fotos_2/a.ARW", b"x" * 9000)
        self.book.look()
        self.assertEqual(self.book.due(), 60)
        for n in range(5):  # growing, for minutes
            self.clock += 59
            self.put("Fotos_2/a.ARW", b"x" * (9001 + n))
            self.assertEqual(self.book.ready(), [])
        self.clock += 61
        self.assertEqual(self.book.ready(), [p])
        self.book.done(p, "fertig")
        # Windows reserves the whole size first; then the copy stops half way
        q = self.put("Fotos_2/b.ARW", b"x" * 5000 + b"\0" * 5000)
        self.book.look()
        self.clock += 61
        self.assertEqual(self.book.ready(), [])
        self.assertGreater(self.book.due(), 800)
        self.put("Fotos_2/b.ARW", b"x" * 10000)
        self.assertEqual(self.book.ready(), [])
        self.clock += 61
        self.assertEqual(self.book.ready(), [q])
        q.unlink()
        self.assertEqual(self.book.ready(), [])

    def test_renaming_and_a_drive_that_was_away(self):
        (self.d / "Fotos_1").rename(self.d / "Fotos_1 Urlaub")
        self.assertEqual((self.look(), self.look()), ([], []))
        self.assertEqual(list(self.book.known), ["Fotos_1 Urlaub/alt.ARW"])
        self.d.rename(str(self.d) + "x")
        self.d.mkdir()
        self.assertEqual(self.look(), [])
        self.d.rmdir()
        with self.assertRaises(OSError):
            self.book.look()
        Path(str(self.d) + "x").rename(self.d)
        self.assertEqual((self.look(), self.look()), ([], []))

    def test_a_copy_is_new_and_a_failure_is_tried_again_once_the_file_changes(self):
        p = self.put("Fotos_2/alt.ARW")
        os.utime(p, ns=((self.d / "Fotos_1/alt.ARW").stat().st_mtime_ns,) * 2)
        self.look()
        self.assertEqual(self.look(), ["Fotos_2/alt.ARW"])
        self.book.done(p, watch.FAILED)
        self.assertEqual((self.look(), self.look()), ([], []))
        self.put("Fotos_2/alt.ARW", b"ganz")
        self.look()
        self.assertEqual(self.look(), ["Fotos_2/alt.ARW"])


class Running(unittest.TestCase):
    """Batch and watch, with a stand-in for the computation."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.log = []

        def begin(path, settings, progress, stop):
            self.log.append(("begin", path.name))
            time.sleep(0.02)
            if "kaputt" in path.name:
                raise rawio.Unsupported("kaputt")
            if "voll" in path.name:
                raise OSError("Platte voll")
            return SimpleNamespace(clean=np.zeros((4, 4, 3)))

        def finish(begun, path, dst, settings, stop):
            time.sleep(0.05)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(settings.device.encode())
            self.log.append(("finish", path.name))
            return {"problem": "", "warning": None, "seconds": 0.1}

        for m in (mock.patch.object(pipeline, "begin", begin), mock.patch.object(pipeline, "finish", finish),
                  mock.patch.object(server, "ready_to_go", lambda *a: None)):  # fmt: skip
            m.start()
            self.addCleanup(m.stop)

    def jobs(self, *names):
        for n in names:
            self.items.append({"state": "wartet"})
            yield self.d / n, self.d / "o" / (Path(n).stem + "-KlarRaw.dng"), self.items[-1]

    def test_overlapping_only_at_full_power(self):
        for device in ("npu", "max"):
            self.items, self.log[:] = [], []
            st = pipeline.Settings.of({"device": device})
            server.carry_out(self.jobs("a.ARW", "kaputt.ARW", "b.ARW", "c.ARW"), st, lambda: False, "replace")
            self.assertEqual([i["state"] for i in self.items], ["fertig", "Fehler", "fertig", "fertig"])
            self.assertEqual([n for what, n in self.log if what == "finish"], ["a.ARW", "b.ARW", "c.ARW"])
            early = self.log.index(("begin", "c.ARW")) < self.log.index(("finish", "b.ARW"))
            self.assertEqual(early, device == "max")

    def test_two_pictures_of_one_name_do_not_overwrite_each_other(self):
        self.items = []
        server.carry_out(self.jobs("a.ARW", "a.RAF"), pipeline.Settings(device="max"), lambda: False, "replace")
        self.assertEqual(sorted(p.name for p in (self.d / "o").iterdir()), ["a-KlarRaw-2.dng", "a-KlarRaw.dng", "erfolgreich.txt"])

    def reports(self, folder="o"):
        return {p.name: p.read_text("utf-8-sig") for p in (self.d / folder).glob("*.txt")}

    def test_a_text_file_says_how_it_went(self):
        def go(*names, stop=lambda: False, existing="replace"):
            self.items = []
            server.carry_out(self.jobs(*names), pipeline.Settings(), stop, existing)
            r = self.reports()
            self.assertEqual(len(r), 1, r)
            return r.popitem()

        name, text = go("kaputt.ARW")
        self.assertEqual(name, "Fehler.txt")
        self.assertIn("| Fehler | kaputt.ARW | kaputt", text)
        # the error stays until the picture has worked
        for _ in range(2):
            name, text = go("a b.ARW", "ü.RAF")
            self.assertEqual(name, "Teils mit Fehlern.txt")
            self.assertIn("2 von 3 Bildern in Ordnung", text)
            self.assertEqual(text.count("ü.RAF"), 1)
        with mock.patch.object(pipeline, "begin", lambda *a: SimpleNamespace(clean=np.zeros((4, 4, 3)))):
            name, text = go("kaputt.ARW")
        self.assertEqual(name, "erfolgreich.txt")
        self.assertIn("3 von 3 Bildern in Ordnung", text)
        # a second run that finds everything done leaves the details alone
        self.assertEqual(go("a b.ARW", existing="skip")[1].count("fertig"), 3)
        name, text = go("neu.ARW", stop=lambda: True)
        self.assertEqual(name, "Teils mit Fehlern.txt")
        self.assertIn("| abgebrochen | neu.ARW", text)

    def test_the_text_file_gives_each_picture_its_own_time(self):
        def go(**ended):
            report.write(self.d, {f"{n}.ARW": {"state": "fertig", "ended": t} for n, t in ended.items()})
            lines = (self.d / "erfolgreich.txt").read_text("utf-8-sig").splitlines()[4:]
            return [(x[11:16], x.split(" | ")[2]) for x in lines]

        t = time.mktime((2026, 12, 31, 23, 58, 0, 0, 0, -1))
        go(b=t, a=t + 60, c=t + 60)
        # the new year comes after the old one, a picture done again moves to the end
        self.assertEqual(go(d=t + 180, b=t + 240),
                         [("23:59", "a.ARW"), ("23:59", "c.ARW"), ("00:01", "d.ARW"), ("00:02", "b.ARW")])  # fmt: skip

    def test_a_text_file_of_someone_else_is_left_alone(self):
        (self.d / "o").mkdir()
        (self.d / "o/erfolgreich.txt").write_text("Meine Notizen")
        self.items = []
        server.carry_out(self.jobs("a.ARW"), pipeline.Settings(), lambda: False)
        self.assertEqual(self.items[0]["state"], "fertig")
        self.assertEqual(self.reports(), {"erfolgreich.txt": "Meine Notizen"})

    def test_watch_from_copy_to_result(self):
        (self.d / "Fotos_1").mkdir()
        (self.d / "Fotos_1/alt.ARW").write_bytes(b"x")
        w = server.Watch()
        m = mock.patch.object(watch, "QUIET", 0.05)
        m.start()
        self.addCleanup(m.stop)

        def until(what):
            end = time.time() + 5
            while not what():
                self.assertLess(time.time(), end, w.state)
                time.sleep(0.02)

        with mock.patch.object(server, "WATCH", w):
            server.api_watch({"on": True, "folder": str(self.d), "device": "npu", "settings": {"device": "cpu"}})
            (self.d / "Fotos_2").mkdir()
            (self.d / "Fotos_2/neu.ARW").write_bytes(b"x")
            (self.d / "Fotos_2/voll.ARW").write_bytes(b"x")
            server.api_look({})
            result = self.d.resolve() / "Fotos_2/KlarRaw/neu-KlarRaw.dng"
            until(lambda: result.exists() and len(w.state["items"]) == 2 and not w.state["running"])
            self.assertEqual(result.read_bytes(), b"npu")
            until(lambda: "Teils mit Fehlern.txt" in self.reports("Fotos_2/KlarRaw"))
            self.assertFalse((self.d / "Fotos_1/KlarRaw").exists())
            # a full drive is no reason to give the picture up, nor to try it over and over
            time.sleep(0.5)
            self.assertNotIn("Fotos_2/voll.ARW", w.ledger.known)
            self.assertLess(self.log.count(("begin", "voll.ARW")), 3)
            server.api_watch({"on": True, "folder": str(self.d), "device": "cpu", "existing": True, "settings": {}})
            until(lambda: (self.d / "Fotos_1/KlarRaw/alt-KlarRaw.dng").exists())
            server.api_watch({"on": False})
            until(lambda: not w.state["running"])
            (self.d / "Fotos_2/spaeter.ARW").write_bytes(b"x")
            server.api_look({})
            time.sleep(0.3)
            self.assertFalse((self.d / "Fotos_2/KlarRaw/spaeter-KlarRaw.dng").exists())
            saved = watch.read(w.file())
            self.assertEqual((saved["on"], len(saved["known"])), (False, 2))
            with self.assertRaises(server.Refused):
                server.api_watch({"on": True, "folder": str(self.d / "Fotos_2"), "out": str(self.d)})



class Fringes(unittest.TestCase):
    """KlarRaw 2: red and blue are laid onto green as the denoised picture shows them."""

    def setUp(self):
        rng = np.random.default_rng(5)
        h, w = 1500, 2000
        base = sharpen.native.smooth(rng.normal(0, 1, (h, w)).astype(np.float32), 1.3)
        self.grey = np.clip(0.25 + 0.35 * base, 0.02, 0.8).astype(np.float32)
        self.true = (0.4, -0.3, 1.1, 0.5), (-0.2, 0.6, -0.9, -0.4)
        half = np.hypot(h, w) / 2
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        y, x = (yy - h / 2) / half, (xx - w / 2) / half
        r2 = y * y + x * x
        self.picture = np.repeat(self.grey[..., None], 3, 2)
        gy, gx = np.gradient(self.grey)
        for c, (sy, sx, k, m) in zip((0, 2), self.true):  # moved outwards by so much, to first order
            dy, dx = sy + y * (k + m * r2), sx + x * (k + m * r2)
            self.picture[..., c] = self.grey - dy * gy - dx * gx
        self.frame = SimpleNamespace(shape=(h, w), kind="bayer", a=np.full(3, 1e-6), b=np.full(3, 1e-8))

    def test_found_and_taken_back(self):
        found = texture.fringes(self.frame, self.picture)
        for got, (sy, sx, k, m) in zip(found, self.true):
            self.assertLess(np.hypot(got[0] - sy, got[1] - sx), 0.12)
            self.assertAlmostEqual(0.7 * (got[2] + got[3] * 0.49), 0.7 * (k + m * 0.49), delta=0.2)
        apart = lens.fringes(None, found, self.frame.shape)
        good = sharpen.native.align(self.picture, (0, 0), self.frame.shape, *apart, None, np.ones(3))
        np.testing.assert_array_equal(good[..., 1], self.picture[..., 1])
        # a part of the picture comes out the same
        part = sharpen.native.align(self.picture[300:700, 1100:1600], (300, 1100), self.frame.shape, *apart, None, np.ones(3))
        np.testing.assert_allclose(part[20:-20, 20:-20], good[320:680, 1120:1580], atol=5e-4)
        off = [np.abs(v[30:-30, 30:-30, 0] - v[30:-30, 30:-30, 1]).mean() for v in (self.picture, good)]
        self.assertLess(off[1], 0.45 * off[0])

    def test_nothing_known_nothing_done(self):
        flat = np.full((1500, 2000, 3), 0.3, np.float32)
        self.assertEqual(texture.fringes(self.frame, flat), (None, None))
        self.assertIsNone(lens.fringes(None, (None, None), (1500, 2000)))
        self.assertIsNone(lens.plain(None))

    def test_the_cameras_data_stand_in(self):
        warp = np.ones((3, 513))
        warp[0] += 0.0005 * lens.FRINGE
        fix = lens.Lens(warp, np.ones(513), (1500, 2000))
        tilt, shift = lens.fringes(fix, (None, (0.0, 0.0, 0.0, 0.0, 0.9)), (1500, 2000))
        np.testing.assert_allclose(tilt[0], 0.0005 * lens.KEPT, rtol=1e-6)
        self.assertFalse(tilt[1].any() or shift.any())
        self.assertIsNone(lens.plain(fix))  # nothing but colour in it
        bent = lens.Lens(1.01 * warp, np.ones(513), (1500, 2000))
        np.testing.assert_array_equal(lens.plain(bent).warp, 1.01 * np.ones((3, 513)))

    def test_no_fringe_comes_back_with_the_sharpening(self):
        rng = np.random.default_rng(6)
        f = SimpleNamespace(**vars(self.frame), wb=np.ones(3), kind_=0, iso=100, crop=(0, 0, 1500, 2000), lens=None, fringes={},
                            shift=(0.0,) * 4, blur=(0.8, 0.9, 9, True), x=self.picture[..., 1])  # fmt: skip
        f.demosaic = lambda _: self.picture + rng.normal(0, 1e-4, self.picture.shape).astype(np.float32)
        st = pipeline.Settings.of({"model": "klarraw2", "sharpen": "standard"})
        got = pipeline.develop(f, st, clean=self.picture.copy())[0]
        off = [np.abs(v[30:-30, 30:-30, 0] - v[30:-30, 30:-30, 1]).mean() / v[..., 1].std() for v in (self.picture, got)]
        self.assertLess(off[1], 0.45 * off[0])

    def test_a_network_without_fringes_gets_none_from_the_raw_data(self):
        """Its preview showed fringes that the finished picture did not have."""
        warp = np.ones((3, 513))
        warp[0], warp[2] = 1.0006, 0.9994
        f = SimpleNamespace(**vars(self.frame), wb=np.ones(3), iso=100, crop=(0, 0, 1500, 2000), fringes={},
                            lens=lens.Lens(warp, np.ones(513), (1500, 2000)))  # fmt: skip
        found = lambda _, clean=None: ((0, 0, 2, 0, 1),) * 2 if clean is None else (None, None)
        told = {}

        def denoise(frame, settings, region, progress, stop, clean, apart):
            told[settings.model, "part" if region else "whole"] = apart
            return self.picture, settings.model, 0

        with mock.patch.multiple(pipeline, denoise=denoise, darkest=lambda _: 0), mock.patch.object(pipeline.texture, "fringes", found):
            for model in ("klarraw2", "klarraw3"):
                st = pipeline.Settings.of({"model": model})
                pipeline.develop(f, st, (0, 0, 300, 400))
                pipeline.develop(f, st, clean=self.picture)
        self.assertIsNotNone(told["klarraw2", "part"])
        self.assertIsNotNone(told["klarraw2", "whole"])
        self.assertIsNone(told["klarraw3", "part"])
        self.assertIsNone(told["klarraw3", "whole"])


class Register(unittest.TestCase):
    """What a network leaves of lateral fringes, different from place to place."""

    WB = np.float32([2.0, 1.0, 1.6])

    def feathers(self, shift=0.0, h=600, w=800):
        """Fine detail of one colour; red lies `shift` pixels to the right on the left half, and to
        the left on the right half, blue the other way."""
        rng = np.random.default_rng(8)
        x = np.fft.fftfreq(w)
        fine = native.smooth(rng.normal(0, 1, (h, w)).astype(np.float32), 1.5)
        fine = 0.35 + 0.1 * fine / fine.std()

        def moved(by):
            return np.real(np.fft.ifft(np.fft.fft(fine, axis=1) * np.exp(-2j * np.pi * x * by), axis=1))

        left = np.arange(w) < w // 2
        red, blue = (np.where(left, moved(s), moved(-s)) for s in (shift, -shift))
        return (np.stack([0.9 * red, fine, 1.1 * blue], 2) / self.WB).astype(np.float32)

    def test_red_and_blue_go_back_on_either_side(self):
        true, img = self.feathers(), self.feathers(0.6)
        got = native.register(img, 3 * self.WB)  # only the ratio counts
        np.testing.assert_array_equal(got[..., 1], img[..., 1])
        for part in (np.s_[60:-60, 60:340], np.s_[60:-60, 460:740]):
            before, after = (np.abs(v - true)[part][:, :, ::2].mean() for v in (img, got))
            self.assertLess(after, 0.15 * before)

    def test_without_a_shift_nothing_moves(self):
        img = self.feathers()
        np.testing.assert_allclose(native.register(img, self.WB), img, atol=1e-3)
        rng = np.random.default_rng(9)  # every colour a pattern of its own: a fabric
        cloth = np.stack([native.smooth(rng.normal(0, 1, (400, 500)).astype(np.float32), 1.5) for _ in range(3)], 2)
        cloth = (0.35 + 0.1 * cloth / cloth.std()) / self.WB
        inner = np.s_[10:-10, 10:-10]  # the outermost rows repeat, which may look like a shift
        np.testing.assert_allclose(native.register(cloth, self.WB)[inner], cloth[inner], atol=2e-3)

    def test_tiles_do_not_show(self):
        img = np.tile(self.feathers(0.5), (2, 2, 1))
        whole, a = native.register(img, self.WB), native.AROUND
        part = native.register(img[840:1180, 840:1340], self.WB)
        np.testing.assert_allclose(part[a:-a, a:-a], whole[840 + a : 1180 - a, 840 + a : 1340 - a], atol=1e-5)


class SharpeningNetworks(unittest.TestCase):
    """engines.sharper around a stand-in for the network."""

    NOISE = (2e-4, 3e-6)

    def network(self, change):
        seen = []

        def run(_, feed):
            seen.append(feed["schaerfen"].copy())
            return [change(feed["schaerfen"][0, 0])[None, None]]

        net = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="schaerfen")], run=run)
        engines._sharpeners.clear()
        self.addCleanup(engines._sharpeners.clear)
        for p in (mock.patch.object(engines, "_open", lambda *a: net), mock.patch.object(engines.models, "sharpener", lambda _: b"")):
            p.start()
            self.addCleanup(p.stop)
        return seen

    def picture(self, h=900, w=1300):
        rng = np.random.default_rng(4)
        return np.clip(native.smooth(rng.normal(0, 1, (h, w)).astype(np.float32), 1.5) * 0.4 + 0.3, 0, 1)

    @staticmethod
    def crisper(v):
        return 0.5 * (v - native.smooth(np.ascontiguousarray(v), 2.0))

    def test_no_change_leaves_the_picture_and_the_noise_is_told(self):
        seen, lum = self.network(np.zeros_like), self.picture()
        got = engines.sharper("net-natural", lum, self.NOISE, lambda y, x: y[:, None] + 0.001 * x, (0, 0, 900, 1300))
        np.testing.assert_allclose(got, lum, atol=2e-6)
        a, b = self.NOISE
        s = np.sqrt(0.375 * a * a + b)
        white = 2 / (np.sqrt(a + s * s) + s)
        y, x = 300, 500
        v = 2 * lum[y, x] / (np.sqrt(a * lum[y, x] + s * s) + s) / white
        first = seen[0][0, :, y + engines.RIM, x + engines.RIM]
        np.testing.assert_allclose(first, [v, (np.log2(1 / white) + 10) / 10, y + 0.001 * x], rtol=1e-5)

    def test_neither_tiles_nor_cut_outs_show(self):
        self.network(self.crisper)
        lum, flat = self.picture(), lambda y, x: 1.0
        whole = engines.sharper("net-strong", lum, self.NOISE, flat, (0, 0, 900, 1300))
        self.assertGreater(np.abs(whole - lum).max(), 0.02)
        part = engines.sharper("net-strong", lum[200:720, 300:1020], self.NOISE, flat, (100, 110, 300, 500))
        np.testing.assert_allclose(part, whole[300:600, 410:910], atol=2e-6)

    def test_the_preview_shows_what_the_file_gets(self):
        self.network(self.crisper)
        img = np.repeat(self.picture()[..., None], 3, 2) * np.float32([0.5, 1, 0.6])
        f = SimpleNamespace(shape=img.shape[:2], kind="bayer", iso=100, crop=(0, 0, 900, 1300), lens=None, fringes={}, blur=(0.8, 1.2, 99, True),
                            wb=np.float32([2, 1, 1.7]), a=np.full(3, 1e-4), b=np.full(3, 1e-6), x=img[..., 1], demosaic=lambda _: img)  # fmt: skip
        st = pipeline.Settings.of({"model": "klarraw3", "sharpen": "net-natural", "strength": "100"})

        def run(frame, model, region, *_):
            y, x, h, w = region or (0, 0, 900, 1300)
            return img[y : y + h, x : x + w].copy()

        with mock.patch.object(engines, "run", run):
            whole = pipeline.develop(f, st, clean=img.copy())[0]
            part = pipeline.develop(f, st, (310, 420, 300, 400))[0]
        self.assertGreater(np.abs(whole - img).max(), 0.02)
        np.testing.assert_allclose(part, whole[310:610, 420:820], atol=1e-3)

    def test_without_its_file_it_is_not_offered(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, KLARRAW_DATA=d):
            self.assertEqual(engines.models.sharpeners(), [])
            with self.assertRaisesRegex(FileNotFoundError, "schaerfen-natuerlich.onnx"):
                engines.models.sharpener("net-natural")
            (engines.models.model_dir() / "schaerfen-stark.onnx").write_bytes(b"x")
            self.assertEqual([m["id"] for m in engines.models.sharpeners()], ["net-strong"])


class Violet(unittest.TestCase):
    """Stray light: twigs before a bright sky come out of the lens violet."""

    WB = np.float32([2.0, 1.0, 1.5])

    def twigs(self, stray=0.08, half=5):
        yy, xx = np.mgrid[:600, :800].astype(np.float32)
        sky = np.where(np.abs((xx + 0.4 * yy) % 60 - 30) < half, 0.04, 1).astype(np.float32)
        around = native.smooth(native.smooth(sky, 4.0), 4.0)
        red = (1 - stray) * sky + stray * around
        return 0.6 * np.stack([red / 2, sky, red / 1.5], 2), sky < 0.5

    def excess(self, img):
        return np.minimum(img[..., 0] * 2, img[..., 2] * 1.5) - img[..., 1]

    def test_twigs_lose_it_and_the_sky_stays(self):
        img, twig = self.twigs()
        got = native.violet(img, 3 * self.WB)  # only the ratio counts
        np.testing.assert_array_equal(got[..., 1], img[..., 1])
        np.testing.assert_allclose(got[~twig], img[~twig], atol=1e-6)
        inner = np.s_[100:-100, 100:-100]
        before, after = (self.excess(v)[inner][twig[inner]] for v in (img, got))
        self.assertGreater(before.mean(), 0.01)
        self.assertLess(after.mean(), 0.1 * before.mean())
        self.assertGreater(after.min(), -1e-4)  # never green

    def test_a_violet_flower_and_a_picture_without_light_stay(self):
        img, twig = self.twigs(0, 10)  # one thinner than that could be stray light as well
        img[twig] = np.float32([0.1, 0.04, 0.15])
        np.testing.assert_allclose(native.violet(img, self.WB), img, atol=2e-3)
        dark = 0.004 * self.twigs()[0]
        np.testing.assert_array_equal(native.violet(dark, self.WB), dark)

    def test_tiles_do_not_show(self):
        img, _ = self.twigs()
        img = np.tile(img, (2, 2, 1))  # 1200 x 1600: four tiles
        part, a = native.violet(img[880:1180, 900:1300], self.WB), native.AROUND
        np.testing.assert_allclose(part[a:-a, a:-a], native.violet(img, self.WB)[880 + a : 1180 - a, 900 + a : 1300 - a], atol=1e-6)

    def print_(self, ground=(0.045, 0.04, 0.042)):
        """White bars on a dark, warm case, a seam of red and blue beside them."""
        yy, xx = np.mgrid[:600, :800].astype(np.float32)
        white = ((np.abs(yy % 150 - 75) < 12) & (xx > 200) & (xx < 600)).astype(np.float32)
        seam = np.maximum(native.smooth(white, 2.0), white)
        ground = np.float32(ground)
        clean = ground + white[..., None] * (0.7 - ground)
        img = clean + (1 - white[..., None]) * seam[..., None] * np.float32([0.05, 0, 0.03])
        return img / (self.WB / self.WB[1]), clean / (self.WB / self.WB[1]), white > 0

    def test_a_seam_goes_and_the_colour_of_the_case_stays(self):
        img, clean, white = self.print_()
        got = native.seam(img, 2 * self.WB)
        np.testing.assert_array_equal(got[..., 1], img[..., 1])
        np.testing.assert_allclose(got[white], img[white], atol=1e-6)
        for c in (0, 2):
            before, after = (np.abs(v - clean)[..., c][~white] for v in (img, got))
            self.assertGreater(before.max(), 0.005)
            self.assertLess(after.sum(), 0.15 * before.sum())
        np.testing.assert_allclose(native.seam(clean, self.WB), clean, atol=2e-4)  # nothing to take, nothing taken

    def test_a_seam_beside_strong_colour_stays(self):
        img, _, white = self.print_((0.08, 0.03, 0.09))
        np.testing.assert_allclose(native.seam(img, self.WB), img, atol=1e-3)

    def test_tiles_of_the_seam_do_not_show(self):
        img = np.tile(self.print_()[0], (2, 2, 1))
        part, a = native.seam(img[840:1180, 840:1340], self.WB), native.AROUND
        whole = native.seam(img, self.WB)
        self.assertGreater(np.abs(whole - img).max(), 0.005)
        np.testing.assert_allclose(part[a:-a, a:-a], whole[840 + a : 1180 - a, 840 + a : 1340 - a], atol=1e-6)

    def test_the_preview_shows_what_the_file_gets(self):
        img, _ = self.twigs()
        for lens_on in (True, False):
            f = SimpleNamespace(shape=img.shape[:2], kind="bayer", iso=100, crop=(0, 0, 600, 800), lens=None, fringes={},
                                wb=self.WB, a=np.full(3, 1e-5), b=np.full(3, 1e-7), x=img[..., 1], demosaic=lambda _: img)  # fmt: skip
            st = pipeline.Settings.of({"model": "klarraw3", "sharpen": "off", "strength": "100", "lens": lens_on})

            def net(frame, model, region, *_):
                y, x, h, w = region or (0, 0, *frame.shape)
                return img[y : y + h, x : x + w].copy()

            with mock.patch.object(engines, "run", net):
                whole = pipeline.denoise(f, st)[0]
                part = pipeline.denoise(f, st, (211, 333, 150, 170))[0]
            np.testing.assert_allclose(part, whole[211:361, 333:503], atol=1e-6)
            self.assertEqual(np.array_equal(whole, img), not lens_on)


class DarkLines(unittest.TestCase):
    def test_none_beside_a_bright_bar_but_dark_hairs_gain(self):
        yy, xx = np.mgrid[:512, :512].astype(np.float32)
        bar = np.where(np.abs(yy - 100 - 0.4 * (xx - 250)) < 2.7, 0.7, 0.01).astype(np.float32)
        hair = np.where(np.abs(yy - 400 + 0.3 * (xx - 250)) < 0.8, 0.03, 0.25).astype(np.float32)
        img = np.where(yy > 330, sharpen.native.smooth(hair, 0.7), sharpen.native.smooth(bar, 0.9))
        got = np.repeat(img[..., None], 3, 2)
        f = SimpleNamespace(blur=(0.8, 0.9, 9, True), shape=img.shape, wb=np.ones(3), a=np.full(3, 1e-5), b=np.full(3, 1e-7))
        sharpen.apply(f, got, (0, 0, 512, 512), "standard", "klar")
        self.assertGreater(got[20:300, 20:490].min(), 0.0095)
        self.assertGreater(got[90:110, 250].max(), img[90:110, 250].max())
        self.assertLess(got[395:405, 250].min(), 0.7 * img[395:405, 250].min())


class OwnNetwork(unittest.TestCase):
    """KlarRaw 2: what goes into the network and comes out, and that it is only there as a file."""

    def frame(self, kind, light):
        cfa = {"bayer": rawio.RGGB, "xtrans": rawio.XTRANS}[kind]
        phase = (1, 0) if kind == "bayer" else (4, 2)
        cfa = np.roll(cfa, phase, (0, 1))
        h, w = light.shape[:2]
        n = len(cfa)
        colour = np.tile(cfa, (h // n + 1, w // n + 1))[:h, :w]
        x = np.take_along_axis(light, colour[..., None], 2)[..., 0].astype(np.float32)
        return SimpleNamespace(x=x, shape=x.shape, cfa=cfa, phase=phase, kind=kind, colour=colour,
                               a=np.array([3e-4, 2e-4, 4e-4]), b=np.array([2e-6, 1e-6, 3e-6]))  # fmt: skip

    def test_what_the_network_sees_and_what_comes_back(self):
        light = np.broadcast_to(np.float32([0.1, 0.4, 0.25]), (700, 900, 3))
        for kind in ("bayer", "xtrans"):
            for region in ((0, 0, 700, 900), (130, 201, 300, 250)):
                f, seen = self.frame(kind, light), []

                class Net:
                    def get_inputs(self):
                        return [SimpleNamespace(name="klar")]

                    def run(self, _, feed):
                        seen.append(feed["klar"])
                        return [np.zeros((1, 3, *feed["klar"].shape[2:]), np.float32)]

                got = engines._klar(f, Net(), region, lambda *a: None, lambda: False)
                self.assertEqual(got.shape, (*region[2:], 3))
                # an even picture is known from its samples alone: nothing for the network to add
                np.testing.assert_allclose(got, light[: region[2], : region[3]], rtol=2e-3)
                for x in seen:
                    self.assertEqual(x.shape[1], 7)
                    self.assertTrue(x.shape[2] % 16 == x.shape[3] % 16 == 0)
                    self.assertTrue((x[0, 3:6].sum(0) == 1).all())
                    self.assertTrue((x[0, :3][x[0, 3:6] == 0] == 0).all())
                    self.assertTrue(0 < x[0, :3].max() < 1 and 0 < x[0, 6].min() <= x[0, 6].max() < 1)
                    top = {"bayer": rawio.RGGB, "xtrans": rawio.XTRANS}[kind]
                    np.testing.assert_array_equal(x[0, 3:6, : len(top), : len(top)].argmax(0), top)

    def test_noise_below_black(self):
        """Cut at black, the noise there averages to more than it is; kept, it comes out even."""
        f = self.frame("bayer", np.zeros((700, 900, 3), np.float32))
        f.x = np.random.default_rng(1).normal(0, 0.002, f.shape).astype(np.float32)
        f.a, f.b = np.full(3, 1e-6), np.full(3, 4e-6)
        for name, low, high in (("klar", 0.0005, 0.0015), ("klar_roh", -0.0001, 0.0001)):
            net = mock.Mock()
            net.get_inputs.return_value = [SimpleNamespace(name=name)]
            net.run = lambda _, feed: [np.zeros((1, 3, *feed[name].shape[2:]), np.float32)]
            del net.stream
            with mock.patch.object(engines, "_Drift", lambda v: lambda t: np.float32(0)):
                got = engines._klar(f, net, (0, 0, 700, 900), lambda *a: None, lambda: False).mean()
            self.assertTrue(low < got < high, (name, got))

    def test_areas_come_back_to_the_colour_of_the_sensor(self):
        """KlarRaw 3: a tint of a dark area goes, a fringe taken away at a hard edge stays away."""
        rng = np.random.default_rng(3)
        true = np.broadcast_to(np.float32([0.02, 0.03, 0.02]), (600, 800, 3)).copy()
        true[:, 400:] *= 20
        for kind in ("bayer", "xtrans"):
            seen = true.copy()
            seen[:, 398:402, 0] *= 1.5  # the lens's fringe, in the raw data only
            f = self.frame(kind, seen)
            f.wb = np.array([1.5, 1.0, 1.5])
            f.a, f.b = np.full(3, 1e-5), np.full(3, 1e-8)
            f.x = (f.x + rng.normal(0, 1, f.shape) * np.sqrt(1e-5 * f.x + 1e-8)).astype(np.float32)
            tinted = true.copy()
            tinted[:, :400, 0] *= 1.1
            got = engines.settle(f, tinted, (0, 0, 600, 800))
            np.testing.assert_array_equal(got[..., 1], tinted[..., 1])
            np.testing.assert_allclose(got[50:-50, 50:360, 0].mean(), 0.02, rtol=0.005)
            self.assertLess(np.abs(got[50:-50, 396:404, 0] / true[50:-50, 396:404, 0] - 1).max(), 0.06)
            part = engines.settle(f, tinted[101:501, 53:753], (101, 53, 400, 700))
            np.testing.assert_allclose(part[90:-90, 90:-90], got[191:411, 143:663], rtol=0.01)

    def test_noise_alone_moves_no_colour(self):
        light = np.full((600, 800, 3), 0.01, np.float32)
        f = self.frame("bayer", light)
        f.wb = np.array([2.0, 1.0, 1.7])
        f.a, f.b = np.full(3, 2e-3), np.full(3, 1e-6)
        f.x = (f.x + np.random.default_rng(4).normal(0, np.sqrt(2e-5 + 1e-6), f.shape)).astype(np.float32)
        got = engines.settle(f, light, (0, 0, 600, 800))
        self.assertLess((got - light)[40:-40, 40:-40].std((0, 1)).max(), 0.004 * 0.01)  # followed blindly: 0.034

    def test_near_black_the_colour_moves_only_so_far(self):
        light = np.full((600, 800, 3), 0.0004, np.float32)
        light[250:350, 350:450, 2] = 0.002  # five times its light, by chance
        f = self.frame("bayer", light)
        f.wb, f.a, f.b = np.ones(3), np.full(3, 1e-7), np.full(3, 1e-12)
        got = engines.settle(f, np.full_like(light, 0.0004), (0, 0, 600, 800))[300, 400, 2] / 0.0004
        self.assertTrue(1.1 < got < 1.7, got)  # both rounds; without the limit: 5.1

    def test_a_cut_out_has_the_colour_of_the_whole(self):
        rng = np.random.default_rng(5)
        light = np.repeat(np.repeat(rng.uniform(0.1, 0.2, (15, 20, 3)), 40, 0), 40, 1).astype(np.float32)
        f = self.frame("bayer", light)
        f.wb = np.ones(3)

        def network(f, s, region, progress, stop):
            y, x, h, w = region
            return np.repeat(light[y : y + h, x : x + w, 1:2], 3, 2)

        with mock.patch.object(engines, "session"), mock.patch.object(engines, "_klar", network):
            whole = engines.run(f, "klarraw3")
            for y, x in ((130, 211), (0, 0), (400, 600)):
                part = engines.run(f, "klarraw3", (y, x, 200, 200))
                np.testing.assert_allclose(part, whole[y : y + 200, x : x + 200], rtol=0.02)

    def test_only_offered_once_its_file_is_there(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, KLARRAW_DATA=d):
            self.assertNotIn("klarraw2", [m["id"] for m in models.status()])
            with self.assertRaisesRegex(server.Refused, "KlarRaw 2"):
                server.loaded(["klarraw2"])
            with self.assertRaisesRegex(FileNotFoundError, "klarraw2.onnx"):
                models.fetch("klarraw2")
            (models.model_dir() / "klarraw2.onnx").write_bytes(b"x" * 3_000_000)
            mine = next(m for m in models.status() if m["id"] == "klarraw2")
            self.assertEqual((mine["ready"], mine["mb"]), (True, 3))
            server.loaded(["klarraw2"])
            self.assertNotIn("klarraw3", [m["id"] for m in models.status()])

    def test_the_device_test_keeps_to_what_the_network_knows(self):
        x = devices.sample((1, 7, 256, 256))
        self.assertTrue((x[0, 3:6].sum(0) == 1).all())
        got = devices.structured(np.where(np.arange(7)[:, None, None] < 3, 5 * x, x))
        np.testing.assert_array_equal(got[:, 3:], x[:, 3:])
        self.assertEqual(got[:, :3].max(), 1)


class Choosing(unittest.TestCase):
    def test_by_iso_and_sensor(self):
        pick = models.pick
        self.assertEqual([pick("klarraw1", "bayer", i) for i in (0, 100, 12800, 16000)], ["klarraw1-fein"] * 3 + ["klarraw1-ruhig"])
        self.assertEqual(models.MODELS[pick("klarraw1", "xtrans", 51200)]["xtrans"], models.MODELS["greycard-best"]["xtrans"])
        self.assertEqual([pick("auto", k) for k in ("bayer", "xtrans")], ["okeinla", "greycard-best"])
        self.assertEqual(pick("rawnind", "bayer", 99999), "rawnind")
        for c, m in models.CHOICES.items():
            self.assertTrue(set(m["needs"]) <= set(models.MODELS))
            for kind in ("bayer", "xtrans"):
                for iso in (100, 99999):
                    self.assertIn(pick(c, kind, iso), m["needs"])
            self.assertEqual(pipeline.Settings.of({"model": c}).model, c)


class Benchmark(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        there = [{"id": d, "name": devices.NAMES[d], "ok": d != "gpu", "note": ""} for d in ("cpu", "gpu", "npu")]
        have = {"okeinla-bayer.onnx", "okeinla-linear.onnx", "greycard-best-bayer.onnx"}
        self.seen, self.wait = [], False

        def measure(weights, shape, device, threads=0, stop=lambda: False):
            self.seen.append((shape, device))
            while self.wait and not stop():
                time.sleep(0.01)
            if device == "npu" and shape[2] == 608:
                raise RuntimeError("Exception from src/a.cpp:1:\nZE_RESULT_ERROR_UNKNOWN")
            return {"seconds": 0.5 if device == "cpu" else 0.25, "problem": "", "off": 0.001, "prepare": 1}

        for m in (mock.patch.dict(os.environ, KLARRAW_DATA=t.name), mock.patch.object(devices, "available", lambda: there),
                  mock.patch.object(models, "have", lambda f: f in have), mock.patch.object(models, "weights", lambda *a: b""),
                  mock.patch.object(devices, "measure", measure)):  # fmt: skip
            m.start()
            self.addCleanup(m.stop)

    def run_it(self, **q):
        server.api_bench(q)
        until = time.monotonic() + 10
        while server.BENCH.state["running"] and time.monotonic() < until:
            time.sleep(0.01)
        return server.BENCH.state

    def test_every_loaded_model_on_every_device(self):
        s = self.run_it(xtrans=True)
        self.assertEqual([(i["model"], i["kind"], i["device"], i["state"]) for i in s["items"]],
                         [("okeinla", "bayer", "cpu", "fertig"), ("okeinla", "bayer", "npu", "fertig"),
                          ("okeinla", "xtrans", "cpu", "fertig"), ("okeinla", "xtrans", "npu", "fertig"),
                          ("greycard-best", "bayer", "cpu", "fertig"), ("greycard-best", "bayer", "npu", "Fehler")])  # fmt: skip
        self.assertAlmostEqual(s["items"][1]["picture"], 0.25 * 50e6 / 896**2, delta=0.1)
        self.assertIn("ZE_RESULT_ERROR_UNKNOWN", s["text"])
        self.assertIn("16 s (0.25 s; 0.10%)", s["text"])
        # and it is there again after a start
        server.BENCH.state = {"running": False, "items": [], "message": ""}
        server.last_bench()
        self.assertEqual(server.BENCH.state["items"], s["items"])

    def test_stopping_keeps_the_last_result(self):
        self.run_it()
        self.wait = True
        server.api_bench({})
        self.assertTrue(server.batching())
        with self.assertRaises(server.Refused):
            server.heavy()
        server.api_stop({"what": "bench"})
        until = time.monotonic() + 10
        while server.BENCH.state["running"] and time.monotonic() < until:
            time.sleep(0.01)
        self.assertEqual({i["state"] for i in server.BENCH.state["items"]}, {"abgebrochen"})
        server.last_bench()
        self.assertEqual(server.BENCH.state["items"][0]["state"], "fertig")


class Net:
    """Stands in for an enlarging network: repeats pixels, and is `off` in colour."""

    def __init__(self, scale, off=0.0):
        self.scale, self.off, self.probe = scale, off, None

    def get_inputs(self):
        return [SimpleNamespace(name="x")]

    def run(self, _names, feed):
        return [feed["x"].repeat(self.scale, 2).repeat(self.scale, 3) + np.float32(self.off)]


class Enlarging(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        self.rng = np.random.default_rng(3)
        m = mock.patch.dict(os.environ, {"KLARRAW_ROOTS": str(self.d)})  # the image has its own
        m.start()
        self.addCleanup(m.stop)

    def test_sixteen_bits_survive(self):
        for shape in ((130, 211, 3), (70, 40, 1), (2100, 30, 3)):
            x = self.rng.integers(0, 65536, shape, np.uint16)
            upscale.write_tiff(self.d / "ü.tif", x, b"profil")
            got, icc, note = upscale.load(self.d / "ü.tif")
            np.testing.assert_array_equal(got, x)
            self.assertEqual((got.dtype, icc, note), (np.uint16, b"profil", ""))

    def test_sixteen_bits_of_other_programs(self):
        """LZW: libtiff packs the bytes as a grey picture, the head is then written anew."""
        x = self.rng.integers(0, 65536, (64, 96, 3), np.uint16)
        x[:, 1:] = x[:, :1] + np.arange(1, 96, dtype=np.uint16)[:, None] * 7
        for predictor in (1, 2):
            v = x.copy()
            if predictor == 2:
                v[:, 1:] -= x[:, :-1]
            Image.fromarray(v.astype("<u2").view(np.uint8).reshape(64, 576)).save(self.d / "b.tif", compression="tiff_lzw")
            with Image.open(self.d / "b.tif") as im:
                t, data = dict(im.tag_v2), (self.d / "b.tif").read_bytes()
            e, many = dng._entry, lambda v: list(v) if isinstance(v, tuple) else [v]
            head = lambda by: dng._ifd([  # noqa: E731
                e(256, 4, [96]), e(257, 4, [64]), e(258, 3, [16] * 3), e(259, 3, [5]), e(262, 3, [2]), e(277, 3, [3]),
                e(273, 4, [o + by for o in many(t[273])]), e(278, 4, many(t[278])), e(279, 4, many(t[279])), e(317, 3, [predictor])], 8)  # fmt: skip
            by = 8 + len(head(0))
            (self.d / "c.tif").write_bytes(b"II*\0\x08\0\0\0" + head(by) + data)
            np.testing.assert_array_equal(upscale.load(self.d / "c.tif")[0], x)

    def test_pictures_stand_upright(self):
        x = np.zeros((40, 60, 3), np.uint8)
        x[:10, :20] = 255  # top left
        for turn in range(1, 9):
            exif = Image.Exif()
            exif[274] = turn
            Image.fromarray(x).save(self.d / "a.png", exif=exif)
            from PIL import ImageOps

            with Image.open(self.d / "a.png") as im:
                want = np.asarray(ImageOps.exif_transpose(im))
            got = upscale.load(self.d / "a.png")[0]
            np.testing.assert_array_equal(got, want)
            self.assertEqual(upscale.size(self.d / "a.png"), got.shape[1::-1])

    def test_what_does_not_go_is_said(self):
        (self.d / "a.jpg").write_text("kein Bild")
        Image.new("RGB", (300, 300)).save(self.d / "b.jpg")
        (self.d / "b.jpg").write_bytes((self.d / "b.jpg").read_bytes()[:900])
        Image.new("CMYK", (30, 30)).save(self.d / "c.jpg")
        Image.new("F", (30, 30)).save(self.d / "d.tif")
        for n in "a.jpg", "b.jpg", "c.jpg", "d.tif":
            with self.assertRaises(rawio.Unsupported, msg=n):
                upscale.load(self.d / n)
        upscale.check(8640, 5760, 2)
        with self.assertRaisesRegex(rawio.Unsupported, "2-fach"):
            upscale.check(8640, 5760, 4)
        with self.assertRaises(ValueError):
            upscale.Settings.of({"model": "okeinla"})

    def test_tiles_join_without_a_trace(self):
        for shape in ((1, 1, 3), (500, 243, 3), (240, 700, 1)):
            x = self.rng.integers(60, 190, shape, np.uint8)
            y = upscale.enlarge(x, Net(2), 2, False)
            np.testing.assert_array_equal(y, x.repeat(2, 0).repeat(2, 1))
        # a network for x4 serves for x2, with 16 bits out of 8; its shift in colour goes
        x = np.full((300, 300, 3), (100, 120, 140), np.uint8)
        y = upscale.enlarge(x, Net(4, 0.03), 2, True)
        self.assertEqual((y.shape, y.dtype), ((600, 600, 3), np.uint16))
        self.assertLess(np.abs(y.astype(float) / 257 - (100, 120, 140)).max(), 0.02)

    def until(self, what):
        end = time.time() + 10
        while not what():
            self.assertLess(time.time(), end)
            time.sleep(0.01)

    def test_folder_or_picture_to_result(self):
        def run(source, **settings):
            server.api_enlarge({"source": str(source), "settings": settings, "existing": settings.pop("existing", "skip")})
            self.until(lambda: not server.ENLARGE.state["running"])
            return [i["state"] for i in server.ENLARGE.state["items"]]

        gray = Image.new("RGB", (30, 20), "gray")
        for n in "a.jpg", "a.png", "ß 1.TIF", "alt-2x.jpg", ".versteckt.jpg":
            gray.save(self.d / n)
        (self.d / "b.jpg").write_text("kein Bild")
        (self.d / "c.ARW").write_bytes(b"x")
        out = self.d / "KlarRaw"
        with mock.patch.object(engines, "session", lambda m, k, *a: Net(int(k[1]))), mock.patch.object(server, "loaded", lambda need: None):
            self.assertEqual([p["name"] for p in server.api_pictures({"source": str(self.d)})["files"]], ["a.jpg", "a.png", "b.jpg", "ß 1.TIF"])
            self.assertEqual(run(self.d), ["fertig", "fertig", "Fehler", "fertig"])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["Teils mit Fehlern.txt", "a-2x-2.jpg", "a-2x.jpg", "ß 1-2x.jpg"])
            with Image.open(out / "a-2x.jpg") as im:
                self.assertEqual(im.size, (60, 40))
            self.assertEqual(run(self.d / "a.jpg"), ["übersprungen"])
            self.assertEqual(run(self.d / "a.jpg", existing="number"), ["fertig"])
            self.assertTrue((out / "a-2x-3.jpg").exists())
            self.assertEqual(run(self.d / "a.jpg", scale=4, format="tiff"), ["fertig"])
            self.assertEqual(upscale.load(out / "a-4x.tif")[0].shape, (80, 120, 3))
            self.assertIn("a.jpg (4x)", (out / "Teils mit Fehlern.txt").read_text("utf-8-sig"))
            for bad in "c.ARW", "fehlt.jpg":
                with self.assertRaises(server.Refused):
                    server.api_pictures({"source": str(self.d / bad)})
            # what was chosen is kept, beside the settings of the batch
            server.save({"folder": "x"})
            self.assertEqual((server.saved()["folder"], server.saved()["enlarge"]["settings"]["scale"]), ("x", 4))

    def test_waits_its_turn_and_can_be_stopped(self):
        Image.new("RGB", (30, 20)).save(self.d / "a.png")
        done = []

        def process(src, dst, settings, progress, stop):
            self.until(stop)
            done.append(src.name)
            raise engines.Stopped

        with mock.patch.object(server, "loaded", lambda need: None), mock.patch.object(upscale, "process", process):
            state = lambda: server.ENLARGE.state  # noqa: E731
            with server.BUSY:
                server.api_enlarge({"source": str(self.d)})
                self.until(lambda: state()["message"].startswith("Wartet"))
                with self.assertRaises(server.Refused):
                    server.heavy()
                server.api_stop({"what": "enlarge"})
                self.until(lambda: not state()["running"])
            self.assertEqual(([i["state"] for i in state()["items"]], state()["message"], done), (["abgebrochen"], "", []))
            server.api_enlarge({"source": str(self.d)})
            self.until(lambda: state()["items"][0]["state"] == "läuft")
            self.assertTrue(server.batching())
            server.api_stop({})  # the other batch's button
            self.assertTrue(state()["running"])
            server.api_stop({"what": "enlarge"})
            self.until(lambda: not state()["running"])
            self.assertEqual((state()["items"][0]["state"], done), ("abgebrochen", ["a.png"]))
            self.assertFalse(server.BUSY.locked())


if __name__ == "__main__":
    unittest.main()
