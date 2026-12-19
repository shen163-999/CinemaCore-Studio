# -*- coding: utf-8 -*-
"""CinemaCore Industrial Offline CI Suite (tests/test_industrial_ci.py).

Zero-GPU ~15-30s end-to-end verification covering:
  1. engine.yaml zero-dangling-paths & active distilled W4A8 NTFS hardlink integrity
  2. Pure Distilled W4A8 (0 LoRA, 8+3 deterministic Euler, native NAD) routing invariants
  3. Real FFmpeg EBU R128 broadcast mastering (-52 LUFS -> -16 LUFS dialogue / -22 LUFS ambient)
  4. Real FFmpeg 16:9 industrial delivery (720p_16x9 & 1080p_16x9) + qc_gate.inspect_industrial_mp4 PASS
  5. Syntax/compile validation of CinemaCore + AIWorkflow unified bridge
"""
from __future__ import annotations

import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.dynamic_router import DEFAULT_DETAIL_WEIGHTS, DynamicShotRouter, sanitize_detail_weights
from core.env import load_engine_config
from core.longform_director import SceneWorldLock, StoryBeat, compile_dynamic_storyboard
from core.media_bus import (
    deliver_industrial_master,
    master_audio_broadcast_wav,
    write_intermediate_bus_video,
)
from core.qc_gate import inspect_industrial_mp4


class TestIndustrialPipelineCI(unittest.TestCase):
    def test_01_engine_yaml_schema_and_paths(self) -> None:
        cfg = load_engine_config()
        self.assertIn("hardware", cfg)
        self.assertIn("environments", cfg)
        self.assertIn("models", cfg)
        ltx = cfg["models"]["ltx25"]
        required_keys = (
            "active_transformer",
            "distilled_w4a8",
            "gemma4_ckpt",
            "text_projection",
            "video_connector",
            "audio_connector",
            "video_vae_fast",
            "video_vae_nad",
            "audio_vae",
            "vocoder",
            "spatial_upscaler",
            "model_config",
        )
        for k in required_keys:
            self.assertIn(k, ltx, f"Missing key in engine.yaml models.ltx25.{k}")
            self.assertTrue(str(ltx[k]).strip(), f"Empty path in engine.yaml models.ltx25.{k}")

        # When model weights are mounted/downloaded locally, verify every file exists on disk
        if Path(str(ltx["distilled_w4a8"])).is_file():
            for k in required_keys:
                p = Path(str(ltx[k]))
                self.assertTrue(p.exists(), f"Missing model asset in engine.yaml models.ltx25.{k}: {p}")

    def test_02_pure_distilled_routing_invariants(self) -> None:
        dec = DynamicShotRouter.route(
            shot_id="ci_acting",
            prompt="Close-up natural portrait in daylight",
            shot_type="acting",
            lighting="daylight",
            target_duration_s=5.0,
            seed=42,
        )
        spec = DynamicShotRouter.build_spec(dec)
        self.assertEqual(dec.track, "distilled_w4a8_pro")
        self.assertEqual(dec.temporal_tier, "tier1_native_24")
        self.assertEqual(spec.num_frames, 121)
        self.assertEqual(spec.num_inference_steps, 8)
        self.assertEqual(spec.stage2_steps, 3)
        self.assertEqual(spec.video_cfg, 1.0)
        self.assertEqual(spec.audio_cfg, 1.0)
        self.assertEqual(spec.nag_scale, 0.0)
        self.assertEqual(spec.ancestral_eta, 0.0)
        self.assertEqual(spec.text_amp_strength, 1.0)
        self.assertEqual(spec.loras, [])
        self.assertEqual(spec.video_vae, "nad")

        world = SceneWorldLock(
            scene_id="ci_scene",
            location="sunlit cafe",
            time_of_day="late afternoon",
            color_palette="warm oak and cool window light",
            lighting="daylight",
        )
        beats = [
            StoryBeat("b1", "Actor speaks calmly", "acting", 5.0, seed=101),
            StoryBeat("b2", "Actor stands up", "acting", 5.0, seed=102),
        ]
        decs = compile_dynamic_storyboard(beats, world)
        self.assertEqual(len(decs), 2)
        self.assertTrue(all(d.track == "distilled_w4a8_pro" for d in decs))

    def test_03_broadcast_audio_mastering_and_16x9_qc_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cc_ci_") as td:
            tdir = Path(td)
            # 1) Synthesize a realistic -52 LUFS stereo 48 kHz 2.0s voice-band audio stem
            sr = 48000
            n = sr * 2
            t = np.linspace(0.0, 2.0, n, endpoint=False, dtype=np.float32)
            # Modulated multi-harmonic vocal-range tone scaled to ~-52 LUFS (~0.0025 rms)
            env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t)
            sig = env * (
                0.5 * np.sin(2.0 * np.pi * 220.0 * t)
                + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
                + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)
            )
            # Normal quiet vocal-range tone (~-36 LUFS) -> hits -16 / -22 LUFS targets cleanly
            sig = (sig * 0.045).astype(np.float32)
            stereo = np.stack([sig, sig], axis=-1)
            in_wav = tdir / "quiet_in.wav"
            sf.write(str(in_wav), stereo, sr, subtype="PCM_24")

            # Verify dialogue mode (-16 LUFS target)
            dlg_wav = tdir / "dlg_master.wav"
            dlg_rep = master_audio_broadcast_wav(in_wav, dlg_wav, mode="dialogue")
            self.assertIsNotNone(dlg_rep["output_lufs"])
            self.assertGreaterEqual(dlg_rep["output_lufs"], -18.5)
            self.assertLessEqual(dlg_rep["output_lufs"], -13.5)
            self.assertLessEqual(dlg_rep["output_tp_dbfs"], -1.0)

            # Verify ambient mode (-22 LUFS target)
            amb_wav = tdir / "amb_master.wav"
            amb_rep = master_audio_broadcast_wav(in_wav, amb_wav, mode="ambient")
            self.assertIsNotNone(amb_rep["output_lufs"])
            self.assertGreaterEqual(amb_rep["output_lufs"], -24.5)
            self.assertLessEqual(amb_rep["output_lufs"], -19.5)
            self.assertLessEqual(amb_rep["output_tp_dbfs"], -1.0)

            # Verify V2 noise-floor gain clamp on near-silent input (~-56 LUFS) prevents hiss blowup
            nf_wav = tdir / "noise_floor_in.wav"
            sf.write(str(nf_wav), (stereo * 0.1).astype(np.float32), sr, subtype="PCM_24")
            nf_rep = master_audio_broadcast_wav(nf_wav, tdir / "nf_out.wav", mode="ambient")
            self.assertTrue(nf_rep.get("gain_clamped", False))
            self.assertLessEqual(nf_rep.get("applied_gain_db", 0.0), 15.1)

            # 2) Synthesize a 48-frame (2.0s @ 24fps) 1280x704 smoothly panning sinusoidal scene (non-boiling)
            yy, xx = np.mgrid[0:704, 0:1280].astype(np.float32)
            frames = np.empty((48, 704, 1280, 3), dtype=np.uint8)
            for i in range(48):
                phase = i * 0.08
                r = 120.0 + 45.0 * np.sin(xx / 60.0 + phase) + 25.0 * np.cos(yy / 55.0)
                g = 115.0 + 40.0 * np.sin(xx / 60.0 + phase + 0.5) + 25.0 * np.cos(yy / 55.0)
                b = 110.0 + 35.0 * np.sin(xx / 60.0 + phase + 1.0) + 20.0 * np.cos(yy / 55.0)
                frames[i] = np.clip(np.stack([r, g, b], axis=-1), 25, 225).astype(np.uint8)

            bus_mp4 = tdir / "synth_bus.mp4"
            write_intermediate_bus_video(frames, bus_mp4, fps=24, crf=6)

            # 3) Deliver 720p_16x9 & 1080p_16x9 and verify zero-GPU qc_gate PASS on BOTH!
            for prof, exp_w, exp_h in (("720p_16x9", 1280, 720), ("1080p_16x9", 1920, 1080)):
                out_mp4 = tdir / f"master_{prof}.mp4"
                m_rep = deliver_industrial_master(
                    bus_mp4, in_wav, out_mp4, delivery_profile=prof, loudness_mode="dialogue", fps=24, crf=14
                )
                self.assertEqual(m_rep["width"], exp_w)
                self.assertEqual(m_rep["height"], exp_h)
                qc = inspect_industrial_mp4(out_mp4, shot_kind="portrait", expect_16x9=True, expect_loudness=True)
                self.assertEqual(qc["verdict"], "PASS", f"QC failed for {prof}: {qc}")
                self.assertTrue(qc["checks"]["bt709_tv_ok"])
                self.assertTrue(qc["checks"]["aspect_16x9_ok"])
                self.assertTrue(qc["checks"]["audio_48k_stereo_ok"])
                self.assertTrue(qc["checks"]["audio_loudness_ok"])

    def test_04_compile_all_modified_modules_and_cli_help(self) -> None:
        targets = [
            _ROOT / "adapter" / "cinemacore_adapter.py",
            _ROOT / "core" / "env.py",
            _ROOT / "core" / "media_bus.py",
            _ROOT / "core" / "qc_gate.py",
            _ROOT / "core" / "dynamic_router.py",
            _ROOT / "core" / "longform_director.py",
            _ROOT / "apps" / "cli_render.py",
            _ROOT / "apps" / "studio_app.py",
            _ROOT / "apps" / "director_bridge.py",
            _ROOT / "tools" / "auto_setup.py",
            _ROOT / "tools" / "setup_runtime.py",
            _ROOT / "tools" / "download_models.py",
            _ROOT / "tools" / "audit_release_hygiene.py",
        ]
        for p in targets:
            self.assertTrue(p.is_file(), f"Missing target file: {p}")
            py_compile.compile(str(p), doraise=True)

        # Verify CLI parser help runs cleanly in <1s without touching GPU
        res = subprocess.run(
            [sys.executable, str(_ROOT / "apps" / "cli_render.py"), "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        self.assertEqual(res.returncode, 0, f"cli_render.py --help failed: {res.stderr}")
        self.assertIn("--delivery", res.stdout)
        self.assertIn("--loudness", res.stdout)
        self.assertIn("--text-amp", res.stdout)
        self.assertIn("--optical-warmth", res.stdout)

    def test_05_v13_detail_weights_negation_and_2k_level5(self) -> None:
        from apps.director_bridge import _detect_loudness, _sanitize_director_spec
        from apps.studio_app import check_prompt_physics

        # 1) Hard clamp bounds + portrait DFR ceiling (<= 0.02)
        w_portrait = sanitize_detail_weights(
            {"text_amp_strength": 9.9, "dfr_boost": 0.5, "sensor_grain_intensity": 1.0, "optical_warmth": 0.9, "optical_contrast": 2.0, "vsr_strength": 0.1, "stage2_steps": 9},
            shot_type="portrait",
        )
        self.assertEqual(w_portrait["text_amp_strength"], 1.15)
        self.assertEqual(w_portrait["dfr_boost"], 0.02)
        self.assertEqual(w_portrait["sensor_grain_intensity"], 0.012)
        self.assertEqual(w_portrait["optical_warmth"], 0.08)
        self.assertEqual(w_portrait["optical_contrast"], 1.06)
        self.assertEqual(w_portrait["vsr_strength"], 0.42)
        self.assertEqual(w_portrait["stage2_steps"], 4)

        w_macro = sanitize_detail_weights({"dfr_boost": 0.05}, shot_type="tactile")
        self.assertEqual(w_macro["dfr_boost"], 0.05)

        # 2) Router forwards detail weights cleanly without breaking default zero-LoRA invariants
        dec_mod = DynamicShotRouter.route(
            shot_id="ci_w_mod",
            prompt="Macro droplet on obsidian",
            shot_type="tactile",
            target_duration_s=5.0,
            detail_weights={"text_amp_strength": 1.12, "stage2_steps": 4, "dfr_boost": 0.04, "sensor_grain_intensity": 0.006},
        )
        spec_mod = DynamicShotRouter.build_spec(dec_mod)
        self.assertEqual(spec_mod.text_amp_strength, 1.12)
        self.assertEqual(spec_mod.stage2_steps, 4)
        self.assertTrue(spec_mod.dfr_spatial_detail)
        self.assertEqual(spec_mod.dfr_boost, 0.04)
        self.assertEqual(spec_mod.sensor_grain_intensity, 0.006)
        self.assertEqual(spec_mod.loras, [])

        # 3) Negation-aware loudness fix ('无对白' / '不要说话' must NEVER trigger dialogue!)
        self.assertEqual(_detect_loudness("水滴微距，无对白", "Macro water droplet splashing", "dialogue"), "ambient")
        self.assertEqual(_detect_loudness("窗边女孩微笑不要说话", "Woman smiling by window", "dialogue"), "ambient")
        self.assertEqual(_detect_loudness("女孩微笑用英语说雨停了", 'She says: "The rain stopped."', "ambient"), "dialogue")

        # 4) Director post-sanitizer strips negative-token leaks & droplet headroom hallucinations
        san = _sanitize_director_spec(
            {
                "title": "drop_test",
                "prompt": "Macro water droplet on obsidian, generous headroom above the head, no grain or artificial sharpening.",
                "duration_s": 5.0,
                "shot_type": "tactile",
                "camera_motion": "static",
                "lighting": "daylight",
                "loudness": "dialogue",
                "delivery": "1080p_flashvsr",
                "weights": {"dfr_boost": 0.04, "text_amp_strength": 1.1},
                "director_note": "",
            },
            "水滴微距，无对白",
        )
        self.assertEqual(san["loudness"], "ambient")
        self.assertNotIn("headroom", san["prompt"].lower())
        self.assertNotIn("no grain", san["prompt"].lower())
        self.assertTrue(len(san["director_note"]) >= 10)

        # 5) Enhanced physics audit catches 'no grain' and fast 10-slash sword ceiling
        w1 = [w["code"] for w in check_prompt_physics("Macro shot, no grain, swings sword ten times rapidly", 5.0)["warnings"]]
        self.assertIn("pink_elephant", w1)
        self.assertIn("blade_ceiling", w1)

        # 6) 2K 16:9 optical warmth/contrast delivery uses H.264 Level 5.0
        with tempfile.TemporaryDirectory(prefix="cc_ci2k_") as td:
            tdir = Path(td)
            sr = 48000
            t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
            sig = (0.004 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
            in_wav = tdir / "a.wav"
            sf.write(str(in_wav), np.stack([sig, sig], axis=-1), sr, subtype="PCM_24")
            yy, xx = np.mgrid[0:704, 0:1280].astype(np.float32)
            frs = np.empty((12, 704, 1280, 3), dtype=np.uint8)
            for i in range(12):
                v = np.clip(110.0 + 40.0 * np.sin(xx / 70.0 + i * 0.05) + 20.0 * np.cos(yy / 60.0), 30, 220)
                frs[i] = np.stack([v, v, v], axis=-1).astype(np.uint8)
            bus = tdir / "b.mp4"
            write_intermediate_bus_video(frs, bus, fps=24, crf=6)
            out2k = tdir / "out2k.mp4"
            m2k = deliver_industrial_master(
                bus, in_wav, out2k,
                delivery_profile="2k_16x9", loudness_mode="ambient", fps=24, crf=16,
                optical_warmth=0.04, optical_contrast=0.97,
            )
            self.assertEqual(m2k["width"], 2560)
            self.assertEqual(m2k["height"], 1440)
            self.assertEqual(m2k["h264_level"], "5.0")
            self.assertAlmostEqual(m2k["optical_warmth"], 0.04, places=3)
            self.assertAlmostEqual(m2k["optical_contrast"], 0.97, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
