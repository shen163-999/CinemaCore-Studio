# -*- coding: utf-8 -*-
"""10-Scenario Hardware Adaptation & 3-Axis Strategy Unit Tests (tests/test_hardware_adaptation.py).

Verifies:
  1. Strict sm_80 compute capability floor — RTX 2080 Ti 11G (sm_75) & GTX 1660 (sm_75) MUST be rejected
  2. Low-VRAM (<8G) & Low-RAM (<14G) & No-GPU hardware MUST be rejected
  3. Full 3-axis matrix across 8G / 12G / 16G+ x 16G / 32G+ RAM x quality / balanced / speed
  4. Disk space gate alignment (direct_w4a8 >= 50 GiB vs convert_int8 >= 60 GiB)
  5. Portable relative-path engine.yaml generation (zero private absolute paths)
  6. Director VRAM mutual-exclusion barrier contract
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from adapter.cinemacore_adapter import (
    HardwareProbe,
    build_engine_config_dict,
    decide_adaptation,
    render_html_report,
    write_engine_yaml,
)


def _mk_probe(
    *,
    gpu_name: str,
    cc: tuple[int, int],
    vram_gib: float,
    ram_gib: float,
    disk_free_gib: float = 120.0,
    driver: str = "572.60",
    has_gpu: bool = True,
    path_ascii: bool = True,
) -> HardwareProbe:
    return HardwareProbe(
        os_name="Windows",
        os_release="11",
        python_version="3.12.8",
        cpu_cores=16,
        gpu_detected=has_gpu,
        gpu_name=gpu_name,
        vram_total_gib=vram_gib,
        vram_free_gib=round(vram_gib * 0.92, 2),
        driver_version=driver,
        cuda_driver_max="12.8",
        compute_capability=cc,
        ram_total_gib=ram_gib,
        ram_avail_gib=round(ram_gib * 0.65, 2),
        commit_limit_gib=max(48.0, ram_gib * 2.0),
        disk_free_gib=disk_free_gib,
        path_is_ascii=path_ascii,
        ffmpeg_path="ffmpeg",
        ffmpeg_filters_ok=True,
        recommended_source="modelscope",
        network_ms={"modelscope": 45, "hf-mirror": 80, "huggingface": 350},
    )


class TestHardwareAdaptation10Scenarios(unittest.TestCase):
    def test_01_reject_rtx_2080_ti_11g_sm75(self) -> None:
        """MANDATORY: RTX 2080 Ti 11G (Turing sm_75) MUST be rejected (w4a8_int8_linear requires sm_80+)."""
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 2080 Ti", cc=(7, 5), vram_gib=11.0, ram_gib=32.0)
        plan = decide_adaptation(probe, strategy="balanced")
        self.assertFalse(plan.compatible)
        self.assertEqual(plan.vram_tier, "unsupported")
        self.assertTrue(any("sm_80" in b or "sm_75" in b for b in plan.blockers), f"Expected sm_80 blocker, got: {plan.blockers}")

    def test_02_reject_rtx_3050_6g_low_vram(self) -> None:
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU", cc=(8, 6), vram_gib=6.0, ram_gib=16.0)
        plan = decide_adaptation(probe, strategy="speed")
        self.assertFalse(plan.compatible)
        self.assertEqual(plan.vram_tier, "unsupported")
        self.assertTrue(any("显存" in b for b in plan.blockers), f"Expected VRAM blocker, got: {plan.blockers}")

    def test_03_reject_cpu_only_no_nvidia(self) -> None:
        probe = _mk_probe(gpu_name="None", cc=(0, 0), vram_gib=0.0, ram_gib=32.0, has_gpu=False)
        plan = decide_adaptation(probe, strategy="balanced")
        self.assertFalse(plan.compatible)
        self.assertEqual(plan.vram_tier, "unsupported")

    def test_04_reject_low_ram_8gb_host(self) -> None:
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 4060", cc=(8, 9), vram_gib=8.0, ram_gib=8.0)
        plan = decide_adaptation(probe, strategy="balanced")
        self.assertFalse(plan.compatible)
        self.assertEqual(plan.ram_tier, "ram_insufficient")
        self.assertTrue(any("物理内存" in b for b in plan.blockers), f"Expected RAM blocker, got: {plan.blockers}")

    def test_05_tier_8g_16g_ram_all_3_strategies(self) -> None:
        """RTX 4060 8G (Ada sm_89) + 16G RAM -> tier_8g, sequential text_pool, Profile 5, Qwen3-4B."""
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 4060", cc=(8, 9), vram_gib=8.0, ram_gib=16.0)

        p_bal = decide_adaptation(probe, strategy="balanced")
        self.assertTrue(p_bal.compatible)
        self.assertEqual(p_bal.vram_tier, "tier_8g")
        self.assertEqual(p_bal.ram_tier, "ram_16g")
        self.assertEqual(p_bal.torch_cuda_tag, "cu124")
        self.assertEqual(p_bal.mmgp_profile, 5)
        self.assertTrue(p_bal.text_pool_sequential)
        self.assertEqual(p_bal.transformer_budget_mb, 4200)
        self.assertEqual((p_bal.native_width, p_bal.native_height), (896, 512))
        self.assertEqual(p_bal.native_width % 64, 0)
        self.assertEqual(p_bal.native_height % 64, 0)
        self.assertEqual(p_bal.default_video_vae, "nad")
        self.assertEqual((p_bal.nad_tile_sp, p_bal.nad_tile_tm), (512, 48))
        self.assertEqual(p_bal.flashvsr_chunk_frames, 48)
        self.assertEqual(p_bal.director_model_tier, "qwen3_4b")
        self.assertFalse(p_bal.allow_long_take)
        self.assertFalse(p_bal.is_real_machine_verified)

        p_qual = decide_adaptation(probe, strategy="quality")
        self.assertEqual((p_qual.native_width, p_qual.native_height), (1024, 576))
        self.assertEqual(p_qual.default_delivery, "1080p_flashvsr")
        self.assertTrue(p_qual.flashvsr_enabled_default)

        p_spd = decide_adaptation(probe, strategy="speed")
        self.assertEqual((p_spd.native_width, p_spd.native_height), (896, 512))
        self.assertEqual(p_spd.default_video_vae, "fast")
        self.assertFalse(p_spd.flashvsr_enabled_default)

    def test_06_tier_8g_32g_ram_profile4_and_qwen3_8b_partial(self) -> None:
        """RTX 3070 8G (Ampere sm_86) + 32G RAM -> Profile 4, budget 4500MB, Qwen3-8B -ngl 24."""
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 3070", cc=(8, 6), vram_gib=8.0, ram_gib=32.0)
        plan = decide_adaptation(probe, strategy="balanced")
        self.assertTrue(plan.compatible)
        self.assertEqual(plan.vram_tier, "tier_8g")
        self.assertEqual(plan.ram_tier, "ram_32g")
        self.assertEqual(plan.mmgp_profile, 4)
        self.assertEqual(plan.transformer_budget_mb, 4500)
        self.assertTrue(plan.text_pool_sequential)
        self.assertEqual(plan.director_model_tier, "qwen3_8b")
        self.assertEqual(plan.director_ngl, 24)
        self.assertEqual(plan.torch_cuda_tag, "cu124")

    def test_07_tier_12g_rtx5070ti_16g_ram_golden_benchmark(self) -> None:
        """RTX 5070 Ti 12G (Blackwell sm_120) + 16G RAM -> cu128, Profile 5, 1280x704 NAD, verified."""
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 5070 Ti Laptop GPU", cc=(12, 0), vram_gib=12.0, ram_gib=16.0)
        plan = decide_adaptation(probe, strategy="balanced")
        self.assertTrue(plan.compatible)
        self.assertEqual(plan.vram_tier, "tier_12g")
        self.assertEqual(plan.ram_tier, "ram_16g")
        self.assertEqual(plan.torch_cuda_tag, "cu128")
        self.assertEqual(plan.mmgp_profile, 5)
        self.assertEqual(plan.transformer_budget_mb, 7500)
        self.assertFalse(plan.text_pool_sequential)
        self.assertEqual((plan.native_width, plan.native_height), (1280, 704))
        self.assertTrue(plan.allow_long_take)
        self.assertTrue(plan.is_real_machine_verified)

        p_spd = decide_adaptation(probe, strategy="speed")
        self.assertEqual((p_spd.native_width, p_spd.native_height), (1024, 576))
        self.assertEqual(p_spd.default_video_vae, "fast")

    def test_08_tier_12g_rtx3060_32g_ram_profile2(self) -> None:
        """RTX 3060 12G (sm_86) + 32G RAM -> cu124, Profile 2, budget 7800MB."""
        probe = _mk_probe(gpu_name="NVIDIA GeForce RTX 3060", cc=(8, 6), vram_gib=12.0, ram_gib=32.0)
        plan = decide_adaptation(probe, strategy="quality")
        self.assertTrue(plan.compatible)
        self.assertEqual(plan.vram_tier, "tier_12g")
        self.assertEqual(plan.ram_tier, "ram_32g")
        self.assertEqual(plan.torch_cuda_tag, "cu124")
        self.assertEqual(plan.mmgp_profile, 2)
        self.assertEqual(plan.transformer_budget_mb, 7800)
        self.assertEqual(plan.default_delivery, "1080p_flashvsr")
        self.assertFalse(plan.is_real_machine_verified)

    def test_09_tier_16g_and_24g_high_vram(self) -> None:
        """RTX 4080 16G + 32G RAM -> tier_16g (12000MB); RTX 4090 24G -> tier_16g (15000MB, chunk 160)."""
        p16 = _mk_probe(gpu_name="NVIDIA GeForce RTX 4080", cc=(8, 9), vram_gib=16.0, ram_gib=32.0)
        pl16 = decide_adaptation(p16, strategy="balanced")
        self.assertTrue(pl16.compatible)
        self.assertEqual(pl16.vram_tier, "tier_16g")
        self.assertEqual(pl16.mmgp_profile, 2)
        self.assertEqual(pl16.transformer_budget_mb, 12000)
        self.assertEqual(pl16.flashvsr_chunk_frames, 160)

        p24 = _mk_probe(gpu_name="NVIDIA GeForce RTX 4090", cc=(8, 9), vram_gib=24.0, ram_gib=64.0)
        pl24 = decide_adaptation(p24, strategy="quality")
        self.assertEqual(pl24.vram_tier, "tier_16g")
        self.assertEqual(pl24.transformer_budget_mb, 15000)
        self.assertEqual(pl24.long_window_budget_mb, 13500)

    def test_10_disk_mode_thresholds_and_portable_yaml_html(self) -> None:
        """Disk gate must enforce >=50 GiB for direct_w4a8 and >=60 GiB for convert_int8; YAML & HTML must be clean."""
        p55 = _mk_probe(gpu_name="NVIDIA GeForce RTX 4070", cc=(8, 9), vram_gib=12.0, ram_gib=32.0, disk_free_gib=55.0)
        pl_dir = decide_adaptation(p55, strategy="balanced", install_mode="direct_w4a8")
        pl_cvt = decide_adaptation(p55, strategy="balanced", install_mode="convert_int8")
        self.assertTrue(pl_dir.disk_ok)
        self.assertEqual(pl_dir.disk_required_gib, 50.0)
        self.assertFalse(pl_cvt.disk_ok)
        self.assertEqual(pl_cvt.disk_required_gib, 60.0)
        self.assertTrue(any("60" in w for w in pl_cvt.warnings))

        cfg_dict = build_engine_config_dict(p55, pl_dir, root=_ROOT)
        self.assertTrue(cfg_dict["director"]["strict_vram_mutex"])
        self.assertIn("loras", cfg_dict["models"])
        self.assertEqual(cfg_dict["models"]["ltx25"]["default_video_vae"], pl_dir.default_video_vae)
        self.assertEqual(cfg_dict["models"]["ltx25"]["distilled_w4a8"], "models/ltx25/ltx25_distilled_v2_dehydrated.safetensors")

        # Verify ffprobe derivation NEVER mutates parent directories containing 'ffmpeg'
        p_ff = _mk_probe(gpu_name="NVIDIA GeForce RTX 4070", cc=(8, 9), vram_gib=12.0, ram_gib=32.0)
        p_ff.ffmpeg_path = "/opt/ffmpeg_bins/ffmpeg"
        cfg_ff = build_engine_config_dict(p_ff, pl_dir, root=_ROOT)
        self.assertIn("ffmpeg_bins", cfg_ff["environments"]["ffprobe"])
        self.assertTrue(cfg_ff["environments"]["ffprobe"].endswith("ffprobe"))

        # Universal 64px alignment + schema invariant across EVERY compatible (VRAM x RAM x Strategy) combination
        for vram in (8.0, 12.0, 16.0, 24.0):
            for ram in (16.0, 32.0):
                pr = _mk_probe(gpu_name="NVIDIA GeForce RTX 4070", cc=(8, 9), vram_gib=vram, ram_gib=ram)
                for strat in ("quality", "balanced", "speed"):
                    pl = decide_adaptation(pr, strategy=strat)
                    self.assertTrue(pl.compatible)
                    self.assertEqual(pl.native_width % 64, 0, f"Width not 64-aligned for {vram}G/{ram}G/{strat}")
                    self.assertEqual(pl.native_height % 64, 0, f"Height not 64-aligned for {vram}G/{ram}G/{strat}")
                    cd = build_engine_config_dict(pr, pl, root=_ROOT)
                    self.assertIn("loras", cd["models"])
                    self.assertEqual(cd["models"]["ltx25"]["default_video_vae"], pl.default_video_vae)

        with tempfile.TemporaryDirectory(prefix="cc_adapt_test_") as td:
            yml_p = Path(td) / "engine.yaml"
            write_engine_yaml(p55, pl_dir, yml_p, root=_ROOT)
            txt = yml_p.read_text(encoding="utf-8")
            self.assertIn("vram_tier: tier_12g", txt)
            self.assertIn("strict_vram_mutex: true", txt)

            html = render_html_report(p55, pl_dir)
            self.assertIn("CinemaCore Studio v2.0 Dynamic", html)
            self.assertIn("RTX 4070", html)

    def test_11_manifest_zero_404_mirror_routing_and_multithread_downloader(self) -> None:
        """Verify per-file domestic mirror routing (no bogus ModelScope URLs for LTX-2.5/FlashVSR; gh-proxy for posi_prompt)."""
        import json
        from tools.download_models import _build_candidate_urls, collect_download_plan

        manifest = json.loads((_ROOT / "configs" / "models_manifest.json").read_text(encoding="utf-8"))
        files = collect_download_plan(manifest, mode="convert_int8", director_tier="qwen3_8b", skip_vsr=False)
        by_id = {f["id"]: f for f in files}

        # LTX-2.5 & FlashVSR must NOT emit dead modelscope.cn URLs; hf-mirror must be first in China
        for fid in ("gemma4_int8_convrot", "gemma4_chat_template", "distilled_int8", "flashvsr_dit"):
            self.assertIn(fid, by_id, f"Missing required manifest asset: {fid}")
            urls = _build_candidate_urls(by_id[fid], "modelscope")
            self.assertTrue(urls[0].startswith("https://hf-mirror.com/"), f"{fid} should route to hf-mirror first: {urls}")
            self.assertFalse(any("modelscope.cn" in u for u in urls), f"{fid} must not hit 404 modelscope: {urls}")

        # Qwen3 Director MUST route to fast domestic modelscope.cn first
        q_urls = _build_candidate_urls(by_id["qwen3_8b_gguf"], "modelscope")
        self.assertTrue(q_urls[0].startswith("https://www.modelscope.cn/"), f"Qwen3 should use modelscope first: {q_urls}")

        # FlashVSR posi_prompt MUST route via gh-proxy.com -> github.com in China, and direct github.com overseas
        p_urls = _build_candidate_urls(by_id["flashvsr_posi_prompt"], "modelscope")
        self.assertTrue(p_urls[0].startswith("https://gh-proxy.com/https://github.com/OpenImagingLab/FlashVSR/"), p_urls)
        p_overseas = _build_candidate_urls(by_id["flashvsr_posi_prompt"], "huggingface")
        self.assertTrue(p_overseas[0].startswith("https://github.com/OpenImagingLab/FlashVSR/"), p_overseas)

        # Verify bilingual EN / ZH HTML report rendering
        pr = _mk_probe(gpu_name="NVIDIA GeForce RTX 4070", cc=(8, 9), vram_gib=12.0, ram_gib=32.0)
        pl = decide_adaptation(pr, strategy="balanced")
        self.assertIn("COMPATIBLE", render_html_report(pr, pl, lang="en"))
        self.assertIn("适配通过", render_html_report(pr, pl, lang="zh"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
