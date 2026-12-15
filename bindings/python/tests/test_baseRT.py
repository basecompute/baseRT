"""
Tests for the baseRT Python bindings that do NOT require a GPU or model file.

Covers: ctypes struct layout, dataclass construction, SamplingConfig defaults,
library path resolution, error handling, and the token callback type.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

# Ensure the bindings package is importable regardless of working directory.
_BINDINGS_DIR = Path(__file__).resolve().parent.parent
if str(_BINDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_BINDINGS_DIR))

import baseRT
from baseRT import (
    BASERT_TOKEN_CALLBACK,
    BaseRTGenerationStats,
    BaseRTModelConfig,
    BaseRTSamplingConfig,
    BaseRTTranscribeStats,
    GenerationStats,
    ModelConfig,
    TranscribeStats,
    TensorInfo,
    BaseRTError,
    _find_library,
    _lib_names,
)

# macOS shared-library name (the only shipping backend); tests below
# simulate the project layout with this filename.
_LIB_NAME = "libbaseRT.dylib"


# -------------------------------------------------------------------------
# ctypes struct sizes and field expectations
# -------------------------------------------------------------------------


class TestBaseRTModelConfig:
    """Verify BaseRTModelConfig struct layout."""

    def test_field_names(self):
        names = [f[0] for f in BaseRTModelConfig._fields_]
        # Head of the struct — exact order matters for every field after it.
        expected_head = [
            "dim", "n_layers", "n_heads", "n_kv_heads", "head_dim",
            "q_dim", "kv_dim", "ffn_dim", "vocab_size", "max_seq_len",
            "norm_eps", "rope_theta", "sliding_window_pattern", "sliding_window",
            "rope_local_theta", "architecture",
            "enc_n_layers", "enc_n_heads", "enc_dim", "enc_ffn_dim",
            "n_mels", "enc_max_seq_len",
        ]
        assert names[: len(expected_head)] == expected_head
        # Block ordering — one sentinel per block, in types.h order.
        block_order = [
            "n_embd_per_layer",     # Gemma 4
            "attn_output_gate",     # Qwen3.5 GDN
            "n_experts",            # MoE
            "vision_n_layers",      # vision tower
            "vision_arch",          # vision family selector
            "audio_n_layers",       # audio tower
            "q_lora_rank",          # GLM 5.2 / glm-dsa
            "rope_yarn_beta_fast",  # gpt-oss
            "hc_count",             # Qwen3.8-Flash-Next (qwen4_exp)
            "ink_loop_start",       # Inkling 2 Mini
        ]
        indices = [names.index(f) for f in block_order]
        assert indices == sorted(indices)

    def test_field_count(self):
        # Keep this in sync with include/baseRT/types.h. The runtime ABI-size
        # assertion below catches layout drift; this count catches accidental
        # omission of same-sized fields from the ctypes mirror.
        assert len(BaseRTModelConfig._fields_) == 165  # 149 + the 16 Inkling 2 fields

    def test_qwen4_exp_tail_layout(self):
        # The qwen4_exp block is the first with a uint64_t member: it starts
        # right after the gpt-oss block (1792, the whole struct before it) and
        # its ngram_mult[4] lands on an 8-byte boundary, so the struct is now
        # 8-byte aligned. Offsets from include/baseRT/types.h.
        assert BaseRTModelConfig.hc_count.offset == 1792
        assert BaseRTModelConfig.ngram_head_vocab.offset == 1832
        assert BaseRTModelConfig.ngram_head_off.offset == 1960
        assert BaseRTModelConfig.indexer_n_heads.offset == 2088
        assert BaseRTModelConfig._q4_pad.offset == 2104
        assert BaseRTModelConfig.ngram_mult.offset == 2112
        assert ctypes.alignment(BaseRTModelConfig) == 8

    def test_inkling2_tail_layout(self):
        # The Inkling 2 block starts where the qwen4_exp block ended (2144):
        # 16 four-byte fields, the struct stays 8-byte aligned at 2208.
        assert BaseRTModelConfig.ink_loop_start.offset == 2144
        assert BaseRTModelConfig.ink_log_alpha.offset == 2176
        assert BaseRTModelConfig.ink_embed_rows.offset == 2204

    def test_architecture_field_is_char_array(self):
        # architecture should be a fixed 32-byte char array
        for name, ctype, *rest in BaseRTModelConfig._fields_:
            if name == "architecture":
                inst = BaseRTModelConfig()
                field_val = getattr(inst, "architecture")
                assert len(field_val) <= 32
                break
        else:
            pytest.fail("architecture field not found")

    def test_default_zeroed(self):
        cfg = BaseRTModelConfig()
        assert cfg.dim == 0
        assert cfg.n_layers == 0
        assert cfg.vocab_size == 0
        assert cfg.norm_eps == 0.0
        assert cfg.rope_theta == 0.0
        assert cfg.architecture == b""

    def test_roundtrip_values(self):
        cfg = BaseRTModelConfig()
        cfg.dim = 4096
        cfg.n_layers = 32
        cfg.n_heads = 32
        cfg.n_kv_heads = 8
        cfg.head_dim = 128
        cfg.vocab_size = 151936
        cfg.norm_eps = 1e-5
        cfg.rope_theta = 500000.0
        cfg.architecture = b"qwen3"
        cfg.enc_n_layers = 6
        cfg.n_mels = 80

        assert cfg.dim == 4096
        assert cfg.n_layers == 32
        assert cfg.n_kv_heads == 8
        assert cfg.vocab_size == 151936
        assert abs(cfg.norm_eps - 1e-5) < 1e-10
        assert cfg.architecture == b"qwen3"
        assert cfg.enc_n_layers == 6
        assert cfg.n_mels == 80


class TestBaseRTSamplingConfig:
    """Verify BaseRTSamplingConfig struct layout and defaults."""

    def test_field_names(self):
        names = [f[0] for f in BaseRTSamplingConfig._fields_]
        assert names == [
            "temperature", "top_k", "top_p", "min_p", "repeat_penalty",
            "presence_penalty", "frequency_penalty", "seed", "n_logit_bias",
            "logit_bias_tokens", "logit_bias_values",
        ]

    def test_field_count(self):
        assert len(BaseRTSamplingConfig._fields_) == 11

    def test_construction_with_values(self):
        sc = BaseRTSamplingConfig(
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=0.5,
            frequency_penalty=-0.25,
            seed=42,
        )
        assert abs(sc.temperature - 0.7) < 1e-6
        assert sc.top_k == 50
        assert abs(sc.top_p - 0.95) < 1e-6
        assert abs(sc.min_p - 0.05) < 1e-6
        assert abs(sc.repeat_penalty - 1.1) < 1e-6
        assert abs(sc.presence_penalty - 0.5) < 1e-6
        assert abs(sc.frequency_penalty - (-0.25)) < 1e-6
        assert sc.seed == 42

    def test_default_zeroed(self):
        sc = BaseRTSamplingConfig()
        assert sc.temperature == 0.0
        assert sc.top_k == 0
        assert sc.top_p == 0.0
        assert sc.presence_penalty == 0.0
        assert sc.frequency_penalty == 0.0
        assert sc.seed == 0
        assert sc.n_logit_bias == 0

    def test_size_is_reasonable(self):
        # 7 floats + 1 uint32 + 1 int32 (+ pad) + 2 pointers (8B each on 64-bit)
        # = 28 + 4 + 4 (+ 4 pad) + 16 = 56 bytes on 64-bit Apple Silicon
        assert ctypes.sizeof(BaseRTSamplingConfig) >= 56


class TestBaseRTGenerationStats:
    """Verify BaseRTGenerationStats struct layout."""

    def test_field_names(self):
        names = [f[0] for f in BaseRTGenerationStats._fields_]
        assert names == [
            "prompt_tokens", "generated_tokens",
            "prefill_time_ms", "decode_time_ms",
            "prefill_tokens_per_sec", "decode_tokens_per_sec",
        ]

    def test_field_count(self):
        assert len(BaseRTGenerationStats._fields_) == 6

    def test_roundtrip(self):
        gs = BaseRTGenerationStats()
        gs.prompt_tokens = 42
        gs.generated_tokens = 100
        gs.prefill_time_ms = 12.5
        gs.decode_time_ms = 800.0
        gs.prefill_tokens_per_sec = 3360.0
        gs.decode_tokens_per_sec = 125.0
        assert gs.prompt_tokens == 42
        assert gs.generated_tokens == 100
        assert abs(gs.prefill_time_ms - 12.5) < 1e-3


class TestBaseRTTranscribeStats:
    """Verify BaseRTTranscribeStats struct layout."""

    def test_field_names(self):
        names = [f[0] for f in BaseRTTranscribeStats._fields_]
        assert names == ["n_tokens", "audio_ms", "encode_ms", "decode_ms", "total_ms"]

    def test_field_count(self):
        assert len(BaseRTTranscribeStats._fields_) == 5

    def test_roundtrip(self):
        ts = BaseRTTranscribeStats()
        ts.n_tokens = 200
        ts.audio_ms = 30000.0
        ts.encode_ms = 50.0
        ts.decode_ms = 400.0
        ts.total_ms = 450.0
        assert ts.n_tokens == 200
        assert abs(ts.total_ms - 450.0) < 1e-3


# -------------------------------------------------------------------------
# Token callback type
# -------------------------------------------------------------------------


class TestTokenCallback:
    """Verify the BASERT_TOKEN_CALLBACK cfunctype."""

    def test_null_callback(self):
        cb = BASERT_TOKEN_CALLBACK(0)
        # A null callback should be falsy when cast
        assert not cb

    def test_callable_callback(self):
        called_with = []

        @BASERT_TOKEN_CALLBACK
        def my_cb(tid, text, ud):
            called_with.append((tid, text))
            return True

        # The wrapped callback should be truthy
        assert my_cb


# -------------------------------------------------------------------------
# Pythonic dataclass construction
# -------------------------------------------------------------------------


class TestModelConfigDataclass:
    """Test ModelConfig dataclass and _from_c conversion."""

    def test_construction(self):
        mc = ModelConfig(
            dim=2048, n_layers=24, n_heads=16, n_kv_heads=4,
            head_dim=128, q_dim=2048, kv_dim=512, ffn_dim=5504,
            vocab_size=32000, max_seq_len=4096, norm_eps=1e-5,
            rope_theta=10000.0, sliding_window_pattern=0,
            rope_local_theta=0.0, architecture="llama",
            enc_n_layers=0, enc_n_heads=0, enc_dim=0, enc_ffn_dim=0,
            n_mels=0, enc_max_seq_len=0,
        )
        assert mc.dim == 2048
        assert mc.architecture == "llama"
        assert mc.vocab_size == 32000

    def test_from_c_struct(self):
        c = BaseRTModelConfig()
        c.dim = 768
        c.n_layers = 12
        c.n_heads = 12
        c.n_kv_heads = 12
        c.head_dim = 64
        c.q_dim = 768
        c.kv_dim = 768
        c.ffn_dim = 3072
        c.vocab_size = 50257
        c.max_seq_len = 2048
        c.norm_eps = 1e-5
        c.rope_theta = 10000.0
        c.sliding_window_pattern = 0
        c.rope_local_theta = 0.0
        c.architecture = b"gpt2"
        c.enc_n_layers = 0
        c.enc_n_heads = 0
        c.enc_dim = 0
        c.enc_ffn_dim = 0
        c.n_mels = 0
        c.enc_max_seq_len = 0

        mc = ModelConfig._from_c(c)
        assert mc.dim == 768
        assert mc.n_layers == 12
        assert mc.vocab_size == 50257
        assert mc.architecture == "gpt2"
        assert mc.norm_eps == pytest.approx(1e-5)

    def test_from_c_strips_null_bytes_in_architecture(self):
        c = BaseRTModelConfig()
        c.architecture = b"qwen3\x00\x00\x00"
        mc = ModelConfig._from_c(c)
        assert mc.architecture == "qwen3"
        assert "\x00" not in mc.architecture


class TestGenerationStatsDataclass:
    """Test GenerationStats dataclass and _from_c conversion."""

    def test_construction(self):
        gs = GenerationStats(
            prompt_tokens=10, generated_tokens=50,
            prefill_time_ms=5.0, decode_time_ms=200.0,
            prefill_tokens_per_sec=2000.0, decode_tokens_per_sec=250.0,
        )
        assert gs.prompt_tokens == 10
        assert gs.generated_tokens == 50

    def test_from_c_struct(self):
        c = BaseRTGenerationStats()
        c.prompt_tokens = 15
        c.generated_tokens = 75
        c.prefill_time_ms = 3.0
        c.decode_time_ms = 300.0
        c.prefill_tokens_per_sec = 5000.0
        c.decode_tokens_per_sec = 250.0

        gs = GenerationStats._from_c(c)
        assert gs.prompt_tokens == 15
        assert gs.generated_tokens == 75
        assert gs.prefill_time_ms == pytest.approx(3.0)
        assert gs.decode_tokens_per_sec == pytest.approx(250.0)


class TestTranscribeStatsDataclass:
    """Test TranscribeStats dataclass and _from_c conversion."""

    def test_construction(self):
        ts = TranscribeStats(
            n_tokens=100, audio_ms=30000.0,
            encode_ms=50.0, decode_ms=400.0, total_ms=450.0,
        )
        assert ts.n_tokens == 100
        assert ts.total_ms == 450.0

    def test_from_c_struct(self):
        c = BaseRTTranscribeStats()
        c.n_tokens = 80
        c.audio_ms = 15000.0
        c.encode_ms = 25.0
        c.decode_ms = 200.0
        c.total_ms = 225.0

        ts = TranscribeStats._from_c(c)
        assert ts.n_tokens == 80
        assert ts.audio_ms == pytest.approx(15000.0)
        assert ts.total_ms == pytest.approx(225.0)


class TestTensorInfoDataclass:
    """Test TensorInfo dataclass."""

    def test_construction(self):
        ti = TensorInfo(index=0, name="model.embed_tokens.weight", dtype=7, raw_dtype="Q4_0")
        assert ti.index == 0
        assert ti.name == "model.embed_tokens.weight"
        assert ti.dtype == 7
        assert ti.raw_dtype == "Q4_0"


# -------------------------------------------------------------------------
# SamplingConfig helper via Model._make_sampling
# -------------------------------------------------------------------------


class TestMakeSampling:
    """Test Model._make_sampling static method."""

    def test_defaults(self):
        sc, anchor = baseRT.Model._make_sampling()
        assert sc.temperature == pytest.approx(0.0)
        assert sc.top_k == 40
        assert sc.top_p == pytest.approx(0.9)
        assert sc.min_p == pytest.approx(0.0)
        assert sc.repeat_penalty == pytest.approx(1.0)
        assert sc.presence_penalty == pytest.approx(0.0)
        assert sc.frequency_penalty == pytest.approx(0.0)
        assert sc.seed == 0
        assert sc.n_logit_bias == 0
        assert anchor is None

    def test_custom_values(self):
        sc, _anchor = baseRT.Model._make_sampling(
            temperature=1.2, top_k=100, top_p=0.95,
            min_p=0.05, repeat_penalty=1.3,
            presence_penalty=0.3, frequency_penalty=-0.2, seed=123,
        )
        assert sc.temperature == pytest.approx(1.2)
        assert sc.top_k == 100
        assert sc.top_p == pytest.approx(0.95)
        assert sc.min_p == pytest.approx(0.05)
        assert sc.repeat_penalty == pytest.approx(1.3)
        assert sc.presence_penalty == pytest.approx(0.3)
        assert sc.frequency_penalty == pytest.approx(-0.2)
        assert sc.seed == 123

    def test_greedy_defaults(self):
        # temperature=0 means greedy
        sc, _anchor = baseRT.Model._make_sampling(temperature=0.0)
        assert sc.temperature == pytest.approx(0.0)

    def test_logit_bias_population(self):
        sc, anchor = baseRT.Model._make_sampling(logit_bias={42: 5.0, 100: -3.5})
        assert sc.n_logit_bias == 2
        # Anchor must keep the backing arrays alive — without it the ctypes
        # pointers would dangle once _make_sampling returns.
        assert anchor is not None
        assert sc.logit_bias_tokens[0] in (42, 100)
        assert sc.logit_bias_tokens[1] in (42, 100)


# -------------------------------------------------------------------------
# Library path resolution (_find_library)
# -------------------------------------------------------------------------


class TestWindowsDriverHint:
    """What a load on Windows says when AMD's display driver is missing."""

    def test_says_to_install_amds_driver_when_system32_has_no_hip_runtime(self, tmp_path, monkeypatch):
        (tmp_path / "System32").mkdir()
        monkeypatch.setattr(baseRT.sys, "platform", "win32")
        monkeypatch.setenv("SystemRoot", str(tmp_path))
        hint = baseRT._windows_driver_hint()
        assert hint is not None
        assert "amdhip64_7.dll" in hint and "https://www.amd.com/en/support" in hint
        assert str(tmp_path / "System32") in hint
        (tmp_path / "System32" / "amdhip64_7.dll").write_bytes(b"MZ")
        assert baseRT._windows_driver_hint() is None

    def test_nothing_to_say_elsewhere(self, monkeypatch):
        monkeypatch.setattr(baseRT.sys, "platform", "linux")
        assert baseRT._windows_driver_hint() is None

    def test_a_refused_load_carries_the_hint(self, tmp_path, monkeypatch):
        (tmp_path / "System32").mkdir()
        monkeypatch.setattr(baseRT.sys, "platform", "win32")
        monkeypatch.setenv("SystemRoot", str(tmp_path))
        monkeypatch.setattr(baseRT, "_find_library", lambda: str(tmp_path / "baseRT.dll"))

        def refuse(path):
            raise OSError(f"Could not find module '{path}' (or one of its dependencies).")

        monkeypatch.setattr(baseRT.ctypes, "CDLL", refuse)
        with pytest.raises(OSError) as e:
            baseRT._load_lib()
        assert "or one of its dependencies" in str(e.value)
        assert "AMD's display driver" in str(e.value)


class TestFindLibrary:
    """Test the _find_library helper."""

    def test_env_override(self, tmp_path):
        fake_lib = tmp_path / "fake_libbaseRT.dylib"
        fake_lib.touch()
        with mock.patch.dict(os.environ, {"BASERT_LIB_PATH": str(fake_lib)}):
            result = _find_library()
            assert result == str(fake_lib)

    def test_env_override_takes_precedence_over_filesystem(self, tmp_path):
        # Even if the env path doesn't exist, _find_library returns it
        # (the validation happens later in ctypes.CDLL)
        fake_path = str(tmp_path / "nonexistent.dylib")
        with mock.patch.dict(os.environ, {"BASERT_LIB_PATH": fake_path}):
            result = _find_library()
            assert result == fake_path

    def test_raises_when_not_found(self, tmp_path, monkeypatch):
        # Clear every resolver input. In particular, isolate cwd so a shared
        # library produced by an earlier test/CI build cannot satisfy the
        # fallback lookup and make this test order-dependent.
        # Also hide any engine installed on this machine (~/.basert, Homebrew).
        monkeypatch.chdir(tmp_path)
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("baseRT.__file__", "/nonexistent/bindings/python/baseRT/__init__.py"), \
                 mock.patch("baseRT._installed_engine_dirs", return_value=[]):
                with pytest.raises(OSError, match="Cannot find"):
                    _find_library()

    def test_finds_library_bundled_in_wheel(self, tmp_path):
        # pip install basert: site-packages/baseRT/_engine/libbaseRT.*
        package_dir = tmp_path / "baseRT"
        (package_dir / "_engine").mkdir(parents=True)
        fake_lib = package_dir / "_engine" / _LIB_NAME
        fake_lib.touch()
        fake_init = package_dir / "__init__.py"
        fake_init.touch()
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("baseRT.__file__", str(fake_init)):
                assert _find_library() == str(fake_lib.resolve())

    def test_finds_library_in_install_dir(self, tmp_path, monkeypatch):
        # install.sh: $BASERT_INSTALL_DIR (default ~/.basert)
        monkeypatch.chdir(tmp_path)
        install_dir = tmp_path / "basert-install"
        install_dir.mkdir()
        fake_lib = install_dir / _LIB_NAME
        fake_lib.touch()
        with mock.patch.dict(os.environ, {"BASERT_INSTALL_DIR": str(install_dir)}, clear=True):
            with mock.patch("baseRT.__file__", "/nonexistent/bindings/python/baseRT/__init__.py"):
                assert _find_library() == str(fake_lib.resolve())

    def test_install_dir_outranks_working_directory(self, tmp_path, monkeypatch):
        # A library in the folder the script runs from must not shadow an
        # installed engine, or any project could ship its own libbaseRT.
        project = tmp_path / "project"
        (project / "build").mkdir(parents=True)
        (project / "build" / _LIB_NAME).touch()
        monkeypatch.chdir(project)
        install_dir = tmp_path / "basert-install"
        install_dir.mkdir()
        installed_lib = install_dir / _LIB_NAME
        installed_lib.touch()
        with mock.patch.dict(os.environ, {"BASERT_INSTALL_DIR": str(install_dir)}, clear=True):
            with mock.patch("baseRT.__file__", "/nonexistent/bindings/python/baseRT/__init__.py"):
                assert _find_library() == str(installed_lib.resolve())

    def test_finds_library_in_build_dir(self, tmp_path):
        # Simulate the project layout:
        # tmp_path/bindings/python/baseRT/__init__.py
        # tmp_path/build/libbaseRT.dylib
        build_dir = tmp_path / "build"
        build_dir.mkdir()
        fake_lib = build_dir / _LIB_NAME
        fake_lib.touch()

        bindings_dir = tmp_path / "bindings" / "python" / "baseRT"
        bindings_dir.mkdir(parents=True)

        # Patch the module's __file__ so Path(__file__) resolves relative to tmp_path
        fake_init = bindings_dir / "__init__.py"
        fake_init.touch()

        # We need to patch the `here` variable inside _find_library
        # The function does: here = Path(__file__).resolve().parent
        # We mock __file__ at the module level
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("baseRT.__file__", str(fake_init)):
                result = _find_library()
                assert result == str(fake_lib.resolve())

    def test_lib_name_constant(self):
        assert _lib_names()[0] == _LIB_NAME


# -------------------------------------------------------------------------
# Error handling
# -------------------------------------------------------------------------


class TestBaseRTError:
    """Test the BaseRTError exception class."""

    def test_is_runtime_error(self):
        assert issubclass(BaseRTError, RuntimeError)

    def test_message(self):
        err = BaseRTError("test error message")
        assert str(err) == "test error message"


class TestSetNeuralEngine:
    """The process-wide switch of the prefill's coprocessor split."""

    def test_passes_the_switch_to_the_engine(self):
        fake_lib = mock.MagicMock()
        with mock.patch("baseRT._get_lib", return_value=fake_lib):
            baseRT.set_neural_engine(False)
            baseRT.set_neural_engine(True)
        assert [c.args for c in fake_lib.baseRT_set_neural_engine.call_args_list] == [(0,), (1,)]


class TestCheckModel:
    """Test _check_model helper."""

    def test_raises_on_null_handle(self):
        # _check_model raises BaseRTError when handle is falsy
        with mock.patch("baseRT.get_error", return_value="model not found"):
            with pytest.raises(BaseRTError, match="Failed to load model: model not found"):
                baseRT._check_model(None)

    def test_raises_with_unknown_error_on_null_handle(self):
        with mock.patch("baseRT.get_error", return_value=None):
            with pytest.raises(BaseRTError, match="unknown error"):
                baseRT._check_model(None)

    def test_no_raise_on_valid_handle(self):
        # A non-null handle should not raise
        baseRT._check_model(ctypes.c_void_p(0x1234))


# -------------------------------------------------------------------------
# Model loading with nonexistent model
# -------------------------------------------------------------------------


class TestModelLoadError:
    """Test that loading a nonexistent model raises an appropriate error."""

    def test_nonexistent_model_raises(self):
        """Loading a nonexistent model should raise either OSError (lib not found)
        or BaseRTError (lib found but model load fails)."""
        with pytest.raises((OSError, BaseRTError)):
            baseRT.Model("/nonexistent/path/to/model.base")


# -------------------------------------------------------------------------
# Version constant
# -------------------------------------------------------------------------


class TestVersion:
    def test_version_string(self):
        assert isinstance(baseRT.__version__, str)
        parts = baseRT.__version__.split(".")
        assert len(parts) == 3
        # All parts should be numeric
        for p in parts:
            assert p.isdigit()


# -------------------------------------------------------------------------
# Struct size consistency checks
# -------------------------------------------------------------------------


class TestStructSizes:
    """Sanity check that struct sizes are within expected ranges.

    These are not exact because padding may vary, but they catch
    egregious mismatches (e.g., accidentally duplicating fields).
    """

    def test_model_config_size(self):
        # Exact sizeof(BaseRTModelConfig) from include/baseRT/types.h; the
        # library cross-check happens at import via baseRT_model_config_sizeof.
        # Must match the Rust mirror test (bindings/rust/baseRT-sys).
        assert ctypes.sizeof(BaseRTModelConfig) == 2208

    def test_sampling_config_size(self):
        size = ctypes.sizeof(BaseRTSamplingConfig)
        # 5 floats + 2 floats (presence/freq) + 1 uint32 + 1 int32 + padding +
        # 2 pointers (8 bytes each on 64-bit) ≈ 56 bytes
        assert size >= 56
        assert size <= 80

    def test_generation_stats_size(self):
        size = ctypes.sizeof(BaseRTGenerationStats)
        # 2 ints + 4 floats = 24 bytes
        assert size >= 24
        assert size <= 48

    def test_transcribe_stats_size(self):
        size = ctypes.sizeof(BaseRTTranscribeStats)
        # 1 int + 4 floats = 20 bytes
        assert size >= 20
        assert size <= 40


# -------------------------------------------------------------------------
# _get_lib caching
# -------------------------------------------------------------------------


def _make_mock_model():
    """Build a Model backed by a MagicMock C library (no GPU/model file).

    baseRT_load_model returns a truthy fake handle so __init__ succeeds; every
    other native symbol is a MagicMock attribute the tests configure as needed.
    """
    fake_lib = mock.MagicMock()
    fake_lib.baseRT_load_model.return_value = 0xABCD  # truthy fake handle
    with mock.patch("baseRT._get_lib", return_value=fake_lib):
        m = baseRT.Model("dummy.base")
    return m, fake_lib


class TestCallbackInitiatedClose:
    """Issue 1: close() from within a direct-path callback must be rejected
    BEFORE any lifecycle state changes (no half-closed model)."""

    def test_close_in_callback_raises_before_state_change(self):
        m, _lib = _make_mock_model()
        original_handle = m._handle

        # Simulate being inside a direct generate/transcribe callback on this
        # thread (the trampoline calls enter_callback around the user callback).
        m._handle_lock.enter_callback()
        try:
            with pytest.raises(BaseRTError):
                m.close()
        finally:
            m._handle_lock.exit_callback()

        # The rejection must have happened at the TOP of close(): no lifecycle
        # state may have been mutated.
        assert m._closing is False
        assert m._handle == original_handle
        assert m._pending_free_handle is None

        # And the model is still fully usable (a guarded method does not raise
        # "model is closed").
        _ = m.position  # would raise BaseRTError if _ensure_open saw it closed

    def test_normal_close_still_works(self):
        m, lib = _make_mock_model()
        # Not inside a callback -> depth 0 -> close proceeds normally.
        m.close()
        assert m._closing is True
        assert m._handle is None
        assert m._pending_free_handle is None
        lib.baseRT_free_model.assert_called_once_with(0xABCD)

    def test_is_reentrant_helper(self):
        lock = baseRT._ReentrancyGuardedLock()
        assert lock.is_reentrant() is False
        assert lock.in_callback() is False
        lock.enter_callback()
        try:
            assert lock.is_reentrant() is True
            assert lock.in_callback() is True
        finally:
            lock.exit_callback()
        assert lock.is_reentrant() is False


class TestStreamLifecycle:
    """Stream-start lifecycle hardening:

    * A stream worker QUEUED on _handle_lock that gets cancelled while it waits
      must skip baseRT_generate entirely (not burn GPU on a dead stream), yet
      still fire its done event and queue sentinel so nothing hangs.
    * stream() must reject a callback-initiated start and a start on a closing
      model BEFORE registering a worker / mutating lifecycle state.
    """

    def test_queued_then_cancelled_worker_skips_generate(self):
        m, lib = _make_mock_model()

        # Hold _handle_lock so the stream worker QUEUES behind it, exactly as if
        # another handle call were in flight ahead of it.
        m._handle_lock.acquire()

        results = []

        def consume():
            results.append(list(m.stream([1, 2, 3])))

        consumer = threading.Thread(target=consume, daemon=True)
        consumer.start()

        # Wait until the worker has registered and is blocked on the lock.
        deadline = time.time() + 5
        while not m._streams and time.time() < deadline:
            time.sleep(0.005)
        assert m._streams, "stream worker never registered"
        cancel, _worker, done = m._streams[0]

        # Cancel while the worker is still QUEUED, THEN release the lock so it
        # acquires it and re-checks the cancel flag before the native call.
        cancel.set()
        m._handle_lock.release()

        consumer.join(timeout=5)
        assert not consumer.is_alive(), "consumer never completed"

        # The worker acquired the lock, saw the cancel flag set, and skipped
        # generation instead of entering baseRT_generate.
        lib.baseRT_generate.assert_not_called()
        # Early-out path still fired the completion event and queue sentinel.
        assert done.is_set()
        assert results == [[]]  # sentinel delivered, no tokens yielded
        assert m._streams == []  # consumer deregistered the entry

    def test_stream_in_callback_raises_before_register(self):
        m, lib = _make_mock_model()

        # Simulate being inside a direct generate/transcribe callback on this
        # thread; starting a stream must be rejected up front.
        m._handle_lock.enter_callback()
        try:
            with pytest.raises(BaseRTError):
                next(m.stream([1, 2, 3]))
        finally:
            m._handle_lock.exit_callback()

        # No worker registered, no native call issued.
        assert m._streams == []
        lib.baseRT_generate.assert_not_called()

    def test_stream_while_closing_raises_before_register(self):
        m, lib = _make_mock_model()
        m._closing = True  # model is shutting down

        with pytest.raises(BaseRTError):
            next(m.stream([1, 2, 3]))

        assert m._streams == []
        lib.baseRT_generate.assert_not_called()


class TestCompoundMethodStableHandle:
    """Issue 2: a compound guarded method captures the handle into a local and
    uses it for every native call, even if self._handle is cleared mid-method."""

    def test_embed_uses_captured_handle(self):
        m, lib = _make_mock_model()
        original_handle = m._handle
        seen = []

        # The first native call clears the self._handle ATTRIBUTE, mimicking a
        # concurrent close() that took ownership between the two native calls.
        def dim_side_effect(handle):
            m._handle = None
            return 4

        def embed_side_effect(handle, arr, n, out, max_dims):
            seen.append(handle)
            return max_dims

        lib.baseRT_embedding_dim.side_effect = dim_side_effect
        lib.baseRT_embed.side_effect = embed_side_effect

        result = m.embed([1, 2, 3])

        # The second native call must have received the still-valid captured
        # handle, NOT the cleared None attribute.
        assert seen == [original_handle]
        assert len(result) == 4

    def test_tensors_uses_captured_handle(self):
        m, lib = _make_mock_model()
        original_handle = m._handle
        seen = []

        def count_side_effect(handle):
            m._handle = None  # concurrent close() clears the attribute
            return 2

        lib.baseRT_tensor_count.side_effect = count_side_effect
        lib.baseRT_tensor_name.side_effect = lambda h, i: seen.append(h) or b"t"
        lib.baseRT_tensor_raw_dtype.side_effect = lambda h, i: b"Q4_0"
        lib.baseRT_tensor_dtype.side_effect = lambda h, i: 7

        infos = m.tensors()

        assert len(infos) == 2
        # Every per-index call saw the captured handle, never None.
        assert seen == [original_handle, original_handle]


class TestGetLib:
    """Test _get_lib lazy loading and caching."""

    def test_get_lib_caches(self):
        """Calling _get_lib twice should return the same object (if lib loads)."""
        # We can only test the caching logic if the lib was already loaded or
        # if we mock it. Let's test with a mock.
        sentinel = object()
        with mock.patch("baseRT._lib", sentinel):
            result = baseRT._get_lib()
            assert result is sentinel

    def test_get_lib_calls_load_when_none(self):
        fake_lib = mock.MagicMock()
        with mock.patch("baseRT._lib", None):
            with mock.patch("baseRT._load_lib", return_value=fake_lib) as load_mock:
                with mock.patch("baseRT._setup_signatures") as setup_mock:
                    result = baseRT._get_lib()
                    load_mock.assert_called_once()
                    setup_mock.assert_called_once_with(fake_lib)


# -------------------------------------------------------------------------
# Mixed-version engine: the binding and the installed library disagree on
# sizeof(BaseRTModelConfig)
# -------------------------------------------------------------------------

# Every C symbol the binding resolves: _setup_signatures touches each one, so
# the stand-in engine exports all of them (never called here).
_BINDING_SOURCE = (_BINDINGS_DIR / "baseRT" / "__init__.py").read_text()
_ALL_SYMBOLS = sorted(set(re.findall(r"\bbaseRT_[A-Za-z0-9_]+\b", _BINDING_SOURCE)))

# The previous layout (0.5.2, before the qwen4_exp block) ends where the first
# appended field begins.
_OLD_SIZE = BaseRTModelConfig.hc_count.offset

_IMPLEMENTED = {
    "baseRT_load_model",
    "baseRT_free_model",
    "baseRT_get_error",
    "baseRT_version_string",
    "baseRT_model_config_sizeof",
    "baseRT_get_config",
    "baseRT_get_config_into",
}


def _build_old_engine(tmp_path: Path, *, sized_getter: bool) -> str:
    """Compile an engine built against the previous header, with or without the sized getter."""
    off = lambda f: getattr(BaseRTModelConfig, f).offset  # noqa: E731
    stubs = "\n".join(f"void {s}(void) {{}}" for s in _ALL_SYMBOLS if s not in _IMPLEMENTED)
    sized = (
        """
size_t baseRT_get_config_into(void *m, void *out, size_t out_size) {
    size_t n = out_size < OLD_SIZE ? out_size : OLD_SIZE;
    if (!m) { memset(out, 0, out_size); return OLD_SIZE; }
    memcpy(out, &g_cfg, n);
    if (out_size > n) memset((unsigned char *)out + n, 0, out_size - n);
    return OLD_SIZE;
}"""
        if sized_getter
        else ""
    )
    src = f"""
#include <stddef.h>
#include <string.h>
#define OLD_SIZE {_OLD_SIZE}
typedef struct {{ unsigned char b[OLD_SIZE]; }} OldConfig;
static OldConfig g_cfg;
static void fill(void) {{
    unsigned int v;
    memset(&g_cfg, 0, sizeof g_cfg);
    v = 4096u;   memcpy(g_cfg.b + {off("dim")}, &v, 4);
    v = 32u;     memcpy(g_cfg.b + {off("n_layers")}, &v, 4);
    v = 151936u; memcpy(g_cfg.b + {off("vocab_size")}, &v, 4);
    memcpy(g_cfg.b + {off("architecture")}, "qwen3", 6);
    /* _gptoss_pad, the old struct's last byte: a copy that stops short shows here */
    g_cfg.b[OLD_SIZE - 1] = 0xA5;
}}
void *baseRT_load_model(const char *p, const char *k, int c) {{ (void)p; (void)k; (void)c; fill(); return &g_cfg; }}
void baseRT_free_model(void *m) {{ (void)m; }}
const char *baseRT_get_error(void) {{ return "stand-in engine"; }}
const char *baseRT_version_string(void) {{ return "0.5.2-stand-in"; }}
size_t baseRT_model_config_sizeof(void) {{ return OLD_SIZE; }}
OldConfig baseRT_get_config(void *m) {{ (void)m; return g_cfg; }}
{sized}
{stubs}
"""
    tag = "sized" if sized_getter else "legacy"
    src_path = tmp_path / f"engine-{tag}.c"
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_path = tmp_path / f"libbaseRT-prev-{tag}.{ext}"
    src_path.write_text(src)
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(lib_path), str(src_path)], check=True)
    return str(lib_path)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler for the stand-in engine")
class TestMixedVersionEngine:
    """A newer binding over an engine still on the previous BaseRTModelConfig layout.

    The struct only ever grows by appended fields and baseRT_get_config_into
    copies the caller's size (zeros past the library's own struct), so such an
    engine must load and read the fields the two share. Only the by-value
    baseRT_get_config fallback needs the exact size. The stand-in engine is
    compiled with ``cc`` (the toolchain ``make shared`` needs anyway).
    """

    def test_previous_layout_is_smaller_than_the_mirror(self):
        assert _OLD_SIZE == 1792
        assert ctypes.sizeof(BaseRTModelConfig) > _OLD_SIZE

    def test_sized_getter_loads_and_appended_fields_read_zero(self, tmp_path):
        lib_path = _build_old_engine(tmp_path, sized_getter=True)
        with mock.patch.dict(os.environ, {"BASERT_LIB_PATH": lib_path}), mock.patch("baseRT._lib", None):
            lib = baseRT._get_lib()  # the size check must accept the smaller engine
            assert lib.baseRT_model_config_sizeof() == _OLD_SIZE

            m = baseRT.Model("any.base")
            try:
                cfg = m.config
                assert cfg.dim == 4096
                assert cfg.n_layers == 32
                assert cfg.vocab_size == 151936
                assert cfg.architecture == "qwen3"

                # Through the raw sized getter, into a full-size mirror that
                # starts out all ones: only the engine's zero-fill can clear it.
                c = BaseRTModelConfig()
                ctypes.memset(ctypes.addressof(c), 0xFF, ctypes.sizeof(c))
                lib_size = lib.baseRT_get_config_into(m._handle, ctypes.byref(c), ctypes.sizeof(c))
                assert lib_size == _OLD_SIZE
                assert c.dim == 4096
                assert c._gptoss_pad == 0xA5  # the old struct's last byte arrived
                raw = bytes(c)
                assert raw[_OLD_SIZE:] == b"\x00" * (ctypes.sizeof(c) - _OLD_SIZE)
                assert c.hc_count == 0
                assert c.indexer_n_heads == 0
                assert list(c.ngram_mult) == [0, 0, 0, 0]
            finally:
                m.close()

    def test_without_sized_getter_another_size_is_still_refused(self, tmp_path):
        lib_path = _build_old_engine(tmp_path, sized_getter=False)
        with mock.patch.dict(os.environ, {"BASERT_LIB_PATH": lib_path}), mock.patch("baseRT._lib", None):
            with pytest.raises(RuntimeError, match="layout drift"):
                baseRT.Model("any.base")
            # The refused library was not cached: a caller that catches the
            # error and retries is refused again, not handed the half-declared
            # library and its by-value getter.
            assert baseRT._lib is None
            with pytest.raises(RuntimeError, match="layout drift"):
                baseRT._get_lib()
