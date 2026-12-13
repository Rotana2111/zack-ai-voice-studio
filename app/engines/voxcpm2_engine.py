"""VoxCPM 2 AI Speech Engine Adapter — GPU-Optimized 48 kHz Multilingual TTS, Cloning & Voice Design."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from app.core.hardware import get_hardware_snapshot, release_gpu_memory
from app.core.models import (
    EngineCapabilities,
    EngineId,
    GenerationRequest,
    GenerationResult,
    RENDER_MODE_PRESETS,
    RenderMode,
    RenderStage,
)
from app.engines.base import BaseTTSEngine, EngineStatus
from app.services.audio_processor import AudioProcessor
from app.services.cache_manager import CacheManager

logger = logging.getLogger("zack_studio.engines.voxcpm2")


def _configure_cuda_performance() -> None:
    """Enable PyTorch TensorCore TF32 & high-precision matmul (keep cudnn.benchmark=False for variable-length audio!)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # Variable-length 1D convs in AudioVAE/LocEnc re-benchmark on every new length if True (+10-20s/chunk!)
            torch.backends.cudnn.benchmark = False
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
    except Exception:
        pass


def _patch_minicpm_fast_step_attention(tts_model: Any) -> int:
    """Patch MiniCPMAttention.forward_step to slice active KV length [:pos+1] with attn_mask=None.

    Mathematically identical to masking out unused slots in StaticKVCache, while eliminating
    full 8,192-slot attention scans and boolean mask allocations on every token step.
    """
    import types
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    patched = 0
    try:
        from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb  # type: ignore
    except Exception:
        return 0

    def _make_fast_forward_step(attn_mod):
        def _fast_forward_step(self, hidden_states, position_emb, position_id, kv_cache):
            bsz, _ = hidden_states.size()
            query_states = self.q_proj(hidden_states).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)

            if position_emb is not None:
                cos, sin = position_emb
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            key_cache, value_cache = kv_cache
            pos_int = int(position_id.item()) if torch.is_tensor(position_id) else int(position_id)
            key_cache[:, :, pos_int : pos_int + 1, :] = key_states
            value_cache[:, :, pos_int : pos_int + 1, :] = value_states

            # Slice strictly to active prefix [:pos_int + 1] -> no attn_mask needed, fused SDPA enabled
            k_active = key_cache[:, :, : pos_int + 1, :]
            v_active = value_cache[:, :, : pos_int + 1, :]

            attn_output = F.scaled_dot_product_attention(
                query_states,
                k_active,
                v_active,
                attn_mask=None,
                is_causal=False,
                enable_gqa=True,
            )
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, self.num_heads * self.head_dim)
            return self.o_proj(attn_output)

        return types.MethodType(_fast_forward_step, attn_mod)

    for lm_name in ("base_lm", "residual_lm"):
        lm = getattr(tts_model, lm_name, None)
        if lm is None:
            continue
        for layer in getattr(lm, "layers", []):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "forward_step"):
                attn.forward_step = _make_fast_forward_step(attn)
                patched += 1
    return patched


def _optimize_low_vram_layout(
    tts_model: Any, target_device: str = "cuda", compact_kv_len: int = 2048
) -> None:
    """Place VoxCPM2 directly into a ~4.05 GiB steady-state GPU layout (zero WDDM paging on 6-8 GB GPUs).

    When loaded with `device="cpu"` first, this moves ONLY the active compute submodules onto CUDA in BF16
    so peak VRAM NEVER spikes above ~4.55 GiB (avoiding Windows WDDM silent weight eviction to System RAM!):
    - Compact StaticKVCache 8192 -> 2048 (-227 MiB VRAM; plenty of headroom for Khmer/multilingual tokens).
    - Keep prefill-only base_lm.embed_tokens (301 MiB) on CPU (<0.5 ms per chunk).
    - Keep AudioVAE (380 MiB) on CPU during LM+DiT steps, and transiently run BF16 streaming GPU decode.
    """
    import gc
    import types
    import torch  # type: ignore

    lm_dtype = torch.bfloat16 if (target_device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    tts_model.device = target_device
    tts_model.config.device = target_device
    tts_model.config.dtype = "bfloat16" if lm_dtype == torch.bfloat16 else "float16"

    # 1. Move active compute modules selectively onto GPU (never uploading embed_tokens or audio_vae!)
    for child_name, child_mod in tts_model.named_children():
        if child_name == "audio_vae":
            continue
        if child_name == "base_lm":
            for lm_child_name, lm_child_mod in child_mod.named_children():
                if lm_child_name == "embed_tokens":
                    lm_child_mod.to("cpu", dtype=lm_dtype)
                else:
                    lm_child_mod.to(target_device, dtype=lm_dtype)
            # Move any direct buffers/parameters on base_lm (e.g. rope_emb)
            for buf_name, buf in list(child_mod._buffers.items()):
                if buf is not None:
                    child_mod._buffers[buf_name] = buf.to(target_device)
        else:
            child_mod.to(target_device, dtype=lm_dtype)

    # 2. Create compact StaticKVCache on GPU (2048 slots = ~75 MiB vs 302 MiB default!)
    for lm_name in ("base_lm", "residual_lm"):
        lm = getattr(tts_model, lm_name, None)
        if lm is not None and hasattr(lm, "setup_cache"):
            lm.setup_cache(1, compact_kv_len, target_device, lm_dtype)
    tts_model.config.max_length = compact_kv_len

    # 3. Wrap CPU-resident prefill-only embed_tokens
    base_lm = getattr(tts_model, "base_lm", None)
    if base_lm is not None and hasattr(base_lm, "embed_tokens"):
        emb = base_lm.embed_tokens
        orig_emb_fwd = emb.forward

        def _cpu_embed_forward(self_emb, input_ids):
            out = orig_emb_fwd(input_ids.to("cpu"))
            return out.to(target_device, dtype=lm_dtype, non_blocking=True)

        emb.forward = types.MethodType(_cpu_embed_forward, emb)

    # 4. Transient BF16 GPU streaming AudioVAE
    if hasattr(tts_model, "audio_vae"):
        vae = tts_model.audio_vae
        vae_dtype = lm_dtype
        vae.to("cpu", dtype=vae_dtype)
        orig_encode = vae.encode
        orig_decode = vae.decode

        def _fast_encode(audio_data, sample_rate):
            # Reference encoding runs ONCE per voice profile and is cached by CacheManager.
            # Keeping it on CPU avoids pushing peak reserved VRAM past the Windows WDDM ceiling!
            with torch.inference_mode():
                vae.to("cpu", dtype=torch.float32)
                return orig_encode(audio_data.to("cpu", dtype=torch.float32), sample_rate)

        def _fast_decode(z):
            with torch.inference_mode():
                try:
                    if target_device == "cuda":
                        torch.cuda.empty_cache()
                    vae.to(target_device, dtype=vae_dtype)
                    t_len = z.shape[-1]
                    if t_len <= 16 or not hasattr(vae, "streaming_decode"):
                        return orig_decode(z.to(target_device, dtype=vae_dtype)).to(torch.float32).cpu()
                    with vae.streaming_decode() as dec:
                        parts = []
                        for start in range(0, t_len, 16):
                            chunk_z = z[..., start : start + 16].to(target_device, dtype=vae_dtype)
                            parts.append(dec.decode_chunk(chunk_z).to(torch.float32).cpu())
                        return torch.cat(parts, dim=-1)
                except RuntimeError as exc:
                    logger.warning("GPU AudioVAE decode fallback to CPU: %s", exc)
                    vae.to("cpu", dtype=torch.float32)
                    release_gpu_memory()
                    return orig_decode(z.to("cpu", dtype=torch.float32))
                finally:
                    vae.to("cpu")
                    release_gpu_memory()

        vae.encode = _fast_encode
        vae.decode = _fast_decode

    gc.collect()
    release_gpu_memory()
    # Brief transient 1024x1024 BF16 pulse (<4 MB, immediately freed) to wake GPU out of idle P-state
    if target_device == "cuda":
        try:
            with torch.inference_mode():
                w = torch.full((1024, 1024), 0.01, device="cuda", dtype=lm_dtype)
                for _ in range(6):
                    _ = w @ w
                del w
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


class VoxCPM2Engine(BaseTTSEngine):
    """GPU-optimized adapter for OpenBMB VoxCPM 2 (48 kHz, 30 languages incl. Khmer, prompt-cached cloning, voice design)."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.VOXCPM2.value,
        display_name="VoxCPM 2",
        version="2.0 (2B)",
        repo_id="openbmb/VoxCPM2",
        license_name="Apache-2.0",
        license_verified=True,
        commercial_use_allowed=True,
        native_sample_rate=48000,
        supports_zero_shot_cloning=True,
        supports_cross_lingual_cloning=True,
        supports_voice_design=True,
        supports_emotion_control=True,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Khmer",
            "Chinese Mandarin",
            "Japanese",
            "Korean",
            "Thai",
            "Vietnamese",
            "Indonesian",
            "Malay",
            "Filipino",
            "Burmese",
            "Lao",
            "Hindi",
            "Arabic",
            "French",
            "German",
            "Spanish",
            "Portuguese",
            "Italian",
            "Russian",
            "Turkish",
            "Dutch",
            "Swedish",
            "Danish",
            "Norwegian",
            "Finnish",
            "Greek",
            "Polish",
            "Hebrew",
            "Swahili",
        ],
        min_vram_gb=6.0,
        min_ram_gb=12.0,
        estimated_size_gb=4.9,
        runtime_package="voxcpm",
        khmer_support_note="Officially supported (km) — 30-language multilingual backbone",
        description=(
            "Primary 48 kHz tokenizer-free diffusion TTS, controllable/ultimate voice cloning, "
            "and natural-language voice design supporting 30 languages including Khmer."
        ),
    )

    def __init__(
        self,
        model_dir: Path,
        cache_manager: Optional[CacheManager] = None,
        low_vram_mode: str = "auto",
        anchor_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(model_dir)
        self._cache = cache_manager or CacheManager()
        self._low_vram_mode = low_vram_mode
        self._low_vram_active = False
        self._anchor_dir = Path(anchor_dir) if anchor_dir else (Path(model_dir) / "_preset_anchors")

    def set_cache_manager(self, cache_manager: CacheManager) -> None:
        self._cache = cache_manager

    def set_low_vram_mode(self, mode: str) -> None:
        self._low_vram_mode = mode

    def get_preset_anchor_path(self, voice_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", (voice_id or "default").strip()) or "default"
        return self._anchor_dir / f"{safe}.wav"

    def clear_preset_anchor(self, voice_id: str) -> bool:
        p = self.get_preset_anchor_path(voice_id)
        if p.exists():
            p.unlink(missing_ok=True)
            return True
        return False

    @staticmethod
    def _seed_for_voice(voice_id: str) -> int:
        seed = int(hashlib.sha256((voice_id or "default").encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
        try:
            import torch  # type: ignore

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass
        return seed

    def _save_anchor_clip(self, arr: np.ndarray, sr: int, voice_id: str) -> Optional[str]:
        """Persist a clean 2.0-7.0s reference anchor WAV from Chunk 1 to lock speaker identity across all chunks."""
        if arr is None or arr.size == 0 or sr <= 0:
            return None
        trimmed = AudioProcessor.trim_silence_array(arr, sr, threshold_db=-42.0, pad_ms=80)
        if trimmed.size < int(sr * 1.2):
            trimmed = arr
        max_samples = int(sr * 7.0)
        clip = trimmed[:max_samples]
        if clip.size < int(sr * 0.8):
            return None
        self._anchor_dir.mkdir(parents=True, exist_ok=True)
        anchor_path = self.get_preset_anchor_path(voice_id)
        self.write_wav(clip, sr, anchor_path)
        return str(anchor_path)

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def get_preset_voices(self) -> List[Dict[str, str]]:
        """Curated multilingual & 30+ Khmer Voice-Design character presets (each anchor-locked on VoxCPM 2).

        NOTE: VoxCPM 2 is a tokenizer-free Voice-Design & Zero-Shot Cloning model (not a fixed speaker-ID table).
        Each preset maps to a distinct verified voice-design prompt + deterministic seed + persistent anchor WAV
        so voice identity stays 100% consistent across every sentence and chunk.
        """
        return [
            # --- 15 KHMER MALE CHARACTERS ---
            {"id": "voxcpm2_km_sokha", "name": "Sokha – Warm Narrator", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Warm Narrator", "narration_style": "Story Narrator", "description": "Warm, rich Cambodian male voice ideal for audiobooks and storytelling.", "prompt": "A warm adult Cambodian male narrator, rich resonant clear voice, steady storytelling cadence"},
            {"id": "voxcpm2_km_dara", "name": "Dara – Young Male", "gender": "Male", "language": "Khmer", "age_style": "Young", "voice_type": "Voice Design (Anchor Lock)", "style": "Young / Earnest", "narration_style": "Story Narrator", "description": "Bright, earnest young Khmer male voice ideal for youth protagonists.", "prompt": "A young male speaker in his late teens, bright earnest clear natural voice"},
            {"id": "voxcpm2_km_vicheka", "name": "Vicheka – Professional Male", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Professional", "narration_style": "News Presenter", "description": "Polished, articulate adult male voice for corporate and educational content.", "prompt": "A polished professional adult male speaker, crisp clear articulate studio voice"},
            {"id": "voxcpm2_km_piseth", "name": "Piseth – Deep Mature Male", "gender": "Male", "language": "Khmer", "age_style": "Mature", "voice_type": "Voice Design (Anchor Lock)", "style": "Deep / Wise", "narration_style": "Story Narrator", "description": "Deep, grounded mature male voice ideal for fathers, mentors, and authority roles.", "prompt": "A deep mature male speaker, resonant warm fatherly voice, calm measured delivery"},
            {"id": "voxcpm2_km_rithy", "name": "Rithy – Friendly Male", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Friendly", "narration_style": "Conversational", "description": "Approachable, friendly Khmer male voice for tutorials and podcasts.", "prompt": "A friendly approachable adult male host, pleasant smiling clear conversational voice"},
            {"id": "voxcpm2_km_borey", "name": "Borey – Confident Male", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Confident", "narration_style": "Documentary Narrator", "description": "Strong, confident male voice for explainers, commercials, and narration.", "prompt": "A confident strong adult male presenter, steady bold clear broadcast voice"},
            {"id": "voxcpm2_km_sovann", "name": "Sovann – Calm Storyteller", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Calm", "narration_style": "Story Narrator", "description": "Soothing, unhurried male storyteller ideal for bedtime and historical tales.", "prompt": "A calm soothing male storyteller, gentle smooth voice, relaxed unhurried pacing"},
            {"id": "voxcpm2_km_visal", "name": "Visal – Energetic Male", "gender": "Male", "language": "Khmer", "age_style": "Young", "voice_type": "Voice Design (Anchor Lock)", "style": "Energetic", "narration_style": "Conversational", "description": "Lively, upbeat young male voice for dynamic videos and YouTube narration.", "prompt": "An energetic upbeat young male speaker, lively expressive clear enthusiastic voice"},
            {"id": "voxcpm2_km_chantha", "name": "Chantha – Gentle Male", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Gentle", "narration_style": "Story Narrator", "description": "Soft-spoken, kind male voice for emotional narration and heartfelt dialogue.", "prompt": "A gentle kind soft-spoken adult male speaker, tender warm clear natural voice"},
            {"id": "voxcpm2_km_ratanak", "name": "Ratanak – Documentary Narrator", "gender": "Male", "language": "Khmer", "age_style": "Mature", "voice_type": "Voice Design (Anchor Lock)", "style": "Documentary", "narration_style": "Documentary Narrator", "description": "Cinematic documentary narrator with gravitas and clear Khmer diction.", "prompt": "A mature male documentary narrator, cinematic deep clear authoritative yet warm voice"},
            {"id": "voxcpm2_km_makara", "name": "Makara – News Presenter", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Broadcast / News", "narration_style": "News Presenter", "description": "Formal broadcast news anchor with crisp articulation and steady cadence.", "prompt": "A professional male broadcast news presenter, crisp formal clear studio articulation"},
            {"id": "voxcpm2_km_vibol", "name": "Vibol – Authoritative Male", "gender": "Male", "language": "Khmer", "age_style": "Mature", "voice_type": "Voice Design (Anchor Lock)", "style": "Authoritative", "narration_style": "Documentary Narrator", "description": "Commanding, firm male voice suited for leadership speeches and history.", "prompt": "A commanding authoritative mature male speaker, firm resonant powerful studio voice"},
            {"id": "voxcpm2_km_samnang", "name": "Samnang – Natural Conversational", "gender": "Male", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Natural", "narration_style": "Conversational", "description": "Everyday natural Khmer male voice for dialogues and vlogs.", "prompt": "A natural everyday adult male speaker, relaxed authentic conversational tone"},
            {"id": "voxcpm2_km_rotha", "name": "Rotha – Dramatic Narrator", "gender": "Male", "language": "Khmer", "age_style": "Mature", "voice_type": "Voice Design (Anchor Lock)", "style": "Dramatic", "narration_style": "Story Narrator", "description": "Expressive dramatic male narrator for suspense, legends, and cinema trailers.", "prompt": "A dramatic expressive male narrator, theatrical rich deep voice with emotional weight"},
            {"id": "voxcpm2_km_chenda", "name": "Chenda – Elderly Male", "gender": "Male", "language": "Khmer", "age_style": "Elderly", "voice_type": "Voice Design (Anchor Lock)", "style": "Elderly / Wise", "narration_style": "Elderly Man", "description": "Warm elderly grandfatherly male voice with gentle wisdom and slower cadence.", "prompt": "An elderly grandfatherly male speaker in his seventies, warm slightly raspy gentle wise voice, slow steady pace"},

            # --- 15 KHMER FEMALE CHARACTERS ---
            {"id": "voxcpm2_km_sreymom", "name": "Sreymom – Warm Narrator", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Warm Narrator", "narration_style": "Story Narrator", "description": "Warm, comforting Khmer female narrator ideal for stories and mothers.", "prompt": "A warm comforting adult female narrator, gentle soothing clear natural storytelling voice"},
            {"id": "voxcpm2_km_sophea", "name": "Sophea – Professional Female", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Professional", "narration_style": "News Presenter", "description": "Confident, articulate female voice for business, e-learning, and explainers.", "prompt": "A confident professional adult female presenter, crisp clear polished studio voice"},
            {"id": "voxcpm2_km_bopha", "name": "Bopha – Gentle Female", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Gentle", "narration_style": "Story Narrator", "description": "Delicate, gentle female voice for heartfelt stories and poetic narration.", "prompt": "A gentle delicate female speaker, soft sweet warm natural voice, calm delivery"},
            {"id": "voxcpm2_km_malika", "name": "Malika – Young Female", "gender": "Female", "language": "Khmer", "age_style": "Young", "voice_type": "Voice Design (Anchor Lock)", "style": "Young / Bright", "narration_style": "Conversational", "description": "Youthful, bright Khmer female voice for young characters and modern content.", "prompt": "A young woman in her early twenties, bright lively clear friendly natural voice"},
            {"id": "voxcpm2_km_davy", "name": "Davy – Natural Storyteller", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Storytelling", "narration_style": "Story Narrator", "description": "Engaging natural female storyteller with authentic expressive pacing.", "prompt": "An engaging female storyteller, warm expressive natural voice with clear rhythmic pacing"},
            {"id": "voxcpm2_km_kunthea", "name": "Kunthea – Calm Narrator", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Calm", "narration_style": "Story Narrator", "description": "Serene, peaceful female voice for meditation, guides, and calm audiobooks.", "prompt": "A serene calm adult female narrator, peaceful smooth soft voice, unhurried cadence"},
            {"id": "voxcpm2_km_sovannary", "name": "Sovannary – Mature Female", "gender": "Female", "language": "Khmer", "age_style": "Mature", "voice_type": "Voice Design (Anchor Lock)", "style": "Mature / Poised", "narration_style": "Documentary Narrator", "description": "Poised, mature female voice with warmth and elegance.", "prompt": "A poised mature female speaker in her forties, graceful warm rich articulate voice"},
            {"id": "voxcpm2_km_sreyneang", "name": "Sreyneang – Energetic Female", "gender": "Female", "language": "Khmer", "age_style": "Young", "voice_type": "Voice Design (Anchor Lock)", "style": "Energetic", "narration_style": "Conversational", "description": "Cheerful, upbeat female voice ideal for lively narration and youth content.", "prompt": "An energetic cheerful young female host, bright upbeat enthusiastic clear voice"},
            {"id": "voxcpm2_km_monika", "name": "Monika – Documentary Narrator", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Documentary", "narration_style": "Documentary Narrator", "description": "Clear, insightful female documentary narrator for culture and science.", "prompt": "A refined female documentary narrator, articulate composed clear informative studio voice"},
            {"id": "voxcpm2_km_chanmony", "name": "Chanmony – Soft Female", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Soft / Intimate", "narration_style": "Story Narrator", "description": "Soft, intimate Khmer female voice for quiet reflections and drama.", "prompt": "A soft gentle female speaker, quiet tender expressive intimate natural voice"},
            {"id": "voxcpm2_km_sreyleak", "name": "Sreyleak – News Presenter", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Broadcast / News", "narration_style": "News Presenter", "description": "Crisp, clear female television news presenter for formal reporting.", "prompt": "A female broadcast news anchor, crisp articulate formal clear studio voice"},
            {"id": "voxcpm2_km_pisey", "name": "Pisey – Friendly Female", "gender": "Female", "language": "Khmer", "age_style": "Young", "voice_type": "Voice Design (Anchor Lock)", "style": "Friendly", "narration_style": "Conversational", "description": "Warm, approachable female voice for podcasts, tutorials, and hosts.", "prompt": "A friendly welcoming young female host, warm smiling conversational clear voice"},
            {"id": "voxcpm2_km_mony", "name": "Mony – Conversational Female", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Natural", "narration_style": "Conversational", "description": "Relaxed everyday conversational Khmer female voice for dialogues.", "prompt": "A natural everyday adult female speaker, authentic relaxed conversational delivery"},
            {"id": "voxcpm2_km_rachana", "name": "Rachana – Dramatic Narrator", "gender": "Female", "language": "Khmer", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Dramatic", "narration_style": "Story Narrator", "description": "Expressive dramatic female voice for emotional stories and audio drama.", "prompt": "A dramatic expressive female narrator, vivid emotional theatrical storytelling voice"},
            {"id": "voxcpm2_km_chansophal", "name": "Chansophal – Elderly Female", "gender": "Female", "language": "Khmer", "age_style": "Elderly", "voice_type": "Voice Design (Anchor Lock)", "style": "Elderly / Warm", "narration_style": "Elderly Woman", "description": "Gentle grandmotherly Khmer female voice full of warmth and folk storytelling charm.", "prompt": "An elderly grandmotherly female speaker in her seventies, warm tender wise voice, gentle slow cadence"},

            # --- ADDITIONAL CHARACTER ARCHETYPES (KHMER & MULTILINGUAL) ---
            {"id": "voxcpm2_km_young_boy", "name": "Koma – Young Boy", "gender": "Male", "language": "Khmer", "age_style": "Child", "voice_type": "Voice Design (Anchor Lock)", "style": "Child / Playful", "narration_style": "Young Boy", "description": "Curious, bright young boy character voice for children's stories and animations.", "prompt": "A young boy around nine years old, bright curious cheerful clear child voice"},
            {"id": "voxcpm2_km_young_girl", "name": "Bormey – Young Girl", "gender": "Female", "language": "Khmer", "age_style": "Child", "voice_type": "Voice Design (Anchor Lock)", "style": "Child / Sweet", "narration_style": "Young Girl", "description": "Sweet, lively young girl character voice for fables and children's books.", "prompt": "A young girl around nine years old, sweet bright expressive cheerful child voice"},
            {"id": "voxcpm2_km_cartoon", "name": "Touk – Cartoon Character", "gender": "Unspecified", "language": "Khmer", "age_style": "Character", "voice_type": "Voice Design (Anchor Lock)", "style": "Playful / Animated", "narration_style": "Cartoon Character", "description": "Playful, exaggerated animated character voice for cartoons and kids' tales.", "prompt": "A playful expressive cartoon character voice, animated energetic quirky cheerful delivery"},

            # --- ENGLISH & MANDARIN STUDIO PRESETS ---
            {"id": "voxcpm2_narrator_m", "name": "Studio Narrator (Male)", "gender": "Male", "language": "English", "age_style": "Mature", "voice_type": "Voice Design (Anchor Lock)", "style": "Audiobook / Narrator", "narration_style": "Story Narrator", "description": "Warm, rich male English studio narrator with steady audiobook cadence.", "prompt": "A mature male studio narrator, warm deep clear voice, calm steady pacing"},
            {"id": "voxcpm2_narrator_f", "name": "Warm Storyteller (Female)", "gender": "Female", "language": "English", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Storytelling", "narration_style": "Story Narrator", "description": "Gentle, expressive female English storyteller ideal for fiction and narration.", "prompt": "A young woman, gentle warm storytelling voice, natural expressive delivery"},
            {"id": "voxcpm2_news_m", "name": "News Anchor (Male)", "gender": "Male", "language": "English", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Broadcast / News", "narration_style": "News Presenter", "description": "Crisp, authoritative male English presenter for news and reports.", "prompt": "A confident male news presenter, crisp broadcast articulation, professional tone"},
            {"id": "voxcpm2_zh_f", "name": "Mandarin Studio (Female)", "gender": "Female", "language": "Chinese Mandarin", "age_style": "Adult", "voice_type": "Voice Design (Anchor Lock)", "style": "Studio / Clear", "narration_style": "Story Narrator", "description": "Clear, gentle Mandarin female studio narrator.", "prompt": "A clear female Mandarin studio host, gentle and articulate voice"},
        ]

    # Backward-compatible aliases for earlier preset IDs stored in existing projects
    _LEGACY_VOICE_ALIASES: Dict[str, str] = {
        "voxcpm2_khmer_m01": "voxcpm2_km_sokha",
        "voxcpm2_khmer_m02": "voxcpm2_km_dara",
        "voxcpm2_khmer_m03": "voxcpm2_km_piseth",
        "voxcpm2_khmer_f01": "voxcpm2_km_sreymom",
        "voxcpm2_khmer_f": "voxcpm2_km_sophea",
        "voxcpm2_khmer_m": "voxcpm2_km_ratanak",
    }

    def resolve_preset_id(self, voice_id: Optional[str]) -> Optional[str]:
        if not voice_id:
            return None
        vid = self._LEGACY_VOICE_ALIASES.get(voice_id, voice_id)
        for pv in self.get_preset_voices():
            if pv["id"] == vid:
                return vid
        return None

    def is_valid_voice_id(self, voice_id: Optional[str]) -> bool:
        if not voice_id:
            return False
        if self.resolve_preset_id(voice_id) is not None:
            return True
        return self.get_preset_anchor_path(voice_id).exists()

    def _preset_prompt(self, voice_id: Optional[str]) -> str:
        resolved = self.resolve_preset_id(voice_id)
        if not resolved:
            return ""
        for pv in self.get_preset_voices():
            if pv["id"] == resolved:
                return pv.get("prompt", "")
        return ""

    def load(self, device: str = "auto") -> None:
        if self._model is not None and self.status == EngineStatus.READY:
            return  # Already loaded in memory — reuse without reloading!

        if not self.is_installed():
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(
                f"VoxCPM 2 model files not found in '{self.local_model_path}'. "
                "Install the model from the AI Models Manager first."
            )
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        _configure_cuda_performance()

        try:
            from voxcpm import VoxCPM  # type: ignore

            has_triton = importlib.util.find_spec("triton") is not None
            hw = get_hardware_snapshot(self.device)
            use_low_vram = (
                self.device == "cuda"
                and (
                    self._low_vram_mode == "on"
                    or (self._low_vram_mode == "auto" and 0.0 < hw.vram_total_gb <= 8.5)
                )
            )
            self._low_vram_active = use_low_vram

            t0 = time.perf_counter()
            sig = inspect.signature(VoxCPM.from_pretrained)
            kwargs: Dict[str, Any] = {}
            if "load_denoiser" in sig.parameters:
                kwargs["load_denoiser"] = False
            if "local_files_only" in sig.parameters:
                kwargs["local_files_only"] = True
            if "optimize" in sig.parameters:
                kwargs["optimize"] = bool(has_triton and self.device == "cuda" and not use_low_vram)
            if "device" in sig.parameters:
                # For low-VRAM GPUs (<=8.5 GB), load onto CPU first so peak VRAM NEVER spikes above WDDM limit!
                kwargs["device"] = "cpu" if use_low_vram else self.device
            self._model = VoxCPM.from_pretrained(str(self.local_model_path), **kwargs)

            tts_model = getattr(self._model, "tts_model", None)
            if tts_model is not None:
                if use_low_vram:
                    _optimize_low_vram_layout(tts_model, target_device=self.device, compact_kv_len=2048)
                # Patch active-prefix KV slicing in MiniCPMAttention (huge speedup across all GPUs/CPU)
                n_patched = _patch_minicpm_fast_step_attention(tts_model)

                logger.info(
                    "VoxCPM 2 loaded on %s in %.2fs (patched_attn=%d, low_vram=%s, triton=%s)",
                    self.device,
                    time.perf_counter() - t0,
                    n_patched,
                    use_low_vram,
                    has_triton,
                )

            self.status = EngineStatus.READY
            self.last_error = ""
        except ImportError as exc:
            self.status = EngineStatus.ERROR
            self.last_error = "Python package 'voxcpm' is not installed. Run: pip install voxcpm"
            raise RuntimeError(
                "VoxCPM 2 weights are present locally, but the 'voxcpm' Python package is not installed.\n"
                "Install it in .venv with: .venv\\Scripts\\pip.exe install voxcpm"
            ) from exc
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load VoxCPM 2: {exc}") from exc

    def _build_styled_text(self, text: str, request: GenerationRequest, has_reference: bool) -> str:
        """Format VoxCPM2 style / voice design instruction prefix in parentheses."""
        parts: List[str] = []
        design_prompt = request.voice_prompt or (
            request.voice_profile.voice_prompt if request.voice_profile else ""
        )
        if not has_reference:
            if design_prompt:
                parts.append(design_prompt.strip())
            else:
                preset_p = self._preset_prompt(request.voice_id)
                if preset_p:
                    parts.append(preset_p)

        if request.settings.emotion and request.settings.emotion != "Neutral":
            parts.append(f"{request.settings.emotion.lower()} tone")
        if request.settings.speaking_style and request.settings.speaking_style != "Natural":
            parts.append(f"{request.settings.speaking_style.lower()} style")
        if request.settings.accent:
            parts.append(f"{request.settings.accent} accent")
        if request.settings.speed >= 1.15:
            parts.append("slightly faster pace")
        elif request.settings.speed <= 0.85:
            parts.append("slower calm pace")

        if parts:
            return f"({', '.join(parts)}){text}"
        return text

    def _resolve_inference_params(self, request: GenerationRequest) -> tuple[float, int, bool]:
        """Resolve (cfg_value, inference_timesteps, retry_badcase) from RenderMode + voice cloning sliders."""
        mode = getattr(request.settings, "render_mode", RenderMode.BALANCED.value) or RenderMode.BALANCED.value
        preset = RENDER_MODE_PRESETS.get(mode, RENDER_MODE_PRESETS[RenderMode.BALANCED.value])
        timesteps = int(preset["inference_timesteps"])
        retry_badcase = bool(preset["retry_badcase"])
        # Official sweet spot is ~2.0; allow similarity slider to nudge cleanly in [1.4, 2.8]
        cfg_value = round(1.4 + float(request.settings.similarity) * 1.2, 2)
        return cfg_value, timesteps, retry_badcase

    def _get_or_build_prompt_cache(
        self, ref_wav: Optional[str], ref_transcript: str
    ) -> tuple[Optional[dict], bool]:
        """Build or reuse cached AudioVAE speaker/reference features (eliminates duplicate encoding!)."""
        if not ref_wav:
            return None, False
        tts_model = getattr(self._model, "tts_model", None)
        if tts_model is None or not hasattr(tts_model, "build_prompt_cache"):
            return None, False

        prompt_wav = ref_wav if ref_transcript else None
        prompt_txt = ref_transcript if ref_transcript else None

        def _build():
            return tts_model.build_prompt_cache(
                prompt_text=prompt_txt,
                prompt_wav_path=prompt_wav,
                reference_wav_path=ref_wav,
            )

        return self._cache.get_or_build_prompt_feature(
            engine_id=self.engine_id,
            reference_path=ref_wav,
            prompt_path=prompt_wav,
            prompt_text=ref_transcript,
            builder=_build,
        )

    def _count_tokens(self, text: str) -> int:
        """Measure exact VoxCPM2 token count (Khmer/Thai/Burmese UTF-8 scripts use ~2.5-3.0 tokens/char)."""
        tts_model = getattr(self._model, "tts_model", None)
        tok = getattr(tts_model, "text_tokenizer", None)
        if tok is not None:
            try:
                return len(tok(text))
            except Exception:
                pass
        return len(text.encode("utf-8", errors="ignore"))

    def _split_to_token_budget(self, chunks: List[str], max_text_tokens: int = 520) -> List[str]:
        """Sub-split dense Unicode chunks (e.g. Khmer at ~2.9 tok/char) along natural boundaries to stay within KV budget."""
        from app.services.text_processor import TextProcessor

        safe_chunks: List[str] = []
        for ch in chunks:
            txt = ch.strip()
            if not txt:
                continue
            if self._count_tokens(txt) <= max_text_tokens:
                safe_chunks.append(txt)
                continue

            # Split on sentence boundaries (including Khmer '។', '.', '?', '!', newline) first
            sents = TextProcessor.split_sentences(txt)
            if len(sents) <= 1:
                # Fallback: split by whitespace or character slices if one mega-sentence has no punctuation
                words = txt.split()
                if len(words) > 1:
                    sents = words
                else:
                    step = max(40, int(len(txt) * (max_text_tokens / max(1, self._count_tokens(txt))) * 0.85))
                    sents = [txt[i : i + step] for i in range(0, len(txt), step)]

            cur = ""
            for piece in sents:
                piece = piece.strip()
                if not piece:
                    continue
                if self._count_tokens(piece) > max_text_tokens:
                    if cur:
                        safe_chunks.append(cur)
                        cur = ""
                    # Hard-slice overly long single clause proportionally to its real token ratio
                    ratio = max(1.0, self._count_tokens(piece) / max(1, len(piece)))
                    char_step = max(32, int((max_text_tokens * 0.85) / ratio))
                    for i in range(0, len(piece), char_step):
                        sub = piece[i : i + char_step].strip()
                        if sub:
                            safe_chunks.append(sub)
                    continue
                cand = f"{cur} {piece}".strip() if cur else piece
                if self._count_tokens(cand) <= max_text_tokens:
                    cur = cand
                else:
                    if cur:
                        safe_chunks.append(cur)
                    cur = piece
            if cur:
                safe_chunks.append(cur)
        return safe_chunks or chunks

    def _ensure_kv_capacity(self, tts_model: Any, needed_total_tokens: int) -> int:
        """Guarantee StaticKVCache can hold prefix + generated tokens without tensor-shape mismatch."""
        import torch  # type: ignore

        cur_cap = int(getattr(tts_model.config, "max_length", 2048))
        if needed_total_tokens <= cur_cap:
            return cur_cap
        new_cap = min(8192, max(needed_total_tokens + 256, cur_cap * 2))
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        lm_dtype = dtype_map.get(getattr(tts_model.config, "dtype", "bfloat16"), torch.bfloat16)
        dev = getattr(tts_model, "device", self.device)
        logger.info("Expanding VoxCPM2 StaticKVCache %d -> %d for long multilingual prompt", cur_cap, new_cap)
        for lm_name in ("base_lm", "residual_lm"):
            lm = getattr(tts_model, lm_name, None)
            if lm is not None and hasattr(lm, "setup_cache"):
                lm.setup_cache(1, new_cap, dev, lm_dtype)
        tts_model.config.max_length = new_cap
        release_gpu_memory()
        return new_cap

    def _infer_single_array(
        self,
        styled_text: str,
        prompt_cache: Optional[dict],
        cfg_value: float,
        timesteps: int,
        retry_badcase: bool,
    ) -> tuple[np.ndarray, int]:
        """Run one chunk through VoxCPM2Model using cached prompt features & inference_mode."""
        import torch  # type: ignore

        tts_model = getattr(self._model, "tts_model", None)
        sr = int(getattr(tts_model, "sample_rate", self.capabilities.native_sample_rate))

        clean = " ".join(styled_text.replace("\n", " ").split())
        if tts_model is not None and hasattr(tts_model, "generate_with_prompt_cache"):
            # Compute exact prefix length (prompt text + target text + reference/prompt audio patches)
            prompt_txt = (prompt_cache.get("prompt_text", "") if prompt_cache else "") or ""
            text_toks = self._count_tokens(prompt_txt + clean) + 8
            audio_toks = 0
            if prompt_cache:
                for k in ("audio_feat", "ref_audio_feat"):
                    feat = prompt_cache.get(k)
                    if feat is not None and hasattr(feat, "size"):
                        audio_toks += int(feat.size(0)) + 4
            prefix_tokens = text_toks + audio_toks

            # Ensure KV cache comfortably fits prefix + audio generation steps (never crashes on Khmer/UTF-8!)
            est_gen_steps = max(180, min(900, int(len(clean) * 2.5) + 100))
            kv_cap = self._ensure_kv_capacity(tts_model, prefix_tokens + min(est_gen_steps, 400))
            dyn_max_len = max(32, min(est_gen_steps, kv_cap - prefix_tokens - 16))

            with torch.inference_mode():
                wav_tensor, _, _ = tts_model.generate_with_prompt_cache(
                    target_text=clean,
                    prompt_cache=prompt_cache,
                    min_len=2,
                    max_len=dyn_max_len,
                    inference_timesteps=timesteps,
                    cfg_value=cfg_value,
                    retry_badcase=retry_badcase,
                    retry_badcase_max_times=2 if retry_badcase else 1,
                )
            arr = wav_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
            return arr, sr

        # Generic fallback if a mock/custom model doesn't expose tts_model
        wav = self._model.generate(
            text=clean,
            cfg_value=cfg_value,
            inference_timesteps=timesteps,
        )
        return np.asarray(wav, dtype=np.float32), sr

    def synthesize_chunks(
        self,
        chunks: List[str],
        request: GenerationRequest,
        *,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        stage_cb: Optional[Callable[..., None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        save_per_chunk_dir: Optional[Path] = None,
    ) -> GenerationResult:
        """High-throughput multi-chunk synthesis: caches reference features ONCE and merges chunks in RAM."""
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not in VoxCPM 2's verified language list.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="VoxCPM 2 is not loaded. Load the model in AI Models Manager.",
            )
        if not chunks:
            return GenerationResult(success=False, engine_id=self.engine_id, error_message="No text chunks to synthesize.")

        # Ensure every chunk fits cleanly inside the token budget (protects Khmer & dense UTF-8 scripts!)
        chunks = self._split_to_token_budget(chunks, max_text_tokens=520)

        def _emit(pct: int, msg: str, stage: str, audio_dur: float = 0.0, done: int = 0, total: int = len(chunks)) -> None:
            if progress_cb:
                progress_cb(pct, msg)
            if stage_cb:
                stage_cb(pct, msg, stage=stage, audio_dur=audio_dur, chunks_done=done, chunks_total=total)

        try:
            ref_wav = None
            ref_transcript = ""
            if request.voice_profile is not None:
                resolved_voice_id = request.voice_profile.voice_id
                if request.voice_profile.reference_audio_path:
                    if not request.voice_profile.consent_confirmed:
                        return GenerationResult(
                            success=False,
                            engine_id=self.engine_id,
                            error_message="Voice consent must be confirmed before using a cloned voice.",
                        )
                    if not Path(request.voice_profile.reference_audio_path).exists():
                        return GenerationResult(
                            success=False,
                            engine_id=self.engine_id,
                            error_message=(
                                f"Reference audio file for voice '{request.voice_profile.name}' is missing: "
                                f"{request.voice_profile.reference_audio_path}"
                            ),
                        )
                    ref_wav = request.voice_profile.reference_audio_path
                    ref_transcript = request.voice_profile.reference_transcript.strip()
            else:
                req_vid = (request.voice_id or "").strip()
                if req_vid:
                    canonical_vid = self.resolve_preset_id(req_vid)
                    if canonical_vid is None and not request.voice_prompt.strip() and not self.get_preset_anchor_path(req_vid).exists():
                        return GenerationResult(
                            success=False,
                            engine_id=self.engine_id,
                            error_message=(
                                f"Invalid or unknown voice ID '{req_vid}' for VoxCPM 2. "
                                "Please select a valid character from the Voice Library (random fallback is disabled)."
                            ),
                        )
                    resolved_voice_id = canonical_vid or req_vid
                elif request.voice_prompt.strip():
                    resolved_voice_id = "voxcpm2_designed_" + hashlib.sha256(request.voice_prompt.encode("utf-8")).hexdigest()[:8]
                else:
                    return GenerationResult(
                        success=False,
                        engine_id=self.engine_id,
                        error_message="No voice ID or voice profile was specified. Select a voice character first.",
                    )

                # CRITICAL VOICE-CONSISTENCY FIX:
                # Reuse the persistent speaker anchor WAV for this preset/designed voice_id if already locked!
                # Without a locked reference anchor, diffusion sampling picks a different speaker on every chunk.
                existing_anchor = self.get_preset_anchor_path(resolved_voice_id)
                if existing_anchor.exists():
                    ref_wav = str(existing_anchor)

            _emit(5, "Extracting / loading locked voice identity...", RenderStage.EXTRACTING_FEATURES.value)
            prompt_cache, cache_hit = self._get_or_build_prompt_cache(ref_wav, ref_transcript)
            if ref_wav:
                logger.info(
                    "VoxCPM2 voice identity locked (%s) for voice_id=%s (%s)",
                    "CACHE HIT" if cache_hit else "CACHE BUILD",
                    resolved_voice_id,
                    Path(ref_wav).name,
                )

            cfg_value, timesteps, retry_badcase = self._resolve_inference_params(request)
            arrays: List[np.ndarray] = []
            chunk_paths: List[str] = []
            chunk_durations: List[float] = []
            total_audio_sec = 0.0
            sr = self.capabilities.native_sample_rate

            t_infer0 = time.perf_counter()
            for idx, raw_chunk in enumerate(chunks):
                if cancel_check and cancel_check():
                    return GenerationResult(success=False, engine_id=self.engine_id, error_message="Generation cancelled by user.")

                # Once prompt_cache is locked (either from saved profile, existing anchor, or Chunk 1),
                # keep has_reference=True so every subsequent chunk uses the EXACT SAME speaker voice!
                is_locked = prompt_cache is not None
                styled = self._build_styled_text(raw_chunk, request, has_reference=is_locked)
                if not is_locked:
                    # Deterministic seed per voice_id so initial anchor voice is consistent & distinct
                    self._seed_for_voice(resolved_voice_id)

                pct_start = 10 + int((idx / len(chunks)) * 78)
                _emit(
                    pct_start,
                    f"Generating chunk {idx + 1}/{len(chunks)} ({timesteps} steps)...",
                    RenderStage.AI_GENERATION.value,
                    audio_dur=total_audio_sec,
                    done=idx,
                )

                try:
                    arr, sr = self._infer_single_array(styled, prompt_cache, cfg_value, timesteps, retry_badcase)
                except RuntimeError as oom_exc:
                    if "out of memory" in str(oom_exc).lower():
                        logger.warning("CUDA OOM on chunk %d; clearing cache and retrying once.", idx + 1)
                        release_gpu_memory()
                        arr, sr = self._infer_single_array(styled, prompt_cache, cfg_value, max(6, timesteps - 2), False)
                    else:
                        raise

                c_dur = len(arr) / float(sr) if sr > 0 else 0.0
                total_audio_sec += c_dur
                arrays.append(arr)
                chunk_durations.append(round(c_dur, 3))

                # FIRST-CHUNK VOICE IDENTITY LOCK:
                # If this was a preset/designed voice without an anchor yet, save Chunk 1's voice anchor
                # and extract its speaker embedding immediately so Chunks 2..N + future runs stay 100% consistent!
                if prompt_cache is None and arr.size > 0:
                    anchor_wav = self._save_anchor_clip(arr, sr, resolved_voice_id)
                    if anchor_wav:
                        ref_wav = anchor_wav
                        prompt_cache, _ = self._get_or_build_prompt_cache(anchor_wav, "")
                        logger.info(
                            "Locked persistent voice identity anchor for '%s' -> %s (all remaining chunks will use this exact voice)",
                            resolved_voice_id,
                            anchor_wav,
                        )

                if save_per_chunk_dir is not None:
                    save_per_chunk_dir.mkdir(parents=True, exist_ok=True)
                    cp = save_per_chunk_dir / f"chunk_{idx + 1:04d}.wav"
                    self.write_wav(arr, sr, cp)
                    chunk_paths.append(str(cp))

                pct_done = 10 + int(((idx + 1) / len(chunks)) * 78)
                _emit(
                    pct_done,
                    f"Generated chunk {idx + 1}/{len(chunks)} ({total_audio_sec:.1f}s audio)",
                    RenderStage.AI_GENERATION.value,
                    audio_dur=total_audio_sec,
                    done=idx + 1,
                )

            infer_sec = time.perf_counter() - t_infer0

            # Merge directly in RAM (zero redundant disk I/O or resampling!)
            _emit(90, "Merging audio chunks seamlessly in memory...", RenderStage.MERGING_AUDIO.value, audio_dur=total_audio_sec, done=len(chunks))
            merged = AudioProcessor.merge_arrays(
                arrays,
                sr,
                pause_ms=request.settings.pause_ms if len(arrays) > 1 else 0,
                crossfade_ms=request.settings.crossfade_ms,
                trim_edge_silence=len(arrays) > 1,
            )

            # Fast in-memory volume gain (skip extra disk round-trip!)
            if abs(request.settings.volume - 1.0) > 0.01 and merged.size > 0:
                merged = np.clip(merged * float(request.settings.volume), -1.0, 1.0)

            out_path = Path(request.output_path or (self.model_dir / "voxcpm2_out.wav"))
            _emit(95, "Writing 48 kHz studio WAV...", RenderStage.EXPORTING_AUDIO.value, audio_dur=total_audio_sec, done=len(chunks))
            duration = self.write_wav(merged, sr, out_path)

            # Only invoke pitch/speed post-processing when actually requested
            if abs(request.settings.pitch) > 0.05 or abs(request.settings.speed - 1.0) > 0.02:
                _emit(97, "Applying pitch & speed adjustments...", RenderStage.AUDIO_PROCESSING.value, audio_dur=duration, done=len(chunks))
                duration = self.apply_post_pitch_and_speed(
                    out_path,
                    pitch_semitones=request.settings.pitch,
                    speed=request.settings.speed,
                    apply_speed=abs(request.settings.speed - 1.0) > 0.02,
                )

            rtf = round(infer_sec / duration, 3) if duration > 0 else None
            _emit(100, f"Complete ({duration:.2f}s audio, RTF {rtf}x)", RenderStage.COMPLETED.value, audio_dur=duration, done=len(chunks))

            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=sr,
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
                metadata={
                    "voice_id": resolved_voice_id,
                    "voice_anchor_locked": bool(prompt_cache is not None),
                    "anchor_path": ref_wav or "",
                    "cfg_value": cfg_value,
                    "timesteps": timesteps,
                    "render_mode": request.settings.render_mode,
                    "cache_hit": cache_hit,
                    "low_vram_active": self._low_vram_active,
                    "inference_sec": round(infer_sec, 3),
                    "rtf": rtf,
                    "chunk_paths": chunk_paths,
                    "chunk_durations": chunk_durations,
                    "chunks": chunks,
                    "chunk_voice_ids": [resolved_voice_id] * len(chunks),
                },
            )
        except Exception as exc:
            logger.exception("VoxCPM 2 synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"VoxCPM 2 synthesis error: {exc}",
            )

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        return self.synthesize_chunks([request.text], request, progress_cb=progress_cb)
