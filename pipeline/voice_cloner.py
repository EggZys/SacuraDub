"""voice_cloner.py — XTTS v2 клонирование голосов."""
import os
import torch
import soundfile as sf
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from TTS.api import TTS
from .transcriber import Segment


class VoiceCloner:
    def __init__(self, device: str = "cuda", output_dir: str = "output/voices"):
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print("[VoiceCloner] Загрузка XTTS v2...")
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        self.tts.to(device)
        self._cache: Dict[str, any] = {}
        print("[VoiceCloner] Готово.")

    def preload_speaker(self, speaker_id: str, sample_path: str):
        gpt_cond_latent, speaker_embedding = self.tts.synthesizer.tts_model.get_conditioning_latents(
            audio_path=[sample_path]
        )
        self._cache[speaker_id] = {
            "gpt_cond_latent": gpt_cond_latent,
            "speaker_embedding": speaker_embedding,
            "sample_path": sample_path,
        }

    def synthesize(self, text: str, speaker_id: str, output_path: str, speed: float = 1.0) -> str:
        cache = self._cache[speaker_id]
        out = self.tts.synthesizer.tts_model.inference(
            text=text,
            language="ru",
            gpt_cond_latent=cache["gpt_cond_latent"],
            speaker_embedding=cache["speaker_embedding"],
            temperature=0.85,
            length_penalty=0.95,
            repetition_penalty=1.25,
            top_k=60,
            top_p=0.9,
            do_sample=True,
            enable_text_splitting=True,
            speed=speed,
        )
        wav = out["wav"]
        if isinstance(wav, torch.Tensor):
            wav = wav.cpu().numpy()
        sf.write(output_path, wav, 24000)
        return output_path

    def synthesize_default(self, text: str, output_path: str, speed: float = 1.0) -> str:
        self.tts.tts_to_file(text=text, language="ru", speed=speed, file_path=output_path)
        return output_path

    def synthesize_all(self, segments: List[Segment], speaker_samples: Dict[str, str], progress_cb=None) -> List[Segment]:
        for spk, path in speaker_samples.items():
            self.preload_speaker(spk, path)

        total = len(segments)
        for i, seg in enumerate(segments):
            if not seg.translated_text:
                continue
            speaker = seg.speaker or "SPEAKER_00"
            if speaker not in self._cache:
                if self._cache:
                    speaker = list(self._cache.keys())[0]
                else:
                    out_file = str(self.output_dir / f"seg_{i:04d}.wav")
                    dur = max(0.3, seg.end - seg.start)
                    words = max(1, len(seg.translated_text.split()))
                    speed = float(np.clip(words * 0.45 / dur, 0.95, 1.15))
                    try:
                        self.synthesize_default(seg.translated_text, out_file, speed)
                        seg.audio_file = out_file
                    except Exception as e:
                        print(f"[VoiceCloner] Ошибка {i}: {e}")
                    if progress_cb:
                        progress_cb(i + 1, total, "tts")
                    continue

            out_file = str(self.output_dir / f"seg_{i:04d}.wav")
            dur = max(0.3, seg.end - seg.start)
            words = max(1, len(seg.translated_text.split()))
            speed = float(np.clip(words * 0.45 / dur, 0.95, 1.15))
            try:
                self.synthesize(seg.translated_text, speaker, out_file, speed)
                seg.audio_file = out_file
            except Exception as e:
                print(f"[VoiceCloner] Ошибка {i}: {e}")
            if progress_cb:
                progress_cb(i + 1, total, "tts")

        return segments
