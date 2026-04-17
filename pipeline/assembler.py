"""assembler.py — сборка финального видео."""
import subprocess
import json
import os
import numpy as np
from pathlib import Path
from typing import List
from pydub import AudioSegment
from .transcriber import Segment
#dfdfdfdf

class Assembler:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_dubbed_audio(self, original_audio: str, segments: List[Segment], output_path: str, bg_volume: float = 0.15, speaker_volumes: dict = None) -> str:
        original = AudioSegment.from_wav(original_audio)
        bg = original - int(20 * (1 - max(0.01, bg_volume)))

        for seg in segments:
            if not seg.audio_file or not os.path.exists(seg.audio_file):
                continue
            start_ms = int(seg.start * 1000)
            end_ms = int(seg.end * 1000)
            try:
                synth = AudioSegment.from_wav(seg.audio_file)
                if len(synth) > (end_ms - start_ms):
                    synth = synth[:end_ms - start_ms]
                # Индивидуальная громкость спикера
                if speaker_volumes and seg.speaker in speaker_volumes:
                    vol = float(speaker_volumes[seg.speaker])
                    if vol > 0 and vol != 1.0:
                        import math
                        synth = synth + (20 * math.log10(vol))
                bg = bg.overlay(synth, position=start_ms)
            except Exception as e:
                print(f"[Assembler] Ошибка наложения: {e}")

        bg = bg.set_channels(2).set_frame_rate(44100)
        bg.export(output_path, format="wav")
        return output_path

    def combine_video_audio(self, video_path: str, audio_path: str, output_path: str) -> str:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            str(output_path),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg: {r.stderr}")
        return str(output_path)

    def export_subtitles(self, segments: List[Segment], output_path: str, mode: str = "translated") -> str:
        def ts(s):
            h, m = int(s // 3600), int((s % 3600) // 60)
            sec, ms = int(s % 60), int((s % 1) * 1000)
            return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

        lines = []
        idx = 1
        for seg in segments:
            text = seg.translated_text if mode == "translated" else seg.original_text
            if not text.strip():
                continue
            lines += [str(idx), f"{ts(seg.start)} --> {ts(seg.end)}", text, ""]
            idx += 1

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return output_path

    def save_project(self, segments: List[Segment], path: str):
        data = [
            {
                "start": seg.start, "end": seg.end,
                "original_text": seg.original_text,
                "translated_text": seg.translated_text,
                "speaker": seg.speaker,
                "audio_file": seg.audio_file,
                "confidence": seg.confidence,
            }
            for seg in segments
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
