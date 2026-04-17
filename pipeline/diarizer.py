"""diarizer.py — разделение спикеров через pyannote."""
import os
from typing import List, Optional
from pathlib import Path


class Diarizer:
    def __init__(self, hf_token: Optional[str] = None, device: str = "cuda"):
        import torch
        from pyannote.audio import Pipeline

        token = hf_token or os.environ.get("HF_TOKEN")
        if not token:
            raise ValueError("HuggingFace токен не указан. Нужен для pyannote.")

        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        self.pipeline.to(torch.device(device))

    def diarize(self, audio_path: str) -> dict:
        diarization = self.pipeline(audio_path)
        speaker_segments = {}
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            if speaker not in speaker_segments:
                speaker_segments[speaker] = []
            speaker_segments[speaker].append((turn.start, turn.end))
        return speaker_segments

    def assign_speakers(self, segments, speaker_map: dict):
        def find_speaker(start, end):
            best_speaker, best_overlap = "SPEAKER_00", 0.0
            for speaker, intervals in speaker_map.items():
                for s, e in intervals:
                    overlap = max(0, min(end, e) - max(start, s))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_speaker = speaker
            return best_speaker

        for seg in segments:
            seg.speaker = find_speaker(seg.start, seg.end)
        return segments


def extract_speaker_samples(audio_path, speaker_map, output_dir, sample_duration=8.0):
    from pydub import AudioSegment
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_wav(audio_path)
    samples = {}
    for speaker, intervals in speaker_map.items():
        intervals_sorted = sorted(intervals, key=lambda x: x[1]-x[0], reverse=True)
        best_start, best_end = intervals_sorted[0]
        best_end = min(best_end, best_start + sample_duration)
        sample = audio[int(best_start*1000):int(best_end*1000)]
        out_path = output_dir / f"sample_{speaker}.wav"
        sample.export(str(out_path), format="wav")
        samples[speaker] = str(out_path)
    return samples
