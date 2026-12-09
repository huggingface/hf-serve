import base64
import subprocess
from typing import Any, Optional, Union


class CohereAsrV2:
    """Run models that require the processor to construct a transcription prompt."""

    def __init__(self, model_id: str, revision: Optional[str], dtype: Optional[str], device: str) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype or "auto",
            device_map=device,
            trust_remote_code=False,
            use_safetensors=True,
        ).eval()

    def __call__(
        self,
        audio: Union[bytes, str],
        return_timestamps: Optional[Union[bool, str]],
        language: Optional[str],
        transcript_mode: str,
        **generation_options: Any,
    ) -> dict[str, Any]:
        import numpy as np
        import torch

        if return_timestamps not in (None, False, True, "word"):
            raise ValueError('return_timestamps must be true, false, or "word" for Cohere ASR v2.')
        if isinstance(audio, str):
            try:
                audio = base64.b64decode(audio, validate=True)
            except ValueError as error:
                raise ValueError("Provide audio bytes or base64-encoded audio.") from error

        sampling_rate = str(self.processor.feature_extractor.sampling_rate)
        # Restrict decoding to the uploaded stream, including formats that reference other inputs.
        decoded = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-vn",
                "-ar",
                sampling_rate,
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=audio,
            capture_output=True,
        )
        if decoded.returncode or not decoded.stdout:
            raise ValueError("Could not decode a nonempty audio stream.")

        with torch.inference_mode():
            inputs = self.processor.apply_transcription_request(
                np.frombuffer(decoded.stdout, dtype="<f4"),
                language=language,
                transcript_mode=transcript_mode,
            ).to(self.model.device, dtype=self.model.dtype)
            chunk_index = inputs["audio_chunk_index"]
            if return_timestamps:
                outputs = self.model.generate(**inputs, **generation_options, return_alignment_logits=True)
                transcripts = self.processor.decode(outputs.sequences, skip_special_tokens=True)
                aligned = self.processor.align_word_timestamps(
                    transcripts,
                    outputs.alignment_logits,
                    inputs["attention_mask"],
                    language=language,
                    audio_chunk_index=chunk_index,
                )[0]
                return {"text": aligned["text"], "chunks": aligned["chunks"]}

            outputs = self.model.generate(**inputs, **generation_options)
            text = self.processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
            return {"text": text}
