import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hf_serve.routers.predict_media import media_router
from hf_serve.tasks.transformers.automatic_speech_recognition import (
    AutomaticSpeechRecognition,
    AutomaticSpeechRecognitionFormInput,
    AutomaticSpeechRecognitionInput,
    AutomaticSpeechRecognitionOutput,
)


class AutomaticSpeechRecognitionResponseTests(unittest.TestCase):
    def test_predict_preserves_timestamp_bounds_and_transcript(self):
        predictor = AutomaticSpeechRecognition.__new__(AutomaticSpeechRecognition)
        predictor.chunk_length_s = 30
        app = FastAPI()
        app.include_router(
            media_router(
                predictor,
                AutomaticSpeechRecognitionInput,
                AutomaticSpeechRecognitionFormInput,
                AutomaticSpeechRecognitionOutput,
                accepted_mimetypes=["audio/*"],
            )
        )
        text = " Hello world."
        with (
            TestClient(app) as client,
            patch(
                "hf_serve.tasks.transformers.automatic_speech_recognition.AudioSegment.from_file",
                return_value=SimpleNamespace(duration_seconds=50),
            ),
        ):
            for return_timestamps, pipeline_result, expected_chunks in (
                (
                    True,
                    {
                        "text": text,
                        "chunks": [
                            {"text": " Hello", "timestamp": (0.0, 1.24)},
                            {"text": " world.", "timestamp": (49.86, None)},
                        ],
                    },
                    [
                        {"text": " Hello", "timestamp": [0.0, 1.24]},
                        {"text": " world.", "timestamp": [49.86, None]},
                    ],
                ),
                (False, {"text": text}, None),
            ):
                with self.subTest(return_timestamps=return_timestamps):
                    predictor.pipeline = Mock(return_value=pipeline_result)
                    response = client.post(
                        "/predict",
                        json={"inputs": "YXVkaW8=", "parameters": {"return_timestamps": return_timestamps}},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json(), {"text": text, "chunks": expected_chunks})
                    predictor.pipeline.assert_called_once_with(
                        b"audio", return_timestamps=return_timestamps, chunk_length_s=30, batch_size=2
                    )
