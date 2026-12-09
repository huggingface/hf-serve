import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from starlette.datastructures import UploadFile

from hf_serve.tasks.transformers.automatic_speech_recognition import (
    AutomaticSpeechRecognition,
    AutomaticSpeechRecognitionFormInput,
    AutomaticSpeechRecognitionInput,
)
from hf_serve.tasks.transformers.cohere_asr_v2 import CohereAsrV2


class CohereAsrV2Tests(unittest.TestCase):
    def test_dispatches_by_model_type_and_forwards_cohere_options(self):
        model_id = "example/asr-checkpoint"
        backend = Mock(spec=CohereAsrV2, return_value={"text": "hello"})
        with (
            patch(
                "transformers.PretrainedConfig.get_config_dict",
                return_value=({"model_type": "cohere_asr_v2"}, {}),
            ),
            patch(
                "hf_serve.tasks.transformers.automatic_speech_recognition.CohereAsrV2", return_value=backend
            ) as factory,
        ):
            predictor = AutomaticSpeechRecognition(model_id, revision="pinned", device="cpu")

        factory.assert_called_once_with(model_id, "pinned", None, "cpu")
        payload = AutomaticSpeechRecognitionInput(
            inputs=b"audio",
            parameters={
                "return_timestamps": "word",
                "generation_parameters": {"language": "en", "transcript_mode": "clean", "max_new_tokens": 64},
            },
        )
        self.assertEqual(predictor(payload).text, "hello")
        backend.assert_called_once()
        self.assertEqual(backend.call_args.args, (b"audio",))
        self.assertEqual(
            backend.call_args.kwargs,
            {"return_timestamps": "word", "language": "en", "transcript_mode": "clean", "max_new_tokens": 64},
        )

    def test_asr_form_accepts_an_upload_file(self):
        upload = UploadFile(BytesIO(b"wave data"), filename="speech.wav")
        self.assertEqual(
            AutomaticSpeechRecognitionFormInput.model_validate({"file": upload}).file, b"wave data"
        )
