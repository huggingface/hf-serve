import base64
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hf_serve.routers.predict_media import media_router
from hf_serve.tasks.examples import AUDIO_BASE64, IMAGE_BASE64
from hf_serve.tasks.transformers.audio_classification import (
    AudioClassificationFormInput,
    AudioClassificationInput,
    AudioClassificationOutput,
)
from hf_serve.tasks.transformers.image_classification import (
    ImageClassificationFormInput,
    ImageClassificationInput,
    ImageClassificationOutput,
)


class MultipartUploadTests(unittest.TestCase):
    def test_media_router_passes_multipart_file_bytes_and_parameters_to_predictor(self):
        cases = (
            (
                AudioClassificationInput,
                AudioClassificationFormInput,
                AudioClassificationOutput,
                "sample.wav",
                "audio/wav",
                AUDIO_BASE64,
            ),
            (
                ImageClassificationInput,
                ImageClassificationFormInput,
                ImageClassificationOutput,
                "sample.png",
                "image/png",
                IMAGE_BASE64,
            ),
        )
        for input_schema, form_schema, output_schema, filename, mime_type, encoded in cases:
            with self.subTest(task=input_schema.__name__):
                content = base64.b64decode(encoded)
                predictor = Mock(return_value=output_schema(results=[]))
                app = FastAPI()
                app.include_router(
                    media_router(
                        predictor=predictor,
                        input_schema=input_schema,
                        input_form_schema=form_schema,
                        output_schema=output_schema,
                        accepted_mimetypes=[mime_type.split("/")[0] + "/*"],
                    )
                )
                with TestClient(app) as client:
                    response = client.post(
                        "/predict-form",
                        files={"file": (filename, content, mime_type)},
                        data={"top_k": "2"},
                    )
                self.assertEqual(response.status_code, 200, response.text)
                predictor.assert_called_once_with(payload=input_schema(inputs=content, parameters={"top_k": 2}))
