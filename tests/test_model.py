from pathlib import Path
import unittest
from unittest.mock import mock_open, patch

from huawei_annotator.model import Rejected, encode_image


class ImageEncodingTests(unittest.TestCase):
    def test_image_is_encoded_without_exposing_its_path(self):
        with patch.object(Path, "open", mock_open(read_data=b"fixture")):
            media, data = encode_image(Path("/private/source.png"))
        self.assertEqual(media, "image/png")
        self.assertEqual(data, "Zml4dHVyZQ==")

    def test_empty_image_is_rejected(self):
        with patch.object(Path, "open", mock_open(read_data=b"")):
            with self.assertRaises(Rejected):
                encode_image(Path("empty.png"))
