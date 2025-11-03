import os
import re
from typing import List


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


_num_re = re.compile(r"(\d+)")


def _natural_key(s: str):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(_num_re, s)]


def list_images(folder: str) -> List[str]:
    files = []
    for name in os.listdir(folder):
        ext = os.path.splitext(name)[1].lower()
        if ext in SUPPORTED_EXTS:
            files.append(os.path.join(folder, name))
    files.sort(key=lambda p: _natural_key(os.path.basename(p)))
    return files
