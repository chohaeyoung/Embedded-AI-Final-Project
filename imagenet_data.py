"""ImageNet-1k validation 폴더를 클래스 순서대로 읽는 ImageFolder.

노트북 안에서 정의한 클래스는 DataLoader worker (Windows에서는 새 프로세스로 뜬다)가 import할 수 없어
num_workers > 0 으로 쓰려면 이 파일처럼 모듈에 두어야 한다.
"""
import re
from pathlib import Path

from timm.data.imagenet_info import ImageNetInfo
from torchvision.datasets import ImageFolder

_imagenet_info = ImageNetInfo()
SYNSETS = _imagenet_info.label_names()
CLASS_NAMES = _imagenet_info.label_descriptions()


def _class_folder_names(class_names):
    """클래스 설명을 Windows에서 쓸 수 있는 폴더 이름으로 바꾼다 (중복은 ' (2)' 등을 붙인다)"""
    folder_names, used_names = [], set()
    for description in class_names:
        base_name = re.sub(r'[<>:"/\|?*\x00-\x1f]', "_", description).strip(" .")
        if not base_name or re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", base_name):
            base_name = f"class {base_name}"
        folder_name = base_name
        suffix = 2
        while folder_name.casefold() in used_names:
            folder_name = f"{base_name} ({suffix})"
            suffix += 1
        folder_names.append(folder_name)
        used_names.add(folder_name.casefold())
    return folder_names


CLASS_FOLDER_NAMES = _class_folder_names(CLASS_NAMES)


class ImageNetClassImageFolder(ImageFolder):
    def find_classes(self, directory):
        # Folders are synset IDs when freshly extracted, description names if renamed by an older run.
        folders = [
            synset if (Path(directory) / synset).is_dir() else folder_name
            for synset, folder_name in zip(SYNSETS, CLASS_FOLDER_NAMES)
        ]
        return CLASS_FOLDER_NAMES, {folder: class_id for class_id, folder in enumerate(folders)}
