"""Extract the verified AppWorld dataset to a new private directory."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

BUNDLE = Path(__file__).resolve().with_name("appworld.bundle")
BUNDLE_SHA256 = "6eabd32d52e3b9b1b1d72ae39994b60a1547ff8aceabdc7773a244ea6165cd1d"
FILES = {
    "rl/LICENSE": "3786bdb398d95201c067c3b59a3943659a36783579f70ad0fab99f915b499609",
    "rl/README_BEFORE_SHARING.md": "07a8965d361da3aea3429fdd3f5ab4a62d8837bcaae6ad7d874bf14889c434ae",
    "rl/train.jsonl": "ba327fb0f0c3b0e73d9289a34d83dec47df8219a951e57a228fa28ea9f5bca8b",
    "sft/LICENSE": "3786bdb398d95201c067c3b59a3943659a36783579f70ad0fab99f915b499609",
    "sft/README_BEFORE_SHARING.md": "07a8965d361da3aea3429fdd3f5ab4a62d8837bcaae6ad7d874bf14889c434ae",
    "sft/train.jsonl": "abd29ff47e702cc0b4f24e53f924bf48c8c9799b2c0a9da6fd916d4c49d35f0b",
    "sft/validation.jsonl": "0867324f6832454bfeee154839070d6095d1dd3565dd10aaaeb0308ae90fa323"
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_verified(bundle, expected, destination):
    if not bundle.is_file() or digest(bundle) != expected:
        raise ValueError(f"Missing or damaged bundle {bundle.name}")
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.utils import unpack_bundle

    unpack_bundle(str(bundle), str(destination), PASSWORD, SALT)


def verify_files(folder):
    files = {
        path.relative_to(folder).as_posix(): digest(path)
        for path in folder.rglob("*") if path.is_file()
    }
    if files != FILES:
        raise ValueError("Dataset contents differ from the release. Choose a fresh directory.")


def unpack(destination):
    if destination.exists():
        raise FileExistsError("Choose a new directory for private training data.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir(mode=0o700)
        extract_verified(BUNDLE, BUNDLE_SHA256, staged)
        verify_files(staged)
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for local use")
    args = parser.parse_args()
    unpack(args.out.resolve())
    print("Verified 928 SFT training records, 49 SFT validation records and 60 synthetic RL tasks.")
