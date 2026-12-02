"""Fetch the exact llama.cpp source and install this project's CPU changes."""

from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
COMMIT = "391fac16460f15233a7740550d858ac96df3419d"
URL = "https://codeload.github.com/ggml-org/llama.cpp/zip/391fac164"
SHA256 = "479830f3d5249650f4ddf02f9c5015db2a86fdfcb46df0715794ac51c93a4fd6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use an existing copy of the pinned source ZIP."
    )
    args = parser.parse_args()
    source = HERE / "source"
    source.mkdir(exist_ok=True)
    tree = source / "llama.cpp-391fac164"
    with TemporaryDirectory(dir=source) as temp:
        temp = Path(temp)
        archive = args.archive
        if not tree.exists():
            if archive is None:
                archive = temp / "llama.zip"
                with urlopen(URL, timeout=120) as download, archive.open("wb") as dst:
                    shutil.copyfileobj(download, dst)
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != SHA256:
                raise ValueError(
                    f"The source archive has an unexpected SHA-256: {digest}"
                )
            with ZipFile(archive) as contents:
                contents.extractall(temp)
            working = temp / tree.name
        else:
            working = tree

        patch = str(HERE / "llama-runtime.patch")
        # The extracted source is inside the project checkout. Set a ceiling so
        # git treats paths in the diff as relative to the extracted llama.cpp.
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(working.parent)}
        command = ["git", "-c", "core.autocrlf=false", "apply", "--ignore-space-change"]
        if subprocess.run(
            command + ["--reverse", "--check", patch],
            cwd=working,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode:
            subprocess.run(
                command + ["--check", patch], cwd=working, env=env, check=True
            )
            subprocess.run(command + [patch], cwd=working, env=env, check=True)
        for name in ("rqc.cpp", "rqc.h"):
            shutil.copyfile(HERE / name, working / "ggml/src" / name)
        if working != tree:
            working.rename(tree)
    print(f"Prepared llama.cpp {COMMIT} with the packed-row loader.")


if __name__ == "__main__":
    main()
