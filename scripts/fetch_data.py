"""Fetch the exact public archives used in the benchmarks and verify SHA-256."""

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen


TUM = "https://cvg.cit.tum.de/rgbd/dataset"
TARTAN = ("https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/"
          "AUTH_ac8533a83cff4d48bc8c608ad222d330/tartanair_v2/ArchVizTinyHouseNight/Data_easy")
MALAGA = ("https://ingmec.ual.es/~jlblanco/malaga-urban-dataset/"
          "extracts/malaga-urban-dataset-extract-03.zip")
MALAGA_SHA256 = "ef268be54d81db35525e259901d6366b0810eb58a37b39be3491bf264da754f9"
SEQUENCES = {
    "desk": ("freiburg1", "desk", "e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c"),
    "desk2": ("freiburg1", "desk2", "a569e4cb453a3cd9285bc985fcb109e65f055c75b33a4b155acd9a68d96b77d2"),
    "office": ("freiburg3", "long_office_household", "c7cd8e1afb87c80e5744a356214819b110fa09b4744fa4ba0cc2382f9ba59e9c"),
}
TARTAN_ARCHIVES = {
    "depth_lcam_front": "3b588d706066e5c78987ebd9831288c4666855d99683ad9bcce1e3e44285dc62",
    "depth_lcam_right": "5cb7d512afaa73de504467e5efe342856decdb06e63902746ffdc49ef335604a",
    "image_lcam_front": "545dafb03e6eeea0e5ed225cb8f4ab40f645d3676be72905340191260e2227bf",
    "image_lcam_right": "e484154109453f4a6bd8ab160f92b63d8d41c7544d105f3d008e2ed46ce3b7cf",
}


def fetch(url: str, destination: Path, sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        verify(destination, sha256)
        return
    print(f"Downloading {destination.name}", flush=True)
    request = Request(url, headers={"User-Agent": "rgbd-map-lab dataset fetcher"})
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            stream.close()
            verify(temporary, sha256)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def verify(path: Path, sha256: str) -> None:
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"SHA-256 mismatch on {path}, got {digest}")
    print(f"Verified {path}", flush=True)


def complete_tum_tree(folder: Path) -> bool:
    return (all((folder / name).is_file() for name in ("rgb.txt", "depth.txt", "groundtruth.txt"))
            and all((folder / name).is_dir() for name in ("rgb", "depth")))


def extract_tum(archive: Path, output: Path) -> None:
    if complete_tum_tree(output):
        print(f"Already extracted {output}")
        return
    if output.exists():
        raise FileExistsError(f"Incomplete dataset directory. Choose another --out or move {output} aside.")
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as work:
        with tarfile.open(archive, "r:gz") as dataset:
            dataset.extractall(work, filter="data")
        folder = Path(work) / output.name
        if not complete_tum_tree(folder):
            raise ValueError(f"Expected RGB, depth and reference trajectory in {archive}")
        try:
            folder.rename(output)
        except OSError:
            if not complete_tum_tree(output):
                raise
    print(f"Extracted {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*SEQUENCES, "tartan", "malaga03"])
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.dataset == "malaga03":
        fetch(MALAGA, args.out / "archives" / "malaga03.zip", MALAGA_SHA256)
        return
    if args.dataset == "tartan":
        for asset, digest in TARTAN_ARCHIVES.items():
            fetch(f"{TARTAN}/{asset}.zip", args.out / "tartan-zips" / f"{asset}.zip", digest)
        return

    family, sequence, digest = SEQUENCES[args.dataset]
    name = f"rgbd_dataset_{family}_{sequence}"
    archive = args.out / "archives" / f"{name}.tgz"
    fetch(f"{TUM}/{family}/{name}.tgz", archive, digest)
    extract_tum(archive, args.out / name)


if __name__ == "__main__":
    main()
