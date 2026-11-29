"""Fetch the exact public archives used in the benchmarks and verify SHA-256."""

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import tarfile
from urllib.request import Request, urlopen


TUM = "https://cvg.cit.tum.de/rgbd/dataset"
TARTAN = ("https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/"
          "AUTH_ac8533a83cff4d48bc8c608ad222d330/tartanair_v2/ArchVizTinyHouseNight/Data_easy")
SEQUENCES = {
    "desk": ("freiburg1", "desk", "e983d6830916e66dc4a46a71368046b179b283de87769690e7aa4e0b9483530c"),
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
    source = destination
    if not destination.exists():
        source = destination.with_suffix(destination.suffix + ".part")
        print(f"Downloading {destination.name}", flush=True)
        request = Request(url, headers={"User-Agent": "rgbd-map-lab dataset fetcher"})
        with urlopen(request, timeout=60) as response, source.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"SHA-256 mismatch on {source}, got {digest}")
    if source != destination:
        source.replace(destination)
    print(f"Verified {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["desk", "office", "tartan"])
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.dataset == "tartan":
        for asset, digest in TARTAN_ARCHIVES.items():
            fetch(f"{TARTAN}/{asset}.zip", args.out / "tartan-zips" / f"{asset}.zip", digest)
        return

    family, sequence, digest = SEQUENCES[args.dataset]
    name = f"rgbd_dataset_{family}_{sequence}"
    archive = args.out / "archives" / f"{name}.tgz"
    fetch(f"{TUM}/{family}/{name}.tgz", archive, digest)
    output = args.out / name
    if all((output / filename).is_file() for filename in ("rgb.txt", "depth.txt", "groundtruth.txt")):
        print(f"Already extracted {output}")
        return
    with tarfile.open(archive, "r:gz") as dataset:
        dataset.extractall(args.out, filter="data")
    print(f"Extracted {output}")


if __name__ == "__main__":
    main()
