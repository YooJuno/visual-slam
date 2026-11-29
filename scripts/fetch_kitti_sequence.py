"""Fetch one grayscale sequence and the reference poses from the official KITTI archives."""

import argparse
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
GRAY_ZIP = f"{KITTI}/data_odometry_gray.zip"
POSES_ZIP = f"{KITTI}/data_odometry_poses.zip"
CHUNK = 1024 * 1024


def download_range(url: str, stream, interval: str, expected_total: int | None = None) -> tuple[int, int, int]:
    with urlopen(Request(url, headers={"Range": f"bytes={interval}"}), timeout=60) as response:
        bounds = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or bounds is None:
            raise OSError("KITTI server did not return a byte range")
        start, end, total = map(int, bounds.groups())
        expected = f"{start}-{end}" if expected_total else f"-{end - start + 1}"
        if expected != interval or (expected_total is not None and total != expected_total):
            raise OSError("KITTI server returned an unexpected byte range")
        print(f"Downloading {(end - start + 1) / 1e6:.1f} MB from the KITTI archive", flush=True)
        stream.seek(start)
        copyfileobj(response, stream, CHUNK)
        if stream.tell() != end + 1:
            raise OSError("KITTI archive range download was incomplete")
    return start, end, total


def sequence_members(archive: ZipFile, sequence: str):
    prefix = f"dataset/sequences/{sequence}/"
    wanted = re.compile(r"(?:image_[01]/\d{6}\.png|calib\.txt|times\.txt)")
    members = [entry for entry in archive.infolist()
               if entry.filename.startswith(prefix) and wanted.fullmatch(entry.filename[len(prefix):])]
    if not members:
        raise ValueError(f"No grayscale frames found for KITTI sequence {sequence}")
    return members


def fetch_sparse_archive(path: Path, sequence: str) -> None:
    with path.open("w+b") as stream:
        _, _, total = download_range(GRAY_ZIP, stream, "-12000000")
        with ZipFile(stream) as archive:
            members = sequence_members(archive, sequence)
            start = min(entry.header_offset for entry in members)
            last = max(entry.header_offset for entry in members)
            next_header = min((entry.header_offset for entry in archive.infolist() if entry.header_offset > last),
                              default=archive.start_dir)
        download_range(GRAY_ZIP, stream, f"{start}-{next_header - 1}", total)


def fetch(root: Path, sequence: str, gray_zip: Path | None) -> None:
    destination = root / "dataset" / "sequences" / sequence
    if destination.exists():
        raise FileExistsError(f"Sequence already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".download-") as working:
        work = Path(working)
        if gray_zip is None:
            gray_zip = work / "grayscale.zip"
            fetch_sparse_archive(gray_zip, sequence)
        with ZipFile(gray_zip) as archive:
            for member in sequence_members(archive, sequence):
                relative = PurePosixPath(member.filename).relative_to(f"dataset/sequences/{sequence}")
                file = work / "sequence" / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, file.open("wb") as stream:
                    copyfileobj(source, stream)
        poses = root / "data_odometry_poses.zip"
        if int(sequence) <= 10 and not poses.exists():
            temporary = work / "poses.zip"
            with urlopen(POSES_ZIP, timeout=60) as response, temporary.open("wb") as stream:
                copyfileobj(response, stream, CHUNK)
            with ZipFile(temporary) as archive:
                archive.read(f"dataset/poses/{sequence}.txt")
            temporary.replace(poses)
        (work / "sequence").rename(destination)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=int, choices=range(22), metavar="00–21")
    parser.add_argument("output", type=Path)
    parser.add_argument("--gray-zip", type=Path, help="use a local data_odometry_gray.zip")
    args = parser.parse_args()
    fetch(args.output, f"{args.sequence:02d}", args.gray_zip)


if __name__ == "__main__":
    main()
