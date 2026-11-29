from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .dataset import Camera


@dataclass
class Keyframe:
    timestamp: float
    world_from_camera: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray


@dataclass
class VisualMap:
    camera: Camera
    keyframes: list[Keyframe]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        offsets = np.cumsum([0, *(len(k.points) for k in self.keyframes)])
        metadata = {"format_version": 1, "camera": asdict(self.camera),
                    "coordinate_frame": "first RGB optical frame, meters"}
        temporary = directory / "feature_map.tmp.npz"
        np.savez_compressed(temporary, metadata=json.dumps(metadata), offsets=offsets,
                            timestamps=[k.timestamp for k in self.keyframes],
                            poses=np.stack([k.world_from_camera for k in self.keyframes]),
                            points=np.concatenate([k.points for k in self.keyframes]),
                            descriptors=np.concatenate([k.descriptors for k in self.keyframes]))
        temporary.replace(directory / "feature_map.npz")
        (directory / "map.json").write_text(json.dumps({**metadata, "keyframes": len(self.keyframes),
                                                      "landmarks": int(offsets[-1])}, indent=2) + "\n")

    @classmethod
    def load(cls, directory: Path) -> "VisualMap":
        with np.load(directory / "feature_map.npz", allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata["format_version"] != 1:
                raise ValueError("Feature map format version is unsupported")
            offsets, timestamps, poses = data["offsets"], data["timestamps"], data["poses"]
            points, descriptors = data["points"], data["descriptors"]
            keyframes = [Keyframe(float(t), transform, points[start:end], descriptors[start:end])
                         for t, transform, start, end in zip(timestamps, poses, offsets[:-1], offsets[1:], strict=True)]
        return cls(Camera(**metadata["camera"]), keyframes)
