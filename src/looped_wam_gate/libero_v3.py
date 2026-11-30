"""LeRobot v3 LIBERO windows with two 224-pixel camera views."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torchvision.transforms.functional import resize

from looped_wam.preprocessing.normalizer import LinearNormalizer, load_dataset_stats_from_json

from looped_wam.preprocessing.video import decode_selected_rgb

# image2 is the wrist camera in lerobot/libero; the policy uses wrist_image.
CAMERAS = ("image", "wrist_image")
CAMERA_FALLBACK = {"wrist_image": "image2"}
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {}"
ACTIONS = np.arange(32)
IMAGES = np.arange(0, 33, 4)


class LiberoV3Dataset(torch.utils.data.Dataset):
    def __init__(self, root, stats_json=None, *, stride=8, video_tolerance_s=0.15, normalize=True):
        self.root = Path(root)
        info = json.loads((self.root / "meta/info.json").read_text())
        if info.get("codebase_version") != "v3.0":
            raise ValueError("Expected LeRobot v3.0 layout")
        self.info = info
        self.stride = max(1, int(stride))
        self.video_tolerance_s = float(video_tolerance_s)
        self.fps = float(info.get("fps") or 10.0)
        tasks = pq.read_table(self.root / "meta/tasks.parquet")
        names = tasks.column_names
        task_col = "task" if "task" in names else names[-1]
        index_col = "task_index" if "task_index" in names else names[0]
        self.tasks = {
            int(i): str(t) for i, t in zip(tasks[index_col].to_pylist(), tasks[task_col].to_pylist())
        }
        episode_files = sorted((self.root / "meta/episodes").rglob("*.parquet"))
        if not episode_files:
            raise FileNotFoundError("No episode parquet under meta/episodes")
        episodes = pa.concat_tables([pq.read_table(path) for path in episode_files])
        self.episode_table = episodes
        self.episode_index = np.asarray(episodes["episode_index"].to_pylist(), dtype=np.int64)
        length_col = "length" if "length" in episodes.column_names else "meta/length"
        if length_col not in episodes.column_names:
            raise ValueError(f"Episode table missing length, columns={episodes.column_names}")
        self.lengths = np.asarray(episodes[length_col].to_pylist(), dtype=np.int64)
        self.from_index = None
        for key in ("dataset_from_index", "from_index", "index_from"):
            if key in episodes.column_names:
                self.from_index = np.asarray(episodes[key].to_pylist(), dtype=np.int64)
                break
        self.video_meta = {}
        self.camera_keys = {}
        for camera in CAMERAS:
            resolved = self._resolve_camera(camera, episodes.column_names)
            self.camera_keys[camera] = resolved
            prefix = f"videos/observation.images.{resolved}"
            chunk_key = f"{prefix}/chunk_index"
            file_key = f"{prefix}/file_index"
            from_key = f"{prefix}/from_timestamp"
            missing = [key for key in (chunk_key, file_key, from_key) if key not in episodes.column_names]
            if missing:
                raise ValueError(f"Episode table missing {missing} for camera {camera}->{resolved}")
            self.video_meta[camera] = {
                "chunk": np.asarray(episodes[chunk_key].to_pylist(), dtype=np.int64),
                "file": np.asarray(episodes[file_key].to_pylist(), dtype=np.int64),
                "from_ts": np.asarray(episodes[from_key].to_pylist(), dtype=np.float64),
            }
        self.windows = []
        for loc, (episode, length) in enumerate(zip(self.episode_index, self.lengths)):
            for start in range(0, max(int(length), 1), self.stride):
                self.windows.append((int(loc), int(episode), int(start)))
        self.normalize = bool(normalize) and stats_json is not None
        self.normalizer = None
        if self.normalize:
            self.normalizer = LinearNormalizer(
                {"action": [{"key": "default"}], "state": [{"key": "default"}]},
                False, "min/max", None, load_dataset_stats_from_json(stats_json),
            )
        self.data_files = sorted((self.root / "data").rglob("*.parquet"))
        if not self.data_files:
            raise FileNotFoundError("No data parquet files")
        self._file_ranges = []
        start = 0
        for path in self.data_files:
            rows = pq.read_metadata(path).num_rows
            self._file_ranges.append((start, start + rows, path))
            start += rows
        self.total_rows = start

    def _resolve_camera(self, camera, columns):
        candidates = [camera]
        if camera in CAMERA_FALLBACK:
            candidates.append(CAMERA_FALLBACK[camera])
        for name in candidates:
            if f"videos/observation.images.{name}/chunk_index" in columns:
                return name
        raise ValueError(f"Cannot resolve camera {camera} from {columns[:12]}")

    def __len__(self):
        return len(self.windows)

    def _global_row(self, loc, start):
        if self.from_index is not None:
            return int(self.from_index[loc] + start)
        return int(self.lengths[:loc].sum() + start)

    def _row_file(self, global_row):
        for begin, end, path in self._file_ranges:
            if begin <= global_row < end:
                return path, global_row - begin
        raise IndexError(global_row)

    @lru_cache(maxsize=8)
    def _file_table(self, path):
        cols = ("timestamp", "action", "observation.state", "task_index", "episode_index")
        available = set(pq.read_schema(path).names)
        use = [c for c in cols if c in available]
        return pq.read_table(path, columns=use, use_threads=False)

    def _video_path(self, camera, loc):
        key = f"observation.images.{self.camera_keys[camera]}"
        chunk = int(self.video_meta[camera]["chunk"][loc])
        file_index = int(self.video_meta[camera]["file"][loc])
        path = self.root / self.info["video_path"].format(
            video_key=key, chunk_index=chunk, file_index=file_index,
        )
        if not path.is_file():
            alias = self.root / "videos" / f"observation.images.{camera}" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4"
            if alias.is_file():
                return alias
            raise FileNotFoundError(path)
        return path

    def __getitem__(self, index):
        loc, episode, start = self.windows[index]
        length = int(self.lengths[loc])
        last = length - 1
        global_row = self._global_row(loc, start)
        path, local = self._row_file(global_row)
        table = self._file_table(str(path))
        episode_first = local - start
        episode_last = episode_first + last
        action_rows = np.clip(local + ACTIONS, episode_first, episode_last)
        image_rows = np.clip(local + IMAGES, episode_first, episode_last)
        actions = torch.tensor(np.stack([table.column("action")[int(i)].as_py() for i in action_rows]), dtype=torch.float32)
        states = torch.tensor(table.column("observation.state")[int(local)].as_py(), dtype=torch.float32)
        task_index = int(table.column("task_index")[int(local)].as_py())
        if "timestamp" in table.column_names:
            timestamps = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64)
        else:
            timestamps = np.arange(table.num_rows, dtype=np.float64) / self.fps
        views = []
        for camera in CAMERAS:
            video_path = self._video_path(camera, loc)
            times = (float(self.video_meta[camera]["from_ts"][loc]) + timestamps[image_rows]).tolist()
            video = decode_selected_rgb(video_path, times, self.video_tolerance_s)
            video = (video * 255).to(torch.uint8).float() / 255
            views.append(resize(video, [224, 224], antialias=True))
        canvas = torch.cat(views, dim=-1)
        video = (canvas * 2 - 1).permute(1, 0, 2, 3).contiguous().to(torch.bfloat16)
        if self.normalizer is not None:
            normalized = self.normalizer.forward({
                "action": {"default": actions},
                "state": {"default": states.unsqueeze(0)},
            })
            actions = normalized["action"]["default"]
            proprio = normalized["state"]["default"]
        else:
            proprio = states.unsqueeze(0)
        instruction = self.tasks[task_index]
        if "@" in instruction:
            instruction = instruction.split("@")[1]
        image_indices = start + IMAGES
        action_indices = start + ACTIONS
        return {
            "video": video,
            "action": actions,
            "proprio": proprio,
            "image_is_pad": torch.from_numpy(image_indices > last),
            "action_is_pad": torch.from_numpy(action_indices > last),
            "instruction": instruction,
            "prompt": PROMPT.format(instruction),
            "episode_id": torch.tensor(episode, dtype=torch.long),
            "task_id": torch.tensor(task_index, dtype=torch.long),
        }
