"""Read local LeRobot v2.1 episodes and v3.0 sharded datasets directly."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import resize

from looped_wam.preprocessing.statistics import read_jsonl, robotwin_moments

CAMERAS = {
    "robotwin": (("cam_high",), ("cam_left_wrist",), ("cam_right_wrist",)),
    "libero-plus": (("image", "agentview_image", "main_image"),
                    ("wrist_image", "image2", "robot0_eye_in_hand_image")),
}
TASK_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {}"


@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    data: Path
    data_start: int
    videos: dict


def load_episodes(root, info, version, cameras):
    data_template = info["data_path"]
    video_template = info.get("video_path")
    if cameras and not video_template:
        raise ValueError("Video features require meta/info.json video_path")
    if version == "v2.1":
        for row in read_jsonl(root / "meta/episodes.jsonl"):
            index = int(row["episode_index"])
            location = dict(episode_index=index, episode_chunk=index // int(info["chunks_size"]))
            data = root / data_template.format(**location)
            videos = {camera: (root / video_template.format(video_key=camera, **location), 0.0)
                      for camera in cameras}
            yield Episode(index, int(row["length"]), data, 0, videos)
        return

    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            data = root / data_template.format(chunk_index=row["data/chunk_index"],
                                               file_index=row["data/file_index"])
            videos = {}
            for camera in cameras:
                prefix = f"videos/{camera}"
                video = video_template.format(video_key=camera, chunk_index=row[f"{prefix}/chunk_index"],
                                              file_index=row[f"{prefix}/file_index"])
                videos[camera] = (root / video, float(row[f"{prefix}/from_timestamp"]))
            yield Episode(int(row["episode_index"]), int(row["length"]), data,
                          int(row["dataset_from_index"]), videos)


def read_tasks(root, version):
    if version == "v2.1":
        rows = read_jsonl(root / "meta/tasks.jsonl")
        return {int(row["task_index"]): str(row["task"]) for row in rows}

    table = pq.read_table(root / "meta/tasks.parquet")
    # LeRobot v3 can serialize task names as an unnamed pandas index.
    task_column = "task" if "task" in table.column_names else "__index_level_0__"
    return {int(index): str(task) for index, task in
            zip(table["task_index"].to_pylist(), table[task_column].to_pylist())}


class JointTargets:
    def __init__(self, root, stats_path, variant):
        self.variant = variant
        if variant == "libero-plus":
            from looped_wam.preprocessing.normalizer import LinearNormalizer, load_dataset_stats_from_json

            if stats_path is None:
                raise ValueError("LIBERO joint training requires Fast-WAM --dataset-stats JSON")
            shape_meta = {"action": [{"key": "default"}], "state": [{"key": "default"}]}
            self.normalizer = LinearNormalizer(
                shape_meta, False, "min/max", None, load_dataset_stats_from_json(str(stats_path)))
        else:
            path = stats_path or root / "meta/stats.json"
            self.moments = robotwin_moments(path if path.is_file() or stats_path is not None
                                           else root / "meta/episodes_stats.jsonl")

    def __call__(self, actions, state, action_is_pad):
        if self.variant == "libero-plus":
            if actions.shape[-1] != 7 or state.shape != (8,):
                raise ValueError("LIBERO training requires native 7-D actions and 8-D state")
            actions[action_is_pad, :6] = 0
            normalized = self.normalizer.forward({
                "action": {"default": torch.from_numpy(actions)},
                "state": {"default": torch.from_numpy(state)},
            })
            return normalized["action"]["default"], normalized["state"]["default"]
        action = torch.as_tensor(actions, dtype=torch.float32)
        proprio = torch.as_tensor(state, dtype=torch.float32)
        if action.shape[-1:] != (14,) or proprio.shape != (14,):
            raise ValueError(f"Expected 14-D RoboTwin actions and state, got {action.shape}, {proprio.shape}")
        if not torch.isfinite(action).all() or not torch.isfinite(proprio).all():
            raise ValueError("RoboTwin actions and state must be finite")
        action_mean, action_std = self.moments["action"]
        state_mean, state_std = self.moments["state"]
        action = action * (1 / (action_std + 1e-8)) - action_mean / (action_std + 1e-8)
        proprio = proprio * (1 / (state_std + 1e-8)) - state_mean / (state_std + 1e-8)
        return action.clamp(-5, 5).float(), proprio.clamp(-5, 5).float()


def resolve_cameras(features, variant, override):
    aliases = CAMERAS[variant]
    if override is not None:
        keys = [key.strip() for key in override.split(",")]
        if len(keys) != len(aliases) or len(set(keys)) != len(keys):
            raise ValueError(f"--cameras needs {len(aliases)} distinct comma-separated feature names")
    else:
        keys = []
        for alternatives in aliases:
            candidates = [name for alias in alternatives for name in (f"observation.images.{alias}", alias)]
            keys.append(next((name for name in candidates if name in features), candidates[0]))
    for key in keys:
        if features.get(key, {}).get("dtype") not in {"image", "video"}:
            raise ValueError(f"Camera {key} needs an image/video feature in meta/info.json (see --cameras)")
    return tuple(keys)


class LeRobotSamples(Dataset):
    def __init__(self, root, *, variant, joint, stats_path=None, cameras=None, sample_stride=None,
                 video_stride=4, video_frames=9, video_tolerance=None):
        if sample_stride is None:
            sample_stride = 1 if variant == "libero-plus" else 8
        if sample_stride < 1 or video_stride < 1 or video_frames < 5 or (video_frames - 1) % 4:
            raise ValueError("Expected positive strides and video_frames = 1 + 4k, k >= 1")
        if video_tolerance is not None and (not math.isfinite(video_tolerance) or video_tolerance <= 0):
            raise ValueError("Video timestamp tolerance must be positive and finite")
        self.root = Path(root)
        info = json.loads((self.root / "meta/info.json").read_text())
        version = info["codebase_version"]
        if version not in {"v2.1", "v3.0"}:
            raise ValueError(f"Unsupported LeRobot codebase_version: {version}")
        self.version, self.variant = version, variant
        self.sample_stride = sample_stride
        self.image_offsets = np.arange(video_frames) * video_stride
        self.action_offsets = np.arange(32)
        self.fps = float(info["fps"])
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("LeRobot meta/info.json fps must be positive and finite")
        self.tolerance = video_tolerance if video_tolerance is not None else 0.5 / self.fps + 1e-3
        self.cameras = resolve_cameras(info["features"], variant, cameras)
        self.images = tuple(key for key in self.cameras if info["features"][key]["dtype"] == "image")
        video_keys = [key for key in self.cameras if key not in self.images]
        self.tasks = read_tasks(self.root, version)
        self.targets = JointTargets(self.root, stats_path, variant) if joint else None
        self.episodes, self.ends = [], []
        for episode in load_episodes(self.root, info, version, video_keys):
            # Distillation requires a real future frame. Joint training can still use a real tail action.
            stops = episode.length if joint else episode.length - video_stride
            if stops > 0:
                count = (stops + sample_stride - 1) // sample_stride
                self.episodes.append(episode)
                self.ends.append((self.ends[-1] if self.ends else 0) + count)
        if not self.episodes:
            raise ValueError(f"No training windows found in {self.root}")

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=2)
    def _table(self, path):
        columns = ["timestamp", "task_index", "episode_index", *self.images]
        if self.version == "v3.0":
            columns.append("index")
        if self.targets is not None:
            columns.extend(("action", "observation.state"))
        table = pq.read_table(path, columns=columns, use_threads=False)
        indices = table["index"].to_numpy() if self.version == "v3.0" else None
        return table, indices

    def _images(self, table, rows, camera):
        from PIL import Image

        frames = {}
        for row in set(rows.tolist()):
            asset = table[camera][row].as_py()
            source = BytesIO(asset["bytes"]) if asset["bytes"] is not None else self.root / asset["path"]
            with Image.open(source) as image:
                frames[row] = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        return torch.stack([frames[int(row)] for row in rows]).float().div_(255)

    def _video(self, episode, table, rows, times, camera):
        if camera in self.images:
            return self._images(table, rows, camera)
        from looped_wam.preprocessing.video import decode_selected_rgb

        path, offset = episode.videos[camera]
        return decode_selected_rgb(path, (times + offset).tolist(), self.tolerance)

    def __getitem__(self, item):
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)
        slot = bisect_right(self.ends, item)
        start = (item - (self.ends[slot - 1] if slot else 0)) * self.sample_stride
        episode = self.episodes[slot]
        table, indices = self._table(episode.data)
        first = 0 if indices is None else int(np.searchsorted(indices, episode.data_start))
        episode_rows = table["episode_index"].slice(first, episode.length).to_numpy()
        if len(episode_rows) != episode.length or not np.all(episode_rows == episode.index):
            raise ValueError(f"Episode {episode.index} does not match the metadata in {episode.data}")
        image_indices = start + self.image_offsets
        image_rows = first + np.minimum(image_indices, episode.length - 1)
        times = np.asarray([table["timestamp"][int(row)].as_py() for row in image_rows], dtype=np.float64)
        frames = [self._video(episode, table, image_rows, times, camera) for camera in self.cameras]
        if self.variant == "robotwin":
            high, left, right = [resize(resize(video, [240, 320], antialias=True), size, antialias=True)
                                 for video, size in zip(frames, ([256, 320], [128, 160], [128, 160]))]
            canvas = torch.cat((high, torch.cat((left, right), dim=-1)), dim=-2)
        else:
            canvas = torch.cat([resize(video, [224, 224], antialias=True) for video in frames], dim=-1)
        task = self.tasks[int(table["task_index"][first + start].as_py())]
        if "@" in task:
            task = task.split("@")[1]
        prompt = TASK_PROMPT.format(task)
        sample = dict(video=(canvas * 2 - 1).transpose(0, 1).contiguous(), prompt=prompt,
                      image_is_pad=torch.from_numpy(image_indices >= episode.length))
        if self.targets is not None:
            action_indices = start + self.action_offsets
            action_rows = first + np.minimum(action_indices, episode.length - 1)
            actions = np.asarray([table["action"][int(row)].as_py() for row in action_rows], dtype=np.float32)
            state = np.asarray(table["observation.state"][first + start].as_py(), dtype=np.float32)
            action_is_pad = action_indices >= episode.length
            action, proprio = self.targets(actions, state, action_is_pad)
            sample.update(action=action, proprio=proprio,
                          action_is_pad=torch.from_numpy(action_is_pad))
        return sample
