"""Export decoded RGB predictions for review; the NPZ retains exact pixels."""
from pathlib import Path
import os

import av
import numpy as np


def write_prediction_video(path,frames,*,fps=5):
    path=Path(path)
    frames=np.asarray(frames)
    if path.suffix.lower()!=".mp4":raise ValueError("Video output must end in .mp4")
    if frames.dtype!=np.uint8 or frames.ndim!=4 or frames.shape[-1]!=3 or not len(frames):
        raise ValueError("Expected nonempty uint8 RGB [T,H,W,3]")
    if frames.shape[1]%2 or frames.shape[2]%2 or fps<1:raise ValueError("Invalid video dimensions/rate")
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(f".{path.stem}.{os.getpid()}.tmp.mp4")
    try:
        with av.open(str(temporary),mode="w") as container:
            stream=container.add_stream("libx264",rate=fps)
            stream.width=frames.shape[2];stream.height=frames.shape[1]
            stream.pix_fmt="yuv420p";stream.options={"crf":"18","preset":"fast"}
            stream.codec_context.thread_count=2
            for frame in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame,format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():container.mux(packet)
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
