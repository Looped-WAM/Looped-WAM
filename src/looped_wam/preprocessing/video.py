"""PyAV decoding with the original seek/PTS selection, converting selected RGB only."""
import av
import torch


def decode_selected_rgb(video_path, timestamps, tolerance_s, metrics=None):
    # Match torchvision VideoReader(pyav).seek(keyframes_only=True) exactly,
    # including its stream time-base rounding and float32 nearest-PTS selection.
    with av.open(str(video_path), metadata_errors="ignore") as container:
        stream=container.streams.get(video=0)[0]
        first=max(0,min(timestamps));last=max(timestamps)
        container.seek(int(round(first/stream.time_base)),backward=True,any_frame=False,stream=stream)
        frames=[];pts=[]
        iterator=container.decode(video=0)
        while True:
            try: frame=next(iterator)
            except (StopIteration,av.error.EOFError): break
            time=float(frame.pts*frame.time_base)
            frames.append(frame);pts.append(time)
            if time>=last: break
        if not frames: raise RuntimeError(f"No decoded video frames: {video_path}")
        query=torch.tensor(timestamps,dtype=torch.float32)
        loaded=torch.tensor(pts,dtype=torch.float32)
        distances=torch.cdist(query[:,None],loaded[:,None],p=1)
        minimum,indices=distances.min(1)
        assert (minimum<tolerance_s).all(),f"Video PTS outside tolerance: {video_path}; {minimum=}"
        # Repeated tail-padding timestamps share the same conversion. RGB uses
        # precisely the same PyAV operation as torchvision VideoReader.__next__.
        rgb={i:torch.as_tensor(frames[i].to_rgb().to_ndarray()).permute(2,0,1)
             for i in dict.fromkeys(indices.tolist())}
        result=torch.stack([rgb[i] for i in indices.tolist()]).type(torch.float32)/255
        if metrics is not None:
            metrics.update(decoded_frames=len(frames),rgb_converted_frames=len(rgb),requested_frames=len(timestamps))
        return result
