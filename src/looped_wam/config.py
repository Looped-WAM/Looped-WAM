"""Model and robot interface settings for Looped-WAM."""
from dataclasses import asdict, dataclass
import math
from typing import ClassVar


LAYOUT = dict(prelude=5, core=5, coda=5, max_loops=4,
              injection="none", exits="final_plus_mean_of_earlier_per_modality")
LIBERO_LAYOUT = dict(LAYOUT, variant="libero-plus")
SOURCE_LAYERS = (*range(5), *range(12, 17), *range(25, 30))


@dataclass(frozen=True)
class ModelConfig:
    layouts: ClassVar[dict] = {"robotwin": LAYOUT, "libero-plus": LIBERO_LAYOUT}
    action_dim: int = 14
    proprio_dim: int | None = 14
    activation_checkpointing: str = "none"
    split_training_attention: bool = True
    loss_lambda_video: float = 1.0
    loss_lambda_action: float = 1.0
    video_shift: float = 5.0
    action_shift: float = 1.0
    tiny: bool = False  # CPU correctness checks only; full width is the default.
    variant: str = "robotwin"
    pre_loop_layers: int = LAYOUT["prelude"]
    in_loop_layers: int = LAYOUT["core"]
    post_loop_layers: int = LAYOUT["coda"]

    def __post_init__(self):
        if self.variant not in self.layouts:
            raise ValueError(f"Unknown Looped-WAM variant: {self.variant}")
        if (any(type(count) is not int or count < 0 for count in self.loop_layers)
                or self.in_loop_layers == 0 or self.num_layers > 30):
            raise ValueError("Use nonnegative loop layer counts, at least one in-loop layer, and at most 30 total layers")
        if type(self.action_dim) is not int or self.action_dim < 1:
            raise ValueError("action_dim must be a positive integer")
        if self.proprio_dim is not None and (type(self.proprio_dim) is not int or self.proprio_dim < 1):
            raise ValueError("proprio_dim must be a positive integer or None")
        if self.activation_checkpointing not in ("none", "all", "alternating", "two-thirds"):
            raise ValueError("Unknown activation-checkpointing policy")
        for name in ("video_shift", "action_shift", "loss_lambda_video", "loss_lambda_action"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    @property
    def text_dim(self):
        return 16 if self.tiny else 4096

    @property
    def layout(self):
        return dict(self.layouts[self.variant], prelude=self.pre_loop_layers,
                    core=self.in_loop_layers, coda=self.post_loop_layers)

    def matches_layout(self, layout):
        # Older pure-loop LIBERO checkpoints used the exit loss to identify the task.
        if (self.variant == "libero-plus" and isinstance(layout, dict)
                and "variant" not in layout and layout.get("exits") == "all_four_full_codas_equal_GT_loss"):
            layout = dict(layout, variant="libero-plus", exits=LAYOUT["exits"])
        return layout == self.layout

    @property
    def loop_layers(self):
        return self.pre_loop_layers, self.in_loop_layers, self.post_loop_layers

    @property
    def num_layers(self):
        return sum(self.loop_layers)

    @property
    def teacher_layers(self):
        pre, core, post = self.loop_layers
        # Keep the start and end of the teacher. Center the repeated group in
        # the remaining interval, shifting it only to avoid overlap.
        core_start = min(max(pre, (30 - core) // 2), 30 - post - core)
        return (*range(pre), *range(core_start, core_start + core), *range(30 - post, 30))

    def to_dict(self):
        return asdict(self)


def expert_configs(config: ModelConfig):
    tiny = config.tiny
    common = dict(num_layers=config.num_layers, text_dim=config.text_dim,
                  freq_dim=16 if tiny else 256, eps=1e-6,
                  num_heads=4 if tiny else 24, attn_head_dim=8 if tiny else 128)
    video = dict(common, hidden_dim=32 if tiny else 3072,
                 ffn_dim=64 if tiny else 14336, in_dim=48, out_dim=48,
                 patch_size=(1, 2, 2), has_image_input=False,
                 seperated_timestep=True, fuse_vae_embedding_in_latents=True,
                 video_attention_mask_mode="first_frame_causal", action_conditioned=False,
                 action_dim=config.action_dim)
    action = dict(common, hidden_dim=16 if tiny else 1024,
                  ffn_dim=32 if tiny else 4096, action_dim=config.action_dim)
    return video, action
