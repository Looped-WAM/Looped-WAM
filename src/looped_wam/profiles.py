"""Read task settings for the training and offline inference commands."""

import argparse
from pathlib import Path
import sys

TASKS = ("robotwin", "libero")
DEFAULT_CONFIG = Path("config/looped_wam.yaml")
RESOURCE_DIR = Path(__file__).resolve().parent / "resources"


def parse_profile(parser, workflow, argv=None):
    """Use command-line values over YAML values over the command's defaults."""
    parser.add_argument("--config", type=Path, help=f"YAML profiles (default {DEFAULT_CONFIG.name} with --task)")
    parser.add_argument("--task", choices=TASKS, dest="profile_task", help="Select a task profile")
    argv = sys.argv[1:] if argv is None else argv
    if "--help" in argv or "-h" in argv:
        return parser.parse_args(argv)
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--config", type=Path)
    selector.add_argument("--task", choices=TASKS, dest="profile_task")
    selection, _ = selector.parse_known_args(argv)
    if selection.config is None and selection.profile_task is None:
        return parser.parse_args(argv)
    if selection.profile_task is None:
        parser.error("--config requires --task robotwin or --task libero")

    import yaml

    path = selection.config or DEFAULT_CONFIG
    task = selection.profile_task
    try:
        settings = (yaml.safe_load(path.read_text())[task][workflow]
                    if selection.config is not None or path.exists() else {})
        if not isinstance(settings, dict):
            raise ValueError(f"{task}.{workflow} must be a mapping")
        actions = {action.dest: action for action in parser._actions
                   if action.option_strings and action.dest not in {"help", "config", "profile_task", "variant"}}
        for key, value in settings.items():
            if key not in actions:
                raise ValueError(f"Unknown setting {task}.{workflow}.{key}")
            if value is None:
                continue
            action = actions[key]
            if type(action.default) is bool:
                if type(value) is not bool:
                    raise ValueError(f"{key} must be true or false")
            elif action.type is not None:
                if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                    raise ValueError(f"{key} must be a scalar")
                value = action.type(str(value))
            elif not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            if action.choices is not None and value not in action.choices:
                raise ValueError(f"{key} must be one of {tuple(action.choices)}")
            action.required = False
            parser.set_defaults(**{key: value})
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.error(f"{path}: {error}")
    if workflow == "inference":
        args = parser.parse_args(argv)
        if args.task is not None and args.task != task:
            parser.error("The positional task must match --task")
        args.task = task
    else:
        variant = "libero-plus" if task == "libero" else task
        parser.set_defaults(variant=variant)
        args = parser.parse_args(argv)
        if args.variant != variant:
            parser.error("--variant must match --task")
    return args
