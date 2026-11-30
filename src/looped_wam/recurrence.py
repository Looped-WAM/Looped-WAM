"""The shared physical block schedule for distillation, joint training, and inference."""

from .config import LAYOUT

DEFAULT_LOOP_LAYERS = LAYOUT["prelude"], LAYOUT["core"], LAYOUT["coda"]


def block_ranges(layers=DEFAULT_LOOP_LAYERS):
    pre, core, post = layers
    return range(pre), range(pre, pre + core), range(pre + core, pre + core + post)


PRELUDE, CORE, CODA = block_ranges()


def execution_plan(depth, layers=DEFAULT_LOOP_LAYERS):
    pre, core, post = block_ranges(layers)
    return list(pre) + list(core) * depth + list(post)


def checkpoint_layer(policy, index):
    return (policy is True or policy == "all"
            or (policy == "alternating" and index % 2 == 0)
            or (policy == "two-thirds" and index % 3 != 2))


def run_recurrence(state, layer, depth, *, layers=DEFAULT_LOOP_LAYERS, all_exits=False):
    pre, core, post = block_ranges(layers)
    for index in pre:
        state = layer(index, *state)
    exits = []
    for iteration in range(depth):
        for index in core:
            state = layer(index, *state)
        if all_exits or iteration == depth - 1:
            output = state
            for index in post:
                output = layer(index, *output)
            exits.append(output)
    return exits if all_exits else exits[0]
