"""Rewrite the graphs of the speech model and the letter model so that they run faster and give the same numbers, bit for bit.

    python scripts/faster_graphs.py speech.onnx faster.onnx      (needs onnx)
    python scripts/faster_graphs.py letters.onnx faster.onnx

The exported speech model works out every shape at run time and applies masks for batches that Ciada never
makes. No weight changes, and no sum is taken in another order: the model is quantized while it
runs, so even the last bit of a float can flip a step of the scale and move everything after it.
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

LENGTHS = (9, 10, 11, 12, 13, 14, 15, 16, 57, 58, 101, 334)  # frames: what holds at all of these holds at every length
FRONT_BANDS = 19  # what is left of the 80 mel bands where the 7 x 7 filter sits
INT, BOOL = np.dtype(np.int64), np.dtype(bool)


class Graph:
    def __init__(self, model: onnx.ModelProto):
        self.model = model
        g = model.graph
        self.weights = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        self.nodes = []
        for n in g.node:
            if n.op_type == "Constant":
                self.weights[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
            else:
                self.nodes.append(n)
        self.outputs = [o.name for o in g.output]

    def users(self, name: str) -> list:
        return [n for n in self.nodes if name in n.input]

    def maker(self, name: str):
        return next((n for n in self.nodes if name in n.output), None)

    def constant(self, name: str, value) -> str:
        self.weights[name] = np.asarray(value)
        return name

    def use(self, new: str, instead_of: str) -> None:
        for n in self.nodes:
            for k, name in enumerate(n.input):
                if name == instead_of:
                    n.input[k] = new

    def replace(self, node, *new) -> None:
        at = next(k for k, n in enumerate(self.nodes) if n is node)
        self.nodes[at : at + 1] = list(new)

    def clean(self) -> None:
        """Drop what no output needs, and put every node after the ones it reads."""
        captured = lambda n: {i for a in n.attribute if a.type == onnx.AttributeProto.GRAPH for x in a.g.node for i in x.input}
        makers = {o: n for n in self.nodes for o in n.output}
        done, order, stack = set(), [], [(o, False) for o in reversed(self.outputs)]
        while stack:
            name, ready = stack.pop()
            n = makers.get(name)
            if n is None or id(n) in done:
                continue
            if ready:
                done.add(id(n))
                order.append(n)
            else:
                stack.append((name, True))
                stack.extend((i, False) for i in [*n.input, *captured(n)])
        self.nodes = order
        used = {i for n in order for i in [*n.input, *captured(n)]} | set(self.outputs)
        self.weights = {k: v for k, v in self.weights.items() if k in used}

    def save(self) -> onnx.ModelProto:
        g = self.model.graph
        del g.node[:], g.initializer[:], g.value_info[:]
        g.node.extend(self.nodes)
        g.initializer.extend(numpy_helper.from_array(np.ascontiguousarray(v) if v.ndim else v, k) for k, v in self.weights.items())
        onnx.checker.check_model(self.model)
        return self.model


def observed(graph: Graph) -> dict[str, list[np.ndarray]]:
    """Every tensor of the graph at each of the LENGTHS."""
    names = [o for n in graph.nodes for o in n.output if o]
    model = onnx.ModelProto()
    model.CopyFrom(graph.save())
    del model.graph.output[:]
    model.graph.output.extend(onnx.ValueInfoProto(name=o) for o in names)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 2
    so.log_severity_level = 3
    s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(-8, 3, (1, max(LENGTHS), 80)).astype(np.float32)
    runs = [s.run(names, {"x": x[:, :t], "x_lens": np.array([t], np.int64)}) for t in LENGTHS]
    return {name: [r[k] for r in runs] for k, name in enumerate(names)}


def settle_shapes(graph: Graph) -> None:
    """Masks that mask nothing go; shapes that never change become constants, and those that always agree become one."""
    seen = observed(graph)
    for n in [n for n in graph.nodes if n.op_type == "Where"]:
        if seen[n.output[0]][0].dtype == np.float32 and not any(v.any() for v in seen[n.input[0]]):
            graph.use(n.input[2], n.output[0])
    first: dict[tuple, str] = {}
    for n in graph.nodes:
        for name in n.output:
            v = seen[name]
            if v[0].dtype not in (INT, BOOL):
                continue
            same = first.setdefault((v[0].dtype, *((x.shape, x.tobytes()) for x in v)), name)
            if all(x.shape == v[0].shape and (x == v[0]).all() for x in v):
                same = graph.constant(name + "_always", v[0])
            graph.use(same, name)
    for n in [n for n in graph.nodes if n.op_type == "Reshape" and n.input[1] not in graph.weights]:
        if n.input[0] not in seen:
            continue
        old, new = ([x.shape for x in seen[name]] for name in (n.input[0], n.output[0]))
        shape = []
        for k in range(len(new[0])):
            sizes = [s[k] for s in new]
            kept = k < len(old[0]) and sizes == [s[k] for s in old]
            shape.append(sizes[0] if len(set(sizes)) == 1 else 0 if kept else -1)
        if shape.count(-1) <= 1:
            n.input[1] = graph.constant(n.output[0] + "_shape", np.array(shape, np.int64))
    graph.clean()


def settle_branches(graph: Graph) -> None:
    """A branch that is always taken, and only reads a table, becomes the table. Besides the time, onnxruntime 1.24 to
    1.27 cannot load a model in which the condition of an If is a constant."""
    for n in [n for n in graph.nodes if n.op_type == "If" and n.input[0] in graph.weights]:
        taken = "then_branch" if graph.weights[n.input[0]].item() else "else_branch"
        branch = next(a.g for a in n.attribute if a.name == taken)
        if len(branch.node) == 1 and branch.node[0].op_type == "Constant":
            graph.use(graph.constant(n.output[0] + "_table", numpy_helper.to_array(branch.node[0].attribute[0].t)), n.output[0])
    graph.clean()


def clip_with_all_threads(graph: Graph) -> None:
    """min(x, 80), the overflow guard of the activations, as a Clip: Min runs on one thread, Clip on all of them."""
    for n in graph.nodes:
        if n.op_type == "Min":
            n.op_type = "Clip"
            n.input[:] = [n.input[0], "", n.input[1]]


def flat_transposes(graph: Graph) -> None:
    """The attention keys, [time, 1, heads, d] to [heads, 1, d, time], turned as a plain matrix, which is several times faster."""
    for n in [n for n in graph.nodes if n.op_type == "Transpose" and list(n.attribute[0].ints) == [2, 1, 3, 0]]:
        shape = graph.maker(n.input[0])
        assert shape.op_type == "Reshape"
        zero, one, heads, d = graph.weights[shape.input[1]]
        if one != 1 or min(heads, d) < 1:
            continue
        name = n.output[0]
        graph.constant(name + "_rows", np.array([0, heads * d], np.int64))
        graph.constant(name + "_back", np.array([heads, 1, d, -1], np.int64))
        graph.replace(
            n,
            helper.make_node("Reshape", [n.input[0], name + "_rows"], [name + "_a"]),
            helper.make_node("Transpose", [name + "_a"], [name + "_b"], perm=[1, 0]),
            helper.make_node("Reshape", [name + "_b", name + "_back"], [name]),
        )
    graph.clean()


def several_frames_at_once(graph: Graph, frames: int = 8) -> None:
    """The 7 x 7 filter that every channel has for itself: 8 copies of it, each a frame later than the one before, move
    on by 8 frames at a time. The runtime takes a channel's filters together, and one alone is its slowest case.

    Every output still adds up the same products in the same order, with zeros before and after them. That holds
    while a filter has at most 128 weights (here 14 x 7): the runtime cuts longer sums into parts."""
    for n in [n for n in graph.nodes if n.op_type == "Conv"]:
        attributes = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        weights = graph.weights[n.input[1]]
        if weights.shape[1:] != (1, 7, 7) or attributes["group"] != len(weights):
            continue
        channels, _, high, wide = weights.shape
        name = n.output[0]
        copies = np.zeros((channels, frames, high + frames - 1, wide), np.float32)
        for k in range(frames):
            copies[:, k, k : k + high] = weights[:, 0]
        graph.constant(name + "_filters", copies.reshape(channels * frames, 1, high + frames - 1, wide))
        graph.constant(name + "_bias", np.repeat(graph.weights[n.input[2]], frames))
        graph.constant(name + "_apart", np.array([channels, frames, -1, FRONT_BANDS], np.int64))
        graph.constant(name + "_joined", np.array([1, channels, -1, FRONT_BANDS], np.int64))
        graph.constant(name + "_zero", np.array([0], np.int64))
        graph.constant(name + "_axis", np.array([2], np.int64))
        top, left, bottom, right = attributes["pads"]
        graph.replace(
            n,
            helper.make_node("Conv", [n.input[0], name + "_filters", name + "_bias"], [name + "_a"], group=channels, strides=[frames, 1], pads=[top, left, bottom + frames - 1, right]),
            helper.make_node("Reshape", [name + "_a", name + "_apart"], [name + "_b"]),
            helper.make_node("Transpose", [name + "_b"], [name + "_c"], perm=[0, 2, 1, 3]),
            helper.make_node("Reshape", [name + "_c", name + "_joined"], [name + "_d"]),
            helper.make_node("Shape", [n.input[0]], [name + "_frames"], start=2, end=3),
            helper.make_node("Slice", [name + "_d", name + "_zero", name + "_frames", name + "_axis"], [name]),
        )
    graph.clean()


def only_the_word(graph: Graph) -> None:
    """The letter model reads a word with letters of its neighbors, and only the word's own letters are asked for: the
    second layer comes from either side only as far as the word, and only the word is scored. Rows of different
    lengths can be read together, because each layer that comes from the end is told where its row ends.

    New inputs: `length`, the letters in each row; `first` and `last`, where in the rows the words begin and end."""
    node = helper.make_node
    lower, upper = (n for n in graph.nodes if n.op_type == "GRU")
    scores = next(n for n in graph.nodes if n.op_type == "MatMul")
    for name, value in {"zero": [0], "one": [1], "everything": [1 << 40], "both": [0, 0, -1]}.items():
        graph.constant(name, np.array(value, np.int64))
    for k, side in enumerate(("on", "back")):
        for part, name in zip("WRB", upper.input[1:4]):
            graph.constant(f"{side}_{part}", graph.weights[name][k : k + 1])
    size = {"hidden_size": 256, "linear_before_reset": 1}
    lower.input[4] = "length"
    del lower.input[5:]
    y, asked = upper.input[0], scores.input[0]
    graph.nodes = [n for n in graph.nodes if n is not upper and asked not in n.output]
    graph.nodes += [
        node("Slice", [y, "zero", "last", "zero"], ["y_on"]),
        node("GRU", ["y_on", "on_W", "on_R", "on_B"], ["on_all"], direction="forward", **size),
        node("Slice", ["on_all", "first", "last", "zero"], ["on"]),
        node("Slice", [y, "first", "everything", "zero"], ["y_back"]),
        node("Cast", ["first"], ["first_32"], to=onnx.TensorProto.INT32),
        node("Sub", ["length", "first_32"], ["length_back"]),
        node("GRU", ["y_back", "back_W", "back_R", "back_B", "length_back"], ["back_all"], direction="reverse", **size),
        node("Sub", ["last", "first"], ["count"]),
        node("Slice", ["back_all", "zero", "count", "zero"], ["back"]),
        node("Concat", ["on", "back"], ["sides"], axis=1),
        node("Transpose", ["sides"], ["sides_by_row"], perm=[2, 0, 1, 3]),
        node("Reshape", ["sides_by_row", "both"], [asked]),
    ]
    g = graph.model.graph
    g.input.append(helper.make_tensor_value_info("length", onnx.TensorProto.INT32, ["B"]))
    g.input.extend(helper.make_tensor_value_info(name, onnx.TensorProto.INT64, [1]) for name in ("first", "last"))
    g.output[0].type.tensor_type.shape.dim[1].dim_param = "m"
    graph.clean()


def main(source: str, target: str) -> None:
    graph = Graph(onnx.load(source))
    speech = (settle_shapes, settle_branches, clip_with_all_threads, flat_transposes, several_frames_at_once)
    for step in (only_the_word,) if any(n.op_type == "GRU" for n in graph.nodes) else speech:
        step(graph)
        print(f"{step.__name__}: {len(graph.nodes)} nodes")
    onnx.save(graph.save(), target)


if __name__ == "__main__":
    main(*sys.argv[1:])
