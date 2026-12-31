"""Build the historical ONNX graph with the exact node and array order."""

import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T


def export(models, destination):
    W = (48, 96, 192, 256)
    N = []
    I = []
    c = [0]

    def k(a):
        c[0] += 1
        n = f"k{c[0]}"
        I.append(nh.from_array(np.ascontiguousarray(a), n))
        return n

    def op(t, *x, **a):
        c[0] += 1
        n = f"v{c[0]}"
        N.append(h.make_node(t, list(x), [n], **a))
        return n

    def cv(x, w, s=1):
        return op(
            "Conv",
            x,
            k(np.transpose(np.asarray(w, "f4"), (3, 2, 0, 1))),
            strides=[s, s],
            kernel_shape=list(w.shape[:2]),
            auto_pad="SAME_UPPER",
        )

    def nm(x, g, b, sz):
        f = lambda v: k(
            np.broadcast_to(np.asarray(v, "f4")[:, None, None], (len(v), sz, sz)).copy()
        )
        return op("LayerNormalization", x, f(g), f(b), axis=1, epsilon=1e-5)

    def net(P, x0):
        x = cv(x0, P["stem"], 2)
        i = 0
        sz = 32
        for j in range(4):
            for t in range(2):
                b = P["blocks"][i]
                i += 1
                y = op("Relu", nm(x, b["ga"], b["ba"], sz) if i > 1 else x)
                s = x if "s" not in b else cv(x, b["s"])
                x = op(
                    "Add",
                    s,
                    cv(op("Relu", nm(cv(y, b["a"]), b["gb"], b["bb"], sz)), b["b"]),
                )
            if j < 2:
                x = op("MaxPool", x, kernel_shape=[2, 2], strides=[2, 2])
                sz //= 2
        e = [0, 3, 5, 8]
        ax = k(np.array([2, 3], "i8"))
        f = [op("ReduceMean", x, ax, keepdims=0)] + [
            op(
                "ReduceMax",
                op(
                    "Slice",
                    x,
                    k(np.array([e[a], e[d]], "i8")),
                    k(np.array([e[a + 1], e[d + 1]], "i8")),
                    ax,
                ),
                ax,
                keepdims=0,
            )
            for a in range(3)
            for d in range(3)
        ]
        x = op("Relu", op("Concat", *f, axis=1))
        x = op(
            "Relu",
            op("Gemm", x, k(np.asarray(P["w1"], "f4")), k(np.asarray(P["b1"], "f4"))),
        )
        return op(
            "Softmax",
            op("Gemm", x, k(np.asarray(P["w2"], "f4")), k(np.asarray(P["b2"], "f4"))),
            axis=1,
        )

    x0 = op("Mul", op("Sub", "x", k(np.float32(0.25))), k(np.float32(3)))
    y = [net(model, x0) for model in models]
    s = y[0]
    for v in y[1:]:
        s = op("Add", s, v)
    N.append(h.make_node("Div", [s, k(np.float32(len(models)))], ["p"]))
    m = h.make_model(
        h.make_graph(
            N,
            "reader",
            [h.make_tensor_value_info("x", T.FLOAT, ["n", 1, 64, 64])],
            [h.make_tensor_value_info("p", T.FLOAT, ["n", 25])],
            I,
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(m)
    onnx.save(m, destination)
