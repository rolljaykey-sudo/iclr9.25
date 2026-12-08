"""Selective release reader for trusted MMSA NumPy pickles (protocols 3–5).

The stack stores byte ranges and symbolic constructors. Tensor bytes stay on disk;
no GLOBAL, REDUCE, NEWOBJ or BUILD can execute code. Only the selected ID and M
objects are materialized, after whole-file verification by the caller.
"""
import math
import pickle
import re
import struct
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class _Span:
    offset: int
    size: int
    kind: str


@dataclass(frozen=True, slots=True)
class _Global:
    module: str
    name: str


@dataclass(slots=True)
class _Call:
    symbol: object
    args: tuple
    state: object = None


def _read_at(stream, span, limit):
    if not isinstance(span, _Span) or span.size > limit:
        raise ValueError("Invalid or oversized field in release pickle")
    position = stream.tell()
    stream.seek(span.offset)
    value = stream.read(span.size)
    stream.seek(position)
    if len(value) != span.size:
        raise ValueError("Truncated release pickle")
    return value


def _text(stream, value, limit=256):
    if not isinstance(value, _Span) or value.kind not in ("str", "bytes"):
        raise ValueError("Expected a string in release pickle")
    return _read_at(stream, value, limit).decode("utf-8")


# Reuse CPython's memo and container stack. The table explicitly excludes all
# built-in handlers for object construction, external buffers and code execution.
_CONTAINER_OPS = (
    "PROTO STOP MARK NONE NEWTRUE NEWFALSE EMPTY_DICT DICT SETITEM SETITEMS EMPTY_LIST "
    "LIST APPEND APPENDS EMPTY_TUPLE TUPLE TUPLE1 TUPLE2 TUPLE3 BINPUT LONG_BINPUT "
    "BINGET LONG_BINGET MEMOIZE POP POP_MARK DUP"
).split()


class _Index(pickle._Unpickler):
    dispatch = {getattr(pickle, op)[0]: pickle._Unpickler.dispatch[getattr(pickle, op)[0]]
                for op in _CONTAINER_OPS}

    def __init__(self, stream):
        super().__init__(stream)
        self.stream = stream
        self.metadata_reads = 0
        self._file_read = self.read_metadata
        self.end = stream.seek(0, 2)
        stream.seek(0)

    def read_metadata(self, size):
        # A hostile/unsupported layout of millions of pickled Python scalar objects
        # must not turn the metadata pass into a second full in-memory archive.
        self.metadata_reads += 1
        if self.metadata_reads > 2_000_000 or size > 8:
            raise ValueError("Release pickle metadata exceeds the bounded NumPy layout")
        return self.stream.read(size)

    def span(self, size, kind):
        offset = self.stream.tell()
        if size < 0 or size > self.end - offset:
            raise ValueError("Invalid byte extent in release pickle")
        self.append(_Span(offset, size, kind))
        self.stream.seek(size, 1)

    def frame(self):
        # Discard the frame header; CPython's normal handler buffers a whole frame.
        size = int.from_bytes(self.read(8), "little")
        if size > self.end - self.stream.tell():
            raise ValueError("Invalid release pickle frame")

    def global_name(self):
        names = []
        for _ in range(2):
            line = self.stream.readline(256)
            if not line.endswith(b"\n"):
                raise ValueError("Invalid global name in release pickle")
            names.append(line[:-1].decode("ascii"))
        self.append(_Global(*names))

    def stack_global(self):
        name = _text(self.stream, self.stack.pop())
        module = _text(self.stream, self.stack.pop())
        self.append(_Global(module, name))

    def symbolic_call(self):
        args = self.stack.pop()
        self.stack[-1] = _Call(self.stack[-1], args)

    def symbolic_build(self):
        state = self.stack.pop()
        if not isinstance(self.stack[-1], _Call):
            raise ValueError("Unsupported BUILD in release pickle")
        self.stack[-1].state = state


def _counted_span(width, kind):
    def load(reader):
        size = int.from_bytes(reader.read(width), "little")
        reader.span(size, kind)
    return load


def _fixed_span(size, kind):
    def load(reader):
        reader.span(size, kind)
    return load


for _op, _width, _kind in (
    ("SHORT_BINUNICODE", 1, "str"), ("BINUNICODE", 4, "str"), ("BINUNICODE8", 8, "str"),
    ("SHORT_BINBYTES", 1, "bytes"), ("BINBYTES", 4, "bytes"), ("BINBYTES8", 8, "bytes"),
    ("BYTEARRAY8", 8, "bytes"), ("LONG1", 1, "long"), ("LONG4", 4, "long"),
):
    _Index.dispatch[getattr(pickle, _op)[0]] = _counted_span(_width, _kind)
for _op, _size, _kind in (
    ("BININT", 4, "<i"), ("BININT1", 1, "<B"), ("BININT2", 2, "<H"), ("BINFLOAT", 8, ">d"),
):
    _Index.dispatch[getattr(pickle, _op)[0]] = _fixed_span(_size, _kind)
for _op, _method in (("FRAME", "frame"), ("GLOBAL", "global_name"), ("STACK_GLOBAL", "stack_global"),
                     ("REDUCE", "symbolic_call"), ("NEWOBJ", "symbolic_call"), ("BUILD", "symbolic_build")):
    _Index.dispatch[getattr(pickle, _op)[0]] = getattr(_Index, _method)


def _field(stream, obj, name):
    if not isinstance(obj, dict):
        raise ValueError("Expected a release split dictionary")
    keys = [k for k in obj if isinstance(k, _Span) and k.kind in ("str", "bytes") and k.size == len(name)
            and _read_at(stream, k, len(name)) == name.encode()]
    if len(keys) != 1:
        raise ValueError(f"Missing or ambiguous release field {name}")
    return obj[keys[0]]


def _is_call(obj, name, modules):
    return (isinstance(obj, _Call) and isinstance(obj.symbol, _Global) and obj.symbol.name == name
            and obj.symbol.module in modules and isinstance(obj.args, tuple))


def _dtype(stream, obj):
    if not _is_call(obj, "dtype", ("numpy",)) or not obj.args:
        raise ValueError("Unsupported release ndarray dtype representation")
    spec = _text(stream, obj.args[0], 32)
    if not re.fullmatch(r"[<>=|]?[OUSifu][0-9]{0,7}", spec):
        raise ValueError("Unsupported release ndarray dtype")
    dtype = np.dtype(spec)
    if isinstance(obj.state, tuple) and len(obj.state) >= 2:
        order = _text(stream, obj.state[1], 1)
        if order not in ("<", ">", "|", "="):
            raise ValueError("Unsupported release dtype byte order")
        dtype = dtype.newbyteorder(order)
    return dtype


def _number(stream, value):
    if isinstance(value, _Span):
        if value.kind in ("<i", "<B", "<H", ">d"):
            return struct.unpack(value.kind, _read_at(stream, value, 8))[0]
        if value.kind == "long":
            return int.from_bytes(_read_at(stream, value, 16), "little", signed=True)
    if _is_call(value, "scalar", ("numpy.core.multiarray", "numpy._core.multiarray")) and len(value.args) == 2:
        dtype = _dtype(stream, value.args[0])
        if dtype.kind in "ifu" and dtype.itemsize <= 16:
            return np.frombuffer(_read_at(stream, value.args[1], dtype.itemsize), dtype, 1)[0].item()
    raise ValueError("Unsupported numeric field in release pickle")


def _vector(stream, obj, n, *, ids, id_width):
    def materialize_list(values):
        if len(values) != n:
            raise ValueError("Unexpected release vector length")
        # The original label reader also accepts N by 1 native labels.
        flat = [x[0] if isinstance(x, (tuple, list)) and len(x) == 1 else x for x in values]
        if ids:
            return [_text(stream, x, id_width) for x in flat]
        return np.asarray([_number(stream, x) for x in flat], dtype=np.float32)

    if isinstance(obj, (list, tuple)):
        return materialize_list(obj)
    if _is_call(obj, "_reconstruct", ("numpy.core.multiarray", "numpy._core.multiarray")):
        if not isinstance(obj.state, tuple) or len(obj.state) != 5:
            raise ValueError("Invalid release ndarray state")
        _, shape, dtype, _, payload = obj.state
    elif _is_call(obj, "_frombuffer", ("numpy.core.numeric", "numpy._core.numeric")) and len(obj.args) == 4:
        payload, dtype, shape, _ = obj.args
    else:
        raise ValueError("Unsupported release vector representation")
    if not isinstance(shape, tuple) or len(shape) > 2:
        raise ValueError("Unexpected release vector rank")
    dimensions = [_number(stream, size) for size in shape]
    if (not all(type(x) is int and x > 0 for x in dimensions) or math.prod(dimensions) != n
            or sum(x != 1 for x in dimensions) > 1):
        raise ValueError("Unexpected release vector shape")
    dtype = _dtype(stream, dtype)
    if dtype.kind == "O" and isinstance(payload, list):
        return materialize_list(payload)
    if ids:
        if dtype.kind not in "SU":
            raise ValueError("Expected string release IDs")
        # Fixed-width string arrays may reserve extra space for padding.
        width_limit = max(1024, 4 * id_width)
    else:
        if dtype.kind not in "ifu":
            raise ValueError("Expected numerical release M")
        width_limit = 16
    if (not 0 < dtype.itemsize <= width_limit or not isinstance(payload, _Span)
            or payload.kind != "bytes" or payload.size != n * dtype.itemsize):
        raise ValueError("Inconsistent release ndarray payload")
    values = np.frombuffer(_read_at(stream, payload, n * width_limit), dtype, count=n)
    if ids:
        return [v.decode() if isinstance(v, bytes) else str(v) for v in values]
    return values.astype(np.float32)


def selected_test_m(stream, expected_ids, scale):
    ids = list(expected_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid expected test IDs")
    try:
        reader = _Index(stream)
        root = reader.load()
        if reader.proto not in (3, 4, 5):
            raise ValueError("Unsupported release pickle protocol")
        part = _field(stream, root, "test")
        id_width = max(len(s.encode("utf-8")) for s in ids)
        actual = _vector(stream, _field(stream, part, "id"), len(ids), ids=True, id_width=id_width)
        if actual != ids:
            raise ValueError("Test IDs differ from the prepared order")
        labels = _vector(stream, _field(stream, part, "regression_labels"), len(ids), ids=False, id_width=0)
    except (KeyError, IndexError, TypeError, EOFError, struct.error) as exc:
        raise ValueError("Unsupported or truncated release pickle layout") from exc
    if not np.isfinite(labels).all() or (np.abs(labels) > scale + 1e-5).any():
        raise ValueError("Invalid native test M")
    return labels
