"""Low-level GGUF field readers.

Pulls typed values out of a GGUFReader without knowing anything about model
architectures, naming conventions, or capability detection.
"""
import re
from typing import cast

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, ReaderTensor

# Mirrors gguf-py's LlamaFileType enum (gguf-py/gguf/constants.py in
# llama.cpp master, 2026-12). IDs 4-6 and 33-35 are retired/reserved (old
# Q4_1_SOME_F16/Q4_2/Q4_3 and the Q4_0_4_4/4_8/8_8 repack formats,
# respectively) and left unmapped. 41, 42 and 143 are newer than the
# released gguf==0.19.0, so they're needed even when the enum imports fine.
_KNOWN_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0",
    8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
    13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4",
    40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3", 143: "PTQ1_0", 1024: "GUESSED",
}

try:
    from gguf.constants import LlamaFileType
    FILE_TYPE_MAP = _KNOWN_FILE_TYPES | {
        e.value: e.name.replace("MOSTLY_", "").replace("ALL_", "")
        for e in LlamaFileType
    }
except ImportError:
    FILE_TYPE_MAP = dict(_KNOWN_FILE_TYPES)

# (block size, bytes per block) of tensor types that llama.cpp master knows
# but the installed gguf lib may not yet (GGML_QUANT_SIZES in
# gguf-py/gguf/constants.py). GGUFReader rejects a file with such a tensor
# outright; open_tolerant_reader uses these sizes to read it anyway.
EXTRA_QUANT_SIZES = {
    42: ("Q2_0", 64, 2 + 16),
    43: ("F8_E4M3", 1, 1),
    143: ("PTQ1_0", 128, 2 + 24 + 2),
}

# "42 is not a valid ..." or, with a numpy scalar, "np.uint32(42) is not a valid ..."
_UNKNOWN_QUANT_RE = re.compile(r"(\d+)\)? is not a valid GGMLQuantizationType")


class UnknownQuantTypeError(ValueError):
    """A tensor uses a type ID neither the gguf lib nor EXTRA_QUANT_SIZES knows."""

    def __init__(self, type_id, tensor_name):
        super().__init__(
            f"Unbekannter Tensor-Typ {type_id} (Tensor {tensor_name}), "
            "installierte gguf-Version zu alt?"
        )
        self.type_id = type_id


def unknown_quant_type_id(exc):
    """The tensor type ID a GGUFReader failure was about, or None if it
    failed for another reason (e.g. a truncated file)."""
    if isinstance(exc, UnknownQuantTypeError):
        return exc.type_id
    m = _UNKNOWN_QUANT_RE.search(str(exc))
    return int(m.group(1)) if m else None


def _tensor_type_and_size(type_id, tensor_name):
    try:
        ggml_type = GGMLQuantizationType(type_id)
        block_size, type_size = GGML_QUANT_SIZES[ggml_type]
        return ggml_type, block_size, type_size
    except (ValueError, KeyError):
        pass
    if type_id in EXTRA_QUANT_SIZES:
        _, block_size, type_size = EXTRA_QUANT_SIZES[type_id]
        return type_id, block_size, type_size
    raise UnknownQuantTypeError(type_id, tensor_name)


class _TolerantReader(GGUFReader):
    """GGUFReader that also lists tensors of the types in EXTRA_QUANT_SIZES.

    Builds the tensor list like GGUFReader._build_tensors, but leaves
    `data` as an empty array (no consumer here reads tensor contents through
    it; they slice reader.data by data_offset/n_bytes) and keeps a tensor's
    type as a plain int where the gguf lib has no enum member for it.
    """

    def _build_tensors(self, start_offs, fields):
        tensors = []
        for field in fields:
            _name_len, name_data, _n_dims, dims, raw_dtype, offset_tensor = field.parts
            name = str(bytes(name_data), encoding="utf-8")
            ggml_type, block_size, type_size = _tensor_type_and_size(int(raw_dtype[0]), name)
            n_elems = int(np.prod(dims))
            tensors.append(ReaderTensor(
                name=name,
                # a plain int for EXTRA_QUANT_SIZES types; IntEnum compares equal
                tensor_type=cast(GGMLQuantizationType, ggml_type),
                shape=dims,
                n_elements=n_elems,
                n_bytes=n_elems * type_size // block_size,
                data_offset=int(start_offs + offset_tensor[0]),
                data=np.empty(0, dtype=np.uint8),
                field=field,
            ))
        self.tensors = tensors


def open_tolerant_reader(file_path):
    """GGUFReader for structural checks (gguf_checker, gguf_security) that
    also copes with the tensor types in EXTRA_QUANT_SIZES. Raises
    UnknownQuantTypeError for a type nobody knows, and whatever GGUFReader
    raises for any other problem."""
    try:
        return GGUFReader(file_path)
    except ValueError as e:
        if unknown_quant_type_id(e) is None:
            raise
    return _TolerantReader(file_path)


try:
    from gguf.constants import GGUFValueType as _GVT
    _STRING_TYPE = _GVT.STRING
    _ARRAY_TYPE = _GVT.ARRAY
except ImportError:
    _STRING_TYPE = None
    _ARRAY_TYPE = None


def open_gguf_reader(file_path):
    try:
        return GGUFReader(file_path)
    except (ValueError, Exception) as e:
        msg = str(e)
        if "reshape" not in msg and "GGMLQuantizationType" not in msg:
            raise
        # Tensor data loading failed (unsupported quant layout, e.g. a tensor
        # dtype ID the installed gguf lib doesn't know yet) — retry reading
        # metadata-only by temporarily suppressing _build_tensors.
        original = GGUFReader._build_tensors
        GGUFReader._build_tensors = lambda self, *a, **kw: None
        try:
            return GGUFReader(file_path)
        finally:
            GGUFReader._build_tensors = original


def field_is_string(field):
    try:
        return field.types[0] == _STRING_TYPE
    except (AttributeError, IndexError):
        return False


def decode_bytes(val, errors='strict'):
    """Decodes a GGUF byte-array field value as UTF-8, stripping NUL padding."""
    return val.tobytes().decode('utf-8', errors=errors).strip('\x00')


def iter_decoded_parts(field, errors='replace'):
    """Yields each part of a GGUF field, decoded as a lowercase string."""
    for part in field.parts:
        try:
            yield decode_bytes(part, errors=errors).lower()
        except (AttributeError, IndexError, UnicodeDecodeError):
            continue


def get_str(reader, key):
    field = reader.fields.get(key)
    if not field:
        return None
    try:
        val = field.parts[-1]
        if hasattr(val, 'tobytes'):
            return decode_bytes(val)
        return str(val)
    except (AttributeError, IndexError, UnicodeDecodeError):
        return None


def _get_int(reader, keys, accept):
    for key in keys:
        field = reader.fields.get(key)
        if not field:
            continue
        try:
            val = field.parts[-1]
            if hasattr(val, 'tolist'):
                val = val.tolist()
            if isinstance(val, list):
                val = val[0]
            result = int(val)
        except (TypeError, ValueError, IndexError):
            continue
        if accept(result):
            return result
    return None


def get_safe_int(reader, *keys):
    """Try multiple keys in order, return first positive integer found."""
    return _get_int(reader, keys, lambda v: v > 0)


def get_nonneg_int(reader, *keys):
    """Try multiple keys in order, return first parsable integer found (0 is valid)."""
    return _get_int(reader, keys, lambda v: True)


def _to_int(val):
    if hasattr(val, 'tolist'):
        val = val.tolist()
    if isinstance(val, list):
        val = val[0]
    return int(val)


def get_int_list(reader, key):
    """Reads a field's values as a list of ints, whether it's stored as a
    GGUF array (one int per element) or a plain scalar (a one-element list).
    Returns None if the key is absent or unparsable."""
    field = reader.fields.get(key)
    if not field:
        return None
    try:
        if field.types and field.types[0] == _ARRAY_TYPE:
            return [_to_int(field.parts[idx]) for idx in field.data]
        return [_to_int(field.parts[-1])]
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def swa_pattern_from_period(period, n_layers, dense_first=False):
    """Expands a periodic sliding-window pattern into one flag per layer
    (True = local/SWA), mirroring llama.cpp's llama_hparams::set_swa_pattern:
    one full/global-attention layer per period, at the end of each period
    (or at its start with dense_first). period <= 0 marks every layer local."""
    if period <= 0:
        return (True,) * n_layers
    if dense_first:
        return tuple(i % period != 0 for i in range(n_layers))
    return tuple(i % period < period - 1 for i in range(n_layers))


def get_sliding_window(reader, arch, n_layers, default_period=None, dense_first=False):
    """Reads {arch}.attention.sliding_window(_pattern) and returns
    (window_size, swa_pattern): how many tokens the model's
    local/sliding-window-attention layers cache, and one flag per layer,
    True for those local layers (the rest use full/global attention with an
    uncapped, ctx-sized KV cache). Returns (None, None) if the model doesn't
    use sliding-window attention at all.

    default_period/dense_first is the architecture's built-in pattern for
    files that carry a window but no sliding_window_pattern (Gemma3: 6,
    gpt-oss: 2, ...). Without either, llama.cpp ignores the window and every
    layer keeps a full KV cache, so (None, None) is returned then as well.
    """
    window = get_safe_int(reader, f"{arch}.attention.sliding_window")
    if not window or not n_layers:
        return None, None

    pattern = get_int_list(reader, f"{arch}.attention.sliding_window_pattern")
    if pattern is not None and len(pattern) > 1:
        # Explicit per-layer array (gguf_writer.add_sliding_window_pattern):
        # a nonzero value means this layer is local/SWA, 0 means full/global.
        flags = tuple(bool(v) for v in pattern[:n_layers])
        return window, flags + (False,) * (n_layers - len(flags))

    period = pattern[0] if pattern is not None else default_period
    if period is None:
        return None, None
    return window, swa_pattern_from_period(period, n_layers, dense_first)


def get_vocab_size(reader, arch):
    v = get_safe_int(reader, f"{arch}.vocab_size", "tokenizer.ggml.vocab_size")
    if v:
        return v
    field = reader.fields.get("tokenizer.ggml.tokens")
    if not field:
        return None
    try:
        return len(field.data)
    except (AttributeError, TypeError):
        return None
