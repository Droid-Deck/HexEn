"""Opt-in exact E4 decode lookup, scoped to a cloned final-tail call graph.

No import changes the original decoder or any model default.
"""
from types import FunctionType, SimpleNamespace
import numpy as np
from . import numerics as original_n
from . import offline as original_o


def clone(function, **bindings):
    result = FunctionType(function.__code__, dict(function.__globals__, **bindings),
                          function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def make_tail(original_tail):
    # A bytes-backed array cannot be made writeable again by changing flags.
    table = np.frombuffer(original_n.decode(np.arange(256, dtype=np.uint8)).tobytes(), dtype=np.float32)

    def decode(codes):
        return table[np.asarray(codes, dtype=np.uint8)]

    publish = clone(original_n.publish, decode=decode)
    normalize = clone(original_n.normalize, publish=publish)
    numeric = SimpleNamespace(**vars(original_n))
    numeric.decode, numeric.publish, numeric.normalize = decode, publish, normalize
    attention = clone(original_o.attention, n=numeric)
    offline = SimpleNamespace(**vars(original_o))
    offline.attention = attention
    tail = clone(original_tail, o=offline)
    proof = dict(table_bytes=table.nbytes, writeable=table.flags.writeable,
        publish_code_identical=publish.__code__ is original_n.publish.__code__,
        normalize_code_identical=normalize.__code__ is original_n.normalize.__code__,
        attention_code_identical=attention.__code__ is original_o.attention.__code__,
        tail_code_identical=tail.__code__ is original_tail.__code__,
        encode_identity=numeric.encode is original_n.encode,
        original_decode_unchanged=original_n.publish.__globals__['decode'] is original_n.decode,
        original_normalize_unchanged=original_n.normalize.__globals__['publish'] is original_n.publish,
        original_attention_unchanged=original_o.attention.__globals__['n'] is original_n,
        changed_bindings=['cloned publish.decode', 'cloned normalize.publish', 'cloned attention.n', 'cloned post30.o.attention'])
    assert table.nbytes == 1024 and not table.flags.writeable
    assert all(proof[k] for k in ['publish_code_identical','normalize_code_identical','attention_code_identical',
        'tail_code_identical','encode_identity','original_decode_unchanged','original_normalize_unchanged','original_attention_unchanged'])
    return SimpleNamespace(tail=tail, attention=attention, numeric=numeric,
                           decode=decode, publish=publish, table=table, proof=proof)
