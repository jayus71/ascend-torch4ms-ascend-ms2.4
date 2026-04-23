import sys
from typing import Optional, Sequence, Tuple, Union, Callable
import functools

import math
import numpy as np
import torch
import torch.distributed._functional_collectives
import mindspore as ms
import mindspore.ops as ops
import mindspore.numpy as mnp

from torch4ms.ops import ops_registry
from torch4ms.ops import op_base, mappings
from torch4ms import minterop
from torch4ms.view import View

# Keys are OpOverload, value is a callable that takes
# Tensor
all_ops = {}


def op(*aten, **kwargs):
    def inner(func):
        for a in aten:
            ops_registry.register_torch_dispatch_op(a, func, **kwargs)
        return func

    return inner


@functools.lru_cache(maxsize=128)
def _get_conv2d_prim(out_channel, kernel_h, kernel_w, pad, stride_h, stride_w, dilation_h, dilation_w, groups):
    return ops.Conv2D(
        out_channel=int(out_channel),
        kernel_size=(int(kernel_h), int(kernel_w)),
        mode=1,
        pad_mode="pad",
        pad=int(pad),
        stride=(int(stride_h), int(stride_w)),
        dilation=(int(dilation_h), int(dilation_w)),
        group=int(groups),
    )


_BIAS_ADD_NCHW = ops.BiasAdd(data_format="NCHW")


@op(
    torch.ops.aten.view_copy,
    torch.ops.aten.view,
    torch.ops.aten._unsafe_view,
    torch.ops.aten.reshape,
)
def _aten_unsafe_view(x, shape):
    return mnp.reshape(x, shape)


@op(torch.ops.aten.add)
@op(torch.ops.aten.add.Scalar)
def _aten_add(x, y, *, alpha=1):
    res = x + y * alpha
    if isinstance(x, float) or isinstance(y, float):
        new_dtype = mappings.t2ms_dtype(torch.get_default_dtype())
        res = res.astype(new_dtype)
    return res


@op(
    torch.ops.aten.copy_, is_mindspore_function=False, is_view_op=True, needs_env=True
)
def _aten_copy(x, y, memory_format=None, env=None):
    if isinstance(y, torch.Tensor):
        if bool(getattr(y, "is_meta", False)):
            # Fake/meta tensor has no backing storage. Keep graph execution moving.
            return x
        y = env.t2ms_iso(y)
    elif isinstance(y, View):
        y = y.ms()
    elif hasattr(y, "mindspore") and callable(getattr(y, "mindspore", None)):
        y = y.mindspore()

    if isinstance(x, View):
        x.update(y)
        return x

    if isinstance(x, ms.Tensor):
        return ops.assign(x, y)

    if hasattr(x, "_elem") and isinstance(getattr(x, "_elem"), ms.Tensor):
        x._elem = ops.assign(x._elem, y)
        return x

    return y


@op(torch.ops.aten.index_put_, is_mindspore_function=False, is_view_op=True, needs_env=True)
def _aten_index_put_(x, indices, values, accumulate=False, env=None):
    """
    Compatibility implementation for in-place advanced indexing writes.
    Falls back to NumPy advanced indexing to preserve semantics.
    """
    def _to_ms(v):
        if v is None:
            return None
        if isinstance(v, ms.Tensor):
            return v
        if isinstance(v, View):
            return v.ms()
        if isinstance(v, torch.Tensor):
            if bool(getattr(v, "is_meta", False)):
                return None
            return env.t2ms_iso(v) if env is not None else ms.Tensor(v.detach().cpu().numpy())
        if hasattr(v, "mindspore") and callable(getattr(v, "mindspore", None)):
            return v.mindspore()
        return ms.Tensor(v)

    base = x
    is_wrapper = hasattr(x, "_elem") and isinstance(getattr(x, "_elem"), ms.Tensor)
    if is_wrapper:
        base = x._elem
    elif isinstance(x, View):
        base = x.ms()

    if not isinstance(base, ms.Tensor):
        return x

    base_np = base.asnumpy()
    idx_seq = indices if isinstance(indices, (tuple, list)) else (indices,)
    np_indices = []
    for idx in idx_seq:
        idx_ms = _to_ms(idx)
        if idx_ms is None:
            np_indices.append(None)
            continue
        np_indices.append(idx_ms.asnumpy() if isinstance(idx_ms, ms.Tensor) else idx_ms)
    np_indices = tuple(np_indices)

    val_ms = _to_ms(values)
    if val_ms is None:
        # Conservative compatibility: no-op when value is None.
        return x
    val_np = val_ms.asnumpy() if isinstance(val_ms, ms.Tensor) else np.asarray(val_ms)

    if accumulate:
        base_np[np_indices] = base_np[np_indices] + val_np
    else:
        base_np[np_indices] = val_np

    out = ms.Tensor(base_np, dtype=base.dtype)
    if isinstance(x, View):
        x.update(out)
        return x
    if is_wrapper:
        x._elem = out
        return x
    return out


@op(torch.ops.aten.set_, is_mindspore_function=False, is_view_op=True, needs_env=True)
def _aten_set_(x, source=None, storage_offset=0, size=None, stride=None, env=None):
    """
    Compatibility implementation for Tensor.set_.
    torch4ms has no storage-level aliasing semantics, so we keep it runnable:
    - tensor/view source: copy/assign into x and return x
    - storage-based source (e.g. _rebuild_tensor path): no-op and return x
    """
    if source is None:
        return x

    y = source
    if isinstance(y, torch.Tensor):
        if bool(getattr(y, "is_meta", False)):
            return x
        y = env.t2ms_iso(y) if env is not None else y
    elif isinstance(y, View):
        y = y.ms()
    elif hasattr(y, "mindspore") and callable(getattr(y, "mindspore", None)):
        y = y.mindspore()

    # storage-based set_ call shape: set_(storage, storage_offset, size, stride)
    # No storage aliasing semantics in torch4ms. Rebuild a tensor with target shape
    # to avoid leaving wrapper tensors in empty/default shape.
    if not isinstance(y, ms.Tensor):
        if size is not None:
            try:
                if isinstance(size, int):
                    target_shape = (int(size),)
                else:
                    target_shape = tuple(int(d) for d in size)
                if isinstance(x, View):
                    x_ms = x.ms()
                    rebuilt = ops.zeros(target_shape, x_ms.dtype)
                    x.update(rebuilt)
                    return x
                if isinstance(x, ms.Tensor):
                    return ops.zeros(target_shape, x.dtype)
                if hasattr(x, "_elem") and isinstance(getattr(x, "_elem"), ms.Tensor):
                    rebuilt = ops.zeros(target_shape, x._elem.dtype)
                    x._elem = rebuilt
                    return x
            except Exception:
                pass
        return x

    if isinstance(x, View):
        x.update(y)
        return x
    if isinstance(x, ms.Tensor):
        # MindSpore Tensor shape is immutable for assign; return rebound tensor.
        return y
    if hasattr(x, "_elem") and isinstance(getattr(x, "_elem"), ms.Tensor):
        # set_ semantics are storage rebinding, not value-only copy.
        x._elem = y
        return x
    return x


@op(torch.ops.aten.sub)
@op(torch.ops.aten.sub.Scalar)
def _aten_sub(x, y, *, alpha=1):
    return x - y * alpha


@op(torch.ops.aten.add_)
def _aten_add_inplace(x, y, *, alpha=1):
    # 鍑芥暟寮忔墽琛屼笅杩斿洖鏇存柊鍚庣殑鍊硷紱璋冪敤鏂?out += y)浼氱粦瀹氳杩斿洖鍊笺€?
    return x + y * alpha


@op(torch.ops.aten.mul)
@op(torch.ops.aten.mul.Scalar)
def _aten_mul(x, y):
    return x * y


@op(torch.ops.aten.div)
@op(torch.ops.aten.div.Scalar)
def _aten_div(x, y, rounding_mode=None):
    # MindSpore鐨勯櫎娉曢粯璁よ涓虹被浼糚yTorch鐨?trunc'妯″紡
    if rounding_mode == 'floor':
        return ops.floor_div(x, y)
    return x / y


@op(torch.ops.aten.pow)
@op(torch.ops.aten.pow.Scalar)
def _aten_pow(x, y):
    if not isinstance(x, ms.Tensor):
        x = ms.Tensor(float(x), dtype=ms.float32)
    if not isinstance(y, ms.Tensor):
        y = ms.Tensor(float(y), dtype=x.dtype)
    else:
        y_dtype = getattr(y, "dtype", None)
        if y_dtype is not None and "Int" in str(y_dtype):
            y = ops.cast(y, x.dtype)
    return ops.pow(x, y)


@op(torch.ops.aten.neg)
def _aten_neg(x):
    return -x


@op(torch.ops.aten.abs)
def _aten_abs(x):
    return ops.abs(x)


@op(torch.ops.aten.sum)
def _aten_sum(x, dim=None, keepdim=False, dtype=None):
    return ops.reduce_sum(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.mean)
def _aten_mean(x, dim=None, keepdim=False, dtype=None):
    return ops.reduce_mean(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.max)
def _aten_max(x, dim=None, keepdim=False):
    if dim is None:
        return ops.max(x)
    values, indices = ops.max(x, axis=dim, keep_dims=keepdim)
    return values, indices


@op(torch.ops.aten.min)
def _aten_min(x, dim=None, keepdim=False):
    if dim is None:
        return ops.min(x)
    values, indices = ops.min(x, axis=dim, keep_dims=keepdim)
    return values, indices


@op(torch.ops.aten.argmax)
def _aten_argmax(x, dim=None, keepdim=False):
    return ops.argmax(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.argmin)
def _aten_argmin(x, dim=None, keepdim=False):
    return ops.argmin(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.matmul)
def _aten_matmul(x, y):
    return ops.matmul(x, y)


@op(torch.ops.aten.t)
def _aten_t(x):
    return ops.transpose(x, (1, 0))


@op(torch.ops.aten.transpose)
def _aten_transpose(x, dim0, dim1):
    return ops.transpose(x, (dim0, dim1))


@op(torch.ops.aten.permute)
def _aten_permute(x, dims):
    return ops.transpose(x, dims)


@op(torch.ops.aten.reshape)
def _aten_reshape(x, shape):
    if not isinstance(x, ms.Tensor):
        x = ms.Tensor(float(x), dtype=ms.float32)
    return ops.reshape(x, shape)


@op(torch.ops.aten.expand)
def _aten_expand(x, size, implicit=False):
    return ops.broadcast_to(x, size)


@op(torch.ops.aten.squeeze, is_mindspore_function=True)
def _aten_squeeze(x, dim=None):
    if dim is None:
        return ops.squeeze(x)
    return ops.squeeze(x, dim)


@op(torch.ops.aten.unsqueeze)
def _aten_unsqueeze(x, dim):
    return ops.unsqueeze(x, dim)


@op(torch.ops.aten.cat)
def _aten_cat(tensors, dim=0):
    return ops.concat(tensors, axis=dim)


@op(torch.ops.aten.stack)
def _aten_stack(tensors, dim=0):
    return ops.stack(tensors, axis=dim)


@op(torch.ops.aten.split)
def _aten_split(x, split_size_or_sections, dim=0):
    return ops.split(x, split_size_or_sections, axis=dim)


@op(torch.ops.aten.chunk)
def _aten_chunk(x, chunks, dim=0):
    return ops.chunk(x, chunks, axis=dim)


@op(torch.ops.aten.exp)
def _aten_exp(x):
    return ops.exp(x)


@op(torch.ops.aten.log)
def _aten_log(x):
    return ops.log(x)


@op(torch.ops.aten.log10)
def _aten_log10(x):
    return ops.log10(x)


@op(torch.ops.aten.log2)
def _aten_log2(x):
    return ops.log2(x)


@op(torch.ops.aten.sin)
def _aten_sin(x):
    return ops.sin(x)


@op(torch.ops.aten.cos)
def _aten_cos(x):
    return ops.cos(x)


@op(torch.ops.aten.tan)
def _aten_tan(x):
    return ops.tan(x)


@op(torch.ops.aten.asin)
def _aten_asin(x):
    return ops.asin(x)


@op(torch.ops.aten.acos)
def _aten_acos(x):
    return ops.acos(x)


@op(torch.ops.aten.atan)
def _aten_atan(x):
    return ops.atan(x)


@op(torch.ops.aten.atan2)
def _aten_atan2(x, y):
    return ops.atan2(x, y)


@op(torch.ops.aten.sinh)
def _aten_sinh(x):
    return ops.sinh(x)


@op(torch.ops.aten.cosh)
def _aten_cosh(x):
    return ops.cosh(x)


@op(torch.ops.aten.tanh)
def _aten_tanh(x):
    return ops.tanh(x)


@op(torch.ops.aten.relu)
def _aten_relu(x):
    return ops.relu(x)


@op(torch.ops.aten.leaky_relu)
def _aten_leaky_relu(x, negative_slope=0.01):
    return ops.leaky_relu(x, negative_slope)


@op(torch.ops.aten.sigmoid)
def _aten_sigmoid(x):
    return ops.sigmoid(x)


@op(torch.ops.aten.softmax)
def _aten_softmax(x, dim=-1, dtype=None):
    return ops.softmax(x, axis=dim)


@op(torch.ops.aten.log_softmax)
def _aten_log_softmax(x, dim=-1, dtype=None):
    return ops.log_softmax(x, axis=dim)


@op(torch.ops.aten.layer_norm)
def _aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    # 鎵嬪伐瀹炵幇 layer_norm锛岄伩鍏嶉儴鍒?MindSpore 鐗堟湰 layer_norm 鍐呮牳涓嶅彲鐢?
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    else:
        normalized_shape = tuple(normalized_shape)

    ndim = int(x.ndim)
    k = len(normalized_shape)
    axes = tuple(range(ndim - k, ndim))

    mean = ops.mean(x, axis=axes, keep_dims=True)
    centered = x - mean
    var = ops.mean(centered * centered, axis=axes, keep_dims=True)
    y = centered / ops.sqrt(var + eps)

    if weight is not None:
        w_shape = (1,) * (ndim - k) + normalized_shape
        y = y * ops.reshape(weight, w_shape)
    if bias is not None:
        b_shape = (1,) * (ndim - k) + normalized_shape
        y = y + ops.reshape(bias, b_shape)

    return y


@op(torch.ops.aten.batch_norm)
def _aten_batch_norm(x, running_mean, running_var, weight=None, bias=None, 
                    training=False, momentum=0.1, eps=1e-5):
    # MindSpore鐨凚atchNorm鎺ュ彛鐣ユ湁涓嶅悓锛岃繖閲屼娇鐢∕indSpore鐨剅educe鎿嶄綔瀹炵幇
    if training:
        # 璁粌妯″紡涓嬬殑BatchNorm - 璁＄畻褰撳墠batch鐨勫潎鍊煎拰鏂瑰樊
        # 浣跨敤 MindSpore 鐨?mean 璁＄畻鍧囧€硷紙璇ョ増鏈弬鏁板悕涓?keep_dims锛?
        mean = ops.mean(x, axis=(0, 2, 3), keep_dims=True)
        # 璁＄畻鏂瑰樊锛欵[(x - E[x])^2]
        centered = x - mean
        var = ops.mean(centered * centered, axis=(0, 2, 3), keep_dims=True)
        # 鏇存柊running_mean鍜宺unning_var锛堢畝鍖栧疄鐜帮級
        if running_mean is not None:
            running_mean = running_mean * (1 - momentum) + mean.squeeze() * momentum
        if running_var is not None:
            running_var = running_var * (1 - momentum) + var.squeeze() * momentum
    else:
        # 鎺ㄧ悊妯″紡 - 浣跨敤running statistics
        mean = ops.reshape(running_mean, (1, -1, 1, 1))
        var = ops.reshape(running_var, (1, -1, 1, 1))
    
    # 褰掍竴鍖?
    x_norm = (x - mean) / ops.sqrt(var + eps)
    
    # 搴旂敤缂╂斁鍜屽亸绉?
    if weight is not None:
        x_norm = x_norm * ops.reshape(weight, (1, -1, 1, 1))
    if bias is not None:
        x_norm = x_norm + ops.reshape(bias, (1, -1, 1, 1))
    
    return x_norm


@op(torch.ops.aten.gelu)
def _aten_gelu(x, approximate='none'):
    if approximate == 'tanh':
        return ops.gelu(x, approximate=True)
    return ops.gelu(x, approximate=False)


@op(torch.ops.aten.silu)
def _aten_silu(x):
    return ops.silu(x)


@op(torch.ops.aten.dropout)
def _aten_dropout(x, p=0.5, training=True):
    if training:
        out = ops.dropout(x, p)
        # 閮ㄥ垎 MindSpore 鐗堟湰杩斿洖 (output, mask)
        if isinstance(out, tuple):
            return out[0]
        return out
    return x


@op(torch.ops.aten.flatten)
def _aten_flatten(x, start_dim=0, end_dim=-1):
    return ops.flatten(x, start_dim, end_dim)


@op(torch.ops.aten._adaptive_avg_pool2d)
def _aten_adaptive_avg_pool2d(x, output_size):
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    else:
        output_size = tuple(output_size)
    return ops.adaptive_avg_pool2d(x, output_size)


@op(torch.ops.aten.eye)
def _aten_eye(n, m=None, *, dtype=None, layout=None, device=None, requires_grad=False):
    if m is None:
        m = n
    return ops.eye(n, m, dtype=dtype or ms.float32)


@op(torch.ops.aten.zeros_like)
def _aten_zeros_like(x, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    return ops.zeros_like(x, dtype=dtype)


@op(torch.ops.aten.ones_like)
def _aten_ones_like(x, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    return ops.ones_like(x, dtype=dtype)


@op(torch.ops.aten.eq)
def _aten_eq(x, y):
    return ops.equal(x, y)


@op(torch.ops.aten.ne)
def _aten_ne(x, y):
    return ops.not_equal(x, y)


@op(torch.ops.aten.lt)
def _aten_lt(x, y):
    return ops.less(x, y)


@op(torch.ops.aten.le)
def _aten_le(x, y):
    return ops.less_equal(x, y)


@op(torch.ops.aten.gt)
def _aten_gt(x, y):
    return ops.greater(x, y)


@op(torch.ops.aten.ge)
def _aten_ge(x, y):
    return ops.greater_equal(x, y)


@op(torch.ops.aten.clamp)
def _aten_clamp(x, min=None, max=None):
    return ops.clip_by_value(x, min, max)


@op(torch.ops.aten.erf)
def _aten_erf(x):
    return ops.erf(x)


@op(torch.ops.aten.erfc)
def _aten_erfc(x):
    return ops.erfc(x)


@op(torch.ops.aten.sqrt)
def _aten_sqrt(x):
    return ops.sqrt(x)


@op(torch.ops.aten.rsqrt)
def _aten_rsqrt(x):
    return ops.rsqrt(x)


@op(torch.ops.aten.cumsum)
def _aten_cumsum(x, dim, dtype=None):
    return ops.cumsum(x, axis=dim)


@op(torch.ops.aten.cumprod)
def _aten_cumprod(x, dim, dtype=None):
    return ops.cumprod(x, axis=dim)


# 鏆傛椂娉ㄩ噴鎺塽nique鎿嶄綔绗︼紝鍥犱负褰撳墠PyTorch鐗堟湰涓嶆敮鎸乼orch.ops.aten.unique
# @op(torch.ops.aten.unique)
def _aten_unique(x, sorted=True, return_inverse=False, return_counts=False, dim=None):
    unique_values, indices = ops.unique(x, return_idx=True, dim=dim)
    result = [unique_values]
    
    if return_inverse:
        # MindSpore涓嶇洿鎺ユ敮鎸乺eturn_inverse锛岃繖閲屽仛绠€鍖栧鐞?
        # 瀹為檯搴旂敤涓彲鑳介渶瑕佹洿澶嶆潅鐨勫疄鐜?
        result.append(indices)
    
    if return_counts:
        # MindSpore涓嶇洿鎺ユ敮鎸乺eturn_counts锛岃繖閲屽仛绠€鍖栧鐞?
        counts = ops.ones_like(unique_values, dtype=ms.int32)
        result.append(counts)
    
    return result[0] if len(result) == 1 else tuple(result)


@op(torch.ops.aten.where)
def _aten_where(condition, x, y):
    return ops.where(condition, x, y)


@op(torch.ops.aten.masked_select)
def _aten_masked_select(x, mask):
    return ops.masked_select(x, mask)


@op(torch.ops.aten.masked_fill)
def _aten_masked_fill(x, mask, value):
    return ops.masked_fill(x, mask, value)


@op(torch.ops.aten.index_select)
def _aten_index_select(x, dim, index):
    return ops.gather(x, dim, index)


@op(torch.ops.aten.scatter)
def _aten_scatter(input, dim, index, src):
    return ops.scatter(input, dim, index, src)


@op(torch.ops.aten.scatter_add)
def _aten_scatter_add(input, dim, index, src):
    x_np = input.asnumpy().copy()
    idx_np = index.asnumpy()
    src_np = src.asnumpy()

    if idx_np.size == 0:
        return ms.Tensor(x_np, dtype=input.dtype)

    if idx_np.shape != src_np.shape:
        src_np = np.broadcast_to(src_np, idx_np.shape)

    nd = x_np.ndim
    axis = int(dim)
    if axis < 0:
        axis += nd

    for pos in np.ndindex(idx_np.shape):
        dst = list(pos)
        dst[axis] = int(idx_np[pos])
        x_np[tuple(dst)] += src_np[pos]

    return ms.Tensor(x_np, dtype=input.dtype)


@op(torch.ops.aten.narrow)
def _aten_narrow(x, dim, start, length):
    return ops.slice(x, (start,), (length,), axis=dim)


@op(torch.ops.aten.select)
def _aten_select(x, dim, index):
    return ops.take(x, index, dim=dim)


@op(torch.ops.aten.meshgrid)
def _aten_meshgrid(*tensors, indexing='ij'):
    return ops.meshgrid(*tensors, indexing=indexing)


@op(torch.ops.aten.unbind)
def _aten_unbind(x, dim=0):
    return ops.unbind(x, axis=dim)


@op(torch.ops.aten.bmm)
def _aten_bmm(x, y):
    return ops.bmm(x, y)


@op(torch.ops.aten.einsum)
def _aten_einsum(equation, *operands):
    return ops.einsum(equation, *operands)


@op(torch.ops.aten.linalg_norm)
def _aten_linalg_norm(x, ord=None, dim=None, keepdim=False, dtype=None):
    if ord is None:
        ord = 'fro'  # 榛樿浣跨敤Frobenius鑼冩暟
    return ops.norm(x, ord=ord, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.linalg_inv)
def _aten_linalg_inv(x):
    return ops.inv(x)


@op(torch.ops.aten.linalg_svd)
def _aten_linalg_svd(x, full_matrices=True, compute_uv=True):
    u, s, v = ops.svd(x, full_matrices=full_matrices)
    if compute_uv:
        return u, s, v
    return s

@op(
    torch.ops.aten.convolution,
    torch.ops.aten.convolution.out,
    is_mindspore_function=True
)
def _aten_convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, *, out=None):
    """
    瀹炵幇PyTorch鐨刟ten.convolution绠楀瓙锛岃繖鏄墍鏈夊嵎绉搷浣滅殑搴曞眰瀹炵幇
    鍙傝€?JAX/XLA 鐨勫疄鐜伴€昏緫锛屼娇鐢?MindSpore API
    
    娉ㄦ剰锛氬嚱鏁扮鍚嶅繀椤讳笌 PyTorch 鐨?aten::convolution 瀹屽叏鍖归厤锛?
    (input, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
    
    娉ㄦ剰锛氱敱浜庝娇鐢ㄤ簡is_mindspore_function=True锛宨nput銆亀eight銆乥ias绛夊弬鏁?
    搴旇宸茬粡閫氳繃env.t2ms_iso杞崲鎴愪簡MindSpore Tensor锛岃繖閲屼笉闇€瑕佸啀娆¤浆鎹?
    
    Args:
        input: 杈撳叆寮犻噺锛圡indSpore Tensor锛?
        weight: 鏉冮噸寮犻噺锛圡indSpore Tensor锛?
        bias: 鍋忕疆寮犻噺锛圡indSpore Tensor 鎴?None锛?
        stride: 姝ラ暱
        padding: 濉厖
        dilation: 鑶ㄨ儉鐜?
        transposed: 鏄惁涓鸿浆缃嵎绉?
        output_padding: 杈撳嚭濉厖锛堜粎鐢ㄤ簬杞疆鍗风Н锛?
        groups: 缁勬暟
    
    Returns:
        鍗风Н缁撴灉锛圡indSpore Tensor锛?
    """
    # 杞疆鍗风Н鐩墠涓嶆敮鎸侊紝鎶涘嚭寮傚父
    if transposed:
        raise NotImplementedError("Transposed convolution (deconvolution) is not yet implemented")
    
    # 娉ㄦ剰锛氱敱浜庝娇鐢ㄤ簡is_mindspore_function=True锛宨nput銆亀eight銆乥ias绛夊弬鏁?
    # 搴旇宸茬粡閫氳繃env.t2ms_iso杞崲鎴愪簡MindSpore Tensor锛屼絾涓轰簡瀹夊叏璧疯锛屾垜浠啀娆＄‘淇濆畠浠槸 MindSpore Tensor
    # 濡傛灉鍙傛暟浠嶇劧鏄?torch4ms.Tensor锛屾彁鍙栧叾搴曞眰鐨?MindSpore Tensor
    import mindspore as ms
    import torch4ms.tensor as torch4ms_tensor
    
    # 杞崲 input
    if isinstance(input, ms.Tensor):
        # 宸茬粡鏄?MindSpore Tensor锛岀洿鎺ヤ娇鐢?
        pass
    elif isinstance(input, torch4ms_tensor.Tensor):
        # torch4ms.Tensor锛屾彁鍙栧簳灞?MindSpore Tensor
        input = input._elem if hasattr(input, '_elem') else input.mindspore()
    elif hasattr(input, '_elem') and isinstance(input._elem, ms.Tensor):
        # 鍙兘鏄?View 鎴栧叾浠栧寘瑁呯被鍨?
        input = input._elem
    elif hasattr(input, 'mindspore'):
        # 鏈?mindspore() 鏂规硶
        input = input.mindspore()
    else:
        # 灏濊瘯鐩存帴杞崲涓?MindSpore Tensor
        try:
            input = ms.Tensor(input)
        except:
            raise TypeError(f"Unable to convert input to MindSpore Tensor. Type: {type(input)}")
    
    # 杞崲 weight
    if isinstance(weight, ms.Tensor):
        pass
    elif isinstance(weight, torch4ms_tensor.Tensor):
        weight = weight._elem if hasattr(weight, '_elem') else weight.mindspore()
    elif hasattr(weight, '_elem') and isinstance(weight._elem, ms.Tensor):
        weight = weight._elem
    elif hasattr(weight, 'mindspore'):
        weight = weight.mindspore()
    else:
        try:
            weight = ms.Tensor(weight)
        except:
            raise TypeError(f"Unable to convert weight to MindSpore Tensor. Type: {type(weight)}")
    
    # 杞崲 bias锛堝鏋滄彁渚涳級
    if bias is not None:
        if isinstance(bias, ms.Tensor):
            pass
        elif isinstance(bias, torch4ms_tensor.Tensor):
            bias = bias._elem if hasattr(bias, '_elem') else bias.mindspore()
        elif hasattr(bias, '_elem') and isinstance(bias._elem, ms.Tensor):
            bias = bias._elem
        elif hasattr(bias, 'mindspore'):
            bias = bias.mindspore()
        else:
            try:
                bias = ms.Tensor(bias)
            except:
                raise TypeError(f"Unable to convert bias to MindSpore Tensor. Type: {type(bias)}")
    
    # 璁＄畻绌洪棿缁村害鏁伴噺锛歸eight鐨勭淮搴﹀噺1锛堝幓鎺塷ut_channel鍜宨n_channel锛?
    num_shape_dim = weight.ndim - 2
    
    # 纭繚鍙傛暟鏍煎紡姝ｇ‘ - 鍙傝€冨弬鑰冧唬鐮佺殑閫昏緫
    if isinstance(stride, int):
        stride = (stride,) * num_shape_dim
    elif isinstance(stride, list):
        stride = tuple(stride)
    elif not isinstance(stride, tuple):
        stride = tuple(stride) if hasattr(stride, '__iter__') else (stride,) * num_shape_dim
    
    # 纭繚stride闀垮害姝ｇ‘
    if len(stride) == 1 and num_shape_dim > 1:
        stride = stride * num_shape_dim
    stride = tuple(int(s) for s in stride)
    
    if isinstance(padding, int):
        padding = (padding,) * num_shape_dim
    elif isinstance(padding, list):
        padding = tuple(padding)
    elif not isinstance(padding, tuple):
        padding = tuple(padding) if hasattr(padding, '__iter__') else (padding,) * num_shape_dim
    
    # 纭繚padding闀垮害姝ｇ‘
    if len(padding) == 1 and num_shape_dim > 1:
        padding = padding * num_shape_dim
    padding = tuple(int(p) for p in padding)
    
    # 澶勭悊dilation鍙傛暟
    if isinstance(dilation, bool):
        dilation = 1
    if isinstance(dilation, int):
        dilation = (dilation,) * num_shape_dim
    elif isinstance(dilation, list):
        dilation = tuple(dilation)
    elif not isinstance(dilation, tuple):
        dilation = tuple(dilation) if hasattr(dilation, '__iter__') else (dilation,) * num_shape_dim
    
    # 纭繚dilation闀垮害姝ｇ‘
    if len(dilation) == 1 and num_shape_dim > 1:
        dilation = dilation * num_shape_dim
    dilation = tuple(int(d) for d in dilation)
    
    # 澶勭悊groups鍙傛暟
    if isinstance(groups, bool):
        groups = 1 if groups else 0
    groups = int(groups)
    
    # 澶勭悊output_padding锛堢敤浜庤浆缃嵎绉紝鐩墠涓嶄娇鐢級
    if isinstance(output_padding, int):
        output_padding = (output_padding,) * num_shape_dim
    elif isinstance(output_padding, list):
        output_padding = tuple(output_padding)
    elif not output_padding:
        output_padding = (0,) * num_shape_dim
    
    # 鏍规嵁绌洪棿缁村害鏁伴噺閫夋嫨瀵瑰簲鐨勫嵎绉搷浣?
    # 鐩存帴浣跨敤 ops.convXd锛岃 weight/bias 浣滀负鏄惧紡杈撳叆鍙備笌鍥捐绠楋紝閬垮厤 set_data 閫犳垚姊害閾炬柇瑁傘€?
    
    if num_shape_dim == 1:
        pad_val = int(padding[0]) if len(padding) > 0 else 0
        res = ops.conv1d(
            input,
            weight,
            bias=bias,
            stride=int(stride[0]),
            pad_mode='pad',
            padding=pad_val,
            dilation=int(dilation[0]),
            groups=groups,
        )
    
    elif num_shape_dim == 2:
        # Use primitive Conv2D path for better GRAPH-mode stability on CPU.
        if len(padding) == 1:
            pad_h = pad_w = int(padding[0])
        else:
            pad_h = int(padding[0])
            pad_w = int(padding[1])
        if pad_h != pad_w:
            raise NotImplementedError(
                f"Asymmetric 2D padding is not supported yet: padding={padding}"
            )
        pad_val = pad_h

        conv2d_op = _get_conv2d_prim(
            int(weight.shape[0]),
            int(weight.shape[2]),
            int(weight.shape[3]),
            pad_val,
            int(stride[0]),
            int(stride[1]),
            int(dilation[0]),
            int(dilation[1]),
            groups,
        )
        res = conv2d_op(input, weight)
        if bias is not None:
            res = _BIAS_ADD_NCHW(res, bias)
    
    elif num_shape_dim == 3:
        # 3D鍗风Н - 浣跨敤 nn.Conv3d
        # 灏唒adding杞崲涓哄厓缁勬牸寮?
        if isinstance(padding, int):
            pad_val = padding
        elif len(padding) == 1:
            pad_val = padding[0]
        elif len(padding) == 3:
            # 瀵逛簬3D锛屽鏋滄彁渚?涓€间笖閮界浉鍚岋紝浣跨敤鍗曚釜鍊?
            if padding[0] == padding[1] == padding[2]:
                pad_val = padding[0]
            else:
                pad_val = tuple(padding[:3])
        else:
            pad_val = tuple(padding[:3])
        
        res = ops.conv3d(
            input,
            weight,
            bias=bias,
            stride=tuple(stride),
            pad_mode='pad',
            padding=pad_val,
            dilation=tuple(dilation),
            groups=groups,
        )
    
    else:
        raise NotImplementedError(f"Convolution not supported for {num_shape_dim}D spatial dimensions (weight.ndim={weight.ndim})")
    
    # 濡傛灉鎻愪緵浜?out 鍙傛暟锛屽皢缁撴灉鍐欏叆 out
    if out is not None:
        # 灏嗙粨鏋滃鍒跺埌 out 鍙傛暟涓?
        if hasattr(out, '_elem'):
            # torch4ms.Tensor - 鐩存帴鏇存柊 _elem
            out._elem = res
            return out
        elif isinstance(out, ms.Tensor):
            # MindSpore Tensor - 浣跨敤 assign_value 鎴栫洿鎺ヨ祴鍊?
            try:
                out.assign_value(res)
                return out
            except:
                # 濡傛灉 assign_value 涓嶅彲鐢紝灏濊瘯鐩存帴璧嬪€?
                out = res
                return out
        else:
            # 鍏朵粬绫诲瀷锛屽皾璇曠洿鎺ヨ祴鍊?
            return res
    
    return res

@op(torch.ops.aten.randn, needs_env=True)
def _aten_randn(
    *size,
    generator=None,
    out=None,
    dtype=None,
    layout=torch.strided,
    device=None,
    requires_grad=False,
    pin_memory=False,
    env=None,
):
    # 浣跨敤MindSpore鐨勯殢鏈烘暟鐢熸垚鏇夸唬PyTorch鐨剅andn
    # *size 鎰忓懗鐫€size鏄竴涓厓缁勶紝鍖呭惈鎵€鏈夊昂瀵稿弬鏁?
    # 澶勭悊size鍙傛暟锛氱‘淇濆畠鏄竴涓寘鍚暣鏁扮殑鍏冪粍
    if not size:
        shape = (1,)
    elif len(size) == 1 and isinstance(size[0], (list, tuple)):
        # 濡傛灉浼犲叆鐨勬槸鍗曚釜鍒楄〃鎴栧厓缁勶紝濡?torch.randn((2, 3))
        shape = tuple(int(x) for x in size[0])
    else:
        # 濡傛灉浼犲叆鐨勬槸澶氫釜鍙傛暟锛屽 torch.randn(2, 3)
        shape = tuple(int(x) for x in size)
    # MindSpore鐨刵ormal鎿嶄綔鐢熸垚鏍囧噯姝ｆ€佸垎甯冪殑闅忔満鏁?
    tensor = ops.normal(shape=shape, mean=0.0, stddev=1.0)
    
    # 杞崲dtype锛堝鏋滈渶瑕侊級
    if dtype is not None:
        ms_dtype = mappings.t2ms_dtype(dtype) if isinstance(dtype, torch.dtype) else dtype
        tensor = tensor.astype(ms_dtype)
    
    # 濡傛灉鎻愪緵浜唀nv锛屼娇鐢ㄧ幆澧冭繘琛岃浆鎹?
    if env is not None:
        return env.ms2t_iso(tensor)
    
    # 鍚﹀垯鐩存帴杩斿洖MindSpore Tensor
    return tensor


# ==================== 鍙傝€?torchax 娣诲姞鐨勭畻瀛愬疄鐜?====================

@op(torch.ops.aten.clone)
def _aten_clone(x, memory_format=None):
    """鍏嬮殕寮犻噺"""
    return mnp.copy(x)


@op(torch.ops.aten.trunc)
def _aten_trunc(x):
    """鎴柇鍑芥暟锛屽皢姣忎釜鍏冪礌鍚戦浂鍙栨暣"""
    return mnp.trunc(x).astype(x.dtype)


@op(torch.ops.aten.index_copy)
def _aten_index_copy(x, dim, indexes, source):
    """鍦ㄦ寚瀹氱淮搴︿笂锛屼娇鐢ㄧ储寮曚粠source澶嶅埗鍊煎埌x"""
    if x.ndim == 0:
        return source
    if x.ndim == 1:
        source = mnp.squeeze(source)
    if dim < 0:
        dim += x.ndim
    
    # 鏋勫缓绱㈠紩
    indices = [mnp.arange(x.shape[i]) if i != dim else indexes for i in range(x.ndim)]
    indices = mnp.meshgrid(*indices, indexing='ij')
    result = mnp.copy(x)
    result[tuple(indices)] = source
    return result


@op(torch.ops.aten.mm)
def _aten_mm(x, y):
    """鐭╅樀涔樻硶"""
    return ops.matmul(x, y)


@op(torch.ops.aten.detach, is_mindspore_function=False)
@op(torch.ops.aten.positive)
def _aten_detach(x):
    """鍒嗙姊害锛屽湪MindSpore涓繑鍥炲師寮犻噺"""
    return x


@op(torch.ops.aten.log1p)
def _aten_log1p(x):
    """log(1 + x)"""
    return mnp.log1p(x)


@op(torch.ops.aten.expm1)
def _aten_expm1(x):
    """exp(x) - 1"""
    return mnp.expm1(x)


@op(torch.ops.aten.floor)
def _aten_floor(x):
    """鍚戜笅鍙栨暣"""
    return mnp.floor(x).astype(x.dtype)


@op(torch.ops.aten.ceil)
def _aten_ceil(x):
    """鍚戜笂鍙栨暣"""
    return mnp.ceil(x).astype(x.dtype)


@op(torch.ops.aten.round)
def _aten_round(x, decimals=0):
    """鍥涜垗浜斿叆"""
    return mnp.round(x, decimals)


@op(torch.ops.aten.sign)
def _aten_sign(x):
    """绗﹀彿鍑芥暟"""
    return mnp.sign(x)


@op(torch.ops.aten.reciprocal)
def _aten_reciprocal(x):
    """鍊掓暟 1/x"""
    return 1.0 / x


@op(torch.ops.aten.prod)
def _aten_prod(x, dim=None, keepdim=False, dtype=None):
    """涔樼Н"""
    if dtype is not None:
        x = x.astype(mappings.t2ms_dtype(dtype))
    # 浣跨敤 MindSpore 鐨?ReduceProd 绫伙紙绫讳技 ReduceMin/ReduceMax锛?
    # 娉ㄦ剰锛歁indSpore 鍙兘娌℃湁 ops.reduce_prod 鍑芥暟褰㈠紡锛屾墍浠ョ洿鎺ヤ娇鐢ㄧ被褰㈠紡
    if dim is None:
        reduce_prod_op = ops.ReduceProd(keep_dims=keepdim)
        return reduce_prod_op(x)
    reduce_prod_op = ops.ReduceProd(keep_dims=keepdim)
    return reduce_prod_op(x, axis=dim)


@op(torch.ops.aten.var)
def _aten_var(x, dim=None, unbiased=True, keepdim=False, correction=None):
    """鏂瑰樊"""
    # correction 鍙傛暟瀵瑰簲 ddof (delta degrees of freedom)
    ddof = 1 if (unbiased or correction == 1) else (correction or 0)
    return mnp.var(x, axis=dim, ddof=ddof, keepdims=keepdim)


@op(torch.ops.aten.std)
def _aten_std(x, dim=None, unbiased=True, keepdim=False, correction=None):
    """Standard deviation."""
    ddof = 1 if (unbiased or correction == 1) else (correction or 0)
    return mnp.std(x, axis=dim, ddof=ddof, keepdims=keepdim)


@op(torch.ops.aten.all)
def _aten_all(x, dim=None, keepdim=False):
    """鎵€鏈夊厓绱犱负True"""
    # 浣跨敤 MindSpore 鐨?ReduceAll 绫伙紙绫讳技 ReduceProd/ReduceMin/ReduceMax锛?
    if dim is None:
        reduce_all_op = ops.ReduceAll(keep_dims=keepdim)
        return reduce_all_op(x)
    reduce_all_op = ops.ReduceAll(keep_dims=keepdim)
    return reduce_all_op(x, axis=dim)


@op(torch.ops.aten.any)
def _aten_any(x, dim=None, keepdim=False):
    """浠绘剰鍏冪礌涓篢rue"""
    # 浣跨敤 MindSpore 鐨?ReduceAny 绫伙紙绫讳技 ReduceAll锛?
    if dim is None:
        reduce_any_op = ops.ReduceAny(keep_dims=keepdim)
        return reduce_any_op(x)
    reduce_any_op = ops.ReduceAny(keep_dims=keepdim)
    return reduce_any_op(x, axis=dim)


@op(torch.ops.aten.logical_and)
def _aten_logical_and(x, y):
    """閫昏緫涓"""
    return mnp.logical_and(x, y)


@op(torch.ops.aten.logical_or)
def _aten_logical_or(x, y):
    """閫昏緫鎴"""
    return mnp.logical_or(x, y)


@op(torch.ops.aten.logical_not)
def _aten_logical_not(x):
    """閫昏緫闈"""
    return mnp.logical_not(x)


@op(torch.ops.aten.logical_xor)
def _aten_logical_xor(x, y):
    """閫昏緫寮傛垨"""
    return mnp.logical_xor(x, y)


@op(torch.ops.aten.isnan)
def _aten_isnan(x):
    """妫€鏌ユ槸鍚︿负NaN"""
    return mnp.isnan(x)


@op(torch.ops.aten.isfinite)
def _aten_isfinite(x):
    """妫€鏌ユ槸鍚︿负鏈夐檺鏁"""
    return mnp.isfinite(x)


@op(torch.ops.aten.isinf)
def _aten_isinf(x):
    """妫€鏌ユ槸鍚︿负鏃犵┓澶"""
    return mnp.isinf(x)


@op(torch.ops.aten.diag)
def _aten_diag(x, diagonal=0):
    """鎻愬彇鎴栨瀯閫犲瑙掔嚎鐭╅樀"""
    return mnp.diag(x, k=diagonal)


@op(torch.ops.aten.diagflat)
def _aten_diagflat(x, offset=0):
    """浠庢墎骞宠緭鍏ュ垱寤哄瑙掔煩闃"""
    return mnp.diagflat(x, k=offset)


@op(torch.ops.aten.triu)
def _aten_triu(x, diagonal=0):
    """涓婁笁瑙掔煩闃"""
    return mnp.triu(x, k=diagonal)


@op(torch.ops.aten.tril)
def _aten_tril(x, diagonal=0):
    """涓嬩笁瑙掔煩闃"""
    return mnp.tril(x, k=diagonal)


@op(torch.ops.aten.diagonal)
def _aten_diagonal(x, offset=0, dim1=0, dim2=1):
    """鎻愬彇瀵硅绾"""
    return mnp.diagonal(x, offset=offset, axis1=dim1, axis2=dim2)


@op(torch.ops.aten.repeat)
def _aten_repeat(x, repeats):
    """閲嶅寮犻噺"""
    if isinstance(repeats, int):
        repeats = (repeats,) * x.ndim
    return mnp.tile(x, repeats)


@op(torch.ops.aten.take)
def _aten_take(x, index):
    """浠庢墎骞冲寲寮犻噺涓彇绱㈠紩鍏冪礌"""
    flat_x = mnp.ravel(x)
    return flat_x[index]


@op(torch.ops.aten.index_add)
def _aten_index_add(x, dim, index, source):
    """鍦ㄦ寚瀹氱淮搴︿笂锛屼娇鐢ㄧ储寮曞皢source鍔犲埌x"""
    if x.ndim == 0:
        return x + source
    if x.ndim == 1:
        source = mnp.squeeze(source)
    if dim < 0:
        dim += x.ndim
    
    # 鏋勫缓绱㈠紩骞舵墽琛岀储寮曞姞娉?
    indices = [mnp.arange(x.shape[i]) if i != dim else index for i in range(x.ndim)]
    indices = mnp.meshgrid(*indices, indexing='ij')
    result = mnp.copy(x)
    result[tuple(indices)] = result[tuple(indices)] + source
    return result


@op(torch.ops.aten.gather)
def _aten_gather(x, dim, index):
    """浠庤緭鍏ュ紶閲忎腑鏀堕泦鍊"""
    # MindSpore 鐨?gather 鍑芥暟绛惧悕鐣ユ湁涓嶅悓
    return ops.gather_elements(x, dim, index)


@op(torch.ops.aten.embedding)
def _aten_embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    """宓屽叆灞"""
    vocab_size = weight.shape[0]
    on_value = ms.Tensor(1.0, dtype=weight.dtype)
    off_value = ms.Tensor(0.0, dtype=weight.dtype)
    one_hot = ops.one_hot(indices, vocab_size, on_value, off_value)
    return ops.matmul(one_hot, weight)


@op(torch.ops.aten.embedding_renorm_)
def _aten_embedding_renorm_(weight, indices, max_norm, norm_type):
    """閲嶆柊褰掍竴鍖栧祵鍏ユ潈閲"""
    unique_indices = mnp.unique(indices)
    # 鑾峰彇瀵瑰簲鐨勫祵鍏ュ悜閲?
    embedded = ops.gather(weight, unique_indices, axis=0)
    # 璁＄畻鑼冩暟
    norm = mnp.linalg.norm(embedded, ord=norm_type, axis=1)
    # 鎵惧埌闇€瑕佺缉鏀剧殑绱㈠紩
    mask = norm > max_norm
    scale = max_norm / (norm + 1e-7)
    # 搴旂敤缂╂斁
    weight = weight.at[unique_indices].multiply(mnp.where(mask, scale, 1.0)[:, None])
    return weight


@op(torch.ops.aten.narrow)
@op(torch.ops.aten.narrow_copy)
def _aten_narrow(x, dim, start, length):
    """绐勫寲寮犻噺锛堝垏鐗囷級"""
    indices = [slice(None)] * x.ndim
    indices[dim] = slice(start, start + length)
    return x[tuple(indices)]


@op(torch.ops.aten.slice)
def _aten_slice(x, dim=0, start=None, end=None, step=1):
    """鍒囩墖鎿嶄綔"""
    if dim < 0:
        dim += x.ndim
    if end == sys.maxsize or end is None:
        end = x.shape[dim]
    indices = [slice(None)] * x.ndim
    indices[dim] = slice(start, end, step)
    return x[tuple(indices)]


@op(torch.ops.aten.select)
def _aten_select(x, dim, index):
    """閫夋嫨鎸囧畾缁村害鐨勫崟涓储寮"""
    indices = [slice(None)] * x.ndim
    indices[dim] = index
    return x[tuple(indices)]


@op(torch.ops.aten.index_select)
def _aten_index_select(x, dim, index):
    """鏍规嵁绱㈠紩閫夋嫨鍏冪礌"""
    if x.shape == ():
        return x
    return ops.gather(x, index, axis=dim)


@op(torch.ops.aten.masked_fill)
def _aten_masked_fill(x, mask, value):
    """浣跨敤mask濉厖鍊"""
    return mnp.where(mask, value, x)


@op(torch.ops.aten.masked_scatter)
def _aten_masked_scatter(x, mask, source):
    """浣跨敤mask浠巗ource鏁ｅ竷鍊"""
    mask_flat = mnp.ravel(mask)
    source_flat = mnp.ravel(source)
    x_flat = mnp.ravel(x)
    true_indices = mnp.where(mask_flat)[0]
    x_flat = x_flat.at[true_indices[:len(source_flat)]].set(source_flat[:len(true_indices)])
    return x_flat.reshape(x.shape)


@op(torch.ops.aten.scatter)
def _aten_scatter(x, dim, index, src):
    """鏁ｅ竷鎿嶄綔"""
    # MindSpore 鐨?scatter 瀹炵幇
    return ops.scatter(x, dim, index, src)


@op(torch.ops.aten.scatter_)
def _aten_scatter_(x, dim, index, src, reduce=None):
    # In torch4ms functional execution, in-place ops return updated value and caller rebinds.
    if reduce not in (None, "none"):
        if str(reduce) == "add":
            return _aten_scatter_add(x, dim, index, src)
        # Fallback to overwrite semantics for unsupported reduce modes.
    return ops.scatter(x, int(dim), index, src)


@op(torch.ops.aten.scatter_add)
def _aten_scatter_add(x, dim, index, src):
    x_np = x.asnumpy().copy()
    idx_np = index.asnumpy()
    src_np = src.asnumpy()

    if idx_np.size == 0:
        return ms.Tensor(x_np, dtype=x.dtype)

    if idx_np.shape != src_np.shape:
        src_np = np.broadcast_to(src_np, idx_np.shape)

    axis = int(dim)
    if axis < 0:
        axis += x_np.ndim

    for pos in np.ndindex(idx_np.shape):
        dst = list(pos)
        dst[axis] = int(idx_np[pos])
        x_np[tuple(dst)] += src_np[pos]

    return ms.Tensor(x_np, dtype=x.dtype)


@op(torch.ops.aten.topk)
def _aten_topk(x, k, dim=None, largest=True, sorted=True):
    """Top-K鎿嶄綔"""
    if dim is None:
        dim = -1
    
    # 灏濊瘯浣跨敤 ops.topk锛堝鏋滄敮鎸?dim 鍙傛暟锛?
    if hasattr(ops, 'topk'):
        try:
            values, indices = ops.topk(x, k, dim=dim, largest=largest, sorted=sorted)
            return values, indices
        except (TypeError, AttributeError):
            pass
    
    # 鍥為€€鍒?ops.top_k锛堝彲鑳戒笉鏀寔 dim 鍙傛暟锛?
    # 濡傛灉 dim 涓嶆槸鏈€鍚庝竴涓淮搴︼紝闇€瑕佸厛杞疆
    original_shape = x.shape
    if dim != -1 and dim != len(original_shape) - 1:
        # 灏嗙洰鏍囩淮搴︾Щ鍒版渶鍚?
        perm = list(range(len(original_shape)))
        perm[dim], perm[-1] = perm[-1], perm[dim]
        x_transposed = ops.transpose(x, perm)
        if largest:
            values, indices = ops.top_k(x_transposed, k)
        else:
            values, indices = ops.top_k(-x_transposed, k)
            values = -values
        # 濡傛灉 sorted=False锛岄渶瑕佸弽杞粨鏋滐紙top_k 榛樿杩斿洖闄嶅簭锛?
        if not sorted and largest:
            values = mnp.flip(values, axis=-1)
            indices = mnp.flip(indices, axis=-1)
        # 杞疆鍥炴潵
        values = ops.transpose(values, perm)
        indices = ops.transpose(indices, perm)
        return values, indices
    else:
        # dim 鏄渶鍚庝竴涓淮搴︼紝鐩存帴浣跨敤
        if largest:
            values, indices = ops.top_k(x, k)
        else:
            values, indices = ops.top_k(-x, k)
            values = -values
        # 濡傛灉 sorted=False锛岄渶瑕佸弽杞粨鏋?
        if not sorted and largest:
            values = mnp.flip(values, axis=-1)
            indices = mnp.flip(indices, axis=-1)
        return values, indices


@op(torch.ops.aten.sort)
def _aten_sort(x, dim=-1, descending=False, stable=False):
    """鎺掑簭"""
    if x.shape == ():
        return (x, mnp.array(0, dtype=mnp.int64))
    # 浣跨敤 MindSpore 鐨?ops.sort锛屽畠杩斿洖 (values, indices)
    values, indices = ops.sort(x, axis=dim, descending=descending)
    return values, indices.astype(mnp.int64)


@op(torch.ops.aten.argsort)
def _aten_argsort(x, dim=-1, descending=False, stable=False):
    """杩斿洖鎺掑簭绱㈠紩"""
    # 浣跨敤 MindSpore 鐨?ops.argsort
    indices = ops.argsort(x, axis=dim, descending=descending)
    return indices.astype(mnp.int64)


@op(torch.ops.aten.amax)
def _aten_amax(x, dim=None, keepdim=False):
    """娌跨淮搴︽眰鏈€澶у€"""
    # MindSpore 鐨?reduce_max 浣跨敤 keepdim 鑰屼笉鏄?keep_dims
    if dim is None:
        return ops.reduce_max(x)
    reduce_max_op = ops.ReduceMax(keep_dims=keepdim)
    return reduce_max_op(x, axis=dim)


@op(torch.ops.aten.amin)
def _aten_amin(x, dim=None, keepdim=False):
    """娌跨淮搴︽眰鏈€灏忓€"""
    # MindSpore 鐨?reduce_min 闇€瑕佷娇鐢?ReduceMin 绫?
    if dim is None:
        return ops.reduce_min(x)
    reduce_min_op = ops.ReduceMin(keep_dims=keepdim)
    return reduce_min_op(x, axis=dim)


@op(torch.ops.aten.maximum)
def _aten_maximum(x, y):
    """閫愬厓绱犳渶澶у€"""
    return mnp.maximum(x, y)


@op(torch.ops.aten.minimum)
def _aten_minimum(x, y):
    """閫愬厓绱犳渶灏忓€"""
    return mnp.minimum(x, y)


@op(torch.ops.aten.fmod)
def _aten_fmod(x, y):
    """閫愬厓绱犳诞鐐瑰彇妯"""
    return mnp.fmod(x, y)


@op(torch.ops.aten.remainder)
def _aten_remainder(x, y):
    """閫愬厓绱犲彇浣"""
    return mnp.remainder(x, y)


@op(torch.ops.aten.flip)
def _aten_flip(x, dims):
    """缈昏浆寮犻噺"""
    if dims is None:
        dims = tuple(range(x.ndim))
    return mnp.flip(x, axis=dims)


@op(torch.ops.aten.roll)
def _aten_roll(x, shifts, dims=None):
    """婊氬姩寮犻噺"""
    return mnp.roll(x, shifts, axis=dims)


@op(torch.ops.aten.broadcast_to)
def _aten_broadcast_to(x, shape):
    """骞挎挱鍒版寚瀹氬舰鐘"""
    return mnp.broadcast_to(x, shape)


@op(torch.ops.aten.contiguous)
def _aten_contiguous(x, memory_format=None):
    """杩斿洖杩炵画寮犻噺锛圡indSpore涓€氬父宸茬粡鏄繛缁殑锛"""
    return x


@op(torch.ops.aten.zero_)
def _aten_zero_(x):
    """鍘熷湴缃浂"""
    # 浣跨敤 zeros_like 鍒涘缓鍏ㄩ浂寮犻噺锛屼繚鎸佺浉鍚岀殑褰㈢姸鍜岀被鍨?
    return ops.zeros_like(x)


@op(torch.ops.aten.fill_)
def _aten_fill_(x, value):
    """鍘熷湴濉厖鍊"""
    # 浣跨敤 ones_like 鐒跺悗涔樹互 value锛屾垨鑰呯洿鎺ヤ娇鐢ㄥ箍鎾?
    # 鍒涘缓涓€涓笌 x 褰㈢姸鐩稿悓銆佸€间负 value 鐨勫紶閲?
    return ops.ones_like(x) * value


@op(torch.ops.aten.logaddexp)
def _aten_logaddexp(x, y):
    """log(exp(x) + exp(y))"""
    return mnp.logaddexp(x, y)


@op(torch.ops.aten.logaddexp2)
def _aten_logaddexp2(x, y):
    """log2(2^x + 2^y)"""
    return mnp.logaddexp2(x, y)


@op(torch.ops.aten.hypot)
def _aten_hypot(x, y):
    """鐩磋涓夎褰㈢殑鏂滆竟闀垮害 sqrt(x^2 + y^2)"""
    return mnp.hypot(x, y)


@op(torch.ops.aten.nextafter)
def _aten_nextafter(x, y):
    """杩斿洖x鏈濆悜y鐨勪笅涓€涓诞鐐规暟"""
    # MindSpore 鍙兘涓嶇洿鎺ユ敮鎸?nextafter锛屼娇鐢ㄨ繎浼煎疄鐜?
    return x  # 绠€鍖栧疄鐜?


@op(torch.ops.aten.lerp)
def _aten_lerp(start, end, weight):
    """绾挎€ф彃鍊"""
    return start + weight * (end - start)


def _broadcast_shape(shape1, shape2):
    """璁＄畻涓や釜褰㈢姸鐨勫箍鎾悗褰㈢姸锛圥yTorch椋庢牸锛"""
    # 浠庡彸鍒板乏瀵归綈缁村害
    max_ndim = max(len(shape1), len(shape2))
    # 宸﹀～鍏呯淮搴︿负1
    shape1_padded = [1] * (max_ndim - len(shape1)) + list(shape1)
    shape2_padded = [1] * (max_ndim - len(shape2)) + list(shape2)
    
    # 璁＄畻骞挎挱鍚庣殑褰㈢姸
    broadcast_shape = []
    for s1, s2 in zip(shape1_padded, shape2_padded):
        if s1 == s2:
            broadcast_shape.append(s1)
        elif s1 == 1:
            broadcast_shape.append(s2)
        elif s2 == 1:
            broadcast_shape.append(s1)
        else:
            raise ValueError(f"Cannot broadcast shapes {shape1} and {shape2}")
    return tuple(broadcast_shape)


def _broadcast_tensors(*tensors):
    """灏嗗涓紶閲忓箍鎾埌鐩稿悓鐨勫舰鐘"""
    if len(tensors) == 0:
        return []
    if len(tensors) == 1:
        return tensors
    
    # 璁＄畻鎵€鏈夊紶閲忕殑骞挎挱鍚庡舰鐘?
    shapes = [tuple(t.shape) for t in tensors]
    # 浠庡彸鍒板乏瀵归綈锛屾壘鍒版渶澶х淮搴︽暟
    max_ndim = max(len(s) for s in shapes)
    
    # 宸﹀～鍏呯淮搴︿负1
    padded_shapes = []
    for s in shapes:
        padded = [1] * (max_ndim - len(s)) + list(s)
        padded_shapes.append(padded)
    
    # 璁＄畻骞挎挱鍚庣殑褰㈢姸
    broadcast_shape = []
    for i in range(max_ndim):
        dims = [s[i] for s in padded_shapes]
        # 鎵惧埌闈?鐨勭淮搴︼紝濡傛灉閮界浉鍚屾垨鍏朵腑涓€涓负1锛屽垯鍙互骞挎挱
        non_one_dims = [d for d in dims if d != 1]
        if len(non_one_dims) == 0:
            broadcast_shape.append(1)
        elif len(set(non_one_dims)) == 1:
            broadcast_shape.append(non_one_dims[0])
        else:
            # 妫€鏌ユ槸鍚︽湁鍐茬獊
            if len(set(non_one_dims)) > 1:
                raise ValueError(f"Cannot broadcast shapes {shapes}")
            broadcast_shape.append(non_one_dims[0])
    
    target_shape = tuple(broadcast_shape)
    
    # 骞挎挱鎵€鏈夊紶閲?
    broadcasted = []
    for t in tensors:
        if tuple(t.shape) == target_shape:
            broadcasted.append(t)
        else:
            broadcasted.append(mnp.broadcast_to(t, target_shape))
    
    return broadcasted


@op(torch.ops.aten.addcmul)
def _aten_addcmul(input, tensor1, tensor2, *, value=1):
    """鎵ц tensor1 * tensor2 * value + input锛屾敮鎸佸箍鎾"""
    # 灏嗘墍鏈夊紶閲忓箍鎾埌鐩稿悓鐨勫舰鐘?
    input_bc, tensor1_bc, tensor2_bc = _broadcast_tensors(input, tensor1, tensor2)
    # 鎵ц璁＄畻
    return input_bc + value * tensor1_bc * tensor2_bc


@op(torch.ops.aten.addcdiv)
def _aten_addcdiv(input, tensor1, tensor2, *, value=1):
    """鎵ц tensor1 / tensor2 * value + input锛屾敮鎸佸箍鎾"""
    # 灏嗘墍鏈夊紶閲忓箍鎾埌鐩稿悓鐨勫舰鐘?
    input_bc, tensor1_bc, tensor2_bc = _broadcast_tensors(input, tensor1, tensor2)
    # 鎵ц璁＄畻
    return input_bc + value * (tensor1_bc / tensor2_bc)


@op(torch.ops.aten.triu_indices)
def _aten_triu_indices(row, col, offset=0, dtype=None, device=None):
    """杩斿洖涓婁笁瑙掔煩闃电殑绱㈠紩"""
    a, b = mnp.triu_indices(row, offset, col)
    return mnp.stack((a, b))


@op(torch.ops.aten.tril_indices)
def _aten_tril_indices(row, col, offset=0, dtype=None, device=None):
    """杩斿洖涓嬩笁瑙掔煩闃电殑绱㈠紩"""
    a, b = mnp.tril_indices(row, offset, col)
    return mnp.stack((a, b))


# ==================== 寮犻噺鍒涘缓绠楀瓙 ====================

@op(torch.ops.aten.zeros, needs_env=True)
def _aten_zeros(*size, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓鍏ㄩ浂寮犻噺"""
    if not size:
        shape = (1,)
    elif len(size) == 1 and isinstance(size[0], (list, tuple)):
        shape = tuple(int(x) for x in size[0])
    else:
        shape = tuple(int(x) for x in size)
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    tensor = ops.zeros(shape, dtype=ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.ones, needs_env=True)
def _aten_ones(*size, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓鍏ㄤ竴寮犻噺"""
    if not size:
        shape = (1,)
    elif len(size) == 1 and isinstance(size[0], (list, tuple)):
        shape = tuple(int(x) for x in size[0])
    else:
        shape = tuple(int(x) for x in size)
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    tensor = ops.ones(shape, dtype=ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.full, needs_env=True)
def _aten_full(size, fill_value, *, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓濉厖鎸囧畾鍊肩殑寮犻噺"""
    if isinstance(size, int):
        shape = (size,)
    elif isinstance(size, (list, tuple)):
        shape = tuple(int(x) for x in size)
    else:
        shape = tuple(int(x) for x in size)
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    # 浣跨敤ones_like鐒跺悗涔樹互fill_value锛屾垨鑰呬娇鐢╩np.full
    try:
        tensor = mnp.full(shape, fill_value, dtype=ms_dtype)
    except:
        # 鍥為€€鏂规锛氫娇鐢╫nes鐒跺悗涔樹互fill_value
        tensor = ops.ones(shape, dtype=ms_dtype) * fill_value
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.full_like)
def _aten_full_like(input, fill_value, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """鍒涘缓涓庤緭鍏ュ紶閲忓舰鐘剁浉鍚屻€佸～鍏呮寚瀹氬€肩殑寮犻噺"""
    if dtype is not None:
        ms_dtype = mappings.t2ms_dtype(dtype) if isinstance(dtype, torch.dtype) else dtype
    else:
        ms_dtype = input.dtype if hasattr(input, 'dtype') else ms.float32
    
    shape = input.shape if hasattr(input, 'shape') else tuple(input.shape)
    # 浣跨敤ones_like鐒跺悗涔樹互fill_value锛屾垨鑰呬娇鐢╩np.full
    try:
        return mnp.full(shape, fill_value, dtype=ms_dtype)
    except:
        # 鍥為€€鏂规锛氫娇鐢╫nes_like鐒跺悗涔樹互fill_value
        return ops.ones_like(input, dtype=ms_dtype) * fill_value


@op(torch.ops.aten.empty, needs_env=True)
def _aten_empty(*size, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓鏈垵濮嬪寲鐨勫紶閲忥紙MindSpore涓垱寤哄叏闆跺紶閲忥級"""
    if not size:
        shape = (1,)
    elif len(size) == 1 and isinstance(size[0], (list, tuple)):
        shape = tuple(int(x) for x in size[0])
    else:
        shape = tuple(int(x) for x in size)
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    # MindSpore娌℃湁鐪熸鐨勬湭鍒濆鍖栧紶閲忥紝浣跨敤鍏ㄩ浂浠ｆ浛
    tensor = ops.zeros(shape, dtype=ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.empty_like)
def _aten_empty_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
    """鍒涘缓涓庤緭鍏ュ紶閲忓舰鐘剁浉鍚岀殑鏈垵濮嬪寲寮犻噺"""
    if dtype is not None:
        ms_dtype = mappings.t2ms_dtype(dtype) if isinstance(dtype, torch.dtype) else dtype
    else:
        ms_dtype = input.dtype if hasattr(input, 'dtype') else ms.float32
    
    shape = input.shape if hasattr(input, 'shape') else tuple(input.shape)
    # MindSpore娌℃湁鐪熸鐨勬湭鍒濆鍖栧紶閲忥紝浣跨敤鍏ㄩ浂浠ｆ浛
    return ops.zeros(shape, dtype=ms_dtype)


@op(torch.ops.aten.arange, needs_env=True)
def _aten_arange(*args, step=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓绛夊樊鏁板垪寮犻噺
    
    PyTorch鐨刟range绛惧悕锛?
    - arange(end) -> 浠?鍒癳nd-1
    - arange(start, end) -> 浠巗tart鍒癳nd-1
    - arange(start, end, step) -> 浠巗tart寮€濮嬶紝姝ラ暱涓簊tep锛屽埌end-1
    
    娉ㄦ剰锛歛ten.ops.aten.arange鍙兘浠ヤ綅缃弬鏁板舰寮忚皟鐢?
    """
    # 澶勭悊鍙傛暟锛氭牴鎹綅缃弬鏁版暟閲忓垽鏂?
    if len(args) == 1:
        # arange(end)
        start_val = 0
        end_val = args[0]
        step_val = step if step is not None else 1
    elif len(args) == 2:
        # arange(start, end)
        start_val = args[0]
        end_val = args[1]
        step_val = step if step is not None else 1
    elif len(args) >= 3:
        # arange(start, end, step)
        start_val = args[0]
        end_val = args[1]
        step_val = args[2] if len(args) > 2 else (step if step is not None else 1)
    else:
        raise ValueError("arange requires at least 1 argument")
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.int64
    tensor = mnp.arange(start_val, end_val, step_val, dtype=ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.linspace, needs_env=True)
def _aten_linspace(start, end, steps, *, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓绾挎€х┖闂村紶閲"""
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    tensor = mnp.linspace(start, end, steps, dtype=ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.rand, needs_env=True)
def _aten_rand(*size, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓鍧囧寑鍒嗗竷闅忔満鏁板紶閲?[0, 1)"""
    if not size:
        shape = (1,)
    elif len(size) == 1 and isinstance(size[0], (list, tuple)):
        shape = tuple(int(x) for x in size[0])
    else:
        shape = tuple(int(x) for x in size)
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    # MindSpore浣跨敤uniform鐢熸垚[0, 1)鍖洪棿鐨勫潎鍖€鍒嗗竷
    # 娉ㄦ剰锛歁indSpore鐨剈niform鍙兘闇€瑕佷娇鐢ㄤ笉鍚岀殑API
    try:
        # 灏濊瘯浣跨敤ops.uniform
        tensor = ops.uniform(shape, ms_dtype, 0.0, 1.0)
    except (AttributeError, TypeError):
        # 鍥為€€鏂规锛氫娇鐢╪ormal鐒跺悗杞崲锛屾垨鑰呬娇鐢╪umpy
        import numpy as np
        np_array = np.random.rand(*shape).astype(np.float32)
        tensor = ms.Tensor(np_array, dtype=ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


@op(torch.ops.aten.normal, needs_env=True)
def _aten_normal(mean, std, size=None, *, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False, env=None):
    """鍒涘缓姝ｆ€佸垎甯冮殢鏈烘暟寮犻噺"""
    if size is None:
        if isinstance(mean, (int, float)) and isinstance(std, (int, float)):
            shape = (1,)
        else:
            # mean鍜宻td鏄紶閲忥紝浣跨敤瀹冧滑鐨勫舰鐘?
            shape = mean.shape if hasattr(mean, 'shape') else tuple(mean.shape)
    else:
        if isinstance(size, int):
            shape = (size,)
        elif isinstance(size, (list, tuple)):
            shape = tuple(int(x) for x in size)
        else:
            shape = tuple(int(x) for x in size)
    
    ms_dtype = mappings.t2ms_dtype(dtype) if dtype is not None else ms.float32
    
    # 濡傛灉mean鍜宻td鏄爣閲?
    if isinstance(mean, (int, float)) and isinstance(std, (int, float)):
        tensor = ops.normal(shape=shape, mean=float(mean), stddev=float(std))
    else:
        # mean鍜宻td鏄紶閲忥紝闇€瑕佸箍鎾?
        mean_tensor = mean if hasattr(mean, 'shape') else mnp.array(mean)
        std_tensor = std if hasattr(std, 'shape') else mnp.array(std)
        # 绠€鍖栧疄鐜帮細浣跨敤鍥哄畾mean鍜宻td
        tensor = ops.normal(shape=shape, mean=0.0, stddev=1.0) * std_tensor + mean_tensor
    
    if dtype is not None:
        tensor = tensor.astype(ms_dtype)
    
    if env is not None:
        return env.ms2t_iso(tensor)
    return tensor


# ==================== 绱㈠紩鍜屾煡鎵剧畻瀛?====================

@op(torch.ops.aten.nonzero)
def _aten_nonzero(input, *, as_tuple=False):
    """鏌ユ壘闈為浂鍏冪礌鐨勭储寮"""
    indices = ops.nonzero(input)
    if as_tuple:
        # 杩斿洖鍏冪粍褰㈠紡锛屾瘡涓淮搴︿竴涓紶閲?
        if indices.shape[0] == 0:
            # 濡傛灉娌℃湁闈為浂鍏冪礌锛岃繑鍥炵┖寮犻噺鐨勫厓缁?
            return tuple(ops.zeros((0,), dtype=ms.int64) for _ in range(input.ndim))
        # 杞疆骞跺垎绂绘瘡涓淮搴?
        indices_t = ops.transpose(indices, (1, 0))
        return tuple(indices_t[i] for i in range(input.ndim))
    return indices


@op(torch.ops.aten.unique_consecutive)
def _aten_unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    """鏌ユ壘杩炵画鐨勫敮涓€鍊"""
    # 鎵嬪姩瀹炵幇unique_consecutive锛圡indSpore鍙兘娌℃湁杩欎釜鍑芥暟锛?
    # 鍏堝皢input杞崲涓簄umpy鏁扮粍杩涜璁＄畻锛岀劧鍚庤浆鎹㈠洖MindSpore
    if hasattr(input, 'asnumpy'):
        input_np = input.asnumpy()
    elif hasattr(input, 'numpy'):
        input_np = input.numpy()
    else:
        input_np = np.array(input)
    
    if dim is None:
        # 灞曞钩澶勭悊
        input_flat_np = input_np.flatten()
        if len(input_flat_np) == 0:
            unique_vals_np = input_flat_np
            inverse_indices_np = np.array([], dtype=np.int64) if return_inverse else None
            counts_np = np.array([], dtype=np.int64) if return_counts else None
        else:
            # 鎵惧埌杩炵画涓嶅悓鐨勫€?
            if len(input_flat_np) == 1:
                mask_np = np.array([True])
            else:
                # 绗竴涓厓绱犳€绘槸淇濈暀锛岀劧鍚庢壘鍑轰笌鍓嶉潰涓嶅悓鐨勫厓绱?
                diff = input_flat_np[1:] != input_flat_np[:-1]
                mask_np = np.concatenate([np.array([True]), diff])
            
            unique_vals_np = input_flat_np[mask_np]
            
            if return_inverse:
                # 璁＄畻inverse_indices锛氭瘡涓厓绱犲湪unique_vals涓殑绱㈠紩
                inverse_indices_np = np.cumsum(mask_np.astype(np.int64)) - 1
            else:
                inverse_indices_np = None
            
            if return_counts:
                # 璁＄畻姣忎釜鍞竴鍊肩殑杩炵画鍑虹幇娆℃暟
                input_len = len(input_flat_np)
                if input_len == 1:
                    counts_np = np.array([1], dtype=np.int64)
                else:
                    # 鎵惧嚭mask涓璗rue鐨勪綅缃?
                    true_indices_np = np.where(mask_np)[0]
                    num_unique = len(true_indices_np)
                    if num_unique == 1:
                        counts_np = np.array([input_len], dtype=np.int64)
                    else:
                        # 璁＄畻姣忎釜鍖洪棿鐨勯暱搴︼細鐩搁偦True浣嶇疆涔嬮棿鐨勫樊鍊?
                        intervals = []
                        for i in range(len(true_indices_np)):
                            if i == len(true_indices_np) - 1:
                                # 鏈€鍚庝竴涓尯闂达細浠庡綋鍓嶄綅缃埌鏈熬
                                intervals.append(input_len - int(true_indices_np[i]))
                            else:
                                # 涓棿鍖洪棿锛氱浉閭讳綅缃箣闂寸殑宸€?
                                intervals.append(int(true_indices_np[i+1]) - int(true_indices_np[i]))
                        counts_np = np.array(intervals, dtype=np.int64)
            else:
                counts_np = None
        
        # 杞崲鍥濵indSpore Tensor
        unique_vals = ms.Tensor(unique_vals_np, dtype=input.dtype if hasattr(input, 'dtype') else ms.float32)
        if return_inverse and inverse_indices_np is not None:
            inverse_indices = ms.Tensor(inverse_indices_np, dtype=ms.int64)
        else:
            inverse_indices = None
        if return_counts and counts_np is not None:
            counts = ms.Tensor(counts_np, dtype=ms.int64)
        else:
            counts = None
    else:
        # 娌挎寚瀹氱淮搴﹀鐞?- 绠€鍖栧疄鐜帮紝鍙鐞?D鎯呭喌
        if input.ndim == 1:
            return _aten_unique_consecutive(input, return_inverse, return_counts, dim=None)
        else:
            # 瀵逛簬澶氱淮鎯呭喌锛岀畝鍖栧鐞?
            raise NotImplementedError("unique_consecutive with dim parameter for multi-dimensional tensors is not fully implemented")
    
    result = [unique_vals]
    if return_inverse and inverse_indices is not None:
        result.append(inverse_indices)
    if return_counts and counts is not None:
        result.append(counts)
    
    return result[0] if len(result) == 1 else tuple(result)


@op(torch.ops.aten.bincount)
def _aten_bincount(input, weights=None, minlength=0):
    """璁＄畻姣忎釜鍊肩殑鍑虹幇娆℃暟"""
    # MindSpore鐨刡incount瀹炵幇
    if weights is None:
        return ops.bincount(input, minlength=minlength)
    else:
        return ops.bincount(input, weights=weights, minlength=minlength)


@op(torch.ops.aten.bucketize)
def _aten_bucketize(input, boundaries, *, out_int32=False, right=False):
    """灏嗚緭鍏ュ€煎垎妗跺埌杈圭晫瀹氫箟鐨勫尯闂"""
    # MindSpore鍙兘娌℃湁鐩存帴鐨刡ucketize锛屼娇鐢╯earchsorted瀹炵幇
    if right:
        # right=True: 浣跨敤鍙宠竟鐣岋紙鍖呭惈鍙宠竟鐣岋級
        indices = mnp.searchsorted(boundaries, input, side='right')
    else:
        # right=False: 浣跨敤宸﹁竟鐣岋紙鍖呭惈宸﹁竟鐣岋級
        indices = mnp.searchsorted(boundaries, input, side='left')
    
    if out_int32:
        indices = indices.astype(ms.int32)
    return indices


@op(torch.ops.aten.searchsorted)
def _aten_searchsorted(sorted_sequence, self, *, out_int32=False, right=False):
    """鍦ㄦ帓搴忓簭鍒椾腑鎼滅储鎻掑叆浣嶇疆"""
    if right:
        indices = mnp.searchsorted(sorted_sequence, self, side='right')
    else:
        indices = mnp.searchsorted(sorted_sequence, self, side='left')
    
    if out_int32:
        indices = indices.astype(ms.int32)
    return indices


# ==================== 鍏朵粬瀹炵敤绠楀瓙 ====================

@op(torch.ops.aten.unfold)
def _aten_unfold(input, dimension, size, step):
    """灞曞紑寮犻噺锛堟粦鍔ㄧ獥鍙ｏ級"""
    # MindSpore鍙兘娌℃湁鐩存帴鐨剈nfold锛屼娇鐢╯lice鍜宻tack瀹炵幇
    dim = dimension
    if dim < 0:
        dim += input.ndim
    
    input_shape = list(input.shape)
    num_windows = (input_shape[dim] - size) // step + 1
    
    # 鍒涘缓绱㈠紩鍒楄〃
    slices = []
    for i in range(num_windows):
        start_idx = i * step
        end_idx = start_idx + size
        indices = [slice(None)] * input.ndim
        indices[dim] = slice(start_idx, end_idx)
        slices.append(input[tuple(indices)])
    
    # 鍫嗗彔鎵€鏈夊垏鐗?
    result = ops.stack(slices, axis=dim)
    return result


@op(torch.ops.aten.as_strided)
def _aten_as_strided(input, size, stride, storage_offset=None):
    """浣跨敤鎸囧畾鐨勬闀垮垱寤鸿鍥撅紙绠€鍖栧疄鐜帮級"""
    # 杩欐槸涓€涓鏉傜殑鎿嶄綔锛孧indSpore鍙兘涓嶅畬鍏ㄦ敮鎸?
    # 杩欓噷鎻愪緵涓€涓畝鍖栧疄鐜?
    if storage_offset is not None and storage_offset != 0:
        # 濡傛灉鏈夊亸绉伙紝鍏堝垏鐗?
        indices = [slice(None)] * input.ndim
        indices[0] = slice(storage_offset, None)
        input = input[tuple(indices)]
    
    # 绠€鍖栵細鍙鐞嗗熀鏈殑reshape鍜宼ranspose
    # 瀹為檯瀹炵幇闇€瑕佹洿澶嶆潅鐨剆tride澶勭悊
    return ops.reshape(input, size)


@op(torch.ops.aten.unsafe_chunk)
def _aten_unsafe_chunk(input, chunks, dim=0):
    """涓嶅畨鍏ㄧ殑鍒嗗潡鎿嶄綔锛堜笌chunk鐩稿悓锛"""
    return ops.chunk(input, chunks, axis=dim)



