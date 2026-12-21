"""Selected FastH3 tiles, with PyTorch reference and Ascend attention implementations."""
import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(q, k, v, keep, scale):
    if q.device.type != "npu":
        return scaled_dot_product_attention(q, k, v, attn_mask=keep, scale=scale)
    import torch_npu
    excluded = (~keep).expand(*q.shape[:-1], k.shape[-2]).contiguous()
    return torch_npu.npu_fusion_attention(
        q.contiguous(), k.contiguous(), v.contiguous(), q.shape[1], "BNSD",
        atten_mask=excluded, scale=scale, keep_prob=1.0, inner_precise=0)[0]


def selected_tiles(q, k, v, mask, valid, prefix, top, tile, scale, chunk=256):
    """Use the existing tile selection and slot validity. Prefix queries see all live keys."""
    b, s, heads, dim = q.shape
    groups = b * heads
    n = s // tile
    video = n - prefix
    count = prefix + top
    if s % tile or video < 1 or not 0 < top <= video or mask.shape != (b, heads, n, n):
        raise ValueError("Incompatible VSA tile geometry")
    q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    # Each non-prefix query tile sees exactly prefix + top selected key tiles.
    chosen = mask[:, :, prefix:].reshape(groups, video, n).float().topk(count, dim=-1).indices
    offsets = torch.arange(groups, device=q.device).view(-1, 1, 1) * n
    idx = (chosen + offsets).reshape(-1, count)
    live = valid[:, None, :].expand(b, heads, s).reshape(groups * n, tile)
    queries = q[:, :, prefix * tile:].reshape(-1, 1, tile, dim)
    keys = k.view(groups * n, tile, dim)
    values = v.view(groups * n, tile, dim)
    chunks = []
    for i in range(0, groups * video, chunk):
        ids = idx[i:i + chunk].reshape(-1)
        kk = keys.index_select(0, ids).view(-1, 1, count * tile, dim)
        vv = values.index_select(0, ids).view(-1, 1, count * tile, dim)
        keep = live.index_select(0, ids).view(-1, 1, 1, count * tile)
        chunks.append(attention(queries[i:i + chunk], kk, vv, keep, scale))
    out = torch.cat(chunks, dim=0).view(b, heads, video * tile, dim)
    if prefix:
        pre = attention(q[:, :, :prefix * tile], k, v, valid[:, None, None, :], scale)
        out = torch.cat((pre, out), dim=2)
    return out.transpose(1, 2)
