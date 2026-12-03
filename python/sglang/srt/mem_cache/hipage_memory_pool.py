from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    unwrap_write_loc,
)

# mapping on device memory, host memory and memory allocator


logger = logging.getLogger(__name__)


class _MappedIndexKeyCache(IndexKeyCache):
    """Index keys in a mapped address range, one region per indexer layer; pages
    are backed as logical pages come into use."""

    def __init__(self, pool: DSATokenToKVPool, index_buf_size: int, key_range):
        self._key_range = key_range
        self._num_regions_used = 0
        super().__init__(pool, index_buf_size)

    def _allocate_buffer(self, shape: tuple[int, int]) -> torch.Tensor:
        num_pages, page_bytes = shape
        if num_pages == 0:
            return super()._allocate_buffer(shape)
        key_range = self._key_range
        # The ranges were sized from these two numbers before the pool was built.
        el = self.pool._hs_el
        assert shape == (el["ik_pages"], el["ik_page_bytes"]), (shape, el)
        view = key_range.view(self._num_regions_used, num_pages * page_bytes)
        self._num_regions_used += 1
        view = view.view(num_pages, page_bytes)
        view[: key_range.mapped // page_bytes].zero_()
        return view


class HiPageDSATokenToKVPool(HiSparseDSATokenToKVPool):
    """The HiSparse device pool on mapped address ranges."""

    # (class defaults for pools built without __init__: no mapped ranges)
    _hs_el = None
    _hs_va = None

    def __init__(
        self,
        size: int,
        page_size: int,
        kv_lora_rank: int,
        dtype: torch.dtype,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        index_head_dim: int,
        enable_memory_saver: bool,
        kv_cache_dim: int,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        index_kpool: int = 1,
        index_kpool_compress: bool = False,
        tail_extra_slots: int = 0,
        max_running_requests: Optional[int] = None,
        skip_topk_layers: Optional[list[bool]] = None,
        host_to_device_ratio: int = 2,
        kv_scale_ue8m0: bool = False,
        fp8_cast_on_write: bool = False,
        use_fp4_indexer: bool = False,
    ):
        # The parent constructors create the buffers: paged residency maps them
        # into address ranges whose sizes follow from the index-key reservation.
        self._hs_el = None
        self._hs_ratio = host_to_device_ratio
        self._hs_va = None
        # Whether a PD prefill can write the pool's device rows and index keys.
        self.hs_peer_writable = False
        # The host pool's tokens over the device pool's: the logical ratio unless
        # exclusive placement names a smaller host pool.
        self._hs_host_ratio = host_to_device_ratio
        # SGLANG_HISPARSE_PAGED_WLOC_ONCE: [the forward's loc tensor, its version, the map, its
        # version, capture state, last layer id, the translated slots]; [translations, reuses].
        self._hs_wloc_once = bool(envs.SGLANG_HISPARSE_PAGED_WLOC_ONCE.get())
        self._hs_wloc_memo = None
        self._hs_wloc_stats = [0, 0]
        if envs.SGLANG_HISPARSE_PAGED.get():
            index_buf_size = int(size * host_to_device_ratio) // page_size * page_size
            host_tokens = (
                envs.SGLANG_HISPARSE_PAGED_HOST_TOKENS.get()
                if envs.SGLANG_HISPARSE_PAGED_EXCLUSIVE.get()
                else 0
            )
            if host_tokens:
                if (
                    host_tokens < 0
                    or host_tokens % page_size
                    or host_tokens > index_buf_size
                ):
                    raise ValueError(
                        "SGLANG_HISPARSE_PAGED_HOST_TOKENS must be a multiple of the "
                        f"page size ({page_size}) and at most the logical pool "
                        f"({index_buf_size} tokens), got {host_tokens}."
                    )
                # + 0.5: int(size * ratio) gives host_tokens exactly.
                self._hs_host_ratio = (host_tokens + 0.5) / size
            skips = skip_topk_layers if skip_topk_layers is not None else []
            self._hs_el = dict(
                size=size,
                # IndexKeyCache's page count for index_buf_size.
                ik_pages=(index_buf_size + page_size + 1) // page_size,
                n_ik=layer_num - sum(skips),
                ik_page_bytes=page_size
                // index_kpool
                * self.index_bytes_per_token_for(index_head_dim, use_fp4_indexer),
                headroom=envs.SGLANG_HISPARSE_PAGED_INDEX_K_HEADROOM_PAGES.get(),
            )
        super().__init__(
            size=size,
            page_size=page_size,
            kv_lora_rank=kv_lora_rank,
            dtype=dtype,
            qk_rope_head_dim=qk_rope_head_dim,
            layer_num=layer_num,
            device=device,
            index_head_dim=index_head_dim,
            enable_memory_saver=enable_memory_saver,
            kv_cache_dim=kv_cache_dim,
            start_layer=start_layer,
            end_layer=end_layer,
            index_kpool=index_kpool,
            index_kpool_compress=index_kpool_compress,
            tail_extra_slots=tail_extra_slots,
            max_running_requests=max_running_requests,
            skip_topk_layers=skip_topk_layers,
            host_to_device_ratio=host_to_device_ratio,
            kv_scale_ue8m0=kv_scale_ue8m0,
            fp8_cast_on_write=fp8_cast_on_write,
            use_fp4_indexer=use_fp4_indexer,
        )

    @staticmethod
    def _index_buf_size(size: int, page_size: int, host_to_device_ratio) -> int:
        # page-aligned integer for a fractional ratio (= the allocator's logical size)
        return int(size * host_to_device_ratio) // page_size * page_size

    # ---- elastic range ------------------------------------------------------------------------------------------------
    def _create_buffers(self):
        el = self._hs_el
        if el is None:
            return super()._create_buffers()
        from sglang.srt.mem_cache.hisparse_elastic import ElasticFamily

        row = self.kv_cache_dim * torch._utils._element_size(self.store_dtype)
        E = el["n_ik"] * el["ik_pages"] * el["ik_page_bytes"]
        band_max = E // (self.layer_num * row) // self.page_size * self.page_size
        self.hs_peer_writable = self._nvlink_transfer_pool()
        if self.hs_peer_writable:
            # The transport imports one allocation per registered range, once:
            # no rows that are mapped and unmapped at run time.
            band_max = 0
        rows_max = self.size + band_max + self.page_size
        # The host pool's rows follow in the same range: MLATokenToKVPoolHost.size
        # for device_capacity_tokens=self.size (pool_host/base.py).
        host_rows = (
            int(self.size * self._hs_host_ratio) // self.page_size + 1
        ) * self.page_size
        fam = ElasticFamily(
            self.device,
            self.layer_num,
            rows_max * row,
            (self.size + self.page_size) * row,
            "kv",
            host_rows=host_rows,
            item=row,
            page=self.page_size,
            peer_writable=self.hs_peer_writable,
        )
        self._hs_va = fam
        el.update(
            row=row,
            E=E,
            band_max=band_max,
            k_min=self.size,
            k_max=self.size + band_max,
            kv=fam,
            # Ranges mapped once at start: no band, every index key backed.
            pinned=self.hs_peer_writable,
        )
        self.kv_buffer = [
            fam.view(l, rows_max * row)
            .view(self.store_dtype)
            .view(rows_max, 1, self.kv_cache_dim)
            for l in range(self.layer_num)
        ]
        for b in self.kv_buffer:  # the static pool's torch.zeros
            b[: self.size + self.page_size].zero_()
        logger.info(
            "HiSparse elastic: device pool %d slots static + band up to %d slots (%.1f GiB of index-K reservation "
            "to lend), %d layers x %d B rows",
            self.size,
            band_max,
            E / 2**30,
            self.layer_num,
            row,
        )

    def _create_index_key_cache(self):
        el = self._hs_el
        if el is None:
            return super()._create_index_key_cache()
        from sglang.srt.mem_cache.hisparse_elastic import ElasticFamily

        pages, page_bytes = el["ik_pages"], el["ik_page_bytes"]
        ik_layers = [i for i in range(self.layer_num) if not self.skip_topk_layers[i]]
        fam = ElasticFamily(
            self.device,
            len(ik_layers),
            pages * page_bytes,
            pages * page_bytes if el["pinned"] else 0,
            "ik",
            peer_writable=el["pinned"],
        )
        # Graph capture writes dummy keys into the first pages.
        fam.grow_to((el["headroom"] + 2) * page_bytes)
        el.update(ik=fam, ik_layers=ik_layers)
        return _MappedIndexKeyCache(self, self.index_buf_size, fam)

    def _nvlink_transfer_pool(self) -> bool:
        """Whether this worker's pools are NVLink transfer targets (a PD worker
        started with SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK)."""
        if not self.enable_custom_mem_pool:
            return False
        from sglang.srt.disaggregation.mooncake.utils import (
            check_mooncake_custom_mem_pool_enabled,
        )

        _, pool_type = check_mooncake_custom_mem_pool_enabled()
        return pool_type == "NVLINK"

    # ---- paged residency: the host pool and attention's index space in the KV family's range ---------------------------
    def hs_host_region(
        self, host_rows: int, dtype: torch.dtype, dim: int
    ) -> torch.Tensor:
        """The host pool's buffer (layer_first [layers, host_rows, 1, dim]); one slab per layer, so not contiguous."""
        assert self._hs_va is not None and host_rows == self._hs_va.host_rows, (
            host_rows,
            self._hs_va.host_rows,
        )
        return (
            self._hs_va.host_region()
            .view(dtype)
            .view(self.layer_num, host_rows, 1, dim)
        )

    def get_key_buffer(self, layer_id: int):
        if self._hs_va is None:
            return super().get_key_buffer(layer_id)
        view = self._hs_va.unified_view(layer_id - self.start_layer).view(
            self.store_dtype
        )
        view = view.view(-1, 1, self.kv_cache_dim)
        return view.view(self.dtype) if self.store_dtype != self.dtype else view

    def hs_write_slots(self, loc: torch.Tensor, layer_id: int) -> torch.Tensor:
        """The device slots a layer writes a forward's new rows to.

        Off (default): translated at every layer. SGLANG_HISPARSE_PAGED_WLOC_ONCE: translated by the
        first layer that writes in a forward and reused by the layers after it. A forward is the same
        `loc` tensor object (a forward's `out_cache_loc`), unchanged in place, with the map unchanged in
        place, the same capture state, and layer ids that only grow; anything else translates again.
        The map's entries for a forward's write locations are set before its launch and do not change
        while it runs, so the reused table is the one every layer would compute."""
        if not (
            getattr(self, "_hs_wloc_once", False) and loc.is_cuda and loc.ndim == 1
        ):
            return self.translate_loc_to_hisparse_device(loc)
        mapping = self.full_to_hisparse_device_index_mapping
        capturing = torch.cuda.is_current_stream_capturing()
        memo = self._hs_wloc_memo
        if (
            memo is not None
            and memo[0] is loc
            and memo[1] == loc._version
            and memo[2] is mapping
            and memo[3] == mapping._version
            and memo[4] == capturing
            and layer_id > memo[5]
        ):
            memo[5] = layer_id
            self._hs_wloc_stats[1] += 1
            return memo[6]
        out = self.translate_loc_to_hisparse_device(loc)
        self._hs_wloc_memo = [
            loc,
            loc._version,
            mapping,
            mapping._version,
            capturing,
            layer_id,
            out,
        ]
        self._hs_wloc_stats[0] += 1
        return out

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        loc = self.hs_write_slots(
            loc, layer_id_override if layer_id_override is not None else layer.layer_id
        )
        # Past the parent's own write, which would translate the slots again.
        super(HiSparseDSATokenToKVPool, self).set_mla_kv_buffer(
            layer,
            loc,
            cache_k_nope,
            cache_k_rope,
            layer_id_override=layer_id_override,
        )
