"""Zero-copy PyTorch tensor bindings backed by CUDA Driver VMM (PROT_READ / PROT_NONE + Guard Pages)."""

from typing import Optional, Sequence, Tuple
import torch

from kernelguard import _kernelguard_cpp as _cpp

_TORCH_TO_DLPACK = {
    torch.float32: (2, 32),
    torch.float64: (2, 64),
    torch.float16: (2, 16),
    torch.bfloat16: (4, 16),
    torch.int8: (0, 8),
    torch.int16: (0, 16),
    torch.int32: (0, 32),
    torch.int64: (0, 64),
    torch.uint8: (1, 8),
}

_TORCH_DTYPE_BYTES = {dt: bits // 8 for dt, (_, bits) in _TORCH_TO_DLPACK.items()}


class _DLPackAdapter:
    def __init__(self, data_ptr: int, shape: Sequence[int], dtype: torch.dtype, device_id: int):
        self._data_ptr = int(data_ptr)
        self._shape = [int(x) for x in shape]
        self._dtype = dtype
        self._device_id = int(device_id)

    def __dlpack__(self, stream=None):
        code, bits = _TORCH_TO_DLPACK[self._dtype]
        return _cpp.make_cuda_dlpack_capsule(
            self._data_ptr, self._shape, code, bits, self._device_id
        )

    def __dlpack_device__(self):
        return (2, self._device_id)  # kDLCUDA = 2


_FAST_FROM_DLPACK = getattr(getattr(torch, "_C", None), "_from_dlpack", None)


class VmmTensor:
    """Zero-copy PyTorch CUDA tensor backed by a VMM-protected region with 2MB guard pages."""

    __slots__ = ("_arena", "alloc", "shape", "dtype", "_tensor")

    def __init__(
        self,
        arena: "VmmSandboxArena",
        alloc,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
    ):
        self._arena = arena
        self.alloc = alloc
        self.shape = tuple(int(x) for x in shape)
        self.dtype = dtype
        dt_info = _TORCH_TO_DLPACK.get(dtype)
        if _FAST_FROM_DLPACK is not None and dt_info is not None:
            code, bits = dt_info
            cap = _cpp.make_cuda_dlpack_capsule(
                alloc.data_ptr, self.shape, code, bits, arena.device_id
            )
            self._tensor = _FAST_FROM_DLPACK(cap)
        else:
            self._tensor = torch.from_dlpack(
                _DLPackAdapter(alloc.data_ptr, self.shape, dtype, arena.device_id)
            )
        assert self._tensor.data_ptr() == alloc.data_ptr, "DLPack view must be zero-copy!"

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    @property
    def data_ptr(self) -> int:
        return int(self.alloc.data_ptr)

    @property
    def alloc_id(self) -> int:
        return int(self.alloc.id)

    @property
    def nbytes(self) -> int:
        return int(self.alloc.requested_bytes)

    def set_read_only(self):
        self._arena.cpp_arena.set_permissions(self.alloc.id, _cpp.KG_PERM_READ)

    def set_read_write(self):
        self._arena.cpp_arena.set_permissions(self.alloc.id, _cpp.KG_PERM_RW)

    def set_no_access(self):
        self._arena.cpp_arena.set_permissions(self.alloc.id, _cpp.KG_PERM_NONE)

    def free(self):
        self._arena.cpp_arena.free_allocation(self.alloc.id)


if hasattr(_cpp, "register_vmm_tensor_type"):
    _cpp.register_vmm_tensor_type(VmmTensor)


class VmmSandboxArena:
    """Manages CUDA VMM allocations, physical handle cache, and KernelGuardCtx ring buffer."""

    def __init__(
        self,
        device_id: int = 0,
        enable_handle_caching: bool = True,
        prewarm_granules: int = 16,
        enable_slab_suballoc: bool = False,
        slab_threshold_bytes: int = 256 * 1024,
    ):
        self.device_id = int(device_id)
        # Ensure PyTorch initializes primary CUDA context on this device first
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device_id)
            torch.cuda.init()
        self.cpp_arena = _cpp.VmmArena(self.device_id, enable_handle_caching)
        self.cpp_arena.init()
        if enable_slab_suballoc:
            self.cpp_arena.set_slab_suballoc(True, int(slab_threshold_bytes))
        if prewarm_granules > 0:
            self.cpp_arena.prewarm_pool(prewarm_granules)

    def empty(
        self,
        shape: Sequence[int],
        dtype: torch.dtype = torch.float32,
        perms: int = _cpp.KG_PERM_RW,
        name: str = "",
        is_ref_ground_truth: bool = False,
    ) -> VmmTensor:
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_bytes = _TORCH_DTYPE_BYTES.get(dtype)
        if elem_bytes is None:
            elem_bytes = torch.empty((), dtype=dtype).element_size()
        nbytes = max(numel * elem_bytes, elem_bytes)
        alloc = self.cpp_arena.allocate(nbytes, perms, name, is_ref_ground_truth)
        return VmmTensor(self, alloc, tuple(shape), dtype)

    def from_tensor(
        self,
        src: torch.Tensor,
        perms: int = _cpp.KG_PERM_READ,
        name: str = "",
        is_ref_ground_truth: bool = False,
    ) -> VmmTensor:
        """Clone an existing PyTorch tensor into a guarded VMM arena region with target permissions."""
        src_contig = src.detach().contiguous()
        if not src_contig.is_cuda:
            src_contig = src_contig.to(device=f"cuda:{self.device_id}")
        numel = int(src_contig.numel())
        elem_bytes = int(src_contig.element_size())
        nbytes = max(numel * elem_bytes, elem_bytes)
        if numel > 0 and hasattr(self.cpp_arena, "allocate_copy_dtod"):
            alloc = self.cpp_arena.allocate_copy_dtod(
                int(src_contig.data_ptr()),
                nbytes,
                int(perms),
                name,
                bool(is_ref_ground_truth),
            )
            return VmmTensor(self, alloc, tuple(src_contig.shape), src_contig.dtype)
        vt = self.empty(
            src_contig.shape,
            dtype=src_contig.dtype,
            perms=_cpp.KG_PERM_RW,
            name=name,
            is_ref_ground_truth=is_ref_ground_truth,
        )
        if numel > 0:
            self.cpp_arena.copy_dtod(vt.data_ptr, src_contig.data_ptr(), vt.nbytes, 0)
            torch.cuda.synchronize(self.device_id)
        if perms != _cpp.KG_PERM_RW:
            self.cpp_arena.set_permissions(vt.alloc_id, perms)
        return vt

    def zeros(
        self,
        shape: Sequence[int],
        dtype: torch.dtype = torch.float32,
        perms: int = _cpp.KG_PERM_RW,
        name: str = "",
    ) -> VmmTensor:
        vt = self.empty(shape, dtype=dtype, perms=_cpp.KG_PERM_RW, name=name)
        self.cpp_arena.memset_zero(vt.data_ptr, vt.nbytes, 0)
        if perms != _cpp.KG_PERM_RW:
            self.cpp_arena.set_permissions(vt.alloc_id, perms)
        return vt

    def lock_ref_regions(self):
        self.cpp_arena.lock_ref_regions_for_launch()

    def unlock_ref_regions(self):
        self.cpp_arena.unlock_ref_regions_after_launch()

    def unmap_drained_ro_rw_aliases(self) -> int:
        if hasattr(self.cpp_arena, "unmap_drained_ro_rw_aliases"):
            return int(self.cpp_arena.unmap_drained_ro_rw_aliases())
        return 0

    def active_ro_rw_alias_count(self) -> int:
        if hasattr(self.cpp_arena, "active_ro_rw_alias_count"):
            return int(self.cpp_arena.active_ro_rw_alias_count())
        return 0

    def free_all(self):
        self.cpp_arena.free_all_allocations()

    def stats(self) -> dict:
        s = self.cpp_arena.stats()
        return {
            "granularity_bytes": s.granularity,
            "active_allocations": s.active_allocations,
            "active_slab_chunks": s.active_slab_chunks,
            "active_ro_rw_aliases": int(getattr(s, "active_ro_rw_aliases", 0)),
            "slab_suballocations": s.slab_suballocations,
            "cached_handles": s.cached_handles,
            "total_physical_mb": round(s.total_physical_bytes / (1024 * 1024), 2),
            "handle_cache_hits": s.handle_cache_hits,
            "handle_cache_misses": s.handle_cache_misses,
            "last_alloc_us": round(s.last_alloc_us, 2),
            "last_protect_us": round(s.last_protect_us, 2),
        }
