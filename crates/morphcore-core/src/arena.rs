//! Generational handle arena and zero-allocation per-frame bump allocator.

use bytemuck::{Pod, Zeroable};
use core::cell::Cell;
use core::marker::PhantomData;
use core::mem::{align_of, size_of};
use core::ptr::NonNull;
use core::slice;

/// 64-bit generational node identifier (`32-bit generation | 32-bit index`).
///
/// Generation `0` is reserved for [`NodeId::INVALID`], so valid handles always
/// carry a non-zero generation and never collide with `0` (`NULL` in C-ABI).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
pub struct NodeId(pub u64);

impl Default for NodeId {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl NodeId {
    /// Sentinel value representing a null or invalid node handle.
    pub const INVALID: Self = Self(0);

    /// Packs a 32-bit slot index and 32-bit generation into a `NodeId`.
    #[inline]
    pub const fn from_parts(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (index as u64))
    }

    /// Reconstructs a `NodeId` from its raw 64-bit representation.
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw 64-bit representation.
    #[inline]
    pub const fn to_raw(self) -> u64 {
        self.0
    }

    /// Extracts the 32-bit slot index.
    #[inline]
    pub const fn index(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }

    /// Extracts the 32-bit generation counter.
    #[inline]
    pub const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Returns `true` if this handle is syntactically valid (non-zero generation
    /// and non-sentinel index).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0 && self.generation() != 0 && self.index() != u32::MAX
    }
}

#[derive(Debug, Clone)]
enum SlotEntry<T> {
    Occupied(T),
    Vacant { next_free: u32 },
}

#[derive(Debug, Clone)]
struct PoolSlot<T> {
    generation: u32,
    entry: SlotEntry<T>,
}

/// Increments a generation counter, wrapping `u32::MAX` to `1` so `0` remains
/// exclusively reserved for [`NodeId::INVALID`].
#[inline]
const fn next_generation(gen_val: u32) -> u32 {
    let next = gen_val.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

/// O(1) generational object pool with an intrusive freelist.
///
/// Reuses freed slots without ABA aliasing bugs and avoids heap allocations
/// during steady-state `alloc`/`free` cycles once capacity is reserved.
#[derive(Debug, Clone)]
pub struct GenerationalPool<T> {
    slots: Vec<PoolSlot<T>>,
    free_head: u32,
    len: usize,
}

impl<T> Default for GenerationalPool<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> GenerationalPool<T> {
    const EMPTY_LIST: u32 = u32::MAX;

    /// Creates an empty pool with no pre-allocated capacity.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: Self::EMPTY_LIST,
            len: 0,
        }
    }

    /// Creates an empty pool with pre-allocated slot storage for `capacity` items.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_head: Self::EMPTY_LIST,
            len: 0,
        }
    }

    /// Reserves capacity for at least `additional` more elements without reallocating.
    pub fn reserve(&mut self, additional: usize) {
        let free_slots = self.slots.len().saturating_sub(self.len);
        if additional > free_slots {
            self.slots.reserve(additional - free_slots);
        }
    }

    /// Returns the number of currently live items in the pool.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the pool contains no live items.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of slots currently allocated before a resize is needed.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Allocates a slot in O(1) time, storing `value` and returning its generational [`NodeId`].
    pub fn alloc(&mut self, value: T) -> NodeId {
        if self.free_head != Self::EMPTY_LIST {
            let idx = self.free_head;
            let slot = &mut self.slots[idx as usize];
            let next_free = match slot.entry {
                SlotEntry::Vacant { next_free } => next_free,
                SlotEntry::Occupied(_) => unreachable!("corrupt freelist entry"),
            };
            self.free_head = next_free;
            slot.entry = SlotEntry::Occupied(value);
            self.len += 1;
            NodeId::from_parts(idx, slot.generation)
        } else {
            let idx_usize = self.slots.len();
            assert!(
                idx_usize < (u32::MAX as usize),
                "GenerationalPool slot capacity exhausted"
            );
            let idx = idx_usize as u32;
            let generation = 1;
            self.slots.push(PoolSlot {
                generation,
                entry: SlotEntry::Occupied(value),
            });
            self.len += 1;
            NodeId::from_parts(idx, generation)
        }
    }

    /// Frees the item identified by `id` in O(1) time and bumps its slot generation.
    ///
    /// Returns `None` if `id` is invalid, already freed, or stale (ABA mismatch).
    pub fn free(&mut self, id: NodeId) -> Option<T> {
        if !id.is_valid() {
            return None;
        }
        let idx = id.index();
        let slot = self.slots.get_mut(idx as usize)?;
        if slot.generation != id.generation() {
            return None;
        }
        if !matches!(slot.entry, SlotEntry::Occupied(_)) {
            return None;
        }

        let old_entry = core::mem::replace(
            &mut slot.entry,
            SlotEntry::Vacant {
                next_free: self.free_head,
            },
        );
        slot.generation = next_generation(slot.generation);
        self.free_head = idx;
        self.len -= 1;

        match old_entry {
            SlotEntry::Occupied(v) => Some(v),
            SlotEntry::Vacant { .. } => unreachable!(),
        }
    }

    /// Returns a shared reference to the live item for `id`, or `None` if stale/invalid.
    #[inline]
    pub fn get(&self, id: NodeId) -> Option<&T> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get(id.index() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }
        match &slot.entry {
            SlotEntry::Occupied(v) => Some(v),
            SlotEntry::Vacant { .. } => None,
        }
    }

    /// Returns a mutable reference to the live item for `id`, or `None` if stale/invalid.
    #[inline]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut T> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(id.index() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }
        match &mut slot.entry {
            SlotEntry::Occupied(v) => Some(v),
            SlotEntry::Vacant { .. } => None,
        }
    }

    /// Returns `true` if `id` currently resolves to a live item in the pool.
    #[inline]
    pub fn contains(&self, id: NodeId) -> bool {
        self.get(id).is_some()
    }

    /// Removes all live items, advancing every slot's generation so all prior
    /// [`NodeId`] handles become invalid, while retaining backing storage.
    pub fn clear(&mut self) {
        self.free_head = Self::EMPTY_LIST;
        for (idx, slot) in self.slots.iter_mut().enumerate().rev() {
            if matches!(slot.entry, SlotEntry::Occupied(_)) {
                slot.generation = next_generation(slot.generation);
            }
            slot.entry = SlotEntry::Vacant {
                next_free: self.free_head,
            };
            self.free_head = idx as u32;
        }
        self.len = 0;
    }

    /// Iterates over all `(NodeId, &T)` pairs currently live in the pool.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| match &slot.entry {
                SlotEntry::Occupied(v) => Some((NodeId::from_parts(idx as u32, slot.generation), v)),
                SlotEntry::Vacant { .. } => None,
            })
    }

    /// Iterates mutably over all `(NodeId, &mut T)` pairs currently live in the pool.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (NodeId, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(idx, slot)| match &mut slot.entry {
                SlotEntry::Occupied(v) => Some((NodeId::from_parts(idx as u32, slot.generation), v)),
                SlotEntry::Vacant { .. } => None,
            })
    }
}

/// Pre-allocated per-frame bump allocator slab.
///
/// Provides O(1) bump allocations (`alloc_slice`, `alloc`) and O(1) [`FrameArena::reset`]
/// with zero heap allocations after construction. Because `reset` requires `&mut self`,
/// Rust's borrow checker statically ensures no previously allocated slices outlive a reset.
pub struct FrameArena {
    ptr: NonNull<u8>,
    capacity: usize,
    offset: Cell<usize>,
    /// Marks `!Sync` while remaining `Send` when owned.
    _marker: PhantomData<Cell<u8>>,
}

// SAFETY: FrameArena uniquely owns its heap buffer and exposes no shared sync access.
unsafe impl Send for FrameArena {}

impl Drop for FrameArena {
    fn drop(&mut self) {
        if self.capacity > 0 {
            // SAFETY: `self.ptr` and `self.capacity` came from `Box<[u8]>` in `new`.
            unsafe {
                let raw_slice = core::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.capacity);
                drop(Box::from_raw(raw_slice));
            }
        }
    }
}

impl FrameArena {
    /// Allocates a fixed-capacity byte slab on the heap once.
    pub fn new(capacity_bytes: usize) -> Self {
        if capacity_bytes == 0 {
            return Self {
                ptr: NonNull::dangling(),
                capacity: 0,
                offset: Cell::new(0),
                _marker: PhantomData,
            };
        }

        let mut boxed = vec![0u8; capacity_bytes].into_boxed_slice();
        let ptr = NonNull::new(boxed.as_mut_ptr()).expect("boxed slice ptr must be non-null");
        core::mem::forget(boxed);

        Self {
            ptr,
            capacity: capacity_bytes,
            offset: Cell::new(0),
            _marker: PhantomData,
        }
    }

    /// Total capacity of the backing slab in bytes.
    #[inline]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    /// Number of bytes currently consumed since the last [`FrameArena::reset`].
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.get()
    }

    /// Remaining unallocated bytes in the slab.
    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.capacity.saturating_sub(self.offset.get())
    }

    /// Resets the bump cursor to zero in O(1) time without touching or freeing memory.
    #[inline]
    pub fn reset(&mut self) {
        *self.offset.get_mut() = 0;
    }

    #[inline]
    fn alloc_raw_aligned(&self, align: usize, byte_len: usize) -> Option<NonNull<u8>> {
        if byte_len == 0 {
            return Some(NonNull::dangling());
        }
        let align = align.max(1);
        let cur = self.offset.get();
        let cur_addr = (self.ptr.as_ptr() as usize).checked_add(cur)?;
        let misalign = cur_addr % align;
        let pad = if misalign == 0 { 0 } else { align - misalign };
        let start = cur.checked_add(pad)?;
        let end = start.checked_add(byte_len)?;
        if end > self.capacity {
            return None;
        }
        self.offset.set(end);
        // SAFETY: `start < end <= self.capacity`, within the single allocated slab.
        let out = unsafe { self.ptr.as_ptr().add(start) };
        NonNull::new(out)
    }

    /// Allocates a slice of `len` elements initialized to `T::default()`.
    ///
    /// Returns `None` if the slab lacks sufficient space. Performs zero heap allocations.
    pub fn alloc_slice<T: Copy + Default>(&self, len: usize) -> Option<&mut [T]> {
        self.alloc_slice_fill(len, T::default())
    }

    /// Allocates a slice of `len` elements initialized to `value`.
    pub fn alloc_slice_fill<T: Copy>(&self, len: usize, value: T) -> Option<&mut [T]> {
        if len == 0 || size_of::<T>() == 0 {
            // SAFETY: zero-length slice or ZST slice requires no backing bytes; `NonNull::dangling()` is aligned.
            return Some(unsafe { slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), len) });
        }

        let byte_len = size_of::<T>().checked_mul(len)?;
        let raw = self.alloc_raw_aligned(align_of::<T>(), byte_len)?;
        let typed_ptr = raw.as_ptr() as *mut T;
        for i in 0..len {
            // SAFETY: `typed_ptr` is aligned and points to `len` unaliased `T` slots inside the slab.
            unsafe {
                typed_ptr.add(i).write(value);
            }
        }
        // SAFETY: all `len` elements have been initialized and belong exclusively to this slice.
        Some(unsafe { slice::from_raw_parts_mut(typed_ptr, len) })
    }

    /// Allocates a zero-initialized slice of `len` elements.
    pub fn alloc_slice_zeroed<T: Zeroable>(&self, len: usize) -> Option<&mut [T]> {
        if len == 0 || size_of::<T>() == 0 {
            return Some(unsafe { slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), len) });
        }

        let byte_len = size_of::<T>().checked_mul(len)?;
        let raw = self.alloc_raw_aligned(align_of::<T>(), byte_len)?;
        // SAFETY: `raw` is aligned for `T`, covers `byte_len` valid slab bytes, and `T: Zeroable`.
        unsafe {
            core::ptr::write_bytes(raw.as_ptr(), 0, byte_len);
            Some(slice::from_raw_parts_mut(raw.as_ptr() as *mut T, len))
        }
    }

    /// Copies `src` into a newly bump-allocated slice inside the arena.
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> Option<&mut [T]> {
        let len = src.len();
        if len == 0 || size_of::<T>() == 0 {
            return Some(unsafe { slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), len) });
        }

        let byte_len = size_of::<T>().checked_mul(len)?;
        let raw = self.alloc_raw_aligned(align_of::<T>(), byte_len)?;
        let dst = raw.as_ptr() as *mut T;
        // SAFETY: `src` and `dst` are non-overlapping, properly aligned, and valid for `len` items.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst, len);
            Some(slice::from_raw_parts_mut(dst, len))
        }
    }

    /// Bump-allocates a single `Copy` value inside the arena.
    pub fn alloc<T: Copy>(&self, value: T) -> Option<&mut T> {
        let slice = self.alloc_slice_fill(1, value)?;
        Some(&mut slice[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_id_packing_and_invalid() {
        assert!(!NodeId::INVALID.is_valid());
        assert_eq!(NodeId::INVALID.to_raw(), 0);

        let id = NodeId::from_parts(42, 7);
        assert!(id.is_valid());
        assert_eq!(id.index(), 42);
        assert_eq!(id.generation(), 7);
        assert_eq!(NodeId::from_raw(id.to_raw()), id);

        let zero_gen = NodeId::from_parts(5, 0);
        assert!(!zero_gen.is_valid());

        let max_idx = NodeId::from_parts(u32::MAX, 1);
        assert!(!max_idx.is_valid());
    }

    #[test]
    fn pool_aba_safety_and_freelist_reuse() {
        let mut pool = GenerationalPool::with_capacity(4);
        let a = pool.alloc("alpha");
        let b = pool.alloc("beta");
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get(a), Some(&"alpha"));
        assert_eq!(pool.get(b), Some(&"beta"));

        // Free `a` and reallocate: slot index is reused, but generation advances.
        assert_eq!(pool.free(a), Some("alpha"));
        assert_eq!(pool.free(a), None); // double free rejected
        assert_eq!(pool.get(a), None); // stale read rejected

        let c = pool.alloc("gamma");
        assert_eq!(c.index(), a.index());
        assert_eq!(c.generation(), a.generation() + 1);
        assert_eq!(pool.get(a), None); // ABA safe: old handle still fails
        assert_eq!(pool.get(c), Some(&"gamma"));
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn pool_generation_wrap_skips_zero() {
        let mut pool = GenerationalPool::with_capacity(1);
        let first = pool.alloc(100u32);
        let idx = first.index() as usize;

        // Force generation to u32::MAX to test wrap-around safety.
        pool.slots[idx].generation = u32::MAX;
        let max_gen_id = NodeId::from_parts(first.index(), u32::MAX);
        assert_eq!(pool.free(max_gen_id), Some(100u32));

        // Next alloc at same slot must wrap to generation 1 (never 0 / INVALID).
        let wrapped = pool.alloc(200u32);
        assert!(wrapped.is_valid());
        assert_eq!(wrapped.index(), first.index());
        assert_eq!(wrapped.generation(), 1);
        assert_eq!(pool.get(max_gen_id), None);
        assert_eq!(pool.get(wrapped), Some(&200u32));
    }

    #[test]
    fn frame_arena_alignment_and_reset() {
        let mut arena = FrameArena::new(256);
        assert_eq!(arena.capacity_bytes(), 256);
        assert_eq!(arena.used_bytes(), 0);

        let byte = arena.alloc(0xABu8).unwrap();
        assert_eq!(*byte, 0xAB);

        #[repr(align(16))]
        #[derive(Clone, Copy, Default, PartialEq, Debug)]
        struct Aligned16([f32; 4]);

        let aligned = arena.alloc_slice::<Aligned16>(3).unwrap();
        assert_eq!((aligned.as_ptr() as usize) % 16, 0);
        aligned[2] = Aligned16([1.0, 2.0, 3.0, 4.0]);

        let copied = arena.alloc_slice_copy(&[10u32, 20, 30]).unwrap();
        assert_eq!(copied, &[10, 20, 30]);
        assert!(arena.used_bytes() > 0);

        // Exhaustion returns None without panic or allocation.
        assert!(arena.alloc_slice::<u64>(64).is_none());

        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.remaining_bytes(), 256);

        let reused = arena.alloc_slice_zeroed::<u32>(4).unwrap();
        assert_eq!(reused, &[0, 0, 0, 0]);
    }
}
