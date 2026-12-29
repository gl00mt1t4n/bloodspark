// Formal Quint state-machine model of BloodSpark's StoragePool
// Mirrors: src/core/storage.blood (StoragePool, StorageId, StorageMark,
//          pool_alloc_f32, pool_alloc_f64, pool_mark, pool_reset, resolve_meta)
module storage_pool {
  type DType = F32 | F64

  type StorageMeta = {
    dtype: DType,
    base: int,
    len: int,
    gen: int,
  }

  type StorageId = {
    index: int,
    gen: int,
  }

  // NOTE: Fixed in src/core/storage.blood — StorageMark now carries `epoch`
  // (anchored to `entries[entries_used - 1].gen`, or 0 when empty) and
  // `pool_reset` / `pool_reset_checked` reject stale-epoch marks.
  // This model retains the pre-fix mark shape for `step_stale_mark` to document
  // the counterexample that motivated the fix.
  type StorageMark = {
    entries_used: int,
    f32_used: int,
    f64_used: int,
  }

  // Ghost metadata tracked by the model for each issued handle.
  type IssuedHandle = {
    id: StorageId,
    dtype: DType,
    base: int,
    len: int,
    created_epoch: int,
  }

  // Ghost metadata tracked by the model for each saved mark.
  type SavedMark = {
    mark: StorageMark,
    saved_epoch: int,
    live: bool,
  }

  // Pool state
  var entries: List[StorageMeta]
  var entries_used: int
  var f32_used: int
  var f64_used: int
  var f32_len: int
  var f64_len: int
  var epoch: int

  // Ghost verification state
  var active_handles: Set[IssuedHandle]
  var stale_handles: Set[IssuedHandle]
  var saved_marks: Set[SavedMark]
  var stale_resolve_succeeded: bool
  var stale_mark_applied: bool

  pure val ALLOC_SIZES: Set[int] = Set(1, 2, 4, 8)
  pure val MAX_ENTRIES: int = 8

  pure def max_int(a: int, b: int): int = if (a >= b) a else b

  // Mirrors `resolve_meta` in src/core/storage.blood
  pure def can_resolve(
    es: List[StorageMeta],
    e_used: int,
    id: StorageId
  ): bool = {
    id.index >= 0 and id.index < e_used and es[id.index].gen == id.gen
  }

  action init = all {
    entries' = List(),
    entries_used' = 0,
    f32_used' = 0,
    f64_used' = 0,
    f32_len' = 0,
    f64_len' = 0,
    epoch' = 1,
    active_handles' = Set(),
    stale_handles' = Set(),
    saved_marks' = Set(),
    stale_resolve_succeeded' = false,
    stale_mark_applied' = false,
  }

  action alloc_f32 = {
    nondet n = oneOf(ALLOC_SIZES)
    val base = f32_used
    val end_pos = base + n
    val idx = entries_used
    val meta = { dtype: F32, base: base, len: n, gen: epoch }
    val new_entries =
      if (idx < entries.length()) entries.replaceAt(idx, meta)
      else entries.append(meta)
    val handle = {
      id: { index: idx, gen: epoch },
      dtype: F32,
      base: base,
      len: n,
      created_epoch: epoch,
    }
    all {
      entries_used < MAX_ENTRIES,
      entries' = new_entries,
      entries_used' = idx + 1,
      f32_used' = end_pos,
      f64_used' = f64_used,
      f32_len' = max_int(f32_len, end_pos),
      f64_len' = f64_len,
      epoch' = epoch,
      active_handles' = active_handles.union(Set(handle)),
      stale_handles' = stale_handles,
      saved_marks' = saved_marks,
      stale_resolve_succeeded' = stale_resolve_succeeded,
      stale_mark_applied' = stale_mark_applied,
    }
  }

  action alloc_f64 = {
    nondet n = oneOf(ALLOC_SIZES)
    val base = f64_used
    val end_pos = base + n
    val idx = entries_used
    val meta = { dtype: F64, base: base, len: n, gen: epoch }
    val new_entries =
      if (idx < entries.length()) entries.replaceAt(idx, meta)
      else entries.append(meta)
    val handle = {
      id: { index: idx, gen: epoch },
      dtype: F64,
      base: base,
      len: n,
      created_epoch: epoch,
    }
    all {
      entries_used < MAX_ENTRIES,
      entries' = new_entries,
      entries_used' = idx + 1,
      f32_used' = f32_used,
      f64_used' = end_pos,
      f32_len' = f32_len,
      f64_len' = max_int(f64_len, end_pos),
      epoch' = epoch,
      active_handles' = active_handles.union(Set(handle)),
      stale_handles' = stale_handles,
      saved_marks' = saved_marks,
      stale_resolve_succeeded' = stale_resolve_succeeded,
      stale_mark_applied' = stale_mark_applied,
    }
  }

  action mark = {
    val m = {
      mark: {
        entries_used: entries_used,
        f32_used: f32_used,
        f64_used: f64_used,
      },
      saved_epoch: epoch,
      live: true,
    }
    all {
      entries' = entries,
      entries_used' = entries_used,
      f32_used' = f32_used,
      f64_used' = f64_used,
      f32_len' = f32_len,
      f64_len' = f64_len,
      epoch' = epoch,
      active_handles' = active_handles,
      stale_handles' = stale_handles,
      saved_marks' = saved_marks.union(Set(m)),
      stale_resolve_succeeded' = stale_resolve_succeeded,
      stale_mark_applied' = stale_mark_applied,
    }
  }

  // Helper: apply `pool_reset` semantics for a chosen SavedMark `sm`.
  action apply_reset(sm: SavedMark): bool = {
    val m = sm.mark
    val guard_ok =
      m.entries_used <= entries_used and
      m.f32_used <= f32_used and
      m.f64_used <= f64_used
    val rewound =
      guard_ok and (
        m.entries_used < entries_used or
        m.f32_used < f32_used or
        m.f64_used < f64_used
      )
    val next_entries_used = if (guard_ok) m.entries_used else entries_used
    val next_f32_used = if (guard_ok) m.f32_used else f32_used
    val next_f64_used = if (guard_ok) m.f64_used else f64_used
    val next_epoch = if (rewound) epoch + 1 else epoch
    val invalidated =
      if (guard_ok) active_handles.filter(h => h.id.index >= next_entries_used)
      else Set()
    val kept = active_handles.exclude(invalidated)
    // Any saved mark taken above the rewind point is now logically stale.
    val next_marks =
      if (rewound)
        saved_marks.map(x =>
          if (x.mark.entries_used > next_entries_used or
              x.mark.f32_used > next_f32_used or
              x.mark.f64_used > next_f64_used)
            { ...x, live: false }
          else x
        )
      else saved_marks
    all {
      entries' = entries,
      entries_used' = next_entries_used,
      f32_used' = next_f32_used,
      f64_used' = next_f64_used,
      f32_len' = f32_len,
      f64_len' = f64_len,
      epoch' = next_epoch,
      active_handles' = kept,
      stale_handles' = stale_handles.union(invalidated),
      saved_marks' = next_marks,
      stale_resolve_succeeded' = stale_resolve_succeeded,
      stale_mark_applied' = (stale_mark_applied or (guard_ok and not(sm.live))),
    }
  }

  // Scoped reset: only uses marks that are still logically live (LIFO discipline).
  action reset_to_mark = {
    val live_marks = saved_marks.filter(sm => sm.live)
    all {
      live_marks.size() > 0,
      nondet sm = oneOf(live_marks)
      apply_reset(sm),
    }
  }

  // Unchecked reset: mirrors `pool_reset` accepting ANY previously saved StorageMark
  // (including stale marks from earlier epochs, since StorageMark has no epoch field).
  action reset_to_any_mark = {
    all {
      saved_marks.size() > 0,
      nondet sm = oneOf(saved_marks)
      apply_reset(sm),
    }
  }

  // Resolve any issued handle (active or stale) and check for ABA.
  action resolve = {
    val all_handles = active_handles.union(stale_handles)
    all {
      all_handles.size() > 0,
      nondet h = oneOf(all_handles)
      val resolved = can_resolve(entries, entries_used, h.id)
      val is_stale = stale_handles.contains(h)
      all {
        entries' = entries,
        entries_used' = entries_used,
        f32_used' = f32_used,
        f64_used' = f64_used,
        f32_len' = f32_len,
        f64_len' = f64_len,
        epoch' = epoch,
        active_handles' = active_handles,
        stale_handles' = stale_handles,
        saved_marks' = saved_marks,
        stale_resolve_succeeded' = (stale_resolve_succeeded or (is_stale and resolved)),
        stale_mark_applied' = stale_mark_applied,
      }
    }
  }

  // Normal scoped execution (valid LIFO marks).
  action step = any {
    alloc_f32,
    alloc_f64,
    mark,
    reset_to_mark,
    resolve,
  }

  // Adversarial execution allowing stale StorageMarks from earlier epochs.
  action step_stale_mark = any {
    alloc_f32,
    alloc_f64,
    mark,
    reset_to_any_mark,
    resolve,
  }

  // -------------------------------------------------------------------------
  // Invariants
  // -------------------------------------------------------------------------

  // 1. Cursor & slab capacity bounds
  val slabBoundsInv: bool = and {
    entries_used >= 0,
    entries_used <= entries.length(),
    f32_used >= 0,
    f32_used <= f32_len,
    f64_used >= 0,
    f64_used <= f64_len,
    epoch >= 1,
  }

  // 2. Live entries of the same dtype have contiguous, non-overlapping spans
  //    contained within [0, f32_used) / [0, f64_used).
  val nonOverlappingSpansInv: bool = {
    val live_idxs = 0.to(entries_used - 1)
    val spans_in_bounds = live_idxs.forall(i => {
      val m = entries[i]
      val limit = if (m.dtype == F32) f32_used else f64_used
      m.base >= 0 and m.len > 0 and m.base + m.len <= limit
    })
    val pairwise_disjoint = live_idxs.forall(i =>
      live_idxs.forall(j =>
        if (i < j and entries[i].dtype == entries[j].dtype)
          entries[i].base + entries[i].len <= entries[j].base
        else true
      )
    )
    spans_in_bounds and pairwise_disjoint
  }

  // 3. No stale handle from before a reset can resolve to recycled storage (no ABA).
  val noStaleHandleABAInv: bool = and {
    not(stale_resolve_succeeded),
    stale_handles.forall(h => not(can_resolve(entries, entries_used, h.id))),
  }

  // Combined core safety invariant (holds under scoped LIFO mark discipline).
  val allCoreInvariants: bool = and {
    slabBoundsInv,
    nonOverlappingSpansInv,
    noStaleHandleABAInv,
  }

  // Stale-mark safety property (violated under `step_stale_mark` because
  // `StorageMark` in src/core/storage.blood does not carry an `epoch` field).
  val noStaleMarkCorruptionInv: bool = and {
    not(stale_mark_applied),
    nonOverlappingSpansInv,
  }
}
