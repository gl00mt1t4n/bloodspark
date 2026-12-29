// Formal Quint state-machine model of BloodSpark's Wengert Tape
// Mirrors: src/autograd/tape.blood (Tape, Var, TapeNode,
//          tape_var, tape_push_unary, tape_push_binary, tape_reset, tape_backward_into)
module tape {
  type OpKind = Leaf | UnaryOp | BinaryOp

  type TapeNode = {
    op: OpKind,
    leaf_key: int,
    in0: int,
    has_in0: bool,
    in1: int,
    has_in1: bool,
  }

  // NOTE: Fixed in src/autograd/tape.blood — Tape, Var, and GradStore now carry
  // `epoch` (incremented on `tape_reset`), and `tape_backward_into`, `grad_has`,
  // and `grad_of` reject stale-epoch Vars.
  // This model retains the pre-fix `backward_seed_any` guard to document the
  // counterexample that motivated the fix.
  type IssuedVar = {
    node: int,
    requires_grad: bool,
    created_epoch: int,
  }

  // Tape state
  var nodes: List[TapeNode]
  var used: int
  var leaf_nodes: List[int]
  var leaf_used: int

  // Ghost verification state
  var epoch: int
  var active_vars: Set[IssuedVar]
  var stale_vars: Set[IssuedVar]
  var stale_backward_seeded: bool

  pure val LEAF_KEYS: Set[int] = Set(0, 1, 2, 3)
  pure val MAX_NODES: int = 10

  // Mirrors `tape_find_leaf` scan over `leaf_nodes[0..leaf_used]`.
  pure def find_leaf_idx(
    ns: List[TapeNode],
    l_nodes: List[int],
    l_used: int,
    key: int
  ): int = {
    0.to(l_used - 1).fold(-1, (acc, li) =>
      if (acc >= 0) acc
      else if (ns[l_nodes[li]].leaf_key == key) l_nodes[li]
      else -1
    )
  }

  action init = all {
    nodes' = List(),
    used' = 0,
    leaf_nodes' = List(),
    leaf_used' = 0,
    epoch' = 1,
    active_vars' = Set(),
    stale_vars' = Set(),
    stale_backward_seeded' = false,
  }

  // Mirrors `tape_var(mut tape, t, true)` with leaf deduplication.
  action record_leaf = {
    nondet key = oneOf(LEAF_KEYS)
    val existing = find_leaf_idx(nodes, leaf_nodes, leaf_used, key)
    if (existing >= 0) {
      val v = { node: existing, requires_grad: true, created_epoch: epoch }
      all {
        nodes' = nodes,
        used' = used,
        leaf_nodes' = leaf_nodes,
        leaf_used' = leaf_used,
        epoch' = epoch,
        active_vars' = active_vars.union(Set(v)),
        stale_vars' = stale_vars,
        stale_backward_seeded' = stale_backward_seeded,
      }
    } else {
      val idx = used
      val node = {
        op: Leaf,
        leaf_key: key,
        in0: 0,
        has_in0: false,
        in1: 0,
        has_in1: false,
      }
      val new_nodes =
        if (idx < nodes.length()) nodes.replaceAt(idx, node)
        else nodes.append(node)
      val new_leaf_nodes =
        if (leaf_used < leaf_nodes.length()) leaf_nodes.replaceAt(leaf_used, idx)
        else leaf_nodes.append(idx)
      val v = { node: idx, requires_grad: true, created_epoch: epoch }
      all {
        used < MAX_NODES,
        nodes' = new_nodes,
        used' = idx + 1,
        leaf_nodes' = new_leaf_nodes,
        leaf_used' = leaf_used + 1,
        epoch' = epoch,
        active_vars' = active_vars.union(Set(v)),
        stale_vars' = stale_vars,
        stale_backward_seeded' = stale_backward_seeded,
      }
    }
  }

  // Mirrors `tape_push_binary` on two live Vars from the current tape epoch.
  action record_op = {
    all {
      used < MAX_NODES,
      active_vars.size() > 0,
      nondet a = oneOf(active_vars)
      nondet b = oneOf(active_vars)
      val idx = used
      val node = {
        op: BinaryOp,
        leaf_key: -1,
        in0: a.node,
        has_in0: true,
        in1: b.node,
        has_in1: true,
      }
      val new_nodes =
        if (idx < nodes.length()) nodes.replaceAt(idx, node)
        else nodes.append(node)
      val v = { node: idx, requires_grad: true, created_epoch: epoch }
      all {
        nodes' = new_nodes,
        used' = idx + 1,
        leaf_nodes' = leaf_nodes,
        leaf_used' = leaf_used,
        epoch' = epoch,
        active_vars' = active_vars.union(Set(v)),
        stale_vars' = stale_vars,
        stale_backward_seeded' = stale_backward_seeded,
      }
    }
  }

  // Mirrors `tape_reset(mut tape)`: resets `used` and `leaf_used` to 0.
  action tape_reset = all {
    used > 0,
    nodes' = nodes,
    used' = 0,
    leaf_nodes' = leaf_nodes,
    leaf_used' = 0,
    epoch' = epoch + 1,
    active_vars' = Set(),
    stale_vars' = stale_vars.union(active_vars),
    stale_backward_seeded' = stale_backward_seeded,
  }

  // Scoped backward_seed: seeds only with a live Var from the current epoch.
  action backward_seed = {
    all {
      active_vars.size() > 0,
      nondet v = oneOf(active_vars)
      val passes_guard = v.requires_grad and v.node >= 0 and v.node < used
      all {
        passes_guard,
        nodes' = nodes,
        used' = used,
        leaf_nodes' = leaf_nodes,
        leaf_used' = leaf_used,
        epoch' = epoch,
        active_vars' = active_vars,
        stale_vars' = stale_vars,
        stale_backward_seeded' = stale_backward_seeded,
      }
    }
  }

  // Unchecked backward_seed: mirrors `tape_backward_into`'s actual guard
  // (`if loss.node >= tape.used { fail InvalidNodeId }`) on ANY previously issued Var.
  action backward_seed_any = {
    val all_vars = active_vars.union(stale_vars)
    all {
      all_vars.size() > 0,
      nondet v = oneOf(all_vars)
      val passes_guard = v.requires_grad and v.node >= 0 and v.node < used
      val is_stale = v.created_epoch != epoch
      all {
        nodes' = nodes,
        used' = used,
        leaf_nodes' = leaf_nodes,
        leaf_used' = leaf_used,
        epoch' = epoch,
        active_vars' = active_vars,
        stale_vars' = stale_vars,
        stale_backward_seeded' = (stale_backward_seeded or (passes_guard and is_stale)),
      }
    }
  }

  // Normal scoped execution (current-epoch Vars only).
  action step = any {
    record_leaf,
    record_op,
    tape_reset,
    backward_seed,
  }

  // Adversarial execution allowing stale Vars from before `tape_reset`.
  action step_stale_var = any {
    record_leaf,
    record_op,
    tape_reset,
    backward_seed_any,
  }

  // -------------------------------------------------------------------------
  // Invariants
  // -------------------------------------------------------------------------

  // 1. Topological order: every op node k references strictly earlier nodes.
  val topoOrderInv: bool = {
    0.to(used - 1).forall(k => {
      val n = nodes[k]
      val ok0 = if (n.has_in0) (n.in0 >= 0 and n.in0 < k) else true
      val ok1 = if (n.has_in1) (n.in1 >= 0 and n.in1 < k) else true
      ok0 and ok1
    })
  }

  // 2. Unique leaf keys: all live leaf nodes have distinct keys, and
  //    `leaf_nodes[0..leaf_used]` points to valid `.Leaf` entries.
  val uniqueLeafKeysInv: bool = {
    val leaf_idxs = 0.to(leaf_used - 1)
    val bounds_ok = leaf_used >= 0 and leaf_used <= used and used <= nodes.length()
    val valid_refs = leaf_idxs.forall(li => {
      val nid = leaf_nodes[li]
      nid >= 0 and nid < used and nodes[nid].op == Leaf
    })
    val distinct_keys = leaf_idxs.forall(i =>
      leaf_idxs.forall(j =>
        if (i < j) nodes[leaf_nodes[i]].leaf_key != nodes[leaf_nodes[j]].leaf_key
        else true
      )
    )
    bounds_ok and valid_refs and distinct_keys
  }

  // Combined core structural invariant.
  val allCoreInvariants: bool = and {
    topoOrderInv,
    uniqueLeafKeysInv,
  }

  // Stale-Var ABA property (violated under `step_stale_var` because `Var`
  // in src/autograd/tape.blood has no `gen`/`epoch` field).
  val noStaleVarABAInv: bool = not(stale_backward_seeded)
}
