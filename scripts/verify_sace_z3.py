#!/usr/bin/env python3
"""Mechanized Z3 SMT & Exhaustive Bounded-Domain Verification of Core SACE & Rewriter Lemmas.

Scope note: This script mechanically verifies the mathematical and bit-vector soundness of
KernelGuard's core SACE algebraic lemmas, operational PTX guards, and adversarial counterexamples
in isolation (it is NOT an end-to-end formal verification of the full C++ analyzer).

Verified lemmas & counterexamples (16 Z3 SMT checks = 8 UNSAT soundness proofs + 8 SAT witnesses):
  1.  ProdND (UNSAT, Ints over u64 domain): Arbitrary 5-factor 64-bit flattened index < prod(F0..F4) under
      exact C++ `safe_mul_u64` no-overflow precondition (no artificial factor caps).
  2a. div_mul_num_reg (UNSAT, Ints over u32 domain): 0 <= (x / k) * k <= x < 2^32 (no wrap).
  2b. div_mul_num_reg (SAT, QF_BV 32): Signed negative-dividend truncation-toward-zero counterexample.
  3a. cdiv_param_index (UNSAT, Ints over u64 domain): Exact 64-bit ceiling-division bound N <= cdiv*B <= N+B-1 < 2^64.
  3b. cdiv_param_index (SAT, QF_BV 32): 32-bit unsigned overflow wrap counterexample.
  4.  KnownBits (UNSAT, BV32): Interval soundness [ones, ~zeros] and disjoint-OR == ADD equivalence.
  5a/5b. Sub-32-bit wraparound (SAT, BV16): add.s16 step-2 and shl.b16 wrap-to-zero witnesses.
  6a. Address-Space Form conflation (SAT, BV64): StateSpaceSpecific offset passed to generic op.
  6b. Operational `isspacep.shared` + `cvta.to.shared` guard (UNSAT, BV64): Models disjoint shared
      and global windows + exact emitted PTX guard (`isspacep` + overflow-safe bounds); proves NO
      arbitrary 64-bit pointer (global, OOB, or wrapping) can escape `[sh_base, sh_base + sh_limit)`.
  7a. CoalescedGroup non-dominating single-def in loop (SAT, BV32): Explicit 2-iteration loop CFG
      trace where a def between leader and member allows an OOB escape at member.
  7b. CoalescedGroup SSA-dominating single-def in loop (UNSAT, BV32): Explicit 2-iteration loop CFG
      transition proving that when the sole def sits in preheader or before leader in header,
      leader and member observe identical base/guard values on every iteration -> no OOB escape.
  8.  Stage-3 Chained Quotient Cancellation (UNSAT): 0 <= (num / C) / B < A for 0 <= num < A*B*C <= INT32_MAX.
  9a. SEC-C2 `mad` non-exact-offset addend bypass (SAT, BV64): Discarding unknown offset in `c`
      permits arbitrary 64-bit OOB write despite satisfied Linear1D precondition.
  9b. SEC-H1 CoalescedGroup int64 overflow escape (SAT, BV64): Unchecked `const_offset + w` wraps
      to `INT64_MIN`, hiding an OOB member behind leader's `[0, 4)` check.
  9c. SEC-H1 CoalescedGroup overflow-checked span soundness (UNSAT, BV64): Under C++ `safe_add_i64`
      and unsigned span `<= INT64_MAX`, every member access `[base+off_m, base+off_m+w_m)` lies
      strictly inside the leader-checked `[base+min_off, base+max_end)` window without wrapping.

Usage:
    python3 scripts/verify_sace_z3.py [--mode auto|z3|bounded|both]
"""

import argparse
import os
import sys
from pathlib import Path

# Auto-discover repo-local .z3_pkg if z3-solver is not installed in system site-packages
_REPO_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_Z3 = _REPO_ROOT / ".z3_pkg"
if _LOCAL_Z3.is_dir() and str(_LOCAL_Z3) not in sys.path:
    sys.path.append(str(_LOCAL_Z3))


def run_z3_proofs() -> bool:
    import z3  # type: ignore

    print(f"[verify_sace_z3] Running Z3 SMT proofs & counterexamples (Z3 {z3.get_version_string()})...")
    unsat_proofs = 0
    sat_witnesses = 0

    # 1. Generalized 5-factor ProdND over FULL arbitrary 64-bit unsigned domain [0, 2^64)
    #    under exact C++ `safe_mul_u64` partial-product < 2^64 preconditions (NO artificial <=4096 caps!).
    #    Proving every intermediate Horner step h0..h4 stays strictly in [0, 2^64) guarantees that
    #    64-bit unsigned GPU modular arithmetic cannot wrap and equals exact integer arithmetic.
    s1 = z3.Solver()
    U64_LIM = 1 << 64
    f0, f1, f2, f3, f4 = z3.Ints("f0 f1 f2 f3 f4")
    i0, i1, i2, i3, i4 = z3.Ints("i0 i1 i2 i3 i4")
    for f, i in ((f0, i0), (f1, i1), (f2, i2), (f3, i3), (f4, i4)):
        s1.add(f > 0, f < U64_LIM, 0 <= i, i < f)
    p01 = f0 * f1
    p012 = p01 * f2
    p0123 = p012 * f3
    bound5 = p0123 * f4
    # Exact C++ safe_mul_u64 no-overflow precondition on the 5-factor product
    s1.add(p01 < U64_LIM, p012 < U64_LIM, p0123 < U64_LIM, bound5 < U64_LIM)
    # Every Horner step (matching GPU 64-bit evaluation order)
    h1 = i4 * f3 + i3
    h2 = h1 * f2 + i2
    h3 = h2 * f1 + i1
    flat5 = h3 * f0 + i0
    # Prove: NO intermediate Horner step can reach >= 2^64 (zero 64-bit wrap!) AND 0 <= flat5 < bound5
    s1.add(z3.Or(
        h1 < 0, h1 >= U64_LIM,
        h2 < 0, h2 >= U64_LIM,
        h3 < 0, h3 >= U64_LIM,
        flat5 < 0, flat5 >= bound5, flat5 >= U64_LIM,
    ))
    assert s1.check() == z3.unsat, f"ProdND-5D counterexample: {s1.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 1 (5-factor ProdND full u64 domain, all Horner steps < 2^64 & < prod): UNSAT (proved!)")

    # 2a. div_mul_num_reg (exact unsigned [0, 2^32) arithmetic: (x / k) * k <= x and < 2^32, no wrap)
    s2a = z3.Solver()
    xi, ki = z3.Ints("xi ki")
    s2a.add(0 <= xi, xi < (1 << 32), 1 <= ki, ki < (1 << 32))
    prod_u32 = (xi / ki) * ki
    s2a.add(z3.Or(prod_u32 < 0, prod_u32 > xi, prod_u32 >= (1 << 32)))
    assert s2a.check() == z3.unsat, f"div_mul_num_reg u32 counterexample: {s2a.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 2a (Unsigned u32 div_mul_num_reg: 0 <= (x/k)*k <= x < 2^32): UNSAT (proved!)")

    # 2b. Signed negative-dividend counterexample (BV32)
    s2b = z3.SolverFor("QF_BV")
    xs, ks = z3.BitVecs("xs ks", 32)
    s2b.add(ks > 0, xs < 0, (xs / ks) * ks > xs)
    assert s2b.check() == z3.sat, "Expected signed negative dividend counterexample!"
    sat_witnesses += 1
    print(f"  [PASS] Lemma 2b (Signed negative dividend trap witnessed, BV32): {s2b.model()}")

    # 3a. cdiv_param_index (exact 64-bit unsigned proof over full u32 N and 1 <= B <= 1024;
    #     every intermediate value N+B-1 and cdiv*B stays strictly < 2^64 -> identical to BV64!)
    s3a = z3.Solver()
    N, B = z3.Ints("N B")
    s3a.add(1 <= B, B <= 1024, 0 <= N, N <= (1 << 32) - 1)
    num_c = N + B - 1
    cdiv = num_c / B
    prod = cdiv * B
    s3a.add(z3.Or(num_c >= U64_LIM, prod < N, prod > N + B - 1, prod >= U64_LIM))
    assert s3a.check() == z3.unsat, f"cdiv_param_index counterexample: {s3a.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 3a (cdiv_param_index 64-bit bound N <= cdiv*B <= N+B-1 < 2^64): UNSAT (proved!)")

    # 3b. 32-bit cdiv overflow guard necessity (BV32 exact Euclidean quotient/remainder)
    s3b = z3.SolverFor("QF_BV")
    N32, B32, q32, r32 = z3.BitVecs("N32 B32 q32 r32", 32)
    num32 = N32 + B32 - 1
    s3b.add(z3.UGT(B32, 1), z3.ULE(B32, 1024), z3.ULT(r32, B32))
    s3b.add(z3.ZeroExt(32, q32) * z3.ZeroExt(32, B32) + z3.ZeroExt(32, r32) == z3.ZeroExt(32, num32))
    s3b.add(z3.ULT(q32 * B32, N32))
    assert s3b.check() == z3.sat, "Expected u32 cdiv wrap counterexample!"
    sat_witnesses += 1
    print(f"  [PASS] Lemma 3b (32-bit cdiv overflow guard necessity witnessed, BV32): {s3b.model()}")

    # 4. KnownBits: interval [ones, ~zeros] & disjoint-OR == ADD (full 32-bit BitVec)
    s4 = z3.SolverFor("QF_BV")
    a, b, ones_a, zeros_a, ones_b, zeros_b = z3.BitVecs("a b ones_a zeros_a ones_b zeros_b", 32)
    s4.add((ones_a & zeros_a) == 0, (ones_b & zeros_b) == 0)
    s4.add((a & ones_a) == ones_a, (a & zeros_a) == 0)
    s4.add((b & ones_b) == ones_b, (b & zeros_b) == 0)
    s4.add(((~zeros_a) & (~zeros_b)) == 0)
    s4.add(z3.Or(z3.ULT(a, ones_a), z3.UGT(a, ~zeros_a), (a | b) != (a + b)))
    assert s4.check() == z3.unsat, f"KnownBits counterexample: {s4.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 4 (32-bit KnownBits interval + disjoint OR == ADD, BV32): UNSAT (proved!)")

    # 5a/5b. Sub-32-bit wraparound counterexamples (BV16)
    s5a = z3.SolverFor("QF_BV")
    v16 = z3.BitVec("v16", 16)
    s5a.add(v16 < 32767, v16 >= 0, (v16 + 2) < 0)
    assert s5a.check() == z3.sat, "Expected add.s16 wrap counterexample!"
    sat_witnesses += 1
    print(f"  [PASS] Lemma 5a (add.s16 wrap counterexample witnessed, BV16): {s5a.model()}")

    s5b = z3.SolverFor("QF_BV")
    u16 = z3.BitVec("u16", 16)
    s5b.add(z3.UGT(u16, 0), z3.ULT(u16, 65535), (u16 << 1) == 0)
    assert s5b.check() == z3.sat, "Expected shl.b16 wrap counterexample!"
    sat_witnesses += 1
    print(f"  [PASS] Lemma 5b (shl.b16 wrap-to-zero counterexample witnessed, BV16): {s5b.model()}")

    # 6a. Address-Space Form separation: StateSpaceSpecific offset conflated with Generic VA (BV64)
    s6a = z3.SolverFor("QF_BV")
    g_base, sym_off, sz = z3.BitVecs("g_base sym_off sz", 64)
    s6a.add(z3.UGE(g_base, 1 << 32), z3.ULE(g_base, (1 << 48) - (1 << 20)))
    s6a.add(z3.UGT(sz, 0), z3.ULE(sz, 49152))
    s6a.add(z3.ULT(sym_off, sz))
    s6a.add(z3.Or(z3.ULT(sym_off, g_base), z3.UGE(sym_off, g_base + sz)))
    assert s6a.check() == z3.sat, "Expected address-form conflation counterexample!"
    sat_witnesses += 1
    print("  [PASS] Lemma 6a (StateSpace-vs-Generic conflation witnessed, BV64): SAT")

    # 6b. Operational PTX `isspacep.shared` + `cvta.to.shared` + bounds guard soundness (BV64)
    #     Models disjoint GPU generic shared window `[sh_win_base, sh_win_base + sh_win_sz)` vs
    #     global memory, an ARBITRARY 64-bit attacker pointer `ptr`, arbitrary signed const offset
    #     `c_off` (added after cvta), access width `w`, and KernelGuard's exact emitted PTX sequence:
    #       isspacep.shared %kg_p_sp, ptr;
    #       @%kg_p_sp cvta.to.shared.u64 %kg_addr, ptr;
    #       @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;
    #       add.s64 %kg_addr, %kg_addr, c_off;
    #       add.u64 %kg_tmp64, %kg_addr, w;
    #       %kg_ok = (%kg_tmp64 <= sh_lim) && (%kg_tmp64 >= %kg_addr) && %kg_p_sp;
    s6b = z3.SolverFor("QF_BV")
    sh_win_base, sh_win_sz, sh_lim = z3.BitVecs("sh_win_base sh_win_sz sh_lim", 64)
    ptr, c_off, w = z3.BitVecs("ptr c_off w", 64)
    # Valid non-wrapping shared window in 64-bit generic VA space, with active allocation sh_lim <= sh_win_sz
    s6b.add(z3.UGE(sh_win_base, 1 << 32), z3.ULE(sh_win_base, (1 << 48) - (1 << 24)))
    s6b.add(z3.UGT(sh_win_sz, 0), z3.ULE(sh_win_sz, 1 << 20))
    s6b.add(z3.UGT(sh_lim, 0), z3.ULE(sh_lim, sh_win_sz))
    s6b.add(z3.UGT(w, 0), z3.ULE(w, 16))
    # Limit const offset to realistic PTX immediate range [-2^31, 2^31-1]
    s6b.add(c_off >= -(1 << 31), c_off < (1 << 31))
    # Exact hardware `isspacep.shared` semantics on arbitrary 64-bit `ptr`
    p_sp = z3.And(z3.UGE(ptr, sh_win_base), z3.ULT(ptr, sh_win_base + sh_win_sz))
    # Exact emitted PTX semantics
    sentinel = z3.BitVecVal(0xFFFFFFFFFFFFFFFF, 64)
    kg_addr_0 = z3.If(p_sp, ptr - sh_win_base, sentinel)
    kg_addr = kg_addr_0 + c_off
    kg_end = kg_addr + w
    kg_ok = z3.And(p_sp, z3.ULE(kg_end, sh_lim), z3.UGE(kg_end, kg_addr))
    # Effective hardware generic address touched if instruction executes: `eff_va = ptr + c_off`
    eff_va = ptr + c_off
    eff_end = eff_va + w
    # Try to find ANY `ptr` (global, OOB, negative-offset wrap, etc.) where kg_ok is True
    # yet `[eff_va, eff_va + w)` leaves `[sh_win_base, sh_win_base + sh_lim)` or wraps!
    hw_safe = z3.And(
        z3.UGE(eff_va, sh_win_base),
        z3.ULE(eff_end, sh_win_base + sh_lim),
        z3.UGE(eff_end, eff_va),
    )
    s6b.add(kg_ok, z3.Not(hw_safe))
    assert s6b.check() == z3.unsat, f"Operational isspacep+cvta.to.shared escape: {s6b.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 6b (Operational isspacep.shared + cvta.to.shared guard, BV64): UNSAT (proved!)")

    # 7a & 7b. CoalescedGroup Loop-CFG Dominance: Explicit 2-iteration loop transition model!
    #   Loop body has 4 program points per iteration k in {0, 1}:
    #     P0 (header entry), P1 (leader check), P2 (between leader & member), P3 (member access),
    #     P4 (after member, before backedge).
    #   Register `r` (base/guard) has a single syntactic def site `D` in one of 4 locations:
    #     0 = preheader (strictly dominates header),
    #     1 = header before leader (strictly dominates leader),
    #     2 = between leader and member (fails `reg_dom_stmt`),
    #     3 = after member before backedge (fails `reg_dom_stmt`).
    #   In iteration k, executing site D updates the live register state `r` to fresh symbolic value `v[k]`.
    def build_loop_cfg_constraints(solver, def_loc_constraint):
        buf_len = z3.BitVec("buf_len", 32)
        solver.add(z3.UGT(buf_len, 0), z3.ULE(buf_len, 1024))
        D = z3.Int("D")
        solver.add(def_loc_constraint(D))
        # Initial register state from entry, and symbolic values produced at D in iteration 0 & 1
        r_init, v0, v1 = z3.BitVecs("r_init v0 v1", 32)
        g_init, gv0, gv1 = z3.Bools("g_init gv0 gv1")
        # Transition semantics across 2 loop iterations (explicit dataflow propagation):
        # Preheader executes once before iter 0
        r_hdr0 = z3.If(D == 0, v0, r_init)
        g_hdr0 = z3.If(D == 0, gv0, g_init)
        # Iter 0: P0 -> (D==1?) -> leader0 -> (D==2?) -> member0 -> (D==3?) -> backedge
        r_ldr0 = z3.If(D == 1, v0, r_hdr0)
        g_ldr0 = z3.If(D == 1, gv0, g_hdr0)
        r_mem0 = z3.If(D == 2, v0, r_ldr0)
        g_mem0 = z3.If(D == 2, gv0, g_ldr0)
        r_end0 = z3.If(D == 3, v0, r_mem0)
        g_end0 = z3.If(D == 3, gv0, g_mem0)
        # Iter 1 starts with backedge state (r_end0, g_end0)
        r_ldr1 = z3.If(D == 1, v1, r_end0)
        g_ldr1 = z3.If(D == 1, gv1, g_end0)
        r_mem1 = z3.If(D == 2, v1, r_ldr1)
        g_mem1 = z3.If(D == 2, gv1, g_ldr1)
        # Coalesced check at leader passes in both iterations
        solver.add(z3.Implies(g_ldr0, z3.ULT(r_ldr0, buf_len)))
        solver.add(z3.Implies(g_ldr1, z3.ULT(r_ldr1, buf_len)))
        # Escape query: does member execute OOB in either iteration 0 or iteration 1?
        escape = z3.Or(
            z3.And(g_mem0, z3.UGE(r_mem0, buf_len)),
            z3.And(g_mem1, z3.UGE(r_mem1, buf_len)),
        )
        solver.add(escape)

    # 7a: Non-dominating single-def (D in {2, 3}) -> SAT OOB escape witness!
    s7a = z3.Solver()
    build_loop_cfg_constraints(s7a, lambda D: z3.Or(D == 2, D == 3))
    assert s7a.check() == z3.sat, "Expected loop-CFG non-dominating single-def OOB escape!"
    sat_witnesses += 1
    print(f"  [PASS] Lemma 7a (CoalescedGroup 2-iter loop CFG non-dom escape, BV32): SAT (D={s7a.model()[z3.Int('D')]})")

    # 7b: SSA-dominating single-def (D in {0, 1}, matching `reg_dom_stmt`) -> UNSAT (no escape possible!)
    s7b = z3.Solver()
    build_loop_cfg_constraints(s7b, lambda D: z3.Or(D == 0, D == 1))
    assert s7b.check() == z3.unsat, f"CoalescedGroup 2-iter loop CFG dominance counterexample: {s7b.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 7b (CoalescedGroup 2-iter loop CFG SSA-dom invariance, BV32): UNSAT (proved!)")

    # 8. Stage-3 Chained Quotient Cancellation: 0 <= (num / C) / B < A when 0 <= num < A*B*C <= INT32_MAX
    s8 = z3.Solver()
    A, B8, C, num = z3.Ints("A B8 C num")
    s8.add(A > 0, B8 > 0, C > 0)
    abc = A * B8 * C
    s8.add(abc <= 0x7FFFFFFF)
    s8.add(0 <= num, num < abc)
    q = (num / C) / B8
    s8.add(z3.Or(q < 0, q >= A))
    assert s8.check() == z3.unsat, f"Stage-3 chained quotient counterexample: {s8.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 8 (Stage-3 chained quotient cancellation (num/C)/B < A): UNSAT (proved!)")

    # 9a. SEC-C2 `mad` non-exact-offset addend bypass counterexample (SAT, BV64):
    #     If addend `c = base - arb` has unknown offset, discarding `arb` lets `mad(idx, 4, c)`
    #     write outside `[base, base + len)` even when `Linear1D` (`idx * 4 + 4 <= len`) holds!
    s9a = z3.SolverFor("QF_BV")
    base9, arb9, idx9, len9 = z3.BitVecs("base9 arb9 idx9 len9", 64)
    s9a.add(z3.UGE(base9, 1 << 32), z3.ULE(base9, (1 << 48) - (1 << 20)))
    s9a.add(z3.UGT(len9, 0), z3.ULE(len9, 1 << 20))
    s9a.add(z3.ULT(idx9, 1024), z3.ULE(idx9 * 4 + 4, len9))
    c9 = base9 - arb9
    addr9 = idx9 * 4 + c9
    s9a.add(z3.Or(z3.ULT(addr9, base9), z3.UGE(addr9, base9 + len9)))
    assert s9a.check() == z3.sat, "Expected SEC-C2 mad non-exact offset bypass witness!"
    sat_witnesses += 1
    print("  [PASS] Lemma 9a (SEC-C2 mad non-exact-offset addend OOB bypass witnessed, BV64): SAT")

    # 9b. SEC-H1 CoalescedGroup unchecked signed int64 overflow escape (SAT, BV64):
    s9b = z3.SolverFor("QF_BV")
    off_l, off_m, w_l, w_m = z3.BitVecs("off_l off_m w_l w_m", 64)
    s9b.add(off_l == 0, w_l == 4, w_m == 4)
    # Signed 64-bit overflow: `off_m + w_m` wraps to negative so signed max(4, off_m + 4) == 4!
    end_m_wrap = off_m + w_m
    s9b.add(off_m > 0, end_m_wrap < 0)
    s9b.add(z3.SRem(off_m, w_m) == 0)
    assert s9b.check() == z3.sat, "Expected SEC-H1 signed int64 CoalescedGroup overflow witness!"
    sat_witnesses += 1
    print(f"  [PASS] Lemma 9b (SEC-H1 CoalescedGroup signed int64 overflow witness, BV64): off_m={s9b.model()[off_m]}")

    # 9c. SEC-H1 CoalescedGroup overflow-checked span soundness (UNSAT, exact mod-2^64 arithmetic):
    #     With our `safe_add_i64` (no signed overflow on `off_i + w_i`) and unsigned span <= INT64_MAX,
    #     if the leader's unsigned 2-instruction check `[(base + min_off), (base + min_off) + span)` lies
    #     inside region `[rbase, rbase + rlen)` without 64-bit wrap, prove member `[base + off_m, base + off_m + w_m)`
    #     is ALWAYS strictly inside `[rbase, rbase + rlen)` without 64-bit wrap!
    #     Encoded via exact mod-2^64 linear integer arithmetic (100% bit-exact two's-complement wrap
    #     over the full 64-bit address space [0, 2^64), avoiding 64-bit SAT bit-blasting blowup).
    s9c = z3.Solver()
    I64_MIN = -(1 << 63)
    I64_MAX = (1 << 63) - 1

    def mod64(expr, name):
        res, k = z3.Ints(f"{name}_r {name}_k")
        s9c.add(0 <= res, res < U64_LIM, expr == res + k * U64_LIM)
        return res

    rbase, rlen, base_p = z3.Ints("rbase rlen base_p")
    o1, o2, w1, w2 = z3.Ints("o1 o2 w1 w2")
    s9c.add(0 <= base_p, base_p < U64_LIM)
    s9c.add((1 << 20) <= rbase, rbase < U64_LIM)
    s9c.add(0 < rlen, rlen <= (1 << 40), rbase + rlen < U64_LIM)
    s9c.add(I64_MIN <= o1, o1 <= I64_MAX, I64_MIN <= o2, o2 <= I64_MAX)
    s9c.add(1 <= w1, w1 <= 16, 1 <= w2, w2 <= 16)
    # Exact C++ safe_add_i64 guards on both leader and member
    e1 = o1 + w1
    e2 = o2 + w2
    s9c.add(e1 <= I64_MAX, e2 <= I64_MAX)
    min_o = z3.If(o1 <= o2, o1, o2)
    max_e = z3.If(e1 >= e2, e1, e2)
    span_u = max_e - min_o
    s9c.add(0 <= span_u, span_u <= I64_MAX)
    # Leader's emitted unsigned 2-instruction range check on `[start_va, start_va + span_u)` (mod 2^64)
    start_va = mod64(base_p + min_o, "start_va")
    off_in_reg = mod64(start_va - rbase, "off_in_reg")
    s9c.add(off_in_reg <= rlen, span_u <= rlen - off_in_reg)
    # Member's actual runtime 64-bit modular address `[mem_va, mem_va + w2)`
    mem_va = mod64(base_p + o2, "mem_va")
    mem_off = mod64(mem_va - rbase, "mem_off")
    mem_safe = z3.And(mem_off <= rlen, w2 <= rlen - mem_off)
    s9c.add(z3.Not(mem_safe))
    assert s9c.check() == z3.unsat, f"SEC-H1 CoalescedGroup span soundness counterexample: {s9c.model()}"
    unsat_proofs += 1
    print("  [PASS] Lemma 9c (SEC-H1 CoalescedGroup overflow-checked span soundness, exact mod-2^64): UNSAT (proved!)")

    total_checks = unsat_proofs + sat_witnesses
    print(
        f"[verify_sace_z3] ALL {total_checks} Z3 SMT CHECKS PASSED "
        f"({unsat_proofs} UNSAT soundness proofs + {sat_witnesses} SAT adversarial counterexamples)!"
    )
    return True


def run_bounded_proofs() -> bool:
    print("[verify_sace_z3] Running exact bounded-domain verification...")
    checked = 0

    # 1. ProdND exhaustive bounded check
    for gx in range(1, 7):
        for bx in range(1, 7):
            for gy in range(1, 4):
                for by in range(1, 4):
                    bound = gx * bx * gy * by
                    for bidx in range(gx):
                        for tidx in range(bx):
                            for bidy in range(gy):
                                for tidy in range(by):
                                    flat = (bidy * by + tidy) * (gx * bx) + (bidx * bx + tidx)
                                    assert 0 <= flat < bound
                                    checked += 1
    print(f"  [PASS] Lemma 1 (ProdND 2D bounded exhaustive): {checked} states verified")

    # 2. div_mul_num_reg
    for k in range(1, 33):
        for x in range(0, 512):
            assert (x // k) * k <= x and (x // k) * k + (x % k) == x
            checked += 1
    assert int(-1 / 4) * 4 > -1  # C/PTX trunc-toward-zero negative dividend violation
    print("  [PASS] Lemma 2 (div_mul_num_reg unsigned + negative-dividend counterexample)")

    # 3. cdiv_param_index
    for B in range(1, 33):
        for N in range(0, 257):
            cdiv = (N + B - 1) // B
            prod = cdiv * B
            assert N <= prod <= N + B - 1
            checked += 1
    n32, b32 = 0xFFFFFFFF, 16
    assert (((n32 + b32 - 1) & 0xFFFFFFFF) // b32) * b32 < n32
    print("  [PASS] Lemma 3 (cdiv_param_index + u32 overflow witness)")

    # 4. KnownBits interval & disjoint-OR == ADD (TRUE exhaustive over ALL valid 4-bit KnownBits states!)
    kb_checked = 0
    for zeros_a in range(16):
        poss_a = (~zeros_a) & 0xF
        for ones_a in range(16):
            if (ones_a & zeros_a) != 0:
                continue
            for a in range(16):
                if (a & ones_a) != ones_a or (a & zeros_a) != 0:
                    continue
                assert ones_a <= a <= poss_a
                disj_mask = (~poss_a) & 0xF
                for b in range(16):
                    if (b & ~disj_mask) != 0:
                        continue
                    assert (a & b) == 0 and (a | b) == (a + b)
                    kb_checked += 1
    checked += kb_checked
    print(f"  [PASS] Lemma 4 (KnownBits interval + disjoint OR == ADD, exhaustive 4-bit): {kb_checked} states")

    # 5. Sub-32-bit wraparound counterexamples
    v = 0
    for _ in range(40000):
        v = ((v + 2 + 0x8000) & 0xFFFF) - 0x8000
        assert v < 32767
    s = 1
    for _ in range(16):
        s = (s << 1) & 0xFFFF
        assert s < 65535
    assert s == 0
    print("  [PASS] Lemma 5 (add.s16 step-2 & shl.b16 wraparound counterexamples)")

    # 6. Stage-3 chained quotient cancellation exhaustive small domain
    q_checked = 0
    for A in range(1, 9):
        for B in range(1, 9):
            for C in range(1, 9):
                abc = A * B * C
                for num in range(abc):
                    assert 0 <= (num // C) // B < A
                    q_checked += 1
    checked += q_checked
    print(f"  [PASS] Lemma 8 (Stage-3 chained quotient bounded exhaustive): {q_checked} states")

    print(f"[verify_sace_z3] ALL BOUNDED CHECKS PASSED ({checked} concrete evaluations)!")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "z3", "bounded", "both"], default="auto")
    args = ap.parse_args()

    has_z3 = False
    try:
        import z3  # noqa: F401
        has_z3 = True
    except ImportError:
        has_z3 = False

    if args.mode == "z3":
        if not has_z3:
            print("[verify_sace_z3] ERROR: z3-solver not installed (pip install z3-solver)", file=sys.stderr)
            return 2
        return 0 if run_z3_proofs() else 1
    if args.mode == "bounded":
        return 0 if run_bounded_proofs() else 1
    if args.mode == "both":
        ok = True
        if has_z3:
            ok = run_z3_proofs() and ok
        else:
            print("[verify_sace_z3] NOTE: z3-solver not installed; running bounded exhaustive fallback only.")
        ok = run_bounded_proofs() and ok
        return 0 if ok else 1

    # auto mode
    if has_z3:
        return 0 if run_z3_proofs() else 1
    print("[verify_sace_z3] z3-solver not installed; falling back to exact bounded-domain verifier.")
    return 0 if run_bounded_proofs() else 1


if __name__ == "__main__":
    raise SystemExit(main())
