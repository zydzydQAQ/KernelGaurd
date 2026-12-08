#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kernelguard {

enum class PtxSpace {
    Unknown,
    Global,
    Shared,
    Local,
    Param,
    Const,
    Generic
};

enum class PtxMemKind {
    None,
    Load,       // ld.*
    Store,      // st.*
    Atomic,     // atom.*
    Reduce,     // red.*
    CpAsync     // cp.async.*
};

enum class PtxStmtKind {
    BlankOrComment,
    Directive,      // .reg, .shared, .local, .pragma, etc.
    Label,          // $L__BB0_1:
    Instruction,    // [@p] opcode dst, src...;
    BlockOpen,      // {
    BlockClose      // }
};

struct PtxParam {
    int index = -1;
    std::string type;                  // e.g. ".u64", ".u32", ".s32", ".f32", ".b8"
    std::string name;                  // e.g. "_Z6vecAddPfS_S_i_param_0"
    uint32_t align = 1;
    uint32_t array_bytes = 0;
    bool is_pointer_candidate = false; // .u64 / .b64 scalar param
    bool is_reg_param = false;         // .reg param on device .func
    std::string raw_decl;
};

struct PtxSharedDecl {
    std::string name;
    uint32_t align = 1;
    uint64_t byte_size = 0; // 0 => extern dynamic shared memory
    bool is_extern = false;
    bool is_module_scope = false;
};

struct PtxLocalDecl {
    std::string name;
    uint32_t align = 1;
    uint64_t byte_size = 0;
};

struct PtxGlobalDecl {
    std::string name;
    uint32_t align = 1;
    uint64_t byte_size = 0;
    bool is_extern = false;
};

struct PtxConstDecl {
    std::string name;
    uint32_t align = 1;
    uint64_t byte_size = 0;
    bool is_extern = false;
};

struct WgmmaDescSpan {
    std::string reg;
    uint32_t dense_bytes = 0;
    uint32_t sbo_mult = 1;
    uint32_t lbo_mult = 1;
    bool is_trans = false;
};

struct PtxMemOpInfo {
    PtxMemKind kind = PtxMemKind::None;
    PtxSpace space = PtxSpace::Unknown;
    std::string base_reg;
    bool base_is_symbol = false;
    int64_t const_offset = 0;
    uint32_t access_bytes = 4;
    std::string dst_operand;
    std::vector<std::string> dst_regs;
    std::string value_operand;
    std::string addr_expr;
    std::string cp_src_reg;
    int64_t cp_src_offset = 0;
    std::string cp_src_expr;
    std::string cp_size_operand;
    std::string cp_src_size_operand;
    std::string cp_mbar_reg;
    bool cp_mbar_is_symbol = false;
    int64_t cp_mbar_offset = 0;
    bool cp_has_mbar = false;
    bool is_cp_bulk = false;
    bool is_cp_s2g = false;
    bool is_tma_tensor = false;
    bool is_wgmma = false;
    std::vector<std::string> wgmma_desc_regs;
    std::vector<WgmmaDescSpan> wgmma_desc_spans;
    bool is_warp_collective = false;
    uint32_t warp_addr_lane_limit = 32;
    bool is_volatile = false;
    bool must_be_shared_space = false; // ldmatrix / stmatrix / mbarrier / cp.async.mbarrier
};

struct PtxStmt {
    int id = -1;
    int line_no = 0;
    PtxStmtKind kind = PtxStmtKind::BlankOrComment;
    std::string raw_line;
    std::string bare_instruction; // Normalized instruction WITHOUT inline label or leading @guard

    // Structured top-level directive flags (eliminates raw_line substring scans downstream)
    bool is_hoistable_decl = false; // .reg, .shared, or .local declaration

    // For Label
    std::string label_name;

    // For Instruction
    std::string guard_pred;
    bool guard_negated = false;
    std::string full_opcode;
    std::string base_opcode;
    std::vector<std::string> modifiers;
    std::vector<std::string> operands;

    bool is_branch = false;
    bool is_unconditional_branch = false;
    bool is_brx_idx = false;
    bool is_ret_or_exit = false;
    bool is_barrier = false;
    bool is_cta_barrier = false;
    bool is_warp_barrier = false;
    bool is_barrier_arrive = false;
    bool is_cluster_barrier = false;
    bool is_partial_cta_barrier = false;
    std::string barrier_id_expr;
    std::string barrier_count_expr;
    std::string warp_barrier_mask_expr;
    bool is_warp_collective_op = false;
    bool warp_collective_has_mask = false;
    std::string warp_collective_mask_expr;
    bool is_call = false;
    bool is_indirect_call = false;
    bool is_assertfail_call = false;
    bool is_trap_or_brkpt = false;
    bool is_unsupported_unsafe_op = false;
    std::string unsafe_op_reason;
    std::string call_target;
    std::string branch_target;

    PtxMemOpInfo mem;
    std::vector<std::string> defs;
    std::vector<std::string> uses;
};

struct PtxBasicBlock {
    int id = -1;
    std::string label;
    int start_stmt = 0;
    int end_stmt = 0;
    std::vector<int> succs;
    std::vector<int> preds;
    int idom = -1;
    std::vector<int> dom_children;
};

struct PtxFunction {
    std::string name;
    bool is_entry = false;   // true for .entry, false for .func
    bool is_visible = false;
    int header_start_line = 0;
    int body_open_line = 0;
    int body_close_line = 0;

    std::string pre_param_header;
    std::vector<PtxParam> return_params;
    std::vector<PtxParam> params;
    std::vector<PtxParam> local_param_decls; // Body-local `.param` decls (e.g. call-site args/retvals)
    std::string post_param_directives;

    uint32_t reqntid[3] = {0, 0, 0};
    uint32_t maxntid[3] = {0, 0, 0};

    std::vector<PtxStmt> stmts;
    std::vector<PtxSharedDecl> local_shared_decls;
    std::vector<PtxLocalDecl> local_decls;
    std::vector<PtxConstDecl> local_const_decls;
    std::unordered_set<std::string> local_symbols;
    std::unordered_set<int> used_barrier_ids;
    std::unordered_map<std::string, std::vector<std::string>> branch_target_tables;
    bool has_unresolved_indirect_branch = false;
    uint64_t virtual_reg_count = 0;

    // CFG & Register Types
    std::vector<PtxBasicBlock> blocks;
    std::unordered_map<std::string, int> label_to_block;
    std::unordered_map<std::string, std::string> exact_reg_types;
    std::unordered_map<std::string, std::string> prefix_reg_types;

    std::string reg_type_of(const std::string& reg) const;
    bool dominates(int a, int b) const;
};

struct PtxModule {
    std::string raw_source;
    std::vector<std::string> lines;
    std::string ptx_version;
    std::string target_arch;
    int address_size = 64;
    uint64_t total_virtual_regs = 0;

    std::vector<PtxSharedDecl> module_shared_decls;
    std::vector<PtxGlobalDecl> module_global_decls;
    std::vector<PtxConstDecl> module_const_decls;
    std::vector<PtxFunction> functions; // Both .entry and defined .func bodies in source order
    std::unordered_set<std::string> global_symbols;
    std::unordered_set<std::string> const_symbols;
    std::unordered_set<std::string> extern_funcs;
    bool has_parse_error = false;
    std::string parse_error_msg;
};

PtxModule parse_ptx_module(const std::string& ptx_source);
uint32_t ptx_type_byte_width(const std::vector<std::string>& modifiers);
std::string trim_ws(const std::string& s);
bool parse_ptx_int64(const std::string& s, int64_t& out);

} // namespace kernelguard
