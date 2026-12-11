#include "algebra/copy_analyzer.h"
#include "algebra/f2_matrix.h"
#include "layout/layout.h"
#include "layout/swizzle_mode.h"

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace laypipe {
namespace tilelang_passes {

using namespace tvm;
using namespace tvm::tirx;

namespace {

int ElemBitsToU16(int elem_bits) {
  int log2_bits = 0;
  int v = elem_bits;
  while (v > 1) {
    v >>= 1;
    ++log2_bits;
  }
  int u16 = 7 - log2_bits;
  return u16 > 0 ? u16 : 0;
}

std::string JsonEscape(const std::string& s) {
  std::ostringstream oss;
  for (char c : s) {
    switch (c) {
      case '"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\n':
        oss << "\\n";
        break;
      default:
        oss << c;
        break;
    }
  }
  return oss.str();
}

struct BufferInfo {
  std::string name;
  std::string scope;
  std::string dtype;
  int elem_bits = 0;
  std::vector<int64_t> shape;
  int64_t bytes = 0;
};

struct LoopInfo {
  std::string loop_var;
  int64_t extent = -1;
  int64_t num_stages = -1;
  bool has_order = false;
  bool has_stage = false;
};

struct LayoutInfo {
  std::string buffer_name;
  int swizzle_b = 0;
  int swizzle_bytes = 1;
};

class TirSummaryCollector : public StmtExprVisitor {
 public:
  std::vector<BufferInfo> shared_buffers;
  std::vector<BufferInfo> fragment_buffers;
  std::vector<LoopInfo> pipelined_loops;
  std::vector<LayoutInfo> annotated_layouts;
  int64_t total_static_shared_bytes = 0;
  bool has_set_max_nreg = false;
  bool deterministic_lowered = false;
  bool gemm_duality_applied = false;
  int64_t chained_duality_bridges = 0;
  int64_t fast_subbyte_casts = 0;
  bool paired_f2_perm_applied = false;
  std::string paired_f2_rhs_buffer;
  bool post_ws_zero_fill_folded = false;
  bool post_ws_async_wgmma_applied = false;
  bool post_ws_pingpong_applied = false;
  int64_t branch_smem_clones = 0;
  int64_t filtration_shfl_ops = 0;
  int64_t ws_producer_reg = 0;
  int64_t ws_consumer_reg = 0;

  void VisitStmt_(const SBlockNode* op) final {
    std::unordered_map<const VarNode*, Buffer> var_to_buf;
    for (const Buffer& buf : op->alloc_buffers) {
      var_to_buf[buf->data.get()] = buf;
      std::string scope = std::string(buf.scope());
      BufferInfo info;
      info.name = std::string(buf->name);
      info.scope = scope;
      std::ostringstream dt_ss;
      dt_ss << buf->dtype;
      info.dtype = dt_ss.str();
      info.elem_bits = buf->dtype.bits() * buf->dtype.lanes();
      int64_t num_elems = 1;
      bool static_shape = true;
      for (const PrimExpr& dim : buf->shape) {
        if (const auto* imm = dim.as<IntImmNode>()) {
          info.shape.push_back(imm->value);
          num_elems *= imm->value;
        } else {
          info.shape.push_back(-1);
          static_shape = false;
        }
      }
      if (static_shape) {
        info.bytes = (num_elems * info.elem_bits + 7) / 8;
      }
      if (scope.rfind("shared", 0) == 0) {
        shared_buffers.push_back(info);
        total_static_shared_bytes += info.bytes;
      } else if (scope.rfind("local", 0) == 0) {
        fragment_buffers.push_back(info);
      }
    }

    if (op->annotations.count(tvm::tl::attr::kLayoutMap)) {
      auto maybe_map =
          op->annotations.Get(tvm::tl::attr::kLayoutMap)->as<ffi::Map<Var, tvm::tl::Layout>>();
      if (maybe_map.has_value()) {
        for (const auto& kv : maybe_map.value()) {
          auto it = var_to_buf.find(kv.first.get());
          LayoutInfo linfo;
          linfo.buffer_name =
              it != var_to_buf.end() ? std::string(it->second->name) : std::string(kv.first->name_hint);
          if (it != var_to_buf.end()) {
            tvm::tl::SwizzleMode mode = tvm::tl::DetectSwizzleMode(kv.second, it->second);
            linfo.swizzle_b = mode.BBits();
            linfo.swizzle_bytes = mode.ByteWidth();
          }
          annotated_layouts.push_back(linfo);
        }
      }
    }

    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode* op) final {
    bool is_pipelined = op->annotations.count("num_stages") ||
                        op->annotations.count("tl_pipelined_num_stages") ||
                        op->annotations.count("tl_pipeline_order") ||
                        op->annotations.count("tl_pipeline_stage");
    if (is_pipelined) {
      LoopInfo linfo;
      linfo.loop_var = std::string(op->loop_var->name_hint);
      if (const auto* ext = op->extent.as<IntImmNode>()) {
        linfo.extent = ext->value;
      }
      if (auto opt_ns = op->annotations.Get("num_stages")) {
        if (const auto* imm = opt_ns.value().as<IntImmNode>()) {
          linfo.num_stages = imm->value;
        }
      } else if (auto opt_ns2 = op->annotations.Get("tl_pipelined_num_stages")) {
        if (const auto* imm = opt_ns2.value().as<IntImmNode>()) {
          linfo.num_stages = imm->value;
        }
      }
      linfo.has_order = op->annotations.count("tl_pipeline_order") > 0;
      linfo.has_stage = op->annotations.count("tl_pipeline_stage") > 0;
      pipelined_loops.push_back(linfo);
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode* op) final {
    if (const auto* op_node = op->op.as<OpNode>()) {
      std::string op_name = std::string(op_node->name);
      if (op_name == "tl.set_max_nreg" || op_name == "tl.no_set_max_nreg") {
        has_set_max_nreg = true;
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }
};

class JointPlanMutator : public StmtExprMutator {
 public:
  JointPlanMutator(std::unordered_map<std::string, int64_t> buffer_swizzle_b,
                   std::unordered_map<std::string, std::string> buffer_scope_overrides,
                   int64_t pipeline_num_stages, bool lock_linear_if_zero,
                   int64_t target_consumer_threads = -1,
                   int64_t ws_producer_reg = 0,
                   int64_t ws_consumer_reg = 0)
      : buffer_swizzle_b_(std::move(buffer_swizzle_b)),
        buffer_scope_overrides_(std::move(buffer_scope_overrides)),
        pipeline_num_stages_(pipeline_num_stages),
        lock_linear_if_zero_(lock_linear_if_zero),
        target_consumer_threads_(target_consumer_threads),
        ws_producer_reg_(ws_producer_reg),
        ws_consumer_reg_(ws_consumer_reg) {}

  Stmt VisitStmt_(const SBlockNode* op) final {
    // Phase 1: Remap any allocated buffers whose storage scope is overridden by JointPlan (RS <-> SS)
    ffi::Array<Buffer> new_alloc_buffers;
    bool scope_modified = false;
    for (const Buffer& buf : op->alloc_buffers) {
      auto sit = buffer_scope_overrides_.find(std::string(buf->name));
      if (sit != buffer_scope_overrides_.end() && std::string(buf.scope()) != sit->second) {
        const std::string& target_scope = sit->second;
        PointerType new_ptr_type(PrimType(buf->dtype), target_scope);
        Var new_data(buf->data->name_hint, new_ptr_type, buf->data->span);
        Buffer new_buf(new_data, buf->dtype, buf->shape, buf->strides, buf->elem_offset,
                       buf->name, buf->data_alignment, buf->offset_factor, buf->buffer_type,
                       buf->axis_separators, buf->span);
        buf_remap_[buf.get()] = new_buf;
        var_remap_[buf->data.get()] = new_data;
        new_alloc_buffers.push_back(new_buf);
        scope_modified = true;
      } else {
        new_alloc_buffers.push_back(buf);
      }
    }

    // Visit child body AFTER registering buffer remaps so every BufferLoad/BufferStore/T.region updates
    SBlock block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
    if (scope_modified) {
      block.CopyOnWrite()->alloc_buffers = new_alloc_buffers;
    }

    // Phase 2: Inject / update deterministic layout_map for shared buffers
    ffi::Map<Var, tvm::tl::Layout> layout_map;
    if (block->annotations.count(tvm::tl::attr::kLayoutMap)) {
      auto maybe_map =
          block->annotations.Get(tvm::tl::attr::kLayoutMap)->as<ffi::Map<Var, tvm::tl::Layout>>();
      if (maybe_map.has_value()) {
        for (const auto& kv : maybe_map.value()) {
          // Drop stale SMEM swizzle annotations on buffers demoted to local.fragment (RS)
          auto vit = var_remap_.find(kv.first.get());
          if (vit != var_remap_.end()) {
            const auto* pt = vit->second->type_annotation.as<PointerTypeNode>();
            if (pt != nullptr && std::string(pt->storage_scope).rfind("local", 0) == 0) {
              continue;
            }
            layout_map.Set(vit->second, kv.second);
          } else {
            layout_map.Set(kv.first, kv.second);
          }
        }
      }
    }

    bool layout_modified = scope_modified;
    for (const Buffer& buf : block->alloc_buffers) {
      // Only attach SMEM swizzles to shared-scope buffers
      if (std::string(buf.scope()).rfind("shared", 0) != 0) {
        continue;
      }
      auto it = buffer_swizzle_b_.find(std::string(buf->name));
      if (it == buffer_swizzle_b_.end()) {
        continue;
      }
      int b_bits = static_cast<int>(it->second);
      int elem_bits = buf->dtype.bits() * buf->dtype.lanes();
      // Clamp swizzle B-bits to the buffer's physical inner-row byte width:
      // 128B -> B<=3 (Full), 64B -> B<=2 (Half), 32B -> B<=1 (Quarter), <32B -> B=0.
      if (!buf->shape.empty()) {
        if (const auto* inner_dim = buf->shape[buf->shape.size() - 1].as<IntImmNode>()) {
          int64_t row_bytes = (inner_dim->value * elem_bits) / 8;
          int max_b = 0;
          if (row_bytes >= 128 && (row_bytes % 128) == 0) {
            max_b = 3;
          } else if (row_bytes >= 64 && (row_bytes % 64) == 0) {
            max_b = 2;
          } else if (row_bytes >= 32 && (row_bytes % 32) == 0) {
            max_b = 1;
          }
          if (b_bits > max_b) {
            b_bits = max_b;
          }
        }
      }
      // Validate swizzle matrix in LayPipe F2 algebra (single source of truth).
      int u16 = ElemBitsToU16(elem_bits);
      int num_bits = u16 + 6;
      if (b_bits > 0) {
        auto sw_mat = algebra::F2Matrix::MakeXorSwizzle(num_bits, b_bits, u16, 3);
        int sw_rank = sw_mat.Rank();
        ICHECK_EQ(sw_rank, num_bits)
            << "LayPipe F2 swizzle matrix must be bijective for buffer " << buf->name;
      }

      if (b_bits == 3) {
        layout_map.Set(buf->data, tvm::tl::MakeFullBankSwizzleLayout(buf));
        layout_modified = true;
      } else if (b_bits == 2) {
        layout_map.Set(buf->data, tvm::tl::MakeHalfBankSwizzleLayout(buf));
        layout_modified = true;
      } else if (b_bits == 1) {
        layout_map.Set(buf->data, tvm::tl::MakeQuarterBankSwizzleLayout(buf));
        layout_modified = true;
      } else if (b_bits == 0 && lock_linear_if_zero_) {
        layout_map.Set(buf->data, tvm::tl::MakeLinearLayout(buf->shape));
        layout_modified = true;
      }
    }

    if (layout_modified && !layout_map.empty()) {
      block.CopyOnWrite()->annotations.Set(tvm::tl::attr::kLayoutMap, layout_map);
    }

    // Phase 3: Generic Hopper Warp Specialization topology (launch_threads) & setmaxnreg quotas
    if (block->annotations.count("tl.launch_threads")) {
      if (target_consumer_threads_ > 0) {
        ffi::Array<PrimExpr> new_lt{
            IntImm(DataType::Int(32), target_consumer_threads_),
            IntImm(DataType::Int(32), 1),
            IntImm(DataType::Int(32), 1),
        };
        block.CopyOnWrite()->annotations.Set("tl.launch_threads", new_lt);
      }
      if (ws_producer_reg_ >= 24 && ws_consumer_reg_ >= 24) {
        const Op& dec_op = Op::Get("tl.annotate_producer_reg_dealloc");
        const Op& inc_op = Op::Get("tl.annotate_consumer_reg_alloc");
        Stmt dec_stmt = Evaluate(
            Call(DataType::Handle(), dec_op, {IntImm(DataType::Int(32), ws_producer_reg_)}));
        Stmt inc_stmt = Evaluate(
            Call(DataType::Handle(), inc_op, {IntImm(DataType::Int(32), ws_consumer_reg_)}));
        block.CopyOnWrite()->body = SeqStmt({dec_stmt, inc_stmt, block->body});
      }
    }
    return block;
  }

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    BufferLoad load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    auto it = buf_remap_.find(load->buffer.get());
    if (it != buf_remap_.end()) {
      load.CopyOnWrite()->buffer = it->second;
    }
    return load;
  }

  Stmt VisitStmt_(const BufferStoreNode* op) final {
    BufferStore store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    auto it = buf_remap_.find(store->buffer.get());
    if (it != buf_remap_.end()) {
      store.CopyOnWrite()->buffer = it->second;
    }
    return store;
  }

  PrimExpr VisitExpr_(const VarNode* op) final {
    auto it = var_remap_.find(op);
    if (it != var_remap_.end()) {
      return it->second;
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const ForNode* op) final {
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    if (pipeline_num_stages_ >= 0 && loop->annotations.count("num_stages")) {
      auto* loop_ptr = loop.CopyOnWrite();
      if (pipeline_num_stages_ == 0) {
        loop_ptr->annotations.erase("num_stages");
      } else {
        loop_ptr->annotations.Set("num_stages", Integer(pipeline_num_stages_));
      }
      loop_ptr->annotations.Set("laypipe.applied_stages", Integer(pipeline_num_stages_));
    }
    return loop;
  }

 private:
  std::unordered_map<std::string, int64_t> buffer_swizzle_b_;
  std::unordered_map<std::string, std::string> buffer_scope_overrides_;
  int64_t pipeline_num_stages_;
  bool lock_linear_if_zero_;
  int64_t target_consumer_threads_;
  int64_t ws_producer_reg_;
  int64_t ws_consumer_reg_;
  std::unordered_map<const BufferNode*, Buffer> buf_remap_;
  std::unordered_map<const VarNode*, Var> var_remap_;
};

// ============================================================================
// Generic Algebraic GEMM Duality Pass: (A * B)^T = B^T * A^T
//
// Zero operator-specific logic. On Hopper (sm_90a), wgmma.mma_async supports
// SS (A=SMEM, B=SMEM) and RS (A=Reg, B=SMEM), but NOT SR (A=SMEM, B=Reg).
// Whenever JointPlan places the RHS operand B of a GEMM into registers
// (`local.fragment`) while LHS operand A stays in `shared.*`, applying
// algebraic duality swaps (A, B) -> (B, A), flips (transA, transB) -> (!transB, !transA),
// swaps (M, N) -> (N, M), transposes the local accumulator C (M, N) -> (N, M),
// and transposes all reads/writes/copies of C — unlocking true Hopper `wgmma_rs`
// with ZERO intermediate dequant/compute SMEM buffer!
// ============================================================================

struct ParsedRegion {
  Buffer buffer;
  ffi::Array<PrimExpr> mins;
  PrimExpr access_mask;
  ffi::Array<PrimExpr> extents;
};

bool TryParseTlRegion(const PrimExpr& expr, ParsedRegion* out) {
  const auto* call = expr.as<CallNode>();
  if (call == nullptr) return false;
  const auto* op_node = call->op.as<OpNode>();
  if (op_node == nullptr || std::string(op_node->name) != "tl.region") return false;
  if (call->args.size() < 2) return false;
  const auto* load = call->args[0].as<BufferLoadNode>();
  if (load == nullptr) return false;
  out->buffer = load->buffer;
  out->mins = load->indices;
  out->access_mask = call->args[1];
  ffi::Array<PrimExpr> exts;
  for (size_t i = 2; i < call->args.size(); ++i) {
    exts.push_back(call->args[i]);
  }
  out->extents = exts;
  return true;
}

class GemmDualityAnalyzer : public StmtExprVisitor {
 public:
  std::unordered_set<const BufferNode*> sr_candidates;
  std::unordered_set<const BufferNode*> non_sr_accums;
  std::unordered_set<const BufferNode*> used_as_gemm_input;
  std::unordered_set<const BufferNode*> param_buffers;

  void CollectParams(const PrimFunc& func) {
    for (const auto& kv : func->buffer_map) {
      param_buffers.insert(kv.second.get());
    }
  }

  void VisitStmt_(const EvaluateNode* op) final {
    if (const auto* call = op->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        if (std::string(op_node->name) == "tl.tileop.gemm" && call->args.size() >= 10) {
          ParsedRegion a_reg, b_reg, c_reg;
          if (TryParseTlRegion(call->args[0], &a_reg) &&
              TryParseTlRegion(call->args[1], &b_reg) &&
              TryParseTlRegion(call->args[2], &c_reg)) {
            used_as_gemm_input.insert(a_reg.buffer.get());
            used_as_gemm_input.insert(b_reg.buffer.get());

            std::string a_scope = std::string(a_reg.buffer.scope());
            std::string b_scope = std::string(b_reg.buffer.scope());
            std::string c_scope = std::string(c_reg.buffer.scope());

            int64_t m_val = 0, n_val = 0, k_val = 0;
            if (const auto* im = call->args[5].as<IntImmNode>()) m_val = im->value;
            if (const auto* in = call->args[6].as<IntImmNode>()) n_val = in->value;
            if (const auto* ik = call->args[7].as<IntImmNode>()) k_val = ik->value;

            // Hopper WGMMA RS hardware contract after (M, N) -> (N, M):
            // M_dual = N >= 64 (multiple of 64), N_dual = M >= 8 (multiple of 8), K >= 16.
            bool is_sr_hopper =
                (a_scope.rfind("shared", 0) == 0) &&
                (b_scope.rfind("local", 0) == 0) &&
                (c_scope.rfind("local", 0) == 0) &&
                (c_reg.buffer->shape.size() == 2) &&
                (c_reg.extents.size() == 2) &&
                (n_val >= 64 && n_val % 64 == 0) &&
                (m_val >= 8 && m_val % 8 == 0) &&
                (k_val >= 16);

            if (is_sr_hopper) {
              sr_candidates.insert(c_reg.buffer.get());
            } else {
              non_sr_accums.insert(c_reg.buffer.get());
            }
          }
        }
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  std::unordered_set<const BufferNode*> FinalizeDualTargets() const {
    std::unordered_set<const BufferNode*> targets;
    for (const BufferNode* c_ptr : sr_candidates) {
      if (non_sr_accums.count(c_ptr)) continue;
      if (param_buffers.count(c_ptr)) continue;
      targets.insert(c_ptr);
    }
    return targets;
  }

  std::unordered_set<const BufferNode*> FinalizeChainedTargets(
      const std::unordered_set<const BufferNode*>& dual_targets) const {
    std::unordered_set<const BufferNode*> chained;
    for (const BufferNode* c_ptr : dual_targets) {
      if (used_as_gemm_input.count(c_ptr)) {
        chained.insert(c_ptr);
      }
    }
    return chained;
  }
};

class GemmDualityMutator : public StmtExprMutator {
 public:
  GemmDualityMutator(std::unordered_set<const BufferNode*> dual_targets,
                     std::unordered_set<const BufferNode*> chained_targets)
      : dual_targets_(std::move(dual_targets)),
        chained_targets_(std::move(chained_targets)) {}

  bool applied() const { return applied_; }
  int64_t chained_bridges_inserted() const { return chained_bridges_inserted_; }

  Stmt VisitStmt_(const SBlockNode* op) final {
    ffi::Array<Buffer> new_allocs;
    bool changed = false;
    for (const Buffer& buf : op->alloc_buffers) {
      if (dual_targets_.count(buf.get()) && buf->shape.size() == 2) {
        ffi::Array<PrimExpr> new_shape{buf->shape[1], buf->shape[0]};
        ffi::Array<PrimExpr> new_strides;
        if (buf->strides.size() == 2) {
          new_strides = {buf->strides[1], buf->strides[0]};
        }
        Var new_data(buf->data->name_hint + "_dualT", buf->data->type_annotation, buf->data->span);
        Buffer new_buf(new_data, buf->dtype, new_shape, new_strides, buf->elem_offset,
                       buf->name + "_dualT", buf->data_alignment, buf->offset_factor,
                       buf->buffer_type, buf->axis_separators, buf->span);
        dual_buf_map_[buf.get()] = new_buf;
        dual_var_map_[buf->data.get()] = new_data;
        new_allocs.push_back(new_buf);
        changed = true;

        // If this dualized accumulator directly feeds a downstream T.gemm, allocate a
        // lightweight shared.dyn bridge (BN, BM) so Hopper WGMMA hardware SMEM descriptors
        // absorb the transpose without fragment-layout incompatibility!
        if (chained_targets_.count(buf.get())) {
          PointerType sh_ptr(PrimType(buf->dtype), "shared.dyn");
          Var sh_data(buf->data->name_hint + "_dual_bridge", sh_ptr, buf->data->span);
          Buffer sh_buf(sh_data, buf->dtype, new_shape, ffi::Array<PrimExpr>(), buf->elem_offset,
                        buf->name + "_dual_bridge", buf->data_alignment, buf->offset_factor,
                        buf->buffer_type, buf->axis_separators, buf->span);
          chained_bridge_map_[buf.get()] = sh_buf;
          new_allocs.push_back(sh_buf);
        }
      } else {
        new_allocs.push_back(buf);
      }
    }
    SBlock block = Downcast<SBlock>(StmtExprMutator::VisitStmt_(op));
    if (changed) {
      block.CopyOnWrite()->alloc_buffers = new_allocs;
    }
    return block;
  }

  Stmt VisitStmt_(const EvaluateNode* op) final {
    if (const auto* call = op->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        std::string op_name = std::string(op_node->name);
        if (op_name == "tl.tileop.gemm" && call->args.size() >= 10) {
          ParsedRegion a_reg, b_reg, c_reg;
          if (TryParseTlRegion(call->args[0], &a_reg) &&
              TryParseTlRegion(call->args[1], &b_reg) &&
              TryParseTlRegion(call->args[2], &c_reg)) {
            bool a_chained = chained_bridge_map_.count(a_reg.buffer.get()) > 0;
            bool b_chained = chained_bridge_map_.count(b_reg.buffer.get()) > 0;
            bool c_dual = dual_buf_map_.count(c_reg.buffer.get()) > 0;
            if (a_chained || b_chained || c_dual) {
              ffi::Array<Stmt> pre_stmts;
              const Op& region_op = Op::Get("tl.region");
              const Op& copy_op = Op::Get("tl.tileop.copy");
              PrimExpr zero = IntImm(DataType::Int(32), 0);

              bool eff_ta = false;
              bool eff_tb = false;
              if (const auto* ta = call->args[3].as<IntImmNode>()) eff_ta = (ta->value != 0);
              if (const auto* tb = call->args[4].as<IntImmNode>()) eff_tb = (tb->value != 0);

              PrimExpr a_expr;
              if (a_chained && a_reg.extents.size() == 2) {
                Buffer dual_a = dual_buf_map_[a_reg.buffer.get()];
                Buffer br_a = chained_bridge_map_[a_reg.buffer.get()];
                PrimExpr r0 = VisitExpr(a_reg.mins[0]);
                PrimExpr r1 = VisitExpr(a_reg.mins[1]);
                PrimExpr e0 = VisitExpr(a_reg.extents[0]);
                PrimExpr e1 = VisitExpr(a_reg.extents[1]);
                PrimExpr src_r = Call(DataType::Handle(), region_op,
                                      {BufferLoad(dual_a, {r1, r0}), IntImm(DataType::Int(32), 1), e1, e0});
                PrimExpr dst_r = Call(DataType::Handle(), region_op,
                                      {BufferLoad(br_a, {zero, zero}), IntImm(DataType::Int(32), 2), e1, e0});
                pre_stmts.push_back(Evaluate(Call(DataType::Handle(), copy_op, {src_r, dst_r})));
                a_expr = Call(DataType::Handle(), region_op,
                              {BufferLoad(br_a, {zero, zero}), IntImm(DataType::Int(32), 1), e1, e0});
                eff_ta = !eff_ta;
                ++chained_bridges_inserted_;
              } else {
                a_expr = VisitExpr(call->args[0]);
              }

              PrimExpr b_expr;
              if (b_chained && b_reg.extents.size() == 2) {
                Buffer dual_b = dual_buf_map_[b_reg.buffer.get()];
                Buffer br_b = chained_bridge_map_[b_reg.buffer.get()];
                PrimExpr r0 = VisitExpr(b_reg.mins[0]);
                PrimExpr r1 = VisitExpr(b_reg.mins[1]);
                PrimExpr e0 = VisitExpr(b_reg.extents[0]);
                PrimExpr e1 = VisitExpr(b_reg.extents[1]);
                PrimExpr src_r = Call(DataType::Handle(), region_op,
                                      {BufferLoad(dual_b, {r1, r0}), IntImm(DataType::Int(32), 1), e1, e0});
                PrimExpr dst_r = Call(DataType::Handle(), region_op,
                                      {BufferLoad(br_b, {zero, zero}), IntImm(DataType::Int(32), 2), e1, e0});
                pre_stmts.push_back(Evaluate(Call(DataType::Handle(), copy_op, {src_r, dst_r})));
                b_expr = Call(DataType::Handle(), region_op,
                              {BufferLoad(br_b, {zero, zero}), IntImm(DataType::Int(32), 1), e1, e0});
                eff_tb = !eff_tb;
                ++chained_bridges_inserted_;
              } else {
                b_expr = VisitExpr(call->args[1]);
              }

              PrimExpr c_expr = VisitExpr(call->args[2]);
              ffi::Array<PrimExpr> new_args;
              if (c_dual) {
                int64_t orig_policy = 0;
                if (const auto* pol = call->args[8].as<IntImmNode>()) orig_policy = pol->value;
                int64_t new_policy = orig_policy;
                if (orig_policy == 1) {
                  new_policy = 2;  // FullRow -> FullCol
                } else if (orig_policy == 2) {
                  new_policy = 1;  // FullCol -> FullRow
                }
                new_args.push_back(b_expr);            // B becomes new LHS
                new_args.push_back(a_expr);            // A becomes new RHS
                new_args.push_back(c_expr);            // transposed C_dualT
                new_args.push_back(Bool(!eff_tb));     // new trans_A = !eff_tb
                new_args.push_back(Bool(!eff_ta));     // new trans_B = !eff_ta
                new_args.push_back(call->args[6]);     // new M = orig N
                new_args.push_back(call->args[5]);     // new N = orig M
                new_args.push_back(call->args[7]);     // K unchanged
                new_args.push_back(IntImm(call->args[8].dtype(), new_policy));
                new_args.push_back(VisitExpr(call->args[9]));
                if (call->args.size() > 10) new_args.push_back(VisitExpr(call->args[10]));
                if (call->args.size() >= 13) {
                  new_args.push_back(VisitExpr(call->args[12]));
                  new_args.push_back(VisitExpr(call->args[11]));
                }
                for (size_t i = 13; i < call->args.size(); ++i) {
                  new_args.push_back(VisitExpr(call->args[i]));
                }
                applied_ = true;
              } else {
                // Downstream GEMM consuming a dualized upstream accumulator via SMEM bridge
                new_args.push_back(a_expr);
                new_args.push_back(b_expr);
                new_args.push_back(c_expr);
                new_args.push_back(Bool(eff_ta));
                new_args.push_back(Bool(eff_tb));
                for (size_t i = 5; i < call->args.size(); ++i) {
                  new_args.push_back(VisitExpr(call->args[i]));
                }
              }
              Stmt gemm_stmt = Evaluate(Call(call->dtype, call->op, new_args, call->span), op->span);
              if (pre_stmts.empty()) {
                return gemm_stmt;
              }
              pre_stmts.push_back(gemm_stmt);
              return SeqStmt(pre_stmts);
            }
          }
        } else if (op_name == "tl.tileop.copy" && call->args.size() >= 2) {
          ParsedRegion src_reg, dst_reg;
          if (TryParseTlRegion(call->args[0], &src_reg) &&
              TryParseTlRegion(call->args[1], &dst_reg)) {
            bool src_dual = dual_buf_map_.count(src_reg.buffer.get()) > 0;
            bool dst_dual = dual_buf_map_.count(dst_reg.buffer.get()) > 0;
            if (src_dual && !dst_dual && src_reg.extents.size() == 2 &&
                dst_reg.mins.size() >= 2 && dst_reg.extents.size() >= 2) {
              // Rewrite T.copy(C_loc[r0, r1], dst[..., d0, d1]) into coalesced transposed T.parallel
              Buffer dual_src = dual_buf_map_[src_reg.buffer.get()];
              PrimExpr ext_m = VisitExpr(src_reg.extents[0]);
              PrimExpr ext_n = VisitExpr(src_reg.extents[1]);
              Var dm("dual_m", DataType::Int(32));
              Var dn("dual_n", DataType::Int(32));
              PrimExpr src_r0 = VisitExpr(src_reg.mins[0]);
              PrimExpr src_r1 = VisitExpr(src_reg.mins[1]);
              PrimExpr val = BufferLoad(dual_src, {src_r1 + dn, src_r0 + dm});
              if (dst_reg.buffer->dtype != dual_src->dtype) {
                val = Cast(dst_reg.buffer->dtype, val);
              }
              size_t rank = dst_reg.mins.size();
              ffi::Array<PrimExpr> dst_idx;
              for (size_t i = 0; i < rank; ++i) {
                PrimExpr base = VisitExpr(dst_reg.mins[i]);
                if (i == rank - 2) {
                  dst_idx.push_back(base + dm);
                } else if (i == rank - 1) {
                  dst_idx.push_back(base + dn);
                } else {
                  dst_idx.push_back(base);
                }
              }
              Stmt store = BufferStore(dst_reg.buffer, val, dst_idx);
              // Add OOB guard only if destination dim is not statically divisible by tile extent
              bool need_guard = false;
              PrimExpr cond = Bool(true);
              if (dst_reg.buffer->shape.size() == rank) {
                const auto* dim_m = dst_reg.buffer->shape[rank - 2].as<IntImmNode>();
                const auto* em = ext_m.as<IntImmNode>();
                if (dim_m == nullptr || em == nullptr || em->value <= 0 ||
                    (dim_m->value % em->value) != 0) {
                  need_guard = true;
                  cond = cond && (dst_idx[rank - 2] < dst_reg.buffer->shape[rank - 2]);
                }
                const auto* dim_n = dst_reg.buffer->shape[rank - 1].as<IntImmNode>();
                const auto* en = ext_n.as<IntImmNode>();
                if (dim_n == nullptr || en == nullptr || en->value <= 0 ||
                    (dim_n->value % en->value) != 0) {
                  need_guard = true;
                  cond = cond && (dst_idx[rank - 1] < dst_reg.buffer->shape[rank - 1]);
                }
              }
              Stmt body = need_guard ? Stmt(IfThenElse(cond, store)) : store;
              Stmt inner = For(dn, IntImm(DataType::Int(32), 0), ext_n, ForKind::kParallel, body);
              Stmt outer = For(dm, IntImm(DataType::Int(32), 0), ext_m, ForKind::kParallel, inner);
              return outer;
            }
            if (!src_dual && dst_dual && dst_reg.extents.size() == 2 &&
                src_reg.mins.size() >= 2 && src_reg.extents.size() >= 2) {
              // Symmetric case: T.copy(src[..., s0, s1], C_loc[r0, r1])
              Buffer dual_dst = dual_buf_map_[dst_reg.buffer.get()];
              PrimExpr ext_m = VisitExpr(dst_reg.extents[0]);
              PrimExpr ext_n = VisitExpr(dst_reg.extents[1]);
              Var dm("dual_m", DataType::Int(32));
              Var dn("dual_n", DataType::Int(32));
              size_t rank = src_reg.mins.size();
              ffi::Array<PrimExpr> src_idx;
              for (size_t i = 0; i < rank; ++i) {
                PrimExpr base = VisitExpr(src_reg.mins[i]);
                if (i == rank - 2) {
                  src_idx.push_back(base + dm);
                } else if (i == rank - 1) {
                  src_idx.push_back(base + dn);
                } else {
                  src_idx.push_back(base);
                }
              }
              PrimExpr val = BufferLoad(src_reg.buffer, src_idx);
              if (dual_dst->dtype != src_reg.buffer->dtype) {
                val = Cast(dual_dst->dtype, val);
              }
              PrimExpr dst_r0 = VisitExpr(dst_reg.mins[0]);
              PrimExpr dst_r1 = VisitExpr(dst_reg.mins[1]);
              Stmt store = BufferStore(dual_dst, val, {dst_r1 + dn, dst_r0 + dm});
              Stmt inner = For(dn, IntImm(DataType::Int(32), 0), ext_n, ForKind::kParallel, store);
              Stmt outer = For(dm, IntImm(DataType::Int(32), 0), ext_m, ForKind::kParallel, inner);
              return outer;
            }
          }
        }
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const CallNode* op) final {
    if (const auto* op_node = op->op.as<OpNode>()) {
      if (std::string(op_node->name) == "tl.region" && op->args.size() == 4) {
        if (const auto* load = op->args[0].as<BufferLoadNode>()) {
          auto it = dual_buf_map_.find(load->buffer.get());
          if (it != dual_buf_map_.end() && load->indices.size() == 2) {
            PrimExpr r0 = VisitExpr(load->indices[0]);
            PrimExpr r1 = VisitExpr(load->indices[1]);
            PrimExpr e0 = VisitExpr(op->args[2]);
            PrimExpr e1 = VisitExpr(op->args[3]);
            BufferLoad new_load(it->second, {r1, r0}, load->predicate, load->span);
            return Call(op->dtype, op->op, {new_load, op->args[1], e1, e0}, op->span);
          }
        }
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    auto it = dual_buf_map_.find(op->buffer.get());
    if (it != dual_buf_map_.end() && op->indices.size() == 2) {
      PrimExpr i0 = VisitExpr(op->indices[0]);
      PrimExpr i1 = VisitExpr(op->indices[1]);
      return BufferLoad(it->second, {i1, i0}, op->predicate, op->span);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const BufferStoreNode* op) final {
    auto it = dual_buf_map_.find(op->buffer.get());
    if (it != dual_buf_map_.end() && op->indices.size() == 2) {
      PrimExpr i0 = VisitExpr(op->indices[0]);
      PrimExpr i1 = VisitExpr(op->indices[1]);
      PrimExpr val = VisitExpr(op->value);
      return BufferStore(it->second, val, {i1, i0}, op->predicate, op->span);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const VarNode* op) final {
    auto it = dual_var_map_.find(op);
    if (it != dual_var_map_.end()) {
      return it->second;
    }
    return StmtExprMutator::VisitExpr_(op);
  }

 private:
  std::unordered_set<const BufferNode*> dual_targets_;
  std::unordered_set<const BufferNode*> chained_targets_;
  std::unordered_map<const BufferNode*, Buffer> dual_buf_map_;
  std::unordered_map<const BufferNode*, Buffer> chained_bridge_map_;
  std::unordered_map<const VarNode*, Var> dual_var_map_;
  bool applied_ = false;
  int64_t chained_bridges_inserted_ = 0;
};

PrimFunc ApplyGemmDualityToPrimFunc(PrimFunc func) {
  GemmDualityAnalyzer analyzer;
  analyzer.CollectParams(func);
  analyzer(func->body);
  auto dual_targets = analyzer.FinalizeDualTargets();
  if (dual_targets.empty()) {
    return func;
  }
  auto chained_targets = analyzer.FinalizeChainedTargets(dual_targets);
  GemmDualityMutator mutator(std::move(dual_targets), std::move(chained_targets));
  Stmt new_body = mutator(func->body);
  if (mutator.applied()) {
    func.CopyOnWrite()->body = new_body;
    func = WithAttr(std::move(func), "laypipe.gemm_duality_applied", Bool(true));
    func = WithAttr(std::move(func), "laypipe.chained_duality_bridges",
                    Integer(mutator.chained_bridges_inserted()));
  }
  return func;
}

// ============================================================================
// Generic Fast Sub-Byte -> FP16 IEEE-754 Magic-Bias Peephole Pass
//
// Zero operator-specific logic. For any unsigned integer q provably in [0, 255]
// (elem_bits in {2, 4, 8} or masked <= 0xFF):
//   Cast(float16, q) - zp  ===  reinterpret_fp16(0x6400 | uint16(q)) - (1024.0 + zp)
// And for any signed int8 s in [-128, 127]:
//   Cast(float16, s)       ===  reinterpret_fp16(0x6400 | (uint16(uint8(s)) ^ 0x80)) - 1152.0
// Eliminates slow I2F conversion pipe stalls and lets ptxas fuse (mask + OR 0x6400)
// into a single hardware LOP3.B32 instruction, saving registers and VALU latency!
// ============================================================================

bool IsProvablyUnsignedByteBounded(const PrimExpr& expr) {
  if (expr.dtype().is_uint() && expr.dtype().bits() <= 8) {
    return true;
  }
  if (const auto* call = expr.as<CallNode>()) {
    if (call->op.same_as(builtin::bitwise_and()) && call->args.size() == 2) {
      if (const auto* imm = call->args[1].as<IntImmNode>()) {
        if (imm->value > 0 && imm->value <= 255) return true;
      }
      if (const auto* imm = call->args[0].as<IntImmNode>()) {
        if (imm->value > 0 && imm->value <= 255) return true;
      }
    }
  }
  return false;
}

class FastSubByteCastMutator : public StmtExprMutator {
 public:
  int64_t rewritten_count() const { return rewritten_count_; }

  Stmt VisitStmt_(const BindNode* op) final {
    if (IsBoundedU8(op->value)) {
      bounded_u8_vars_.insert(op->var.get());
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const LetNode* op) final {
    bool inserted = false;
    if (IsBoundedU8(op->value)) {
      bounded_u8_vars_.insert(op->var.get());
      inserted = true;
    }
    PrimExpr res = StmtExprMutator::VisitExpr_(op);
    if (inserted) {
      bounded_u8_vars_.erase(op->var.get());
    }
    return res;
  }

  PrimExpr VisitExpr_(const SubNode* op) final {
    // Pattern 1: Cast(float16, bounded_u8_q) - FloatImm(float16, zp)
    if (op->dtype == DataType::Float(16)) {
      const auto* cast_a = op->a.as<CastNode>();
      const auto* zp_b = op->b.as<FloatImmNode>();
      if (cast_a != nullptr && zp_b != nullptr && cast_a->dtype == DataType::Float(16) &&
          IsBoundedU8(cast_a->value)) {
        return EmitMagicBiasSub(VisitExpr(cast_a->value), zp_b->value);
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const CastNode* op) final {
    if (op->dtype == DataType::Float(16)) {
      // Pattern 2a: Cast(float16, Sub(bounded_u8_q, IntImm(zp)))
      if (const auto* sub = op->value.as<SubNode>()) {
        if (const auto* zp_imm = sub->b.as<IntImmNode>()) {
          if (IsBoundedU8(sub->a) && zp_imm->value >= -256 && zp_imm->value <= 256) {
            return EmitMagicBiasSub(VisitExpr(sub->a), static_cast<double>(zp_imm->value));
          }
        }
      }
      // Pattern 2b: standalone Cast(float16, bounded_u8_q)
      if (IsBoundedU8(op->value)) {
        return EmitMagicBiasSub(VisitExpr(op->value), 0.0);
      }
      // Pattern 2c: Cast(float16, int8) -> reinterpret_fp16(0x6400 | (uint16(reinterpret_u8(s)) ^ 0x80)) - 1152.0
      if (op->value.dtype() == DataType::Int(8)) {
        PrimExpr s_val = VisitExpr(op->value);
        PrimExpr u8_val = Call(DataType::UInt(8), builtin::reinterpret(), {s_val});
        PrimExpr u16_val = Cast(DataType::UInt(16), u8_val);
        PrimExpr flipped = Call(DataType::UInt(16), builtin::bitwise_xor(),
                                {u16_val, IntImm(DataType::UInt(16), 0x80)});
        PrimExpr biased = Call(DataType::UInt(16), builtin::bitwise_or(),
                               {flipped, IntImm(DataType::UInt(16), 0x6400)});
        PrimExpr f16_val = Call(DataType::Float(16), builtin::reinterpret(), {biased});
        ++rewritten_count_;
        return Sub(f16_val, FloatImm(DataType::Float(16), 1152.0));
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }

 private:
  bool IsBoundedU8(const PrimExpr& expr) const {
    if (IsProvablyUnsignedByteBounded(expr)) return true;
    if (const auto* v = expr.as<VarNode>()) {
      return bounded_u8_vars_.count(v) > 0;
    }
    if (const auto* c = expr.as<CastNode>()) {
      if (c->dtype.is_int() || c->dtype.is_uint()) {
        return IsBoundedU8(c->value);
      }
    }
    return false;
  }

  PrimExpr EmitMagicBiasSub(const PrimExpr& q_val, double zp) {
    PrimExpr q_u16 = Cast(DataType::UInt(16), q_val);
    PrimExpr biased = Call(DataType::UInt(16), builtin::bitwise_or(),
                           {q_u16, IntImm(DataType::UInt(16), 0x6400)});
    PrimExpr f16_val = Call(DataType::Float(16), builtin::reinterpret(), {biased});
    ++rewritten_count_;
    return Sub(f16_val, FloatImm(DataType::Float(16), 1024.0 + zp));
  }

  std::unordered_set<const VarNode*> bounded_u8_vars_;
  int64_t rewritten_count_ = 0;
};

PrimFunc ApplyFastSubByteCastToPrimFunc(PrimFunc func) {
  FastSubByteCastMutator mutator;
  Stmt new_body = mutator(func->body);
  if (mutator.rewritten_count() > 0) {
    func.CopyOnWrite()->body = new_body;
    func = WithAttr(std::move(func), "laypipe.fast_subbyte_casts",
                    Integer(mutator.rewritten_count()));
  }
  return func;
}

// ============================================================================
// Generic F2 Paired-Permutation Contraction Pass (32-bit Accum -> 8-bit WGMMA RS)
//
// Zero operator-specific logic. On Hopper (sm_90a), a 32-bit WGMMA accumulator
// fragment (acc_f32) assigns column bits (j_2, j_1) to thread lane [0..3],
// whereas an 8-bit (FP8 e4m3/e5m2) WGMMA RS operand-A fragment (act_f8) assigns
// column bits (j_3, j_2) to thread lane [0..3]. Direct `T.copy(acc_f32, act_f8)`
// triggers a layout conflict in TileLang.
//
// By LayPipe's F2 Paired-Permutation algebra on any contraction C2 = P @ B2:
//   sum_j P[i, j] * B2[j, d]  ===  sum_{j'} P[i, pi^{-1}(j')] * B2[pi^{-1}(j'), d]
// where pi(j) in GL(4, F2) maps (j3, j2, j1, j0) -> (j2, j1, j3, j0):
//   jp = (j // 16) * 16 + ((j % 8) // 2) * 4 + ((j % 16) // 8) * 2 + (j % 2)
// Because jp % 16 // 4 == j % 8 // 2 identically in TVM IterMap algebra,
// `act_f8[i, jp] = Cast(fp8, acc_f32[i, j])` is 100% thread-local (zero SMEM,
// zero bar.sync, zero cross-thread shuffle) and unlocks true Hopper FP8 `wgmma_rs`!
// The paired boundary permutation pi is recorded on `rhs_b` for BPP Dual-Codegen.
// ============================================================================

class PairedF2ContractionAnalyzer : public StmtExprVisitor {
 public:
  std::unordered_set<const BufferNode*> f32_gemm_accums;
  std::unordered_map<const BufferNode*, std::string> f8_rs_lhs_to_rhs_name;

  void VisitStmt_(const EvaluateNode* op) final {
    if (const auto* call = op->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        if (std::string(op_node->name) == "tl.tileop.gemm" && call->args.size() >= 10) {
          ParsedRegion a_reg, b_reg, c_reg;
          if (TryParseTlRegion(call->args[0], &a_reg) &&
              TryParseTlRegion(call->args[1], &b_reg) &&
              TryParseTlRegion(call->args[2], &c_reg)) {
            if (std::string(c_reg.buffer.scope()).rfind("local", 0) == 0 &&
                c_reg.buffer->dtype.bits() == 32 && c_reg.buffer->shape.size() == 2) {
              f32_gemm_accums.insert(c_reg.buffer.get());
            }
            bool trans_a = false;
            if (const auto* ta = call->args[3].as<IntImmNode>()) trans_a = (ta->value != 0);
            if (!trans_a && std::string(a_reg.buffer.scope()).rfind("local", 0) == 0 &&
                std::string(b_reg.buffer.scope()).rfind("shared", 0) == 0 &&
                a_reg.buffer->dtype.bits() == 8 && a_reg.buffer->dtype.is_float8() &&
                a_reg.buffer->shape.size() == 2) {
              f8_rs_lhs_to_rhs_name[a_reg.buffer.get()] = std::string(b_reg.buffer->name);
            }
          }
        }
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }
};

class PairedF2ContractionMutator : public StmtExprMutator {
 public:
  PairedF2ContractionMutator(std::unordered_set<const BufferNode*> f32_accums,
                             std::unordered_map<const BufferNode*, std::string> f8_lhs_to_rhs)
      : f32_accums_(std::move(f32_accums)), f8_lhs_to_rhs_(std::move(f8_lhs_to_rhs)) {}

  bool applied() const { return applied_; }
  const std::string& rhs_buffer_name() const { return rhs_buffer_name_; }

  Stmt VisitStmt_(const EvaluateNode* op) final {
    if (const auto* call = op->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        if (std::string(op_node->name) == "tl.tileop.copy" && call->args.size() >= 2) {
          ParsedRegion src_reg, dst_reg;
          if (TryParseTlRegion(call->args[0], &src_reg) &&
              TryParseTlRegion(call->args[1], &dst_reg)) {
            auto it_rhs = f8_lhs_to_rhs_.find(dst_reg.buffer.get());
            if (f32_accums_.count(src_reg.buffer.get()) && it_rhs != f8_lhs_to_rhs_.end() &&
                src_reg.extents.size() == 2 && dst_reg.extents.size() == 2) {
              const auto* ext_n_imm = src_reg.extents[1].as<IntImmNode>();
              if (ext_n_imm != nullptr && ext_n_imm->value > 0 && (ext_n_imm->value % 16) == 0) {
                PrimExpr ext_m = src_reg.extents[0];
                PrimExpr ext_n = src_reg.extents[1];
                Var vi("f2_i", DataType::Int(32));
                Var vj("f2_j", DataType::Int(32));
                PrimExpr c16 = IntImm(DataType::Int(32), 16);
                PrimExpr c8 = IntImm(DataType::Int(32), 8);
                PrimExpr c4 = IntImm(DataType::Int(32), 4);
                PrimExpr c2 = IntImm(DataType::Int(32), 2);
                // IterMap-affine F2 bijection pi(j): (j3,j2,j1,j0) -> (j2,j1,j3,j0)
                PrimExpr jp = floordiv(vj, c16) * c16 +
                              floordiv(floormod(vj, c8), c2) * c4 +
                              floordiv(floormod(vj, c16), c8) * c2 +
                              floormod(vj, c2);
                PrimExpr val = BufferLoad(src_reg.buffer, {src_reg.mins[0] + vi, src_reg.mins[1] + vj});
                val = Cast(dst_reg.buffer->dtype, val);
                Stmt store = BufferStore(dst_reg.buffer, val, {dst_reg.mins[0] + vi, dst_reg.mins[1] + jp});
                Stmt inner = For(vj, IntImm(DataType::Int(32), 0), ext_n, ForKind::kParallel, store);
                Stmt outer = For(vi, IntImm(DataType::Int(32), 0), ext_m, ForKind::kParallel, inner);
                applied_ = true;
                rhs_buffer_name_ = it_rhs->second;
                return outer;
              }
            }
          }
        }
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

 private:
  std::unordered_set<const BufferNode*> f32_accums_;
  std::unordered_map<const BufferNode*, std::string> f8_lhs_to_rhs_;
  bool applied_ = false;
  std::string rhs_buffer_name_;
};

PrimFunc ApplyPairedF2ContractionToPrimFunc(PrimFunc func) {
  PairedF2ContractionAnalyzer analyzer;
  analyzer(func->body);
  if (analyzer.f32_gemm_accums.empty() || analyzer.f8_rs_lhs_to_rhs_name.empty()) {
    return func;
  }
  PairedF2ContractionMutator mutator(std::move(analyzer.f32_gemm_accums),
                                     std::move(analyzer.f8_rs_lhs_to_rhs_name));
  Stmt new_body = mutator(func->body);
  if (mutator.applied()) {
    func.CopyOnWrite()->body = new_body;
    func = WithAttr(std::move(func), "laypipe.paired_f2_perm_applied", Bool(true));
    func = WithAttr(std::move(func), "laypipe.paired_f2_rhs_buffer",
                    ffi::String(mutator.rhs_buffer_name()));
  }
  return func;
}

tvm::ffi::String ExtractTirSummaryJson(PrimFunc func) {
  TirSummaryCollector collector;
  collector(func->body);
  if (auto opt_det = func->GetAttr<Bool>("laypipe.deterministic_lowered")) {
    collector.deterministic_lowered = opt_det.value()->value != 0;
  }
  if (auto opt_dual = func->GetAttr<Bool>("laypipe.gemm_duality_applied")) {
    collector.gemm_duality_applied = opt_dual.value()->value != 0;
  }
  if (auto opt_cb = func->GetAttr<Integer>("laypipe.chained_duality_bridges")) {
    collector.chained_duality_bridges = opt_cb.value()->value;
  }
  if (auto opt_fc = func->GetAttr<Integer>("laypipe.fast_subbyte_casts")) {
    collector.fast_subbyte_casts = opt_fc.value()->value;
  }
  if (auto opt_pf = func->GetAttr<Bool>("laypipe.paired_f2_perm_applied")) {
    collector.paired_f2_perm_applied = opt_pf.value()->value != 0;
  }
  if (auto opt_prhs = func->GetAttr<ffi::String>("laypipe.paired_f2_rhs_buffer")) {
    collector.paired_f2_rhs_buffer = std::string(opt_prhs.value());
  }
  if (auto opt_zf = func->GetAttr<Bool>("laypipe.post_ws_zero_fill_folded")) {
    collector.post_ws_zero_fill_folded = opt_zf.value()->value != 0;
  }
  if (auto opt_aw = func->GetAttr<Bool>("laypipe.post_ws_async_wgmma_applied")) {
    collector.post_ws_async_wgmma_applied = opt_aw.value()->value != 0;
  }
  if (auto opt_pp = func->GetAttr<Bool>("laypipe.post_ws_pingpong_applied")) {
    collector.post_ws_pingpong_applied = opt_pp.value()->value != 0;
  }
  if (auto opt_bc = func->GetAttr<Integer>("laypipe.branch_smem_clones")) {
    collector.branch_smem_clones = opt_bc.value()->value;
  }
  if (auto opt_fs = func->GetAttr<Integer>("laypipe.filtration_shfl_ops")) {
    collector.filtration_shfl_ops = opt_fs.value()->value;
  }
  if (auto opt_pr = func->GetAttr<Integer>("laypipe.ws_producer_reg")) {
    collector.ws_producer_reg = opt_pr.value()->value;
  }
  if (auto opt_cr = func->GetAttr<Integer>("laypipe.ws_consumer_reg")) {
    collector.ws_consumer_reg = opt_cr.value()->value;
  }
  std::string func_name = "main";
  if (auto opt_sym = func->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol)) {
    func_name = std::string(opt_sym.value());
  }

  auto emit_buffers = [](std::ostringstream& oss, const std::vector<BufferInfo>& bufs) {
    oss << "[";
    for (size_t i = 0; i < bufs.size(); ++i) {
      if (i > 0) oss << ",";
      const auto& b = bufs[i];
      oss << "{\"name\":\"" << JsonEscape(b.name) << "\","
          << "\"scope\":\"" << JsonEscape(b.scope) << "\","
          << "\"dtype\":\"" << JsonEscape(b.dtype) << "\","
          << "\"elem_bits\":" << b.elem_bits << ","
          << "\"bytes\":" << b.bytes << ","
          << "\"shape\":[";
      for (size_t j = 0; j < b.shape.size(); ++j) {
        if (j > 0) oss << ",";
        oss << b.shape[j];
      }
      oss << "]}";
    }
    oss << "]";
  };

  std::ostringstream oss;
  oss << "{\"func_name\":\"" << JsonEscape(func_name) << "\","
      << "\"deterministic_lowered\":" << (collector.deterministic_lowered ? "true" : "false") << ","
      << "\"gemm_duality_applied\":" << (collector.gemm_duality_applied ? "true" : "false") << ","
      << "\"chained_duality_bridges\":" << collector.chained_duality_bridges << ","
      << "\"fast_subbyte_casts\":" << collector.fast_subbyte_casts << ","
      << "\"paired_f2_perm_applied\":" << (collector.paired_f2_perm_applied ? "true" : "false") << ","
      << "\"paired_f2_rhs_buffer\":\"" << JsonEscape(collector.paired_f2_rhs_buffer) << "\","
      << "\"post_ws_zero_fill_folded\":" << (collector.post_ws_zero_fill_folded ? "true" : "false") << ","
      << "\"post_ws_async_wgmma_applied\":" << (collector.post_ws_async_wgmma_applied ? "true" : "false") << ","
      << "\"post_ws_pingpong_applied\":" << (collector.post_ws_pingpong_applied ? "true" : "false") << ","
      << "\"branch_smem_clones\":" << collector.branch_smem_clones << ","
      << "\"filtration_shfl_ops\":" << collector.filtration_shfl_ops << ","
      << "\"ws_producer_reg\":" << collector.ws_producer_reg << ","
      << "\"ws_consumer_reg\":" << collector.ws_consumer_reg << ","
      << "\"has_set_max_nreg\":" << (collector.has_set_max_nreg ? "true" : "false") << ","
      << "\"total_static_shared_bytes\":" << collector.total_static_shared_bytes << ","
      << "\"shared_buffers\":";
  emit_buffers(oss, collector.shared_buffers);
  oss << ",\"fragment_buffers\":";
  emit_buffers(oss, collector.fragment_buffers);
  oss << ",\"pipelined_loops\":[";
  for (size_t i = 0; i < collector.pipelined_loops.size(); ++i) {
    if (i > 0) oss << ",";
    const auto& l = collector.pipelined_loops[i];
    oss << "{\"loop_var\":\"" << JsonEscape(l.loop_var) << "\","
        << "\"extent\":" << l.extent << ","
        << "\"num_stages\":" << l.num_stages << ","
        << "\"has_order\":" << (l.has_order ? "true" : "false") << ","
        << "\"has_stage\":" << (l.has_stage ? "true" : "false") << "}";
  }
  oss << "],\"annotated_layouts\":[";
  for (size_t i = 0; i < collector.annotated_layouts.size(); ++i) {
    if (i > 0) oss << ",";
    const auto& a = collector.annotated_layouts[i];
    oss << "{\"buffer_name\":\"" << JsonEscape(a.buffer_name) << "\","
        << "\"swizzle_b\":" << a.swizzle_b << ","
        << "\"swizzle_bytes\":" << a.swizzle_bytes << "}";
  }
  oss << "]}";
  return tvm::ffi::String(oss.str());
}

// ============================================================================
// Generic Post-WS Async WGMMA + Optional Inter-WG Ping-Pong Pass
// ============================================================================
// Operates on ANY post-ProducerConsumerWarpSpecialized PrimFunc (zero operator
// special cases, zero upstream TileLang edits).
// 1. FoldZeroFill: folds `T.fill(C, 0)` + `T.gemm(..., C, clear_accum=False)`
//    into hardware `clear_accum=True` (`scaleD = 0`).
// 2. LoopRotatedAsyncWgmma: for any multi-stage (num_stages >= 2) consumer loop
//    with 2 disjoint-accumulator GEMMs (G1 -> E_pre -> E_post -> G2), rotates
//    the loop to issue G1(k+1) [wg_wait=-1] + G2(k) [wg_wait=1] so E_pre(k+1)
//    executes concurrently with G2(k) on Tensor Cores, followed by
//    `tl.warpgroup_wait(0)` + G2 barrier release + E_post(k+1).
//    Handles dynamic/causal loop bounds safely via `if (N >= 2)` guard and
//    strict SSA fresh loop-var renaming across prologue/steady/epilogue.
// 3. Optional Inter-WG Ping-Pong: staggers 2 consumer warpgroups (256 threads)
//    via Hopper named barriers (bar0, bar1) when explicitly selected by plan/BO.

class LoopVarRefresher : public StmtExprMutator {
 public:
  static Stmt Refresh(Stmt stmt) {
    LoopVarRefresher r;
    return r(std::move(stmt));
  }

 private:
  Stmt VisitStmt_(const ForNode* op) final {
    Var fresh(op->loop_var->name_hint, op->loop_var->dtype);
    vmap_[op->loop_var.get()] = fresh;
    PrimExpr new_min = VisitExpr(op->min);
    PrimExpr new_ext = VisitExpr(op->extent);
    Stmt new_body = VisitStmt(op->body);
    vmap_.erase(op->loop_var.get());
    return For(fresh, new_min, new_ext, op->kind, new_body, op->thread_binding, op->annotations,
               op->step, op->span);
  }

  PrimExpr VisitExpr_(const VarNode* op) final {
    auto it = vmap_.find(op);
    if (it != vmap_.end()) return it->second;
    return ffi::GetRef<Var>(op);
  }

  std::unordered_map<const VarNode*, Var> vmap_;
};

struct StmtBufferAccess {
  std::unordered_set<const VarNode*> reads;
  std::unordered_set<const VarNode*> writes;
};

class StmtBufferCollector : public StmtExprVisitor {
 public:
  static StmtBufferAccess Collect(const Stmt& stmt) {
    StmtBufferCollector c;
    c(stmt);
    return c.acc_;
  }

 private:
  void VisitExpr_(const BufferLoadNode* op) final {
    acc_.reads.insert(op->buffer->data.get());
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode* op) final {
    acc_.writes.insert(op->buffer->data.get());
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode* op) final {
    if (const auto* op_node = op->op.as<OpNode>()) {
      if ((op_node->name == "tl.region" || op_node->name == "tl.tileop.region") &&
          op->args.size() >= 2) {
        if (const auto* bl = op->args[0].as<BufferLoadNode>()) {
          if (const auto* mask = op->args[1].as<IntImmNode>()) {
            if (mask->value & 1) acc_.reads.insert(bl->buffer->data.get());
            if (mask->value & 2) acc_.writes.insert(bl->buffer->data.get());
          }
          // Still visit indices inside BufferLoad, without double-counting the buffer itself
          for (const PrimExpr& idx : bl->indices) VisitExpr(idx);
          return;
        }
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  StmtBufferAccess acc_;
};

class StageModulusDetector : public StmtExprVisitor {
 public:
  static int64_t Detect(const Stmt& stmt, const VarNode* loop_var) {
    StageModulusDetector d(loop_var);
    d(stmt);
    return d.min_mod_;
  }

 private:
  explicit StageModulusDetector(const VarNode* lv) : lv_(lv) {}

  void VisitExpr_(const FloorModNode* op) final {
    if (const auto* imm = op->b.as<IntImmNode>()) {
      if (imm->value >= 2 && ContainsLoopVar(op->a)) {
        if (min_mod_ < 0 || imm->value < min_mod_) {
          min_mod_ = imm->value;
        }
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  bool ContainsLoopVar(const PrimExpr& expr) const {
    bool found = false;
    PostOrderVisit(expr, [&](const ffi::ObjectRef& n) {
      if (const auto* v = n.as<VarNode>()) {
        if (v == lv_) found = true;
      }
    });
    return found;
  }

  const VarNode* lv_;
  int64_t min_mod_ = -1;
};

static const CallNode* AsGemmCall(const Stmt& stmt) {
  const auto* eval = stmt.as<EvaluateNode>();
  if (!eval) return nullptr;
  const auto* call = eval->value.as<CallNode>();
  if (!call) return nullptr;
  const auto* op_node = call->op.as<OpNode>();
  if (!op_node) return nullptr;
  if (op_node->name == "tl.tileop.gemm" || op_node->name == "tl.tileop.gemm_py") {
    return call;
  }
  return nullptr;
}

static const VarNode* ExtractRegionBufData(const PrimExpr& expr) {
  if (const auto* call = expr.as<CallNode>()) {
    if (const auto* op_node = call->op.as<OpNode>()) {
      if ((op_node->name == "tl.region" || op_node->name == "tl.tileop.region") &&
          !call->args.empty()) {
        if (const auto* bl = call->args[0].as<BufferLoadNode>()) {
          return bl->buffer->data.get();
        }
      }
    }
  }
  if (const auto* bl = expr.as<BufferLoadNode>()) {
    return bl->buffer->data.get();
  }
  return nullptr;
}

static const VarNode* AsZeroFillBufData(const Stmt& stmt) {
  const auto* eval = stmt.as<EvaluateNode>();
  if (!eval) return nullptr;
  const auto* call = eval->value.as<CallNode>();
  if (!call || call->args.size() < 2) return nullptr;
  const auto* op_node = call->op.as<OpNode>();
  if (!op_node || op_node->name != "tl.tileop.fill") return nullptr;
  bool is_zero = false;
  if (const auto* iimm = call->args[1].as<IntImmNode>()) {
    is_zero = (iimm->value == 0);
  } else if (const auto* fimm = call->args[1].as<FloatImmNode>()) {
    is_zero = (fimm->value == 0.0);
  }
  if (!is_zero) return nullptr;
  return ExtractRegionBufData(call->args[0]);
}

static bool IsMbarWaitStmt(const Stmt& stmt) {
  if (const auto* eval = stmt.as<EvaluateNode>()) {
    if (const auto* call = eval->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        return op_node->name == "tl.mbarrier_wait_parity";
      }
    }
  }
  if (const auto* ifs = stmt.as<IfThenElseNode>()) {
    if (!ifs->else_case.defined()) {
      return IsMbarWaitStmt(ifs->then_case);
    }
  }
  return false;
}

static bool IsMbarArriveStmt(const Stmt& stmt) {
  if (const auto* eval = stmt.as<EvaluateNode>()) {
    if (const auto* call = eval->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        return op_node->name == "tirx.ptx_arrive_barrier";
      }
    }
  }
  return false;
}

static Stmt RewriteGemmStmtOpts(const Stmt& stmt, int clear_accum_opt, int wg_wait_opt,
                                bool set_wg_wait) {
  const auto* eval = stmt.as<EvaluateNode>();
  ICHECK(eval);
  const auto* call = eval->value.as<CallNode>();
  ICHECK(call);
  ffi::Array<PrimExpr> new_args(call->args.begin(), call->args.end());
  if (clear_accum_opt >= 0 && new_args.size() > 9) {
    new_args.Set(9, Bool(clear_accum_opt != 0));
  }
  ffi::Map<ffi::String, ffi::ObjectRef> new_ann = call->annotations;
  if (set_wg_wait) {
    new_ann.Set("wg_wait", IntImm(DataType::Int(32), wg_wait_opt));
  }
  return Evaluate(Call(call->dtype, call->op, new_args, new_ann, call->span));
}

static Stmt MakeBarSyncStmt(int64_t bar_id, int64_t cnt) {
  return Evaluate(Call(DataType::Int(32), builtin::tvm_storage_sync(),
                       {StringImm("shared"), IntImm(DataType::Int(32), bar_id),
                        IntImm(DataType::Int(32), cnt)}));
}

static Stmt MakeBarArriveStmt(int64_t bar_id, int64_t cnt) {
  return Evaluate(Call(DataType::Handle(), Op::Get("tl.named_barrier_arrive"),
                       {IntImm(DataType::Int(32), bar_id), IntImm(DataType::Int(32), cnt)}));
}

static Stmt MakeWgWaitStmt(int64_t n) {
  return Evaluate(Call(DataType::Handle(), Op::Get("tl.warpgroup_wait"),
                       {IntImm(DataType::Int(32), n)}));
}

static std::vector<Stmt> SubstLoopVarFresh(const std::vector<Stmt>& stmts, const Var& loop_var,
                                           const PrimExpr& expr) {
  std::unordered_map<const VarNode*, PrimExpr> vmap{{loop_var.get(), expr}};
  std::vector<Stmt> out;
  out.reserve(stmts.size());
  for (const Stmt& s : stmts) {
    out.push_back(LoopVarRefresher::Refresh(Substitute(s, vmap)));
  }
  return out;
}

class PostWSAsyncWgmmaMutator : public StmtExprMutator {
 public:
  PostWSAsyncWgmmaMutator(bool fold_zero_fill, bool enable_async_wgmma,
                          bool enable_inter_wg_pingpong, int64_t bar0, int64_t bar1)
      : fold_zero_fill_(fold_zero_fill),
        enable_async_wgmma_(enable_async_wgmma),
        enable_inter_wg_pingpong_(enable_inter_wg_pingpong),
        bar0_(bar0),
        bar1_(bar1) {}

  bool zero_fill_folded = false;
  bool async_wgmma_applied = false;
  bool pingpong_applied = false;

 private:
  Stmt VisitStmt_(const AttrStmtNode* op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      if (const auto* iv = op->node.as<IterVarNode>()) {
        if (iv->thread_tag == "threadIdx.x") {
          tx_var_ = iv->var;
        }
      }
      return StmtExprMutator::VisitStmt_(op);
    }
    if (op->attr_key == "kWarpSpecializationScope") {
      int64_t prod_threads = 128;
      int64_t cons_threads = 256;
      if (auto arr = op->node.as<ffi::Array<PrimExpr>>()) {
        if (arr.value().size() >= 2) {
          if (const auto* p0 = arr.value()[0].as<IntImmNode>()) prod_threads = p0->value;
          if (const auto* p1 = arr.value()[1].as<IntImmNode>()) cons_threads = p1->value;
        }
      }
      const auto* ifs = op->body.as<IfThenElseNode>();
      if (ifs && ifs->else_case.defined() && tx_var_.defined()) {
        std::vector<Stmt> cons_stmts;
        FlattenSeq(ifs->else_case.value(), &cons_stmts);
        std::vector<Stmt> new_cons;
        bool changed = false;
        for (const Stmt& s : cons_stmts) {
          if (const auto* fl = s.as<ForNode>()) {
            if (fl->kind == ForKind::kSerial) {
              auto rewritten = RewriteConsumerLoop(ffi::GetRef<For>(fl), prod_threads, cons_threads);
              if (!rewritten.empty()) {
                for (const Stmt& rs : rewritten) new_cons.push_back(rs);
                changed = true;
                continue;
              }
            }
          }
          new_cons.push_back(s);
        }
        if (changed) {
          Stmt new_else = MakeSeq(new_cons);
          Stmt new_if = IfThenElse(ifs->condition, ifs->then_case, new_else, ifs->span);
          return AttrStmt(op->node, op->attr_key, op->value, new_if, op->span);
        }
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  static void FlattenSeq(const Stmt& s, std::vector<Stmt>* out) {
    if (const auto* seq = s.as<SeqStmtNode>()) {
      for (const Stmt& child : seq->seq) FlattenSeq(child, out);
    } else {
      out->push_back(s);
    }
  }

  static Stmt MakeSeq(const std::vector<Stmt>& stmts) {
    ICHECK(!stmts.empty());
    if (stmts.size() == 1) return stmts[0];
    ffi::Array<Stmt> arr(stmts.begin(), stmts.end());
    return SeqStmt::Flatten(arr);
  }

  std::vector<Stmt> RewriteConsumerLoop(const For& loop, int64_t prod_threads,
                                        int64_t cons_threads) {
    std::vector<Stmt> body_stmts;
    FlattenSeq(loop->body, &body_stmts);
    bool folded_here = false;

    // Step 1: Generic FoldZeroFill (T.fill(C, 0) + T.gemm(..., C, clear_accum=False) -> clear_accum=True)
    if (fold_zero_fill_) {
      std::vector<Stmt> folded;
      size_t i = 0;
      while (i < body_stmts.size()) {
        const VarNode* zbuf = AsZeroFillBufData(body_stmts[i]);
        if (zbuf != nullptr) {
          size_t j = i + 1;
          while (j < body_stmts.size() && IsMbarWaitStmt(body_stmts[j])) {
            ++j;
          }
          if (j < body_stmts.size()) {
            const CallNode* gcall = AsGemmCall(body_stmts[j]);
            if (gcall && gcall->args.size() > 9 &&
                ExtractRegionBufData(gcall->args[2]) == zbuf) {
              for (size_t m = i + 1; m < j; ++m) folded.push_back(body_stmts[m]);
              folded.push_back(RewriteGemmStmtOpts(body_stmts[j], /*clear_accum=*/1, 0, false));
              folded_here = true;
              zero_fill_folded = true;
              i = j + 1;
              continue;
            }
          }
        }
        folded.push_back(body_stmts[i]);
        ++i;
      }
      if (folded_here) {
        body_stmts = std::move(folded);
      }
    }

    For base_loop = folded_here
                        ? For(loop->loop_var, loop->min, loop->extent, loop->kind,
                              MakeSeq(body_stmts), loop->thread_binding, loop->annotations,
                              loop->step, loop->span)
                        : loop;

    if (!enable_async_wgmma_ && !enable_inter_wg_pingpong_) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    // Require multi-stage WS loop (num_stages >= 2) to prevent producer back-pressure stall.
    int64_t stage_mod = StageModulusDetector::Detect(base_loop->body, loop->loop_var.get());
    if (stage_mod < 2) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    // Constant extent < 2 cannot be rotated.
    const auto* ext_imm = loop->extent.as<IntImmNode>();
    if (ext_imm && ext_imm->value < 2) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    // Step 2: Generic 2-GEMM dataflow partition
    std::vector<size_t> gemm_idxs;
    for (size_t idx = 0; idx < body_stmts.size(); ++idx) {
      if (AsGemmCall(body_stmts[idx]) != nullptr) gemm_idxs.push_back(idx);
    }
    if (gemm_idxs.size() != 2) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    size_t g1_idx = gemm_idxs[0];
    size_t g2_idx = gemm_idxs[1];
    const CallNode* g1_call = AsGemmCall(body_stmts[g1_idx]);
    const CallNode* g2_call = AsGemmCall(body_stmts[g2_idx]);
    const VarNode* a1_buf = ExtractRegionBufData(g1_call->args[0]);
    const VarNode* b1_buf = ExtractRegionBufData(g1_call->args[1]);
    const VarNode* c1_buf = ExtractRegionBufData(g1_call->args[2]);
    const VarNode* a2_buf = ExtractRegionBufData(g2_call->args[0]);
    const VarNode* b2_buf = ExtractRegionBufData(g2_call->args[1]);
    const VarNode* c2_buf = ExtractRegionBufData(g2_call->args[2]);
    if (!a1_buf || !b1_buf || !c1_buf || !a2_buf || !b2_buf || !c2_buf) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }
    // Disjointness preconditions for sound G1(k+1) || G2(k) overlap
    if (c1_buf == c2_buf || c1_buf == a2_buf || c1_buf == b2_buf || c2_buf == a1_buf ||
        c2_buf == b1_buf) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    size_t g1_arr_end = g1_idx + 1;
    while (g1_arr_end < g2_idx && IsMbarArriveStmt(body_stmts[g1_arr_end])) ++g1_arr_end;

    size_t g2_wait_start = g2_idx;
    while (g2_wait_start > g1_arr_end && IsMbarWaitStmt(body_stmts[g2_wait_start - 1])) {
      --g2_wait_start;
    }

    size_t g2_arr_end = g2_idx + 1;
    while (g2_arr_end < body_stmts.size() && IsMbarArriveStmt(body_stmts[g2_arr_end])) ++g2_arr_end;

    // Must have WS barrier arrives on both GEMMs and no trailing ops after G2 arrives
    if (g1_arr_end == g1_idx + 1 || g2_arr_end == g2_idx + 1 || g2_arr_end != body_stmts.size()) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    std::vector<Stmt> g1_pre(body_stmts.begin(), body_stmts.begin() + g1_idx);
    Stmt g1_stmt = body_stmts[g1_idx];
    std::vector<Stmt> g1_arrs(body_stmts.begin() + g1_idx + 1, body_stmts.begin() + g1_arr_end);
    std::vector<Stmt> mid_stmts(body_stmts.begin() + g1_arr_end, body_stmts.begin() + g2_wait_start);
    std::vector<Stmt> g2_waits(body_stmts.begin() + g2_wait_start, body_stmts.begin() + g2_idx);
    Stmt g2_stmt = body_stmts[g2_idx];
    std::vector<Stmt> g2_arrs(body_stmts.begin() + g2_idx + 1, body_stmts.begin() + g2_arr_end);

    // Ensure g1_pre (mbar waits + optional causal mask on C1) never touches {A2, B2, C2}
    for (const Stmt& s : g1_pre) {
      auto acc = StmtBufferCollector::Collect(s);
      if (acc.reads.count(a2_buf) || acc.writes.count(a2_buf) || acc.reads.count(b2_buf) ||
          acc.writes.count(b2_buf) || acc.reads.count(c2_buf) || acc.writes.count(c2_buf)) {
        return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
      }
    }

    // Partition mid_stmts into e_pre (disjoint from {A2, B2, C2}, can overlap with G2(k))
    // and e_post (touches A2/B2/C2, must run after warpgroup_wait(0)).
    size_t split_at = mid_stmts.size();
    for (size_t idx = 0; idx < mid_stmts.size(); ++idx) {
      auto acc = StmtBufferCollector::Collect(mid_stmts[idx]);
      if (acc.reads.count(a2_buf) || acc.writes.count(a2_buf) || acc.reads.count(b2_buf) ||
          acc.writes.count(b2_buf) || acc.reads.count(c2_buf) || acc.writes.count(c2_buf)) {
        split_at = idx;
        break;
      }
      if (acc.writes.count(a1_buf) || acc.writes.count(b1_buf)) {
        return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
      }
    }
    if (split_at == 0) {
      return folded_here ? std::vector<Stmt>{base_loop} : std::vector<Stmt>{};
    }

    std::vector<Stmt> e_pre(mid_stmts.begin(), mid_stmts.begin() + split_at);
    std::vector<Stmt> e_post(mid_stmts.begin() + split_at, mid_stmts.end());

    const bool use_pp = enable_inter_wg_pingpong_ && (cons_threads == 256);
    PrimExpr is_wg0 = LT(tx_var_, IntImm(tx_var_->dtype, prod_threads + 128));
    PrimExpr is_wg1 = GE(tx_var_, IntImm(tx_var_->dtype, prod_threads + 128));
    auto pp_sync_enter = [&]() -> Stmt {
      return IfThenElse(is_wg0, MakeBarSyncStmt(bar1_, cons_threads),
                        MakeBarSyncStmt(bar0_, cons_threads));
    };
    auto pp_arrive_exit = [&]() -> Stmt {
      return IfThenElse(is_wg0, MakeBarArriveStmt(bar0_, cons_threads),
                        MakeBarArriveStmt(bar1_, cons_threads));
    };

    const Var& k_var = loop->loop_var;
    const PrimExpr& k_min = loop->min;
    const PrimExpr& N = loop->extent;

    std::vector<Stmt> rotated;
    auto append_all = [](std::vector<Stmt>& dst, const std::vector<Stmt>& src) {
      dst.insert(dst.end(), src.begin(), src.end());
    };

    // --- Prologue (k = k_min) ---
    if (use_pp) {
      rotated.push_back(IfThenElse(is_wg1, MakeBarSyncStmt(bar0_, cons_threads)));
    }
    append_all(rotated, SubstLoopVarFresh(g1_pre, k_var, k_min));
    append_all(rotated,
               SubstLoopVarFresh({RewriteGemmStmtOpts(g1_stmt, -1, 0, true)}, k_var, k_min));
    append_all(rotated, SubstLoopVarFresh(g1_arrs, k_var, k_min));
    if (use_pp) {
      rotated.push_back(pp_arrive_exit());
    }
    append_all(rotated, SubstLoopVarFresh(e_pre, k_var, k_min));
    append_all(rotated, SubstLoopVarFresh(e_post, k_var, k_min));

    // --- Steady-State Loop (k_pipe in [k_min, k_min + N - 1)) ---
    Var k_pipe(std::string(k_var->name_hint) + "_pipe", k_var->dtype);
    PrimExpr kp1 = k_pipe + make_const(k_pipe->dtype, 1);
    std::vector<Stmt> steady;
    if (use_pp) {
      steady.push_back(pp_sync_enter());
    }
    if (enable_async_wgmma_) {
      // Issue G1(k+1) [wg_wait=-1] -> G2(k) [wg_wait=1] -> release K[k+1] ->
      // E_pre(k+1) overlaps with G2(k) -> warpgroup_wait(0) -> release V[k] -> E_post(k+1)
      append_all(steady, SubstLoopVarFresh(g1_pre, k_var, kp1));
      append_all(steady,
                 SubstLoopVarFresh({RewriteGemmStmtOpts(g1_stmt, -1, -1, true)}, k_var, kp1));
      append_all(steady, SubstLoopVarFresh(g2_waits, k_var, k_pipe));
      append_all(steady,
                 SubstLoopVarFresh({RewriteGemmStmtOpts(g2_stmt, -1, 1, true)}, k_var, k_pipe));
      append_all(steady, SubstLoopVarFresh(g1_arrs, k_var, kp1));
      if (use_pp) {
        steady.push_back(pp_arrive_exit());
      }
      append_all(steady, SubstLoopVarFresh(e_pre, k_var, kp1));
      steady.push_back(MakeWgWaitStmt(0));
      append_all(steady, SubstLoopVarFresh(g2_arrs, k_var, k_pipe));
      append_all(steady, SubstLoopVarFresh(e_post, k_var, kp1));
    } else {
      // Synchronous rotated [G2(k), G1(k+1)] MMA burst + Ping-Pong
      append_all(steady, SubstLoopVarFresh(g2_waits, k_var, k_pipe));
      append_all(steady,
                 SubstLoopVarFresh({RewriteGemmStmtOpts(g2_stmt, -1, 0, true)}, k_var, k_pipe));
      append_all(steady, SubstLoopVarFresh(g2_arrs, k_var, k_pipe));
      append_all(steady, SubstLoopVarFresh(g1_pre, k_var, kp1));
      append_all(steady,
                 SubstLoopVarFresh({RewriteGemmStmtOpts(g1_stmt, -1, 0, true)}, k_var, kp1));
      append_all(steady, SubstLoopVarFresh(g1_arrs, k_var, kp1));
      if (use_pp) {
        steady.push_back(pp_arrive_exit());
      }
      append_all(steady, SubstLoopVarFresh(e_pre, k_var, kp1));
      append_all(steady, SubstLoopVarFresh(e_post, k_var, kp1));
    }

    rotated.push_back(For(k_pipe, k_min, N - make_const(N.dtype(), 1), loop->kind,
                          MakeSeq(steady), loop->thread_binding, loop->annotations, loop->step,
                          loop->span));

    // --- Epilogue (k = k_min + N - 1) ---
    PrimExpr k_last = k_min + N - make_const(N.dtype(), 1);
    if (use_pp) {
      rotated.push_back(pp_sync_enter());
    }
    append_all(rotated, SubstLoopVarFresh(g2_waits, k_var, k_last));
    append_all(rotated,
               SubstLoopVarFresh({RewriteGemmStmtOpts(g2_stmt, -1, 0, true)}, k_var, k_last));
    append_all(rotated, SubstLoopVarFresh(g2_arrs, k_var, k_last));
    if (use_pp) {
      rotated.push_back(IfThenElse(is_wg0, MakeBarArriveStmt(bar0_, cons_threads)));
    }

    if (enable_async_wgmma_) async_wgmma_applied = true;
    if (use_pp) pingpong_applied = true;

    if (ext_imm != nullptr) {
      // Static extent >= 2: emit rotated sequence directly with zero branch overhead.
      return rotated;
    }
    // Dynamic/causal extent: guard `if (N >= 2)` so N == 1 executes the untouched original loop!
    Stmt fallback_loop = LoopVarRefresher::Refresh(base_loop);
    return {IfThenElse(GE(N, make_const(N.dtype(), 2)), MakeSeq(rotated), fallback_loop)};
  }

  bool fold_zero_fill_;
  bool enable_async_wgmma_;
  bool enable_inter_wg_pingpong_;
  int64_t bar0_;
  int64_t bar1_;
  Var tx_var_;
};

tvm::transform::Pass ApplyPostWSAsyncWgmmaSchedulePass(bool fold_zero_fill,
                                                       bool enable_async_wgmma,
                                                       bool enable_inter_wg_pingpong,
                                                       int64_t bar0,
                                                       int64_t bar1) {
  auto pass_func = [fold_zero_fill, enable_async_wgmma, enable_inter_wg_pingpong, bar0, bar1](
                       PrimFunc func, const IRModule& /*mod*/,
                       const tvm::transform::PassContext& /*ctx*/) -> PrimFunc {
    PostWSAsyncWgmmaMutator mut(fold_zero_fill, enable_async_wgmma, enable_inter_wg_pingpong, bar0,
                                bar1);
    Stmt new_body = mut(func->body);
    func.CopyOnWrite()->body = new_body;
    if (mut.zero_fill_folded) {
      func = WithAttr(std::move(func), "laypipe.post_ws_zero_fill_folded", Bool(true));
    }
    if (mut.async_wgmma_applied) {
      func = WithAttr(std::move(func), "laypipe.post_ws_async_wgmma_applied", Bool(true));
    }
    if (mut.pingpong_applied) {
      func = WithAttr(std::move(func), "laypipe.post_ws_pingpong_applied", Bool(true));
    }
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "laypipe.ApplyPostWSAsyncWgmmaSchedulePass", {});
}

// ============================================================================
// Generic Heterogeneous If/Else Branch SMEM Auto-Cloning Pass
// ============================================================================
// Resolves cross-branch shared-memory layout conflicts (e.g., if (cond) {
// T.gemm(A, S, C, trans_B=False) } else { T.gemm(A, S, C, trans_B=True) })
// with zero operator special cases: clones S -> S_branch_clone for else_case,
// and guards dominating writes with `if (cond) write(S) else write(S_clone)`
// (zero bandwidth duplication when `cond` does not depend on `S`) or inserts
// an else-local `T.copy(S, S_clone)` fallback otherwise.

struct BranchSmemUseSig {
  int gemm_a_trans_mask = 0;  // bit 0: trans_A=false, bit 1: trans_A=true
  int gemm_b_trans_mask = 0;  // bit 0: trans_B=false, bit 1: trans_B=true
  bool has_gemm = false;
  bool has_non_gemm_read = false;

  bool Used() const { return has_gemm || has_non_gemm_read; }
};

class BranchSmemUsageCollector : public StmtExprVisitor {
 public:
  static BranchSmemUseSig Collect(const Stmt& stmt, const VarNode* buf_data) {
    BranchSmemUsageCollector c(buf_data);
    c(stmt);
    return c.sig_;
  }

 private:
  explicit BranchSmemUsageCollector(const VarNode* bd) : buf_data_(bd) {}

  void VisitExpr_(const CallNode* op) final {
    if (const auto* op_node = op->op.as<OpNode>()) {
      if ((op_node->name == "tl.tileop.gemm" || op_node->name == "tl.tileop.gemm_py") &&
          op->args.size() >= 5) {
        const VarNode* a_bd = ExtractRegionBufData(op->args[0]);
        const VarNode* b_bd = ExtractRegionBufData(op->args[1]);
        bool tA = false;
        bool tB = false;
        if (const auto* imm = op->args[3].as<IntImmNode>()) tA = (imm->value != 0);
        if (const auto* imm = op->args[4].as<IntImmNode>()) tB = (imm->value != 0);
        if (a_bd == buf_data_) {
          sig_.has_gemm = true;
          sig_.gemm_a_trans_mask |= (tA ? 2 : 1);
        }
        if (b_bd == buf_data_) {
          sig_.has_gemm = true;
          sig_.gemm_b_trans_mask |= (tB ? 2 : 1);
        }
        return;  // Don't double-count GEMM operands as non-GEMM reads
      }
      if ((op_node->name == "tl.region" || op_node->name == "tl.tileop.region") &&
          op->args.size() >= 2) {
        if (const auto* bl = op->args[0].as<BufferLoadNode>()) {
          if (bl->buffer->data.get() == buf_data_) {
            if (const auto* mask = op->args[1].as<IntImmNode>()) {
              if (mask->value & 1) sig_.has_non_gemm_read = true;
            }
          }
        }
        return;
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const BufferLoadNode* op) final {
    if (op->buffer->data.get() == buf_data_) {
      sig_.has_non_gemm_read = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  const VarNode* buf_data_;
  BranchSmemUseSig sig_;
};

static bool BranchesHaveLayoutConflict(const BranchSmemUseSig& t, const BranchSmemUseSig& e) {
  if (!t.Used() || !e.Used()) return false;
  if ((t.gemm_a_trans_mask | e.gemm_a_trans_mask) == 3) return true;
  if ((t.gemm_b_trans_mask | e.gemm_b_trans_mask) == 3) return true;
  if ((t.gemm_a_trans_mask != 0 && e.gemm_b_trans_mask != 0) ||
      (t.gemm_b_trans_mask != 0 && e.gemm_a_trans_mask != 0)) {
    return true;
  }
  if (t.has_gemm != e.has_gemm) return true;
  return false;
}

class SingleBufferRemapper : public StmtExprMutator {
 public:
  static Stmt Remap(Stmt stmt, const Buffer& old_buf, const Buffer& new_buf) {
    SingleBufferRemapper r(old_buf, new_buf);
    return r(std::move(stmt));
  }

 private:
  SingleBufferRemapper(const Buffer& old_b, const Buffer& new_b)
      : old_data_(old_b->data.get()), new_buf_(new_b) {}

  PrimExpr VisitExpr_(const VarNode* op) final {
    if (op == old_data_) return new_buf_->data;
    return ffi::GetRef<Var>(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    BufferLoad bl = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    if (bl->buffer->data.get() == old_data_) {
      return BufferLoad(new_buf_, bl->indices, bl->predicate, bl->span);
    }
    return bl;
  }

  Stmt VisitStmt_(const BufferStoreNode* op) final {
    BufferStore bs = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    if (bs->buffer->data.get() == old_data_) {
      return BufferStore(new_buf_, bs->value, bs->indices, bs->predicate, bs->span);
    }
    return bs;
  }

  const VarNode* old_data_;
  Buffer new_buf_;
};

class BranchSmemCloneMutator : public StmtExprMutator {
 public:
  int64_t cloned_count = 0;

 private:
  Stmt VisitStmt_(const SBlockNode* op) final {
    std::unordered_map<const VarNode*, Buffer> shared_bufs;
    for (const Buffer& b : op->alloc_buffers) {
      std::string sc = std::string(b.scope());
      if (sc.rfind("shared", 0) == 0 && sc != "shared.barrier" && sc != "shared.tmem") {
        shared_bufs[b->data.get()] = b;
      }
    }
    if (shared_bufs.empty()) {
      return StmtExprMutator::VisitStmt_(op);
    }

    // Scan all IfThenElse with both branches to find conflicting shared buffers.
    struct ConflictRecord {
      Buffer orig_buf;
      Buffer clone_buf;
      PrimExpr branch_cond;
      bool cond_reads_orig = false;
    };
    std::unordered_map<const VarNode*, ConflictRecord> conflicts;

    PostOrderVisit(op->body, [&](const ffi::ObjectRef& node) {
      const auto* ifs = node.as<IfThenElseNode>();
      if (!ifs || !ifs->else_case.defined()) return;
      for (const auto& kv : shared_bufs) {
        if (conflicts.count(kv.first)) continue;
        auto t_sig = BranchSmemUsageCollector::Collect(ifs->then_case, kv.first);
        auto e_sig = BranchSmemUsageCollector::Collect(ifs->else_case.value(), kv.first);
        if (BranchesHaveLayoutConflict(t_sig, e_sig)) {
          const Buffer& ob = kv.second;
          Var new_data(std::string(ob->name) + "_branch_clone", ob->data->type_annotation);
          Buffer cb(new_data, ob->dtype, ob->shape, ob->strides, ob->elem_offset,
                    std::string(ob->name) + "_branch_clone", ob->data_alignment, ob->offset_factor,
                    ob->buffer_type, ob->axis_separators);
          bool cond_reads = false;
          PostOrderVisit(ifs->condition, [&](const ffi::ObjectRef& cn) {
            if (const auto* bl = cn.as<BufferLoadNode>()) {
              if (bl->buffer->data.get() == kv.first) cond_reads = true;
            }
          });
          conflicts[kv.first] = ConflictRecord{ob, cb, ifs->condition, cond_reads};
        }
      }
    });

    if (conflicts.empty()) {
      return StmtExprMutator::VisitStmt_(op);
    }

    // Rewrite body: guard writes to conflicting S with `if (cond) write(S) else write(S_clone)`
    // (or copy S->S_clone at else start if cond depends on S), and remap else_case S -> S_clone.
    class ScopeRewriter : public StmtExprMutator {
     public:
      explicit ScopeRewriter(const std::unordered_map<const VarNode*, ConflictRecord>& c)
          : conflicts_(c) {}

     private:
      bool IsPureWriteToConflict(const Stmt& stmt, const VarNode** out_bd) const {
        auto acc = StmtBufferCollector::Collect(stmt);
        for (const VarNode* w : acc.writes) {
          if (conflicts_.count(w) && !acc.reads.count(w)) {
            *out_bd = w;
            return true;
          }
        }
        return false;
      }

      Stmt VisitStmt_(const EvaluateNode* op) final {
        if (in_if_branch_) return StmtExprMutator::VisitStmt_(op);
        Stmt s = ffi::GetRef<Stmt>(op);
        const VarNode* bd = nullptr;
        if (IsPureWriteToConflict(s, &bd)) {
          const auto& rec = conflicts_.at(bd);
          if (!rec.cond_reads_orig) {
            Stmt clone_write =
                LoopVarRefresher::Refresh(SingleBufferRemapper::Remap(s, rec.orig_buf, rec.clone_buf));
            return IfThenElse(rec.branch_cond, s, clone_write);
          }
        }
        return s;
      }

      Stmt VisitStmt_(const ForNode* op) final {
        // Check if a parallel loop writes exclusively into a conflicting shared buffer
        if (!in_if_branch_ && op->kind == ForKind::kParallel) {
          Stmt s = ffi::GetRef<Stmt>(op);
          const VarNode* bd = nullptr;
          if (IsPureWriteToConflict(s, &bd)) {
            const auto& rec = conflicts_.at(bd);
            if (!rec.cond_reads_orig) {
              Stmt clone_write = LoopVarRefresher::Refresh(
                  SingleBufferRemapper::Remap(s, rec.orig_buf, rec.clone_buf));
              return IfThenElse(rec.branch_cond, s, clone_write);
            }
          }
        }
        return StmtExprMutator::VisitStmt_(op);
      }

      Stmt VisitStmt_(const IfThenElseNode* op) final {
        if (!op->else_case.defined()) {
          return StmtExprMutator::VisitStmt_(op);
        }
        bool matched_any = false;
        Stmt new_else = op->else_case.value();
        std::vector<Stmt> fallback_copies;
        for (const auto& kv : conflicts_) {
          const auto& rec = kv.second;
          auto t_sig = BranchSmemUsageCollector::Collect(op->then_case, kv.first);
          auto e_sig = BranchSmemUsageCollector::Collect(op->else_case.value(), kv.first);
          if (BranchesHaveLayoutConflict(t_sig, e_sig)) {
            matched_any = true;
            new_else = SingleBufferRemapper::Remap(new_else, rec.orig_buf, rec.clone_buf);
            if (rec.cond_reads_orig) {
              // Build explicit T.copy(orig_buf, clone_buf) at start of else_case
              ffi::Array<PrimExpr> zeros(rec.orig_buf->shape.size(), IntImm(DataType::Int(32), 0));
              ffi::Array<PrimExpr> src_args{BufferLoad(rec.orig_buf, zeros),
                                            IntImm(DataType::Int(32), 1)};
              ffi::Array<PrimExpr> dst_args{BufferLoad(rec.clone_buf, zeros),
                                            IntImm(DataType::Int(32), 2)};
              for (const PrimExpr& dim : rec.orig_buf->shape) {
                src_args.push_back(dim);
                dst_args.push_back(dim);
              }
              PrimExpr src_reg = Call(DataType::Handle(), Op::Get("tl.region"), src_args);
              PrimExpr dst_reg = Call(DataType::Handle(), Op::Get("tl.region"), dst_args);
              fallback_copies.push_back(
                  Evaluate(Call(DataType::Handle(), Op::Get("tl.tileop.copy"),
                                {src_reg, dst_reg, IntImm(DataType::Int(32), -1), Bool(false),
                                 IntImm(DataType::Int(32), 0)})));
            }
          }
        }
        if (matched_any) {
          bool prev = in_if_branch_;
          in_if_branch_ = true;
          Stmt new_then = VisitStmt(op->then_case);
          new_else = VisitStmt(new_else);
          in_if_branch_ = prev;
          if (!fallback_copies.empty()) {
            ffi::Array<Stmt> seq(fallback_copies.begin(), fallback_copies.end());
            seq.push_back(new_else);
            new_else = SeqStmt::Flatten(seq);
          }
          return IfThenElse(op->condition, new_then, new_else, op->span);
        }
        return StmtExprMutator::VisitStmt_(op);
      }

      const std::unordered_map<const VarNode*, ConflictRecord>& conflicts_;
      bool in_if_branch_ = false;
    };

    ScopeRewriter rw(conflicts);
    Stmt new_body = rw(op->body);
    ffi::Array<Buffer> new_allocs(op->alloc_buffers.begin(), op->alloc_buffers.end());
    for (const auto& kv : conflicts) {
      new_allocs.push_back(kv.second.clone_buf);
      ++cloned_count;
    }
    return SBlock(op->iter_vars, op->reads, op->writes, op->name_hint, new_body, op->init,
                  new_allocs, op->match_buffers, op->annotations, op->span);
  }
};

PrimFunc ApplyBranchSmemCloneToPrimFunc(PrimFunc func) {
  BranchSmemCloneMutator mut;
  Stmt new_body = mut(func->body);
  if (mut.cloned_count > 0) {
    func.CopyOnWrite()->body = new_body;
    func = WithAttr(std::move(func), "laypipe.branch_smem_clones", Integer(mut.cloned_count));
  }
  return func;
}

tvm::transform::Pass ApplyBranchSmemClonePass() {
  auto pass_func = [](PrimFunc func, const IRModule& /*mod*/,
                      const tvm::transform::PassContext& /*ctx*/) -> PrimFunc {
    return ApplyBranchSmemCloneToPrimFunc(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "laypipe.ApplyBranchSmemClonePass", {});
}

/// Stage 4 Stop 1c Lowering: Inject zero-SMEM, zero-barrier warp butterfly shuffles
/// (`tl::shfl_xor_sync(0xffffffff, val, mask)`) directly onto fragment BufferLoads
/// using exact F2 Filtration Factorization masks derived in Stage 2.
class FiltrationShflMutator : public StmtExprMutator {
 public:
  explicit FiltrationShflMutator(std::unordered_map<std::string, std::vector<int64_t>> masks_by_buf)
      : masks_by_buf_(std::move(masks_by_buf)) {}

  int64_t injected_shfl_ops = 0;

  PrimExpr VisitExpr_(const CallNode* op) final {
    // Do NOT mutate tl.region(...) pointer arguments (TMA / copy region descriptors)
    if (const auto* op_node = op->op.as<OpNode>()) {
      if (std::string(op_node->name) == "tl.region") {
        return tvm::ffi::GetRef<PrimExpr>(op);
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode* op) final {
    PrimExpr base = StmtExprMutator::VisitExpr_(op);
    std::string bname = std::string(op->buffer->name);
    auto it = masks_by_buf_.find(bname);
    if (it == masks_by_buf_.end() || it->second.empty()) {
      return base;
    }
    PrimExpr cur = base;
    DataType dt = op->dtype;
    for (int64_t xor_mask : it->second) {
      if (xor_mask <= 0 || xor_mask >= 32) {
        continue;
      }
      cur = Call(dt, builtin::call_extern(),
                 {StringImm("tl::shfl_xor_sync"), IntImm(DataType::UInt(32), 0xffffffffU), cur,
                  IntImm(DataType::Int(32), xor_mask)});
      ++injected_shfl_ops;
    }
    return cur;
  }

 private:
  std::unordered_map<std::string, std::vector<int64_t>> masks_by_buf_;
};

tvm::transform::Pass ApplyFiltrationShflPass(
    ffi::Map<ffi::String, ffi::Array<int64_t>> buffer_shfl_masks) {
  std::unordered_map<std::string, std::vector<int64_t>> masks_map;
  for (const auto& kv : buffer_shfl_masks) {
    std::vector<int64_t> ms;
    for (int64_t m : kv.second) {
      ms.push_back(m);
    }
    masks_map[std::string(kv.first)] = std::move(ms);
  }
  auto pass_func = [masks_map](PrimFunc func, const IRModule& /*mod*/,
                               const tvm::transform::PassContext& /*ctx*/) -> PrimFunc {
    if (masks_map.empty()) {
      return func;
    }
    FiltrationShflMutator mut(masks_map);
    Stmt new_body = mut(func->body);
    if (mut.injected_shfl_ops > 0) {
      func.CopyOnWrite()->body = new_body;
      func = WithAttr(std::move(func), "laypipe.filtration_shfl_ops",
                      Integer(mut.injected_shfl_ops));
    }
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "laypipe.ApplyFiltrationShflPass", {});
}

tvm::transform::Pass ApplyLayPipePlanPass(
    ffi::Map<ffi::String, int64_t> buffer_swizzle_b,
    ffi::Map<ffi::String, ffi::String> buffer_scope_overrides,
    int64_t pipeline_num_stages,
    bool lock_linear_if_zero,
    bool enable_gemm_duality,
    bool enable_fast_subbyte_cast,
    int64_t target_consumer_threads,
    int64_t ws_producer_reg,
    int64_t ws_consumer_reg) {
  std::unordered_map<std::string, int64_t> swz_map;
  for (const auto& kv : buffer_swizzle_b) {
    swz_map[std::string(kv.first)] = kv.second;
  }
  std::unordered_map<std::string, std::string> scope_map;
  for (const auto& kv : buffer_scope_overrides) {
    scope_map[std::string(kv.first)] = std::string(kv.second);
  }

  auto pass_func = [swz_map, scope_map, pipeline_num_stages, lock_linear_if_zero,
                    enable_gemm_duality, enable_fast_subbyte_cast,
                    target_consumer_threads, ws_producer_reg, ws_consumer_reg](
                       PrimFunc func, const IRModule& /*mod*/,
                       const tvm::transform::PassContext& /*ctx*/) -> PrimFunc {
    JointPlanMutator mutator(swz_map, scope_map, pipeline_num_stages, lock_linear_if_zero,
                             target_consumer_threads, ws_producer_reg, ws_consumer_reg);
    Stmt new_body = mutator(func->body);
    func.CopyOnWrite()->body = new_body;
    if (enable_gemm_duality) {
      func = ApplyGemmDualityToPrimFunc(std::move(func));
    }
    if (enable_fast_subbyte_cast) {
      func = ApplyFastSubByteCastToPrimFunc(std::move(func));
    }
    // Automatically resolve any 32-bit WGMMA accum -> 8-bit WGMMA RS operand-A layout
    // mismatch via LayPipe's F2 Paired-Permutation bijection (when operand stays in registers)!
    func = ApplyPairedF2ContractionToPrimFunc(std::move(func));
    // Automatically clone any shared buffer facing heterogeneous layout demands across if/else!
    func = ApplyBranchSmemCloneToPrimFunc(std::move(func));
    if (ws_producer_reg >= 24 && ws_consumer_reg >= 24) {
      func = WithAttr(std::move(func), "laypipe.ws_producer_reg", Integer(ws_producer_reg));
      func = WithAttr(std::move(func), "laypipe.ws_consumer_reg", Integer(ws_consumer_reg));
    }
    func = WithAttr(std::move(func), "laypipe.deterministic_lowered", Bool(true));
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "laypipe.ApplyLayPipePlanPass", {});
}

tvm::transform::Pass ApplyFullJointPlanPass(
    ffi::Map<ffi::String, int64_t> buffer_swizzle_b,
    ffi::Map<ffi::String, ffi::String> buffer_scope_overrides,
    int64_t pipeline_num_stages,
    bool lock_linear_if_zero) {
  return ApplyLayPipePlanPass(std::move(buffer_swizzle_b), std::move(buffer_scope_overrides),
                              pipeline_num_stages, lock_linear_if_zero,
                              /*enable_gemm_duality=*/true,
                              /*enable_fast_subbyte_cast=*/true,
                              /*target_consumer_threads=*/-1,
                              /*ws_producer_reg=*/0,
                              /*ws_consumer_reg=*/0);
}

tvm::transform::Pass ApplyFastSubByteCastPass() {
  auto pass_func = [](PrimFunc func, const IRModule& /*mod*/,
                      const tvm::transform::PassContext& /*ctx*/) -> PrimFunc {
    return ApplyFastSubByteCastToPrimFunc(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "laypipe.ApplyFastSubByteCastPass", {});
}

tvm::transform::Pass ApplyGemmDualityPass() {
  auto pass_func = [](PrimFunc func, const IRModule& /*mod*/,
                      const tvm::transform::PassContext& /*ctx*/) -> PrimFunc {
    return ApplyGemmDualityToPrimFunc(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0, "laypipe.ApplyGemmDualityPass", {});
}

tvm::transform::Pass ApplyJointPlanPass(ffi::Map<ffi::String, int64_t> buffer_swizzle_b,
                                        int64_t pipeline_num_stages,
                                        bool lock_linear_if_zero) {
  return ApplyFullJointPlanPass(buffer_swizzle_b, ffi::Map<ffi::String, ffi::String>(),
                                pipeline_num_stages, lock_linear_if_zero);
}

tvm::ffi::String VerifySwizzleF2Equivalence(int64_t num_bits, int64_t b_bits, int64_t elem_bits) {
  int b = static_cast<int>(b_bits);
  int u16 = ElemBitsToU16(static_cast<int>(elem_bits));
  auto sw_mat = algebra::F2Matrix::MakeXorSwizzle(static_cast<int>(num_bits), b, u16, 3);
  int rank = sw_mat.Rank();
  auto g2s = algebra::CopyAbsorptionAnalyzer::AnalyzeG2S(sw_mat, static_cast<int>(elem_bits));
  tvm::tl::SwizzleMode tl_mode = tvm::tl::SwizzleMode::FromBBits(b);

  std::ostringstream oss;
  oss << "{\"b_bits\":" << b
      << ",\"u16\":" << u16
      << ",\"f2_rank\":" << rank
      << ",\"f2_bijective\":" << (rank == num_bits ? "true" : "false")
      << ",\"g2s_can_tma\":" << (g2s.can_tma ? "true" : "false")
      << ",\"g2s_inst\":\"" << JsonEscape(g2s.selected_inst) << "\""
      << ",\"tl_b_bits\":" << tl_mode.BBits()
      << ",\"tl_byte_width\":" << tl_mode.ByteWidth()
      << ",\"tl_smem_align\":" << tl_mode.SmemAlignment()
      << ",\"tl_wgmma_layout_type\":" << tl_mode.WgmmaLayoutType()
      << "}";
  return tvm::ffi::String(oss.str());
}

}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("laypipe.tilelang.extract_tir_summary", ExtractTirSummaryJson)
      .def("laypipe.tilelang.apply_joint_plan_pass", ApplyJointPlanPass)
      .def("laypipe.tilelang.apply_full_joint_plan_pass", ApplyFullJointPlanPass)
      .def("laypipe.tilelang.apply_laypipe_plan_pass", ApplyLayPipePlanPass)
      .def("laypipe.tilelang.apply_gemm_duality_pass", ApplyGemmDualityPass)
      .def("laypipe.tilelang.apply_fast_subbyte_cast_pass", ApplyFastSubByteCastPass)
      .def("laypipe.tilelang.apply_post_ws_schedule_pass", ApplyPostWSAsyncWgmmaSchedulePass)
      .def("laypipe.tilelang.apply_branch_smem_clone_pass", ApplyBranchSmemClonePass)
      .def("laypipe.tilelang.apply_filtration_shfl_pass", ApplyFiltrationShflPass)
      .def("laypipe.tilelang.verify_swizzle_f2_equivalence", VerifySwizzleF2Equivalence);
}

}  // namespace tilelang_passes
}  // namespace laypipe
