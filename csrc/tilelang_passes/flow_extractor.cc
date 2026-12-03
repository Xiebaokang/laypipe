#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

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

std::string JsonEsc(const std::string& s) {
  std::ostringstream oss;
  for (char c : s) {
    if (c == '"')
      oss << "\\\"";
    else if (c == '\\')
      oss << "\\\\";
    else if (c == '\n')
      oss << "\\n";
    else
      oss << c;
  }
  return oss.str();
}

struct ExtractedBuffer {
  std::string name;
  std::string scope;
  std::string dtype;
  int elem_bits = 16;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
  int64_t bytes = 0;
};

struct OpInputUse {
  std::string buffer_name;
  std::string role = "data";
  bool is_transposed = false;
  bool direct_global = false;
};

struct ExtractedOp {
  int op_id = 0;
  std::string name;
  std::string op_kind;  // load | wgmma | elem | cast | reduce | store
  bool in_loop = false;
  int loop_depth = 0;
  std::vector<OpInputUse> inputs;
  std::vector<std::string> outputs;
  bool has_narrow_to_wide_cast = false;
  int narrow_src_bits = 16;
};

ExtractedBuffer InspectBuffer(const Buffer& buf) {
  ExtractedBuffer eb;
  eb.name = std::string(buf->name);
  eb.scope = std::string(buf.scope());
  if (eb.scope.empty()) {
    eb.scope = "global";
  }
  std::ostringstream dt;
  dt << buf->dtype;
  eb.dtype = dt.str();
  eb.elem_bits = buf->dtype.bits() * buf->dtype.lanes();

  int64_t elems = 1;
  bool all_static = true;
  for (const PrimExpr& d : buf->shape) {
    if (const auto* imm = d.as<IntImmNode>()) {
      eb.shape.push_back(imm->value);
      elems *= imm->value;
    } else {
      eb.shape.push_back(-1);
      all_static = false;
    }
  }
  if (!buf->strides.empty()) {
    for (const PrimExpr& s : buf->strides) {
      if (const auto* imm = s.as<IntImmNode>()) {
        eb.strides.push_back(imm->value);
      } else {
        eb.strides.push_back(-1);
      }
    }
  } else if (all_static && !eb.shape.empty()) {
    eb.strides.resize(eb.shape.size(), 1);
    for (int i = static_cast<int>(eb.shape.size()) - 2; i >= 0; --i) {
      eb.strides[static_cast<size_t>(i)] =
          eb.strides[static_cast<size_t>(i + 1)] * eb.shape[static_cast<size_t>(i + 1)];
    }
  }
  if (all_static) {
    eb.bytes = (elems * eb.elem_bits + 7) / 8;
  }
  return eb;
}

bool TryExtractRegionBuffer(const PrimExpr& expr, Buffer* out_buf) {
  if (const auto* call = expr.as<CallNode>()) {
    if (const auto* op_node = call->op.as<OpNode>()) {
      if (std::string(op_node->name) == "tl.region" && !call->args.empty()) {
        if (const auto* load = call->args[0].as<BufferLoadNode>()) {
          *out_buf = load->buffer;
          return true;
        }
      }
    }
  }
  return false;
}

bool ExprMentionsVar(const PrimExpr& expr, const VarNode* target) {
  bool found = false;
  PostOrderVisit(expr, [&](const tvm::ffi::ObjectRef& node) {
    if (const auto* v = node.as<VarNode>()) {
      if (v == target) {
        found = true;
      }
    }
  });
  return found;
}

/// Collects BufferLoad/BufferStore access patterns inside a parallel or compute loop nest.
class LoopBodyAccessCollector : public StmtExprVisitor {
 public:
  explicit LoopBodyAccessCollector(std::vector<const VarNode*> par_vars)
      : par_vars_(std::move(par_vars)) {}

  struct ReadInfo {
    Buffer buffer;
    bool is_transposed = false;
  };

  std::vector<ReadInfo> reads;
  std::vector<Buffer> writes;
  bool has_narrow_to_wide_cast = false;
  int min_read_bits = 64;
  int max_write_bits = 0;

  void VisitExpr_(const BufferLoadNode* op) final {
    bool transposed = false;
    if (par_vars_.size() >= 2 && op->indices.size() >= 2) {
      // Detect reversed indexing buf[v1, v0] relative to enclosing parallel vars (v0, v1)
      const VarNode* v0 = par_vars_[0];
      const VarNode* v1 = par_vars_[1];
      bool i0_has_v1 = ExprMentionsVar(op->indices[0], v1);
      bool i0_has_v0 = ExprMentionsVar(op->indices[0], v0);
      bool i1_has_v0 = ExprMentionsVar(op->indices[1], v0);
      bool i1_has_v1 = ExprMentionsVar(op->indices[1], v1);
      if (i0_has_v1 && !i0_has_v0 && i1_has_v0 && !i1_has_v1) {
        transposed = true;
      }
    }
    int bits = op->buffer->dtype.bits() * op->buffer->dtype.lanes();
    if (bits < min_read_bits) {
      min_read_bits = bits;
    }
    reads.push_back(ReadInfo{op->buffer, transposed});
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode* op) final {
    int bits = op->buffer->dtype.bits() * op->buffer->dtype.lanes();
    if (bits > max_write_bits) {
      max_write_bits = bits;
    }
    writes.push_back(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CastNode* op) final {
    int src_b = op->value.dtype().bits();
    int dst_b = op->dtype.bits();
    if (src_b <= 8 && dst_b >= 16) {
      has_narrow_to_wide_cast = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

 private:
  std::vector<const VarNode*> par_vars_;
};

class GenericFlowExtractor : public StmtExprVisitor {
 public:
  std::unordered_map<std::string, ExtractedBuffer> buffers;
  std::vector<ExtractedOp> ops;
  int launch_threads = 128;
  int default_stages = 1;

  void CollectParamBuffers(const PrimFunc& func) {
    for (const auto& kv : func->buffer_map) {
      ExtractedBuffer eb = InspectBuffer(kv.second);
      eb.scope = "global";
      buffers[eb.name] = eb;
    }
  }

  void VisitStmt_(const SBlockNode* op) final {
    if (auto opt_lt = op->annotations.Get("tl.launch_threads")) {
      if (auto arr = opt_lt.value().as<ffi::Array<PrimExpr>>()) {
        int64_t total = 1;
        for (const PrimExpr& e : arr.value()) {
          if (const auto* imm = e.as<IntImmNode>()) {
            total *= imm->value;
          }
        }
        if (total > 0) {
          launch_threads = static_cast<int>(total);
        }
      }
    }
    for (const Buffer& buf : op->alloc_buffers) {
      ExtractedBuffer eb = InspectBuffer(buf);
      buffers[eb.name] = eb;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode* op) final {
    if (op->kind == ForKind::kThreadBinding) {
      // Grid/thread binding is kernel launch geometry, not an algorithmic loop.
      StmtExprVisitor::VisitStmt_(op);
      return;
    }
    if (op->kind == ForKind::kParallel) {
      // Collapse an entire nested T.Parallel(...) block into a single tile compute FlowNode.
      std::vector<const VarNode*> par_vars;
      Stmt cur_stmt = tvm::ffi::GetRef<Stmt>(op);
      while (const auto* pf = cur_stmt.as<ForNode>()) {
        if (pf->kind != ForKind::kParallel) {
          break;
        }
        par_vars.push_back(pf->loop_var.get());
        cur_stmt = pf->body;
      }
      LoopBodyAccessCollector acc(par_vars);
      acc(cur_stmt);

      ExtractedOp eop;
      eop.op_id = next_op_id_++;
      eop.in_loop = (serial_loop_depth_ > 0);
      eop.loop_depth = serial_loop_depth_;

      std::unordered_set<std::string> write_names;
      for (const Buffer& wb : acc.writes) {
        std::string wname = std::string(wb->name);
        if (buffers.find(wname) == buffers.end()) {
          buffers[wname] = InspectBuffer(wb);
        }
        if (write_names.insert(wname).second) {
          eop.outputs.push_back(wname);
        }
      }

      std::unordered_map<std::string, size_t> seen_in;
      bool self_accum = false;
      for (const auto& ri : acc.reads) {
        std::string rname = std::string(ri.buffer->name);
        if (buffers.find(rname) == buffers.end()) {
          buffers[rname] = InspectBuffer(ri.buffer);
        }
        if (write_names.count(rname)) {
          self_accum = true;
          continue;
        }
        bool is_glob = (buffers[rname].scope == "global");
        auto it = seen_in.find(rname);
        if (it == seen_in.end()) {
          seen_in[rname] = eop.inputs.size();
          eop.inputs.push_back(OpInputUse{rname, "data", ri.is_transposed, is_glob});
        } else if (ri.is_transposed) {
          eop.inputs[it->second].is_transposed = true;
        }
      }

      if (!eop.outputs.empty()) {
        std::string out0 = eop.outputs[0];
        bool out_is_glob = (buffers[out0].scope == "global");
        if (out_is_glob && eop.inputs.size() == 1 && !self_accum) {
          eop.op_kind = "store";
          eop.name = "store_" + out0;
        } else if (self_accum) {
          eop.op_kind = "reduce";
          eop.name = "reduce_" + out0;
        } else if (acc.has_narrow_to_wide_cast && acc.min_read_bits <= 8 && acc.max_write_bits >= 16) {
          eop.op_kind = "cast";
          eop.name = "dequant_" + out0;
          eop.has_narrow_to_wide_cast = true;
          eop.narrow_src_bits = acc.min_read_bits;
        } else {
          eop.op_kind = "elem";
          eop.name = "elem_" + out0;
        }
        ops.push_back(std::move(eop));
      }
      return;  // Do not double-visit inner parallel loops
    }

    // Serial / Pipelined loop
    if (auto opt_ns = op->annotations.Get("num_stages")) {
      if (const auto* imm = opt_ns.value().as<IntImmNode>()) {
        if (imm->value > default_stages) {
          default_stages = static_cast<int>(imm->value);
        }
      }
    }
    ++serial_loop_depth_;
    StmtExprVisitor::VisitStmt_(op);
    --serial_loop_depth_;
  }

  void VisitStmt_(const EvaluateNode* op) final {
    if (const auto* call = op->value.as<CallNode>()) {
      if (const auto* op_node = call->op.as<OpNode>()) {
        std::string op_name = std::string(op_node->name);
        if (op_name == "tl.tileop.copy" && call->args.size() >= 2) {
          Buffer src_buf, dst_buf;
          if (TryExtractRegionBuffer(call->args[0], &src_buf) &&
              TryExtractRegionBuffer(call->args[1], &dst_buf)) {
            std::string sname = std::string(src_buf->name);
            std::string dname = std::string(dst_buf->name);
            if (buffers.find(sname) == buffers.end()) buffers[sname] = InspectBuffer(src_buf);
            if (buffers.find(dname) == buffers.end()) buffers[dname] = InspectBuffer(dst_buf);
            std::string s_scope = buffers[sname].scope;
            std::string d_scope = buffers[dname].scope;

            ExtractedOp eop;
            eop.op_id = next_op_id_++;
            eop.in_loop = (serial_loop_depth_ > 0);
            eop.loop_depth = serial_loop_depth_;
            if (s_scope == "global" && d_scope != "global") {
              eop.op_kind = "load";
              eop.name = "load_" + sname;
              eop.inputs.push_back(OpInputUse{sname, "global_src", false, true});
              eop.outputs.push_back(dname);
            } else if (s_scope != "global" && d_scope == "global") {
              eop.op_kind = "store";
              eop.name = "store_" + dname;
              eop.inputs.push_back(OpInputUse{sname, "out", false, false});
              eop.outputs.push_back(dname);
            } else {
              eop.op_kind = "cast";
              eop.name = "copy_" + sname + "_to_" + dname;
              eop.inputs.push_back(OpInputUse{sname, "data", false, false});
              eop.outputs.push_back(dname);
            }
            ops.push_back(std::move(eop));
          }
        } else if (op_name == "tl.tileop.gemm" && call->args.size() >= 5) {
          Buffer a_buf, b_buf, c_buf;
          if (TryExtractRegionBuffer(call->args[0], &a_buf) &&
              TryExtractRegionBuffer(call->args[1], &b_buf) &&
              TryExtractRegionBuffer(call->args[2], &c_buf)) {
            std::string aname = std::string(a_buf->name);
            std::string bname = std::string(b_buf->name);
            std::string cname = std::string(c_buf->name);
            if (buffers.find(aname) == buffers.end()) buffers[aname] = InspectBuffer(a_buf);
            if (buffers.find(bname) == buffers.end()) buffers[bname] = InspectBuffer(b_buf);
            if (buffers.find(cname) == buffers.end()) buffers[cname] = InspectBuffer(c_buf);

            bool trans_a = false;
            bool trans_b = false;
            if (const auto* ta = call->args[3].as<IntImmNode>()) trans_a = (ta->value != 0);
            if (const auto* tb = call->args[4].as<IntImmNode>()) trans_b = (tb->value != 0);

            ExtractedOp eop;
            eop.op_id = next_op_id_++;
            eop.op_kind = "wgmma";
            eop.name = "wgmma_" + cname;
            eop.in_loop = (serial_loop_depth_ > 0);
            eop.loop_depth = serial_loop_depth_;
            eop.inputs.push_back(OpInputUse{aname, "lhs", trans_a, false});
            eop.inputs.push_back(OpInputUse{bname, "rhs", trans_b, false});
            eop.outputs.push_back(cname);
            ops.push_back(std::move(eop));
          }
        }
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

 private:
  int next_op_id_ = 0;
  int serial_loop_depth_ = 0;
};

tvm::ffi::String ExtractFlowGraphJson(PrimFunc func) {
  GenericFlowExtractor ext;
  ext.CollectParamBuffers(func);
  ext(func->body);

  std::string func_name = "main";
  if (auto opt_sym = func->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol)) {
    func_name = std::string(opt_sym.value());
  }

  std::ostringstream oss;
  oss << "{\"func_name\":\"" << JsonEsc(func_name) << "\","
      << "\"launch_threads\":" << ext.launch_threads << ","
      << "\"default_stages\":" << ext.default_stages << ","
      << "\"buffers\":{";
  bool first_b = true;
  for (const auto& kv : ext.buffers) {
    if (!first_b) oss << ",";
    first_b = false;
    const auto& b = kv.second;
    oss << "\"" << JsonEsc(b.name) << "\":{"
        << "\"scope\":\"" << JsonEsc(b.scope) << "\","
        << "\"dtype\":\"" << JsonEsc(b.dtype) << "\","
        << "\"elem_bits\":" << b.elem_bits << ","
        << "\"bytes\":" << b.bytes << ","
        << "\"shape\":[";
    for (size_t i = 0; i < b.shape.size(); ++i) {
      if (i > 0) oss << ",";
      oss << b.shape[i];
    }
    oss << "],\"strides\":[";
    for (size_t i = 0; i < b.strides.size(); ++i) {
      if (i > 0) oss << ",";
      oss << b.strides[i];
    }
    oss << "]}";
  }
  oss << "},\"ops\":[";
  for (size_t i = 0; i < ext.ops.size(); ++i) {
    if (i > 0) oss << ",";
    const auto& o = ext.ops[i];
    oss << "{\"op_id\":" << o.op_id << ","
        << "\"name\":\"" << JsonEsc(o.name) << "\","
        << "\"op_kind\":\"" << JsonEsc(o.op_kind) << "\","
        << "\"in_loop\":" << (o.in_loop ? "true" : "false") << ","
        << "\"loop_depth\":" << o.loop_depth << ","
        << "\"has_narrow_to_wide_cast\":" << (o.has_narrow_to_wide_cast ? "true" : "false") << ","
        << "\"narrow_src_bits\":" << o.narrow_src_bits << ","
        << "\"inputs\":[";
    for (size_t j = 0; j < o.inputs.size(); ++j) {
      if (j > 0) oss << ",";
      const auto& inp = o.inputs[j];
      oss << "{\"buffer\":\"" << JsonEsc(inp.buffer_name) << "\","
          << "\"role\":\"" << JsonEsc(inp.role) << "\","
          << "\"is_transposed\":" << (inp.is_transposed ? "true" : "false") << ","
          << "\"direct_global\":" << (inp.direct_global ? "true" : "false") << "}";
    }
    oss << "],\"outputs\":[";
    for (size_t j = 0; j < o.outputs.size(); ++j) {
      if (j > 0) oss << ",";
      oss << "\"" << JsonEsc(o.outputs[j]) << "\"";
    }
    oss << "]}";
  }
  oss << "]}";
  return tvm::ffi::String(oss.str());
}

}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("laypipe.tilelang.extract_flow_graph_json", ExtractFlowGraphJson);
}

}  // namespace tilelang_passes
}  // namespace laypipe
