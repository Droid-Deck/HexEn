// Optional Windows ARM64 probe for GenieX's installed GGML DLLs.
// Runs as an isolated process. Optional local tensors arrive through a binary pipe.
#define NOMINMAX
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <vector>
#include "third_party/json.hpp"

namespace fs = std::filesystem;
using Json = nlohmann::json;
using Handle = void*;
struct Params { size_t bytes; void* data; bool no_alloc; };
static_assert(sizeof(Params) == 24 && sizeof(void*) == 8);
using Clock = std::chrono::steady_clock;

static Handle checked(Handle p, const char* message) {
    if (!p) throw std::runtime_error(message);
    return p;
}
template<class Fn>
static Fn symbol(HMODULE lib, const char* name) {
    FARPROC proc = GetProcAddress(lib, name);
    if (!proc) throw std::runtime_error(std::string("Missing GGML export ") + name);
    return reinterpret_cast<Fn>(proc);
}

// Opaque pointers only, no access to internal tensor or backend fields.
struct Api {
    HMODULE base;
#define FN(name, result, ...) result (*name)(__VA_ARGS__) = symbol<decltype(name)>(base, "ggml_" #name)
    FN(backend_reg_dev_count, size_t, Handle);
    FN(backend_reg_dev_get, Handle, Handle, size_t);
    FN(backend_dev_name, const char*, Handle);
    FN(backend_dev_description, const char*, Handle);
    FN(backend_dev_init, Handle, Handle, const char*);
    FN(backend_dev_supports_op, bool, Handle, Handle);
    FN(backend_free, void, Handle);
    FN(init, Handle, Params);
    FN(free, void, Handle);
    FN(new_tensor_2d, Handle, Handle, int, int64_t, int64_t);
    FN(new_tensor_3d, Handle, Handle, int, int64_t, int64_t, int64_t);
    FN(graph_n_nodes, int, Handle);
    FN(graph_node, Handle, Handle, int);
    FN(op_desc, const char*, Handle);
    FN(backend_get_device, Handle, Handle);
    FN(backend_dev_backend_reg, Handle, Handle);
    FN(backend_reg_name, const char*, Handle);
    FN(reshape_2d, Handle, Handle, Handle, int64_t, int64_t);
    FN(reshape_4d, Handle, Handle, Handle, int64_t, int64_t, int64_t, int64_t);
    FN(reshape_3d, Handle, Handle, Handle, int64_t, int64_t, int64_t);
    FN(l2_norm, Handle, Handle, Handle, float);
    FN(cast, Handle, Handle, Handle, int);
    FN(permute, Handle, Handle, Handle, int, int, int, int);
    FN(cont, Handle, Handle, Handle);
    FN(soft_max_ext, Handle, Handle, Handle, Handle, float, float);
    FN(flash_attn_ext, Handle, Handle, Handle, Handle, Handle, Handle, float, float, float);
    FN(mul_mat, Handle, Handle, Handle, Handle);
    FN(add, Handle, Handle, Handle, Handle);
    FN(new_graph_custom, Handle, Handle, size_t, bool);
    FN(gelu, Handle, Handle, Handle);
    FN(silu, Handle, Handle, Handle);
    FN(sigmoid, Handle, Handle, Handle);
    FN(mul, Handle, Handle, Handle, Handle);
    FN(soft_max, Handle, Handle, Handle);
    FN(new_graph, Handle, Handle);
    FN(build_forward_expand, void, Handle, Handle);
    FN(graph_add_node, void, Handle, Handle);
    FN(backend_alloc_ctx_tensors, Handle, Handle, Handle);
    FN(backend_buffer_free, void, Handle);
    FN(backend_buffer_get_size, size_t, Handle);
    FN(backend_get_default_buffer_type, Handle, Handle);
    FN(gallocr_new, Handle, Handle);
    FN(gallocr_free, void, Handle);
    FN(gallocr_alloc_graph, bool, Handle, Handle);
    FN(gallocr_get_buffer_size, size_t, Handle, int);
    FN(set_output, void, Handle);
    FN(get_rows, Handle, Handle, Handle, Handle);
    FN(backend_tensor_set, void, Handle, const void*, size_t, size_t);
    FN(backend_tensor_get, void, Handle, void*, size_t, size_t);
    FN(backend_graph_compute, int, Handle, Handle);
    FN(nbytes, size_t, Handle);
    FN(quantize_chunk, size_t, int, const float*, void*, int64_t, int64_t, int64_t, const float*);
#undef FN
};
struct Context {
    Api& api;
    Handle ctx = checked(api.init({4 * 1024 * 1024, nullptr, true}), "ggml_init");
    Handle buf = nullptr;
    ~Context() {
        if (buf) api.backend_buffer_free(buf);
        api.free(ctx);
    }
};
#include "ggml_swin_block.hpp"
#include "ggml_network.hpp"

struct Block {
    std::vector<__fp16> expand, contract;
    std::vector<float> scale, preview, check, qnn;
    explicit Block(int rows, bool compare) : expand(4096), contract(4096), scale(32),
            preview(rows*32), check(rows*32), qnn(compare ? rows*32 : 0) {
        _setmode(_fileno(stdin), _O_BINARY);
        auto read = [](auto& v) {
            const auto n = v.size()*sizeof(v[0]);
            if (n && !std::cin.read(reinterpret_cast<char*>(v.data()),n))
                throw std::runtime_error("Incomplete block input");
            for (auto x : v) if (!std::isfinite(float(x))) throw std::runtime_error("Invalid block input");
        };
        read(expand); read(contract); read(scale); read(preview); read(check); read(qnn);
    }
};

static Json probe(Api& a, Handle dev, Handle backend, int rows, bool softmax, int runs, bool split,
                  bool q8, bool explicit_act, const Block* block, bool early_skip) {
    Context data{a};
    auto ctx = data.ctx;
    constexpr int f32 = 0, f16 = 1, q8_0 = 8;
    const int weight_type = q8 ? q8_0 : f16;
    const int cols = softmax ? 64 : 32;
    auto x = checked(a.new_tensor_2d(ctx, f32, cols, rows), "input");
    Handle w1 = nullptr, w2 = nullptr, out = nullptr, scale = nullptr, skip = x;
    Json result = {{"rows", rows}, {"channels", cols}, {"supported", true}};
    std::vector<Handle> ops;
    auto op = [&](const char* name, Handle t) {
        checked(t, name);
        bool supported = a.backend_dev_supports_op(dev,t);
        result["operations"][name] = supported;
        if (!supported) result["supported"] = false;
        ops.push_back(t);
        return t;
    };
    if (softmax) {
        out = op("softmax", a.soft_max(ctx,x));
    } else {
        w1 = checked(a.new_tensor_2d(ctx, weight_type, 32,128),"expand weights");
        w2 = checked(a.new_tensor_2d(ctx, weight_type,128,32),"contract weights");
        if (block) {
            scale = checked(a.new_tensor_2d(ctx,f32,32,1),"residual scale");
            if (early_skip) skip = op("scaled_skip",a.mul(ctx,x,scale));
        }
        auto hidden = op("expand", a.mul_mat(ctx,w1,x));
        if (explicit_act) {
            auto gate = op("sigmoid",a.sigmoid(ctx,hidden));
            hidden = op("mul",a.mul(ctx,hidden,gate));
        } else {
            hidden = op("silu",a.silu(ctx,hidden));
        }
        auto delta = op("contract",a.mul_mat(ctx,w2,hidden));
        if (block && !early_skip) skip = op("scaled_skip",a.mul(ctx,x,scale));
        out = op("residual",a.add(ctx,delta,skip));
    }
    if (!result.at("supported").get<bool>()) return result;
    std::vector<Handle> graphs;
    // Building the full graph marks every reachable node for execution.
    // ggml_graph_add_node alone does not set GGML_TENSOR_FLAG_COMPUTE.
    auto graph = checked(a.new_graph(ctx),"graph");
    // Queue the independent skip before projection so the projection and
    // residual addition remain adjacent and eligible for backend fusion.
    if (block && early_skip) a.build_forward_expand(graph,skip);
    a.build_forward_expand(graph,out);
    if (split) {
        for (auto node : ops) {
            auto one = checked(a.new_graph(ctx), "split graph");
            a.graph_add_node(one,node);
            graphs.push_back(one);
        }
    } else {
        graphs.push_back(graph);
    }
    result["dispatches"] = graphs.size();
    data.buf = checked(a.backend_alloc_ctx_tensors(ctx,backend),"alloc_ctx_tensors");
    std::vector<float> input(rows*cols), output(rows*cols);
    std::vector<__fp16> first(32*128), second(128*32);
    for (size_t i=0;i<input.size();++i) input[i] = std::sin(float(i)*0.27f)*0.8f;
    auto put = [&](Handle t,const auto& v) {
        size_t size = v.size()*sizeof(v[0]);
        if (a.nbytes(t)!=size) throw std::runtime_error("Unexpected tensor size");
        a.backend_tensor_set(t,v.data(),0,size);
    };
    if (block) {
        put(scale,block->scale);
        input=block->preview;
        first=block->expand;
        second=block->contract;
    }
    put(x,input);
    if (!softmax) {
        if (!block) for (int i=0;i<4096;i++) {
            first[i] = 0.12f*std::cos(i*1.397f);
            second[i] = 0.07f*std::sin(i*0.414f);
        }
        auto upload = [&](Handle tensor, const std::vector<__fp16>& weights, int width) {
            if (!q8) { put(tensor,weights); return; }
            std::vector<float> fp(weights.begin(),weights.end());
            std::vector<uint8_t> packed(34*(fp.size()/32)); // Q8_0 blocks
            if (a.nbytes(tensor)!=packed.size() ||
                a.quantize_chunk(q8_0,fp.data(),packed.data(),0,fp.size()/width,width,nullptr)!=packed.size())
                throw std::runtime_error("Unexpected Q8_0 block format");
            put(tensor,packed);
        };
        upload(w1,first,32);
        upload(w2,second,128);
        result["weights"] = q8 ? "q8_0" : "f16";
        result["reference"] = "fp16 weights, fp32 arithmetic";
    }
    auto compute = [&] {
        for (auto graph : graphs)
            if (a.backend_graph_compute(backend,graph)!=0) throw std::runtime_error("graph_compute failed");
    };
    auto get = [&] {
        if (a.nbytes(out)!=output.size()*sizeof(float)) throw std::runtime_error("Unexpected output");
        a.backend_tensor_get(out,output.data(),0,a.nbytes(out));
    };
#ifdef HEXEN_GGML_PLAN_ONLY
    // The host stub submits descriptors and zeroes outputs. It cannot
    // establish performance, energy consumption or numerical correctness.
    compute();
    result.erase("reference");
    result["simulated"] = true;
    return result;
#else
    for (int i=0;i<4;++i) compute();
    auto measure = [&](bool transfer) {
        std::vector<double> times;
        for (int i=0;i<runs;++i) {
            auto start = Clock::now();
            if (transfer) put(x,input);
            compute();
            if (transfer) get();
            times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
        }
        std::sort(times.begin(),times.end());
        return Json{{"median_us",times[times.size()/2]}, {"p95_us",times[size_t(std::ceil(0.95*runs))-1]}};
    };
    result["resident"] = measure(false);
    result["with_transfers"] = measure(true);
    // Check the actual graph on a second input, including every row.
    for (size_t i=0;i<input.size();++i) input[i] = float(int((i*47+i/43)%101)-50)/64.f;
    if (block) input=block->check;
    put(x,input);
    compute();
    get();
    double maxerr = 0, mse = 0, qnn_max = 0, qnn_squared = 0, ref_squared = 0;
    for (int row=0;row<rows;++row) {
        float hidden[128]{}, denom = 0;
        auto src = input.data()+size_t(row)*cols;
        if (softmax) {
            for (int j=0;j<cols;++j) denom += std::exp(src[j]);
        } else {
            for (int k=0;k<128;++k) {
                float z=0;
                for (int j=0;j<32;++j) z += float(first[k*32+j])*src[j];
                hidden[k] = z/(1.f+std::exp(-z));
            }
        }
        for (int j=0;j<cols;++j) {
            float expected = softmax ? std::exp(src[j])/denom : src[j];
            if (block) expected *= block->scale[j];
            if (!softmax) for (int k=0;k<128;++k) expected += float(second[j*128+k])*hidden[k];
            double diff = std::abs(double(output[size_t(row)*cols+j])-expected);
            if (!std::isfinite(diff)) throw std::runtime_error("Non-finite output");
            if (block && !block->qnn.empty()) {
                size_t idx=size_t(row)*cols+j;
                double delta=double(output[idx])-block->qnn[idx];
                qnn_max=std::max(qnn_max,std::abs(delta));
                qnn_squared+=delta*delta;
                ref_squared+=std::pow(double(expected)-block->qnn[idx],2);
            }
            maxerr = std::max(maxerr,diff);
            mse += diff*diff;
        }
    }
    if (block && !block->qnn.empty()) {
        result["qnn_u16"] = {{"max_abs_error",qnn_max},{"rmse",std::sqrt(qnn_squared/output.size())},
                             {"reference_rmse",std::sqrt(ref_squared/output.size())}};
    }
    result["rmse"] = std::sqrt(mse/output.size());
    result["max_abs_error"] = maxerr;
    result["smoke_pass"] = maxerr < (softmax ? 0.001 : 0.01);
    return result;
#endif
}

// Swin attention core, one independent 8x8 window per GGML head. The learned
// 64x64 relative-position prior is shared across windows. Q/K normalization,
// window packing and static mask preparation take place before measurement.
static Json attention(Api& a, Handle dev, Handle backend, int rows, const std::wstring& mode) {
    const int windows=rows/64;
    if (rows%64 || !windows || (mode!=L"plain" && mode!=L"masked" && mode!=L"flash" && mode!=L"flat" && mode!=L"batch" && mode!=L"blocked"))
        throw std::runtime_error("Expected complete 8x8 attention windows and plain, masked or flash");
    constexpr int f32=0, f16=1, runs=50;
    const bool blocked=mode==L"blocked";
    const bool batch=mode==L"batch", flat=mode==L"flat" || blocked;
    const bool flash=mode==L"flash" || batch, plain=mode==L"plain" || flat;
    _setmode(_fileno(stdin),_O_BINARY);
    std::vector<float> query(rows*32), prior(4096), output(rows*32), reference(rows*32);
    std::vector<__fp16> key(rows*32), value(rows*32), mask(4096);
    float beta=0;
    auto read = [](auto& v) {
        if (!std::cin.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(v[0])))
            throw std::runtime_error("Truncated attention data");
    };
    if (!std::cin.read(reinterpret_cast<char*>(&beta),sizeof(beta)) || !std::isfinite(beta) || beta<=0)
        throw std::runtime_error("Invalid attention temperature");
    read(query); read(key); read(value); read(prior); read(reference);
    for (size_t i=0;i<mask.size();++i) mask[i]=prior[i]*beta;
    // Match the whole-network formulation with a scaled Q and a unit softmax.
    if (flat) {
        for (float& z:query) z*=beta;
        for (float& z:prior) z*=beta;
        beta=1.f;
    }
    Context c{a};
    auto ctx=c.ctx;
    auto tensor=[&](int type) {
        return checked(a.new_tensor_3d(ctx,type,32,64,windows),"attention tensor");
    };
    auto q=tensor(f32), k=tensor(f16);
    auto v=blocked ? checked(a.new_tensor_3d(ctx,f16,64,32,windows),"packed V") : tensor(f16);
    std::vector<__fp16> transposed(blocked ? value.size() : 0);
    auto bias=checked(a.new_tensor_2d(ctx,plain ? f32 : f16,64,64),"attention bias");
    Json result={{"kernel",std::string(mode.begin(),mode.end())},
                 {"windows",windows},{"rows",rows},{"supported",true}};
    auto op=[&](const char* name, Handle node) {
        checked(node,name);
        const bool supported=a.backend_dev_supports_op(dev,node);
        result["operations"][name]=supported;
        if (!supported) result["supported"]=false;
        return node;
    };
    auto reorder=[&](Handle t,int d0,int d1,int d2) {
        auto p=checked(a.permute(ctx,t,d0,d1,d2,3),"attention layout");
        return op("contiguous",a.cont(ctx,p));
    };
    Handle out;
    if (flash) {
        if (batch) {
            q=a.reshape_4d(ctx,q,32,64,1,windows);
            k=a.reshape_4d(ctx,k,32,64,1,windows);
            v=a.reshape_4d(ctx,v,32,64,1,windows);
        }
        auto x=op("flash_attn_ext",a.flash_attn_ext(ctx,q,k,v,bias,beta,0.f,0.f));
        out=batch ? x : reorder(x,0,2,1);
    } else {
        auto logits=op("qk",a.mul_mat(ctx,k,q));
        if (plain) logits=op("bias",a.add(ctx,logits,bias));
        if (flat) logits=a.reshape_2d(ctx,logits,64,rows);
        auto prob=op("softmax",a.soft_max_ext(ctx,logits,plain ? nullptr : bias,beta,0.f));
        if (flat) prob=a.reshape_3d(ctx,prob,64,64,windows);
        auto vt=blocked ? v : reorder(v,1,0,2);
        out=op("av",a.mul_mat(ctx,vt,prob));
    }
    if (!result["supported"].get<bool>()) return result;
    auto graph=checked(a.new_graph(ctx),"attention graph");
    a.build_forward_expand(graph,out);
    c.buf=checked(a.backend_alloc_ctx_tensors(ctx,backend),"attention allocation");
    auto set=[&](Handle t, const auto& vec) {
        const auto size=vec.size()*sizeof(vec[0]);
        if (size!=a.nbytes(t)) throw std::runtime_error("Unexpected attention input size");
        a.backend_tensor_set(t,vec.data(),0,size);
    };
    auto put=[&] {
        set(q,query);
        set(k,key);
        if (blocked) {
            for (int i=0;i<windows;++i) for (int t=0;t<64;++t) for (int j=0;j<32;++j)
                transposed[(i*32+j)*64+t]=value[(i*64+t)*32+j];
            set(v,transposed);
        } else set(v,value);
    };
    if (plain) set(bias,prior); else set(bias,mask);
    put();
    auto compute=[&] {
        if (a.backend_graph_compute(backend,graph)!=0) throw std::runtime_error("Attention execution failed");
    };
#ifdef HEXEN_GGML_PLAN_ONLY
    compute();
    result["simulated"]=true;
#else
    if (a.nbytes(out)!=output.size()*sizeof(float)) throw std::runtime_error("Unexpected attention output size");
    auto get=[&] { a.backend_tensor_get(out,output.data(),0,a.nbytes(out)); };
    for (int i=0;i<4;++i) compute();
    for (bool transfer : {false,true}) {
        std::vector<double> times;
        for (int i=0;i<runs;++i) {
            auto start=Clock::now();
            if (transfer) put();
            compute();
            if (transfer) get();
            times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
        }
        std::sort(times.begin(),times.end());
        result[transfer ? "with_transfers" : "resident"]={{"median_us",times[runs/2]},
            {"p95_us",times[size_t(std::ceil(0.95*runs))-1]}};
    }
    double maxerr=0, sum=0;
    for (size_t i=0;i<output.size();++i) {
        const double e=std::abs(double(output[i])-reference[i]);
        if (!std::isfinite(e)) throw std::runtime_error("Non-finite attention output");
        sum+=e*e;
        maxerr=std::max(maxerr,e);
    }
    result["rmse"]=std::sqrt(sum/output.size());
    result["max_abs_error"]=maxerr;
    result["smoke_pass"]=maxerr<0.01;
#endif
    return result;
}

int wmain(int argc, wchar_t** argv) {
    try {
        if ((argc != 7 && argc != 9 && argc != 10 && argc != 11) || !fs::path(argv[1]).is_absolute())
            throw std::runtime_error("Expected absolute GenieX llama_cpp path, cpu/hexagon, whole/split, rows, f16/q8_0 and silu/sigmoid-mul");
        const bool cpu = std::wstring(argv[2]) == L"cpu";
        const bool split = std::wstring(argv[3]) == L"split";
        const bool explicit_act = std::wstring(argv[6]) == L"sigmoid-mul";
        const bool q8 = std::wstring(argv[5]) == L"q8_0";
        const int band = std::stoi(argv[4]);
        const bool reuse=argc==10 && std::wstring(argv[7])==L"gguf-reuse";
        const bool network=argc==11 && std::wstring(argv[7])==L"network";
        const bool gguf=network || reuse || (argc>=9 && std::wstring(argv[7])==L"gguf");
        if ((argc==10 && !gguf) || (argc==11 && !network)) throw std::runtime_error("Expected GGUF width");
        if (band < 32 || band > (reuse ? 36864 : 8192) || band%32 != 0) throw std::runtime_error("Invalid row count");
        const bool early_skip = argc==9 && std::wstring(argv[7])==L"early";
        std::unique_ptr<Block> block;
        const bool swin=argc==9 && std::wstring(argv[7])==L"attention";
        if (argc==9 && !swin && !gguf) block=std::make_unique<Block>(band,std::wstring(argv[8])==L"qnn");
        const auto root = fs::canonical(argv[1]);
#ifdef HEXEN_GGML_PLAN_ONLY
        if (std::wstring(argv[2])!=L"plan") throw std::runtime_error("Planner requires plan mode");
#else
        if (!cpu && std::wstring(argv[2])!=L"hexagon") throw std::runtime_error("Invalid backend");
        for (auto name : {L"ggml-base.dll",L"ggml-hexagon.dll",L"ggml-cpu.dll",L"libggml-htp-v81.so",L"libggml-htp.cat"}) {
            if (!cpu && std::wstring_view(name)==L"ggml-cpu.dll") continue;
            auto file = fs::canonical(root/name);
            if (file.parent_path()!=root || !fs::is_regular_file(file)) throw std::runtime_error("Incomplete local runtime");
        }
        if (!cpu) {
            // Match the plugin's driver discovery access. Fail before attempting
            // to load FastRPC when Windows denies the service manager query.
            SC_HANDLE scm = OpenSCManagerW(nullptr,nullptr,STANDARD_RIGHTS_READ);
            if (!scm) throw std::runtime_error("Failed to open SCManager. Error: "+std::to_string(GetLastError()));
            CloseServiceHandle(scm);
        }
#endif
        if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS) ||
            !AddDllDirectory(root.c_str()) || !SetEnvironmentVariableW(L"ADSP_LIBRARY_PATH",root.c_str()) ||
            !SetEnvironmentVariableW(L"GGML_HEXAGON_LIBHTP_DIR",root.c_str()))
            throw std::runtime_error("Cannot configure isolated runtime");
        auto load = [&](const wchar_t* name) {
            auto lib = LoadLibraryExW((root/name).c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!lib) throw std::runtime_error("GenieX DLL loading failed " + std::to_string(GetLastError()));
            return lib;
        };
        Api api{load(L"ggml-base.dll")};
        auto plugin = load(cpu ? L"ggml-cpu.dll" : L"ggml-hexagon.dll");
        auto reg = checked(symbol<Handle(*)()>(plugin,cpu ? "ggml_backend_cpu_reg" : "ggml_backend_hexagon_reg")(),
                           cpu ? "CPU registry" : "Hexagon registry");
        auto count = api.backend_reg_dev_count(reg);
        if (!count) throw std::runtime_error("No GGML devices registered");
        auto dev = checked(api.backend_reg_dev_get(reg,0),"Backend device");
        Json report = {{"device",api.backend_dev_name(dev)},{"description",api.backend_dev_description(dev)}};
        std::cerr << report.dump() << std::endl;
        auto backend = checked(api.backend_dev_init(dev,nullptr),"Cannot initialize backend");
        const std::string registry = api.backend_reg_name(reg);
        const std::string device = api.backend_dev_name(dev);
        if (api.backend_get_device(backend)!=dev || api.backend_dev_backend_reg(dev)!=reg ||
            (!cpu && (registry!="HTP" || device.rfind("HTP",0)!=0 || GetModuleHandleW(L"ggml-cpu.dll"))))
            throw std::runtime_error("Unexpected GGML device or fallback backend");
        report["registry"] = registry;
        if (cpu) symbol<void(*)(Handle,int)>(plugin,"ggml_backend_cpu_set_n_threads")(backend,4);
#ifdef HEXEN_GGML_PLAN_ONLY
        report["backend"] = "plan";
#else
        report["backend"] = cpu ? "cpu" : "hexagon";
#endif
        report["split"] = split;
        bool ok = true;
        std::vector<float> band_output;
        if (gguf) {
            if (split || q8) throw std::runtime_error("Unsupported GGUF configuration");
            const std::wstring mode=argv[8];
            if (mode!=L"plain" && mode!=L"flash" && (mode!=L"batch" && !(network &&
                (mode==L"bias" || mode==L"direct" || mode==L"group" || mode==L"half" ||
                 mode==L"scale" || mode==L"strided" || mode==L"pack" || mode==L"combined" || mode==L"selective"))))
                throw std::runtime_error("Invalid attention");
            auto trial=network ? run_network(api,dev,backend,band,std::stoi(argv[9]),fs::path(argv[10]),
                                      std::wstring(argv[2])==L"plan",mode,band_output) :
                                run_swin_block(api,dev,backend,band,mode!=L"plain",mode==L"batch",
                                      std::wstring(argv[3])==L"trace",band_output,
                                      reuse,explicit_act,argc==10 ? std::stoi(argv[9]) : 64);
            ok=trial["unsupported"].empty();
            report["trials"].push_back(trial);
            if (GetModuleHandleW(L"QnnHtp.dll") || GetModuleHandleW(L"QnnSystem.dll") ||
                (!cpu && GetModuleHandleW(L"ggml-cpu.dll")))
                throw std::runtime_error("GGUF isolation check failed");
        } else if (swin) {
            auto result=attention(api,dev,backend,band,argv[8]);
#ifdef HEXEN_GGML_PLAN_ONLY
            ok=result.value("simulated",false);
#else
            ok=result.value("smoke_pass",false);
#endif
            report["trials"].push_back(result);
        } else for (bool softmax : {true,false}) {
            auto result = probe(api,dev,backend,softmax ? 64 : band,softmax,50,split,q8,explicit_act,softmax ? nullptr : block.get(),early_skip);
            result["kernel"] = softmax ? "softmax64" : (block ? "preseta_b00" : "ffn32_128_32");
#ifdef HEXEN_GGML_PLAN_ONLY
            ok &= result.value("simulated",false);
#else
            ok &= result.value("smoke_pass",false);
#endif
            report["trials"].push_back(result);
        }
        api.backend_free(backend);
        if (gguf) {
            _setmode(_fileno(stdout),_O_BINARY);
            std::cout << report.dump() << '\n';
            if (!band_output.empty()) std::cout.write(reinterpret_cast<char*>(band_output.data()),band_output.size()*4);
        } else std::cout << report.dump(2) << std::endl;
        return ok ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
