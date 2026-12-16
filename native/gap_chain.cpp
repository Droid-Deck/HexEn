// Private V81 diagnostic. A linked edge uses one registered ION allocation
// for its producer and every subsequent reader in the same QNN context.
#define wmain hexen_gap_bench_entry
#include "teacher_v35_unified_bench.cpp"
#undef wmain

namespace {
struct Stage {
    std::string name;
    Qnn_GraphHandle_t handle = nullptr;
    TensorPack pack;
    std::vector<Qnn_Tensor_t> inputs, outputs;
    std::vector<double> times;
    struct Transfer { uint8_t* to; const uint8_t* from; size_t bytes; };
    std::vector<Transfer> copies;
};

struct Edge {
    QT* desc;
    Qnn_MemHandle_t handle;
    uint8_t* ptr;
    size_t size;
    unsigned readers = 0;
};

Json run(const fs::path& root, const fs::path& io, int calls, bool copy) {
    UnifiedRuntime rt(qnn_dep_check::resolve_qnn_sdk_dir());
    auto session = readjson(root/"session.json");
    auto bin = readbytes(root/"context/context.bin");
    auto info = inspectAllGraphs(rt,bin);
    Qnn_ContextHandle_t ctx = nullptr;
    qcheck(rt.api.contextCreateFromBinary(rt.backend,nullptr,nullptr,bin.data(),bin.size(),&ctx,nullptr),"load");
    struct Context {
        UnifiedRuntime& rt;
        Qnn_ContextHandle_t ctx;
        ~Context() { rt.api.contextFree(ctx,nullptr); }
    } guard{rt,ctx};
    PerfGuard power(rt,session.at("graph_options"));
    if (!power.active || !power.rpc_submitted || !power.dcvs_submitted || !power.hmx_timeout_submitted ||
        power.set_status!=QNN_SUCCESS || power.hmx_timeout_status!=QNN_SUCCESS)
        throw std::runtime_error("Power controls unavailable");
    std::deque<Stage> stages;
    std::unordered_map<std::string,Edge> edges;
    qnn_ion_shm::IonSharedManager ion;
    if (!ion.init(rt.api,ctx)) throw std::runtime_error("ION unavailable");
    struct Registry {
        qnn_ion_shm::IonSharedManager& ion;
        ~Registry() { ion.release(); }
    } registry{ion};
    uint8_t* input = nullptr;
    size_t input_size=0, handoff_bytes=0;
    for (const auto& item : session.at("graphs")) {
        auto& s=stages.emplace_back();
        s.name=item.at("name").get<std::string>();
        auto g=std::find_if(info.begin(),info.end(),[&](auto& e){return e.name==s.name;});
        if (g==info.end()) throw std::runtime_error("Missing graph");
        qcheck(rt.api.graphRetrieve(ctx,s.name.c_str(),&s.handle),"retrieve");
        s.pack.load(root/item.at("graph").get<std::string>(),false);
        auto allocate=[&](QT* t,Qnn_Tensor_t& q,size_t bytes){
            auto p=static_cast<uint8_t*>(ion.register_tensor(q,t->dims.data(),uint32_t(t->dims.size()),q.v1.dataType,bytes));
            if(!p) throw std::runtime_error("ION registration failed");
            return p;
        };
        for(size_t i=0;i<s.pack.it.size();++i) {
            auto t=s.pack.it[i];
            auto& data=s.pack.ib[i];
            t->t.v1.id=g->in_ids.at(t->name);
            auto q=gate_buffer(t->t,data.data(),data.size());
            if(stages.size()==1) {
                if(input) throw std::runtime_error("Expected a single external input");
                input=allocate(t,q,data.size());
                input_size=data.size();
            } else {
                auto& e=edges.at(t->name);
                auto d=e.desc;
                if(t->dims!=d->dims || t->bits!=d->bits || t->sign!=d->sign ||
                   t->scale!=d->scale || t->zp!=d->zp || data.size()!=e.size)
                    throw std::runtime_error("Incompatible join: "+t->name);
                if(copy) s.copies.push_back({allocate(t,q,e.size),e.ptr,e.size});
                else {
                    q.v1.memType=QNN_TENSORMEMTYPE_MEMHANDLE;
                    q.v1.memHandle=e.handle;
                }
                ++e.readers;
                handoff_bytes+=e.size;
            }
            s.inputs.push_back(q);
        }
        for(size_t i=0;i<s.pack.ot.size();++i) {
            auto t=s.pack.ot[i];
            auto& data=s.pack.ob[i];
            t->t.v1.id=g->out_ids.at(t->name);
            auto q=gate_buffer(t->t,data.data(),data.size());
            auto ptr=allocate(t,q,data.size());
            if(!edges.emplace(t->name,Edge{t,q.v1.memHandle,ptr,data.size()}).second)
                throw std::runtime_error("Multiple writers: "+t->name);
            s.outputs.push_back(q);
        }
        s.times.reserve(calls);
    }
    if(!input || stages.back().pack.ot.size()!=1) throw std::runtime_error("Bad external I/O");
    auto& out=edges.at(stages.back().pack.ot[0]->name);
    for(const auto& kv:edges)
        if(&kv.second!=&out && !kv.second.readers) throw std::runtime_error("Unconsumed cut");
    auto spec=readjson(io);
    std::vector<std::vector<uint8_t>> frames;
    for(const auto& f:spec.at("frames")) {
        frames.push_back(readbytes(io.parent_path()/f.get<std::string>()));
        if(frames.back().size()!=input_size) throw std::runtime_error("Bad frame size");
    }
    if(frames.empty() || size_t(calls)<frames.size()) throw std::runtime_error("Insufficient frames");
    std::vector<double> total,transfer;
    Json result={{"copy",copy},{"handoff_bytes",handoff_bytes},{"warmup",10},{"hashes",Json::array()}};
    for(int i=-10;i<calls;++i) {
        const size_t index=size_t(i<0 ? i+10 : i)%frames.size();
        std::memcpy(input,frames[index].data(),input_size);
        double begin=now_ms(),copy_ms=0;
        for(auto& s:stages) {
            const double start=now_ms();
            for(auto& t:s.copies) std::memcpy(t.to,t.from,t.bytes);
            const double invoke=now_ms();
            if(!s.copies.empty()) copy_ms+=invoke-start;
            auto rc=rt.api.graphExecute(s.handle,s.inputs.data(),uint32_t(s.inputs.size()),
                                        s.outputs.data(),uint32_t(s.outputs.size()),nullptr,nullptr);
            const double finish=now_ms();
            qcheck(rc,"execute");
            if(i>=0) s.times.push_back(finish-invoke);
        }
        const double end=now_ms();
        if(i>=0) {
            total.push_back(end-begin);
            transfer.push_back(copy_ms);
            auto hash=hashbytes(std::vector<uint8_t>(out.ptr,out.ptr+out.size));
            if(size_t(i)<frames.size()) result["hashes"].push_back(hash);
            else if(result["hashes"][index]!=hash) throw std::runtime_error("Non-repeatable output");
        }
    }
    result["total"]=stats_from_vec(total);
    result["times"]=total;
    result["transfer"]=stats_from_vec(transfer);
    for(auto& s:stages) result["stages"][s.name]=stats_from_vec(s.times);
    return result;
}
}

int wmain(int argc,wchar_t** argv) {
    try {
        if(argc!=6) throw std::runtime_error("Expect context, input JSON, calls, copy flag, report");
        int calls=std::stoi(argv[3]);
        if(calls<4 || calls>1000) throw std::runtime_error("Invalid call count");
        savejson(argv[5],run(argv[1],argv[2],calls,std::stoi(argv[4])!=0));
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<std::endl;
        return 1;
    }
}
