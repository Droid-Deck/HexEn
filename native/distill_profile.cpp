// Standalone developer diagnostic. Use the same context reader and ION bindings as the bench.
#define wmain hexen_bench_entry
#include "teacher_v35_unified_bench.cpp"
#undef wmain

namespace {
struct Completion {
    HANDLE event = CreateEventW(nullptr,FALSE,FALSE,nullptr);
    Qnn_ErrorHandle_t status = QNN_SUCCESS;
    ~Completion() { if (event) CloseHandle(event); }
    static void done(void *opaque,Qnn_NotifyStatus_t status) {
        auto& self=*static_cast<Completion*>(opaque);
        self.status=status.error;
        SetEvent(self.event);
    }
};

void collect(UnifiedRuntime& rt, Json& events, QnnProfile_EventId_t id, unsigned depth=0) {
    if (depth>8) throw std::runtime_error("Unexpected profiling event nesting");
    QnnProfile_EventData_t data=QNN_PROFILE_EVENT_DATA_INIT;
    qcheck(rt.api.profileGetEventData(id,&data),"profileGetEventData");
    events.push_back({{"label",data.identifier?data.identifier:""},{"type",data.type},
                      {"unit",data.unit},{"value",data.value},{"depth",depth}});
    const QnnProfile_EventId_t *children=nullptr;
    uint32_t count=0;
    qcheck(rt.api.profileGetSubEvents(id,&children,&count),"profileGetSubEvents");
    for (uint32_t i=0;i<count;++i) collect(rt,events,children[i],depth+1);
}

Json profile(const fs::path& home, const std::string& graph, int runs, bool detailed, const fs::path& io) {
    UnifiedRuntime rt(qnn_dep_check::resolve_qnn_sdk_dir());
    auto session=readjson(home/"session.json");
    auto bin=readbytes(home/"context/context.bin");
    auto graphs=inspectAllGraphs(rt,bin);
    auto it=std::find_if(graphs.begin(),graphs.end(),[&](auto& g){return g.name==graph;});
    if (it==graphs.end()) throw std::runtime_error("Graph absent");
    Qnn_ContextHandle_t ctx=nullptr;
    qcheck(rt.api.contextCreateFromBinary(rt.backend,nullptr,nullptr,bin.data(),bin.size(),&ctx,nullptr),"context");
    struct Guard {
        UnifiedRuntime& rt;
        Qnn_ContextHandle_t ctx;
        ~Guard() {rt.api.contextFree(ctx,nullptr);}
    } guard{rt,ctx};
    PerfGuard power(rt,session.at("graph_options"));
    if (!power.active || !power.rpc_submitted || !power.dcvs_submitted || !power.hmx_timeout_submitted ||
        power.set_status!=QNN_SUCCESS || power.hmx_timeout_status!=QNN_SUCCESS)
        throw std::runtime_error("Missing power vote");
    Qnn_GraphHandle_t handle=nullptr;
    qcheck(rt.api.graphRetrieve(ctx,graph.c_str(),&handle),"graphRetrieve");
    TensorPack pack;
    for (auto& g:session.at("graphs")) if (g.at("name")==graph) {
        fs::path dir=g.at("graph").get<std::string>();
        pack.load(fs::exists(dir/"tensors.txt") ? dir : home/dir,false);
    }
    qnn_ion_shm::IonSharedManager ion;
    if (!ion.init(rt.api,ctx)) throw std::runtime_error("ION not available");
    auto bind=[&](auto *t, auto& ids, auto& bytes, bool input) {
        t->t.v1.id=ids.at(t->name);
        auto q=gate_buffer(t->t,bytes.data(),bytes.size());
        auto p=static_cast<uint8_t*>(ion.register_tensor(q,t->dims.data(),uint32_t(t->dims.size()),
                                                       q.v1.dataType,bytes.size()));
        if (!p) throw std::runtime_error("ION registration failed");
        if (input) for (size_t i=0;i<bytes.size();++i) p[i]=uint8_t(i*131u);
        return std::make_pair(q,p);
    };
    if (!io.empty()) {
        auto spec=readjson(io);
        std::vector<Qnn_Tensor_t> qi,qo;
        std::vector<uint8_t*> inputs,outputs;
        for(size_t i=0;i<pack.it.size();++i) {
            auto entry=bind(pack.it[i],it->in_ids,pack.ib[i],true);
            qi.push_back(entry.first); inputs.push_back(entry.second);
        }
        for(size_t i=0;i<pack.ot.size();++i) {
            auto entry=bind(pack.ot[i],it->out_ids,pack.ob[i],false);
            qo.push_back(entry.first); outputs.push_back(entry.second);
        }
        Json result={{"graph",graph},{"ion",true},{"frames",Json::array()}};
        if (spec.value("timed",false)) {
            // Keep disk, heap allocations and input copies outside graphExecute.
            const auto& frames=spec.at("frames");
            if (frames.size()<2 || inputs.size()!=1 || outputs.size()!=1 || runs<2)
                throw std::runtime_error("Timing needs multiple frames and a single clean I/O pair");
            std::vector<std::vector<uint8_t>> data;
            for(const auto& f:frames) {
                data.push_back(readbytes(io.parent_path()/f.at("in").at(pack.it[0]->name).get<std::string>()));
                if(data.back().size()!=pack.ib[0].size()) throw std::runtime_error("Wrong replay size");
            }
            std::vector<double> times;
            for(int i=-10;i<runs;++i) {
                size_t frame=size_t(i<0 ? i+10 : i)%data.size();
                std::memcpy(inputs[0],data[frame].data(),data[frame].size());
                double begin=now_ms();
                auto rc=rt.api.graphExecute(handle,qi.data(),1,qo.data(),1,nullptr,nullptr);
                double elapsed=now_ms()-begin;
                qcheck(rc,"clean replay");
                if(i>=0) times.push_back(elapsed);
                if(i>=0 && size_t(i)<data.size()) {
                    std::vector<uint8_t> bytes(outputs[0],outputs[0]+pack.ob[0].size());
                    result["frames"].push_back(hashbytes(bytes));
                }
            }
            result["times"]=times;
            result["qnn_ms"]=stats_from_vec(times);
            ion.release();
            return result;
        }
        for(auto& frame:spec.at("frames")) {
            for(size_t i=0;i<inputs.size();++i) {
                auto data=readbytes(io.parent_path()/frame.at("in").at(pack.it[i]->name).get<std::string>());
                if(data.size()!=pack.ib[i].size()) throw std::runtime_error("Incorrect cut input size");
                std::memcpy(inputs[i],data.data(),data.size());
            }
            qcheck(rt.api.graphExecute(handle,qi.data(),uint32_t(qi.size()),qo.data(),uint32_t(qo.size()),nullptr,nullptr),"cut replay");
            Json row=Json::object();
            for(size_t i=0;i<outputs.size();++i) {
                auto name=pack.ot[i]->name;
                auto file=io.parent_path()/frame.at("out").at(name).get<std::string>();
                std::vector<uint8_t> data(outputs[i],outputs[i]+pack.ob[i].size());
                writevec(file,data);
                row[name]=hashbytes(data);
            }
            result["frames"].push_back(row);
        }
        ion.release();
        return result;
    }
    if (pack.it.size()!=1 || pack.ot.size()!=1) throw std::runtime_error("Profile requires one input and output");
    auto in=bind(pack.it[0],it->in_ids,pack.ib[0],true);
    auto out=bind(pack.ot[0],it->out_ids,pack.ob[0],false);
    auto run=[&](Qnn_ProfileHandle_t p) {
        qcheck(rt.api.graphExecute(handle,&in.first,1,&out.first,1,p,nullptr),"graphExecute");
    };
    for (int i=0;i<10;++i) run(nullptr);
    std::vector<uint8_t> expected(out.second,out.second+pack.ob[0].size());
    Json result={{"graph",graph},{"sha256",hashbytes(expected)},{"ion",true}};
    Completion completion;
    if (!completion.event) throw std::runtime_error("Event creation failed");
    for (int i=0;i<runs;++i) {
        Qnn_ProfileHandle_t p=nullptr;
        qcheck(rt.api.profileCreate(rt.backend,detailed ? QNN_PROFILE_LEVEL_DETAILED : QNN_PROFILE_LEVEL_BASIC,&p),"profileCreate");
        auto start=now_ms();
        run(p);
        Json sample={{"blocking_ms",now_ms()-start},{"events",Json::array()}};
        const QnnProfile_EventId_t *events=nullptr;
        uint32_t count=0;
        qcheck(rt.api.profileGetEvents(p,&events,&count),"profileGetEvents");
        for (uint32_t j=0;j<count;++j) collect(rt,sample["events"],events[j]);
        qcheck(rt.api.profileFree(p),"profileFree");
        if (rt.api.graphExecuteAsync && !result.contains("async_error")) {
            auto begin=now_ms();
            auto status=rt.api.graphExecuteAsync(handle,&in.first,1,&out.first,1,nullptr,nullptr,
                                                 Completion::done,&completion);
            auto submitted=now_ms();
            if (status==QNN_SUCCESS) {
                if (WaitForSingleObject(completion.event,INFINITE)!=WAIT_OBJECT_0)
                    throw std::runtime_error("Completion wait failed");
                sample["wait_ms"]=now_ms()-submitted;
                sample["submit_ms"]=submitted-begin;
                qcheck(completion.status,"completion");
                if (!std::equal(expected.begin(),expected.end(),out.second))
                    throw std::runtime_error("Asynchronous output mismatch");
            } else result["async_error"]=uint64_t(status);
        }
        result["runs"].push_back(sample);
    }
    ion.release();
    return result;
}
}

int wmain(int argc,wchar_t** argv) {
    try {
        if ((argc!=5 && argc!=6) || std::stoi(argv[3])<1 || std::stoi(argv[3])>100)
            throw std::runtime_error("Expected context directory, graph, runs, output.json");
        const bool detailed=argc==6 && std::wstring(argv[5])==L"--detail";
        savejson(argv[4],profile(argv[1],fs::path(argv[2]).string(),std::stoi(argv[3]),detailed,
                                 argc==6 && !detailed ? fs::path(argv[5]) : fs::path{}));
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
