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

Json profile(const fs::path& home, const std::string& graph, int runs) {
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
    if (!ion.init(rt.api,ctx) || pack.it.size()!=1 || pack.ot.size()!=1)
        throw std::runtime_error("Expected one ION input/output");
    auto bind=[&](auto *t, auto& ids, auto& bytes, bool input) {
        t->t.v1.id=ids.at(t->name);
        auto q=gate_buffer(t->t,bytes.data(),bytes.size());
        auto p=static_cast<uint8_t*>(ion.register_tensor(q,t->dims.data(),uint32_t(t->dims.size()),
                                                       q.v1.dataType,bytes.size()));
        if (!p) throw std::runtime_error("ION registration failed");
        if (input) for (size_t i=0;i<bytes.size();++i) p[i]=uint8_t(i*131u);
        return std::make_pair(q,p);
    };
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
        qcheck(rt.api.profileCreate(rt.backend,QNN_PROFILE_LEVEL_BASIC,&p),"profileCreate");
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
        if (argc!=5 || std::stoi(argv[3])<1 || std::stoi(argv[3])>100)
            throw std::runtime_error("Expected context directory, graph, runs, output.json");
        savejson(argv[4],profile(argv[1],fs::path(argv[2]).string(),std::stoi(argv[3])));
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
