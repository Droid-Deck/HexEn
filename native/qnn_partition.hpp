#pragma once
// Optional, explicitly named subgraphs within a single unified context.
// No edges are registered for ordinary one-graph slots.
#include <array>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

class QnnPartition {
    struct Step {
        std::string name;
        Qnn_GraphHandle_t graph = nullptr;
        std::vector<Qnn_Tensor_t> inputs, outputs;
        bool found = false;
    };
    struct Desc {
        std::string name;
        std::array<uint32_t,4> dims;
    };
    std::vector<Step> steps_;
    std::deque<Desc> storage_;

    template<class T>
    Qnn_Tensor_t own(const T& src, Qnn_TensorType_t type) {
        if (!src.name || src.rank != 4 || !src.dimensions || src.dimensions[0] != 1 ||
            src.dataType != QNN_DATATYPE_UFIXED_POINT_16 ||
            src.quantizeParams.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET)
            throw std::runtime_error("Partition edge requires batch-one U16 and scalar encoding");
        auto& d = storage_.emplace_back();
        d.name = src.name;
        std::copy_n(src.dimensions,4,d.dims.begin());
        Qnn_Tensor_t t = QNN_TENSOR_INIT;
        t.v1.name = d.name.c_str();
        t.v1.id = src.id;
        t.v1.type = type;
        t.v1.dataType = src.dataType;
        t.v1.rank = 4;
        t.v1.dimensions = d.dims.data();
        t.v1.quantizeParams = src.quantizeParams;
        t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        return t;
    }
    Qnn_Tensor_t take(const Qnn_Tensor_t& t, Qnn_TensorType_t type) {
        if (t.version == QNN_TENSOR_VERSION_1) return own(t.v1,type);
        if (t.version == QNN_TENSOR_VERSION_2) return own(t.v2,type);
        throw std::runtime_error("Unknown partition tensor version");
    }
    static void connect(Qnn_Tensor_t& dest, const Qnn_Tensor_t& src) {
        auto& a = dest.v1;
        const auto& b = src.v1;
        const auto& x = a.quantizeParams.scaleOffsetEncoding;
        const auto& y = b.quantizeParams.scaleOffsetEncoding;
        if (std::strcmp(a.name,b.name) || a.dataType!=b.dataType || a.rank!=b.rank ||
            !std::equal(a.dimensions,a.dimensions+a.rank,b.dimensions) ||
            x.offset!=y.offset || std::abs(x.scale-y.scale)>1e-6f*std::abs(y.scale) ||
            b.memType!=QNN_TENSORMEMTYPE_MEMHANDLE || !b.memHandle)
            throw std::runtime_error("Incompatible partition edge");
        a.memHandle=b.memHandle;
    }

public:
    explicit QnnPartition(const std::vector<std::string>& names) {
        if (names.size()<2 || names.size()>32) throw std::runtime_error("Bad partition length");
        for (const auto& name:names) {
            if (name.empty() || std::any_of(steps_.begin(),steps_.end(),[&](const auto& s){return s.name==name;}))
                throw std::runtime_error("Invalid partition graph name");
            steps_.push_back(Step{name});
        }
    }
    void inspect(const char* name, Qnn_Tensor_t* ins, uint32_t ni, Qnn_Tensor_t* outs, uint32_t no) {
        for (auto& s:steps_) if (name && s.name==name) {
            if (s.found || !ni || !no || !ins || !outs) throw std::runtime_error("Bad partition I/O");
            for (uint32_t i=0;i<ni;++i) s.inputs.push_back(take(ins[i],QNN_TENSOR_TYPE_APP_WRITE));
            for (uint32_t i=0;i<no;++i) s.outputs.push_back(take(outs[i],QNN_TENSOR_TYPE_APP_READ));
            s.found=true;
        }
    }
    Qnn_GraphHandle_t retrieve(QNN_INTERFACE_VER_TYPE& api, Qnn_ContextHandle_t ctx) {
        for (auto& s:steps_) {
            if (!s.found || api.graphRetrieve(ctx,s.name.c_str(),&s.graph)!=QNN_SUCCESS)
                throw std::runtime_error("Missing partition graph: "+s.name);
        }
        return steps_.front().graph;
    }
    void bind(qnn_ion_shm::IonSharedManager& ion, const Qnn_Tensor_t& input, const Qnn_Tensor_t& output) {
        std::unordered_map<std::string,Qnn_Tensor_t*> edges;
        std::unordered_map<std::string,size_t> readers;
        size_t total=0;
        if (steps_.front().inputs.size()!=1 || steps_.back().outputs.size()!=1)
            throw std::runtime_error("Unexpected external partition boundaries");
        for (auto& s:steps_) {
            for (auto& t:s.inputs) {
                if (&s==&steps_.front()) connect(t,input);
                else {
                    connect(t,*edges.at(t.v1.name));
                    ++readers[t.v1.name];
                }
            }
            for (auto& t:s.outputs) {
                if (&s==&steps_.back()) {
                    connect(t,output);
                    continue;
                }
                if (!edges.emplace(t.v1.name,&t).second) throw std::runtime_error("Duplicate edge producer");
                size_t bytes=sizeof(uint16_t);
                for (unsigned i=0;i<4;++i) {
                    const size_t n=t.v1.dimensions[i];
                    if (!n || n>(64u<<20)/bytes) throw std::runtime_error("Oversized partition edge");
                    bytes*=n;
                }
                total+=bytes;
                if (total>(256u<<20) || !ion.register_tensor(t,t.v1.dimensions,4,t.v1.dataType,bytes))
                    throw std::runtime_error("Cannot allocate partition ION edge");
            }
        }
        if (edges.size()!=readers.size()) throw std::runtime_error("Unused partition edge");
    }
    Qnn_ErrorHandle_t execute(QNN_INTERFACE_VER_TYPE& api) {
        for (auto& s:steps_) {
            const auto rc=api.graphExecute(s.graph,s.inputs.data(),uint32_t(s.inputs.size()),
                                           s.outputs.data(),uint32_t(s.outputs.size()),nullptr,nullptr);
            if (rc!=QNN_SUCCESS) return rc;
        }
        return QNN_SUCCESS;
    }
};
