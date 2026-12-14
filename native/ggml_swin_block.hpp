#pragma once
// Private experimental GGUF v3 architecture for Preset A C32 blocks.
// The model is loaded from memory. Nothing is delegated to a device scheduler.
struct FileParams { bool no_alloc; Handle* ctx; };
struct GgufReader {
    HMODULE lib;
#define GF(n,r,...) r (*n)(__VA_ARGS__)=symbol<decltype(n)>(lib,"gguf_" #n)
    GF(init_from_buffer,Handle,const void*,size_t,FileParams);
    GF(free,void,Handle);
    GF(get_version,uint32_t,Handle);
    GF(get_n_tensors,int64_t,Handle);
    GF(get_data_offset,size_t,Handle);
    GF(find_key,int64_t,Handle,const char*);
    GF(get_kv_type,int,Handle,int64_t);
    GF(get_val_str,const char*,Handle,int64_t);
    GF(get_val_f32,float,Handle,int64_t);
    GF(find_tensor,int64_t,Handle,const char*);
    GF(get_tensor_ne,const int64_t*,Handle,int64_t);
    GF(get_tensor_type,int,Handle,int64_t);
    GF(get_tensor_offset,size_t,Handle,int64_t);
    GF(get_tensor_size,size_t,Handle,int64_t);
#undef GF
    Handle file = nullptr;
    ~GgufReader() { if (file) free(file); }
};

// The graph allocator can recycle intermediates, never the persistent inputs.
struct ScratchGraph {
    Api& api;
    Handle alloc = nullptr;
    ~ScratchGraph() { if (alloc) api.gallocr_free(alloc); }
};

// Packed order is window, y within window, x within window. Map each destination
// pixel to its source. The final, isolated window always stays zero because
// the projections have no biases. Never sample contextualized padding as zero.
struct Grid {
    int width, height, dx, dy;
    int pitch() const { return width + (dx ? 8 : 0); }
    int pixels() const { return pitch() * (height + (dy ? 8 : 0)); }
    int at(int x,int y) const {
        x+=dx;
        y+=dy;
        return ((y/8)*(pitch()/8)+x/8)*64 + (y%8)*8 + x%8;
    }
    std::vector<int32_t> indices(const Grid& src,bool last) const {
        std::vector<int32_t> ids(pixels()+(last ? 0 : 64),src.pixels());
        for (int y=0;y<height;++y)
            for (int x=0;x<width;++x) ids[at(x,y)]=src.at(x,y);
        return ids;
    }
};

static Json run_swin_block(Api& a, Handle dev, Handle backend, int rows, bool flash, bool batch, bool trace,
                           std::vector<float>& output, bool reuse, bool explicit_act, int width) {
    if (rows<64 || rows%64) throw std::runtime_error("Expected complete windows");
    _setmode(_fileno(stdin),_O_BINARY);
    uint32_t bytes=0;
    if (!std::cin.read(reinterpret_cast<char*>(&bytes),4) || bytes<32 || bytes>1024*1024)
        throw std::runtime_error("Invalid GGUF length");
    std::vector<uint8_t> raw(bytes);
    std::vector<float> input(rows*32);
    if (!std::cin.read(reinterpret_cast<char*>(raw.data()),bytes) ||
        !std::cin.read(reinterpret_cast<char*>(input.data()),input.size()*4))
        throw std::runtime_error("Truncated GGUF or feature band");
    GgufReader reader{a.base};
    Handle file=reader.file=checked(reader.init_from_buffer(raw.data(),raw.size(),{true,nullptr}),"GGUF parse failed");
    auto arch=reader.find_key(file,"general.architecture");
    if (arch<0 || reader.get_kv_type(file,arch)!=8 ||
        reader.get_version(file)!=3) throw std::runtime_error("Wrong GGUF format");
    const std::string model=reader.get_val_str(file,arch);
    const bool encoder=model=="hexen-swin-enc1";
    if ((!encoder && model!="hexen-swin-b00") || reader.get_n_tensors(file)!=(encoder ? 40 : 10))
        throw std::runtime_error("Wrong GGUF architecture, schema or version");
    if (encoder && (width<8 || width>256 || width%8 || rows%(8*width) || rows/width>144))
        throw std::runtime_error("Expected complete encoder windows up to 256x144");
    std::string prefix;
    auto scalar=[&](const char* key) {
        auto field="hexen."+prefix+key;
        auto name=field.c_str();
        auto id=reader.find_key(file,name);
        if (id<0 || reader.get_kv_type(file,id)!=6) throw std::runtime_error(name);
        float v=reader.get_val_f32(file,id);
        if (!std::isfinite(v) || v<=0) throw std::runtime_error(name);
        return v;
    };
    Context data{a},c{a};
    ScratchGraph scratch{a};
    auto ctx=c.ctx;
    constexpr int F=0,H=1;
    struct Param { Handle tensor; size_t offset,size; };
    std::vector<Param> params;
    auto weight=[&](const char* key,int type,int cols,int n) {
        auto field=prefix+key;
        auto name=field.c_str();
        auto i=reader.find_tensor(file,name);
        if (i<0 || reader.get_tensor_type(file,i)!=type) throw std::runtime_error(name);
        auto dims=reader.get_tensor_ne(file,i);
        size_t begin=reader.get_data_offset(file), off=reader.get_tensor_offset(file,i);
        size_t size=reader.get_tensor_size(file,i);
        if (dims[0]!=cols || dims[1]!=n || dims[2]!=1 || dims[3]!=1 ||
            begin>bytes || off>bytes-begin || size>bytes-begin-off ||
            size!=size_t(cols)*n*(type==H?2:4)) throw std::runtime_error(name);
        auto t=checked(a.new_tensor_2d(data.ctx,type,cols,n),name);
        params.push_back({t,begin+off,size});
        return t;
    };
    if (encoder) input.resize(input.size()+64*32,0.f);
    auto input_tensor=checked(a.new_tensor_2d(data.ctx,F,32,input.size()/32),"feature band");
    auto g=checked(a.new_graph(ctx),"graph");
    struct Map { Handle tensor; std::vector<int32_t> indices; };
    std::vector<Map> maps;
    const int height=encoder ? rows/width : 0;
    const Grid grids[]={{width,height,0,0},{width,height,4,4},{width,height,4,0},{width,height,0,4}};
    auto repack=[&](Handle src,const Grid& from,const Grid& to,bool last) {
        auto ids=to.indices(from,last);
        auto index=checked(a.new_tensor_2d(data.ctx,26,ids.size(),1),"I32 gather indices");
        maps.push_back({index,std::move(ids)});
        return checked(a.get_rows(ctx,src,index),"window repack");
    };
    Handle out=input_tensor;
    for (int block=0;block<(encoder ? 4 : 1);++block) {
        if (encoder) prefix="b0"+std::to_string(block+1)+".";
        const float eps=scalar("epsilon"), beta=scalar("beta");
        const int count=encoder ? grids[block].pixels()+64 : rows;
        auto x=block ? repack(out,grids[block-1],grids[block],false) : out;
        auto fs=weight("ffn.scale",F,32,1);
        auto w1=weight("ffn.up",H,32,128);
        auto w2=weight("ffn.down",H,128,32);
        auto as=weight("attn.scale",F,32,1);
        auto qw=weight("attn.q",H,32,32), kw=weight("attn.k",H,32,32), vw=weight("attn.v",H,32,32);
        auto proj=weight("attn.out",H,32,32);
        auto bias=flash ? nullptr : weight("attn.bias",F,64,64);
        auto mask=flash ? weight("attn.mask",H,64,64) : nullptr;
        auto skip=a.mul(ctx,x,fs);
        a.build_forward_expand(g,skip);
        auto hidden=a.mul_mat(ctx,w1,x);
        auto act=explicit_act ? a.mul(ctx,hidden,a.sigmoid(ctx,hidden)) : a.silu(ctx,hidden);
        auto f=a.add(ctx,a.mul_mat(ctx,w2,act),skip);
        auto residual=a.mul(ctx,f,as);
        a.build_forward_expand(g,residual);
        auto q=a.mul_mat(ctx,qw,f), k=a.mul_mat(ctx,kw,f), v=a.mul_mat(ctx,vw,f);
        // Group the three projections before consuming any result.
        for (Handle node : {q,k,v}) a.build_forward_expand(g,node);
        // With one head, indexing windows by batch makes flash output
        // contiguous in window order. No transpose or materialization.
        auto window=[&](Handle t) {
            return batch ? a.reshape_4d(ctx,t,32,64,1,count/64) : a.reshape_3d(ctx,t,32,64,count/64);
        };
        q=window(a.l2_norm(ctx,q,eps));
        k=window(a.cast(ctx,a.l2_norm(ctx,k,eps),H));
        v=window(a.cast(ctx,v,H));
        Handle attended=nullptr;
        if (flash) {
            auto y=a.flash_attn_ext(ctx,q,k,v,mask,beta,0.f,0.f);
            attended=batch ? y : a.cont(ctx,a.permute(ctx,y,0,2,1,3));
        } else {
            auto logits=a.add(ctx,a.mul_mat(ctx,k,q),bias);
            auto prob=a.soft_max_ext(ctx,logits,nullptr,beta,0.f);
            auto vt=a.cont(ctx,a.permute(ctx,v,1,0,2,3));
            attended=a.mul_mat(ctx,vt,prob);
        }
        out=a.add(ctx,a.mul_mat(ctx,proj,a.reshape_2d(ctx,attended,32,count)),residual);
        a.build_forward_expand(g,out);
    }
    if (encoder) {
        out=repack(out,grids[3],grids[0],true);
        a.build_forward_expand(g,out);
    }
    a.set_output(out);
    Json unsupported=Json::array();
    const int nodes=a.graph_n_nodes(g);
    for (int i=0;i<nodes;i++) {
        auto node=a.graph_node(g,i);
        if (!a.backend_dev_supports_op(dev,node))
            unsupported.push_back({{"index",i},{"op",a.op_desc(node)}});
    }
    Json result={{"kernel",encoder?"preset-a.encoder1":"preset-a.b00"},
                 {"allocator",reuse?"reuse":"static"},{"activation",explicit_act?"sigmoid-mul":"silu"},{"attention",batch?"batch":flash?"flash":"plain"},
                 {"rows",rows},{"nodes",nodes},{"unsupported",unsupported},{"dispatches",0}};
    if (!unsupported.empty()) return result;
    data.buf=checked(a.backend_alloc_ctx_tensors(data.ctx,backend),"persistent device memory");
    size_t persistent=a.backend_buffer_get_size(data.buf), temporary;
    if (reuse) {
        scratch.alloc=checked(a.gallocr_new(a.backend_get_default_buffer_type(backend)),"graph allocator");
        if (!a.gallocr_alloc_graph(scratch.alloc,g)) throw std::runtime_error("graph allocation failed");
        temporary=a.gallocr_get_buffer_size(scratch.alloc,0);
    } else {
        c.buf=checked(a.backend_alloc_ctx_tensors(ctx,backend),"static graph memory");
        temporary=a.backend_buffer_get_size(c.buf);
    }
    result["persistent_bytes"]=persistent;
    result["intermediate_bytes"]=temporary;
    result["buffer_bytes"]=persistent+temporary;
    result["gathers"]=maps.size();
    for (const auto& m:maps) a.backend_tensor_set(m.tensor,m.indices.data(),0,m.indices.size()*4);
    for (const auto& p:params) a.backend_tensor_set(p.tensor,raw.data()+p.offset,0,p.size);
    auto put=[&]{ a.backend_tensor_set(input_tensor,input.data(),0,input.size()*sizeof(float)); };
    auto compute=[&]{
        if (a.backend_graph_compute(backend,g)!=0) throw std::runtime_error("GGUF compute failed");
    };
    put();
    result["dispatches"]=1;
#ifdef HEXEN_GGML_PLAN_ONLY
    compute();
    result["simulated"]=true;
#else
    output.resize(rows*32);
    auto get=[&]{ a.backend_tensor_get(out,output.data(),0,output.size()*sizeof(float)); };
    if (trace) {
        compute();
        get();
        result["trace"]=true;
    } else {
        for (int i=0;i<4;i++) compute();
        for (bool io : {false,true}) {
            std::vector<double> times;
            for (int i=0;i<50;++i) {
                const auto start=Clock::now();
                if (io) put();
                compute();
                if (io) get();
                times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
            }
            std::sort(times.begin(),times.end());
            result[io?"with_transfers":"resident"]={{"median_us",times[25]},{"p95_us",times[47]}};
        }
    }
    for (float val:output) if (!std::isfinite(val)) throw std::runtime_error("Invalid GGUF output");
#endif
    return result;
}
