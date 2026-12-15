#pragma once
// Full exported 1x network. Host code builds one graph and checks support before
// any submission. No scheduler, CPU kernels or QNN runtime in the HTP path.
static Json run_network(Api& a, Handle dev, Handle backend, int grid, int runs, const fs::path& path, bool plan, const std::wstring& attention,
                        std::vector<float>& output) {
    const bool combined=attention==L"combined" || attention==L"selective";
    const bool direct=combined || attention==L"direct" || attention==L"group" || attention==L"half" ||
                      attention==L"scale" || attention==L"strided" || attention==L"pack";
    Json geometry=Json::array();
    auto loadStart=Clock::now();
    if (runs<1 || runs>500) throw std::runtime_error("Invalid repetition count");
    _setmode(_fileno(stdin),_O_BINARY);
    if (!path.is_absolute() || !fs::is_regular_file(path) || path.extension()!=L".gguf")
        throw std::runtime_error("Expected an absolute local GGUF file");
    auto bytes=fs::file_size(path);
    if (bytes<32 || bytes>(512u<<20))
        throw std::runtime_error("Invalid network file size");
    std::vector<uint8_t> raw(bytes);
    std::ifstream stream(path,std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(raw.data()),bytes))
        throw std::runtime_error("Truncated network");
    GgufReader reader{a.base};
    Handle file=reader.file=checked(reader.init_from_buffer(raw.data(),bytes,{true,nullptr}),"GGUF parse");
    auto meta=[&](const char* key) {
        auto id=reader.find_key(file,key);
        if (id<0 || reader.get_kv_type(file,id)!=8) throw std::runtime_error(key);
        return std::string(reader.get_val_str(file,id));
    };
    auto arch=meta("general.architecture");
    auto steps=Json::parse(meta("hexen.steps"));
    if (reader.get_version(file)!=3 || !steps.is_array() ||
        (arch!="hexen-full-a" && arch!="hexen-full-b") || steps.size()!=(arch=="hexen-full-a"?82:42))
        throw std::runtime_error("Unexpected network schema");
    Context params{a}, graph{a};
    ScratchGraph scratch{a};
    Handle ctx=graph.ctx;
    auto g=checked(a.new_graph_custom(ctx,8192,false),"network graph");
    constexpr int F=0,H=1,I=26;
    struct Param { Handle t; size_t begin,size; };
    std::vector<Param> uploads;
    auto weight=[&](std::string key,int type,int cols,int rows=1,int depth=1) {
        auto id=reader.find_tensor(file,key.c_str());
        if (id<0 || reader.get_tensor_type(file,id)!=type) throw std::runtime_error("Bad tensor "+key);
        auto d=reader.get_tensor_ne(file,id);
        size_t base=reader.get_data_offset(file), off=reader.get_tensor_offset(file,id);
        size_t size=reader.get_tensor_size(file,id);
        if (d[0]!=cols || d[1]!=rows || d[2]!=depth || d[3]!=1 || base>bytes ||
            off>bytes-base || size>bytes-base-off || size!=size_t(cols)*rows*depth*(type==H?2:4))
            throw std::runtime_error("Wrong dimensions "+key);
        auto t=checked(a.new_tensor_3d(params.ctx,type,cols,rows,depth),"network tensor");
        uploads.push_back({t,base+off,size});
        return t;
    };
    int w=grid,h=steps.at(0).at("h"),c=32;
    if (w<320 || w>640 || h<192 || h>360) throw std::runtime_error("Invalid grid");
    const int pixels=w*h;
    std::vector<float> input(pixels*32);
    if (!std::cin.read(reinterpret_cast<char*>(input.data()),input.size()*4))
        throw std::runtime_error("Missing feature input");
    const Handle in=checked(a.new_tensor_2d(params.ctx,F,32,pixels),"network input");
    Handle x=in;
    struct Skip {Handle x;int w,h,c;};
    std::vector<Skip> skips;
    int blocks=0;
    std::vector<std::pair<int,std::string>> boundaries;
    for (const auto& s:steps) {
        const int sw=s.at("w"),sh=s.at("h"),sc=s.at("c");
        const std::string key=s.at("key");
        if (sw<1 || sw>grid || sh<1 || sh>360 || sc>1024 || sc<32 || sc%32)
            throw std::runtime_error("Invalid step "+key);
        const int n=sw*sh;
        auto mm=[&](Handle z,std::string suffix,int src,int dst) {
            return a.mul_mat(ctx,weight(key+suffix,H,src,dst),z);
        };
        auto gather=[&](Handle z,std::string suffix,int count,int group=1) {
            auto idx=weight(key+suffix,I,count);
            const size_t rows=a.nbytes(z)/(sizeof(float)*sc);
            for (int i=0;i<count;++i) {
                uint32_t index;
                std::memcpy(&index,raw.data()+uploads.back().begin+i*4,4);
                if (index>=rows) throw std::runtime_error("Invalid gather "+key);
                if (group>1) {
                    // FLASH returns [D,head,token,batch]. Fold the restoration
                    // into the immutable inverse gather once before upload.
                    const uint32_t win=index/64;
                    index=(win/group*64+index%64)*group+win%group;
                    if (index>=rows) throw std::runtime_error("Invalid packed gather");
                    std::memcpy(raw.data()+uploads.back().begin+i*4,&index,4);
                }
            }
            return a.get_rows(ctx,z,idx);
        };
        auto mul=[&](Handle z,std::string suffix,int cols,int rows=1) {
            return a.mul(ctx,z,weight(key+suffix,F,cols,rows));
        };
        if (s.at("op")=="pool") {
            if (c!=sc || skips.size()>=6) throw std::runtime_error("Invalid downsample");
            skips.push_back({x,w,h,c});
            auto first=a.add(ctx,gather(x,"0",n),gather(x,"1",n));
            auto second=a.add(ctx,gather(x,"2",n),gather(x,"3",n));
            x=mul(a.add(ctx,first,second),".scale",1,n);
            if (skips.size()>1) {
                x=mm(x,".down",c,c*2);
                c*=2;
            }
            w=sw;
            h=sh;
        } else if (s.at("op")=="merge") {
            if (skips.empty()) throw std::runtime_error("Missing skip");
            auto skip=skips.back();
            skips.pop_back();
            if (skip.c!=sc || skip.w!=sw || skip.h!=sh || c!=(s.at("project").get<bool>()?sc*2:sc))
                throw std::runtime_error("Invalid merge "+key);
            if (c!=sc) x=mm(x,".up",c,sc);
            x=a.add(ctx,gather(x,".idx",n),mul(skip.x,".scale",sc));
            c=sc;
            w=sw;
            h=sh;
        } else if (s.at("op")=="block") {
            if (w!=sw || h!=sh || c!=sc) throw std::runtime_error("Invalid block "+key);
            ++blocks;
            const bool vit=s.at("vit"),last=s.at("final"),gelu=s.at("gelu");
            auto skip=mul(x,".fs",c);
            a.build_forward_expand(g,skip);
            auto activate=[&](Handle z){return gelu ? a.gelu(ctx,z) : a.silu(ctx,z);};
            Handle hidden;
            if (c==512) {
                // Eight independent FFNs. Treat groups as a batched matrix
                // dimension so the zero off-diagonal weights are never stored.
                auto z=mm(x,".sa",512,512);
                z=a.cont(ctx,a.permute(ctx,a.reshape_3d(ctx,z,64,8,n),0,2,1,3));
                auto up=a.reshape_3d(ctx,weight(key+".sq0",H,64,2048),64,256,8);
                auto down=a.reshape_3d(ctx,weight(key+".sq2",H,256,512),256,64,8);
                z=a.mul_mat(ctx,down,activate(a.mul_mat(ctx,up,z)));
                z=a.cont(ctx,a.permute(ctx,z,0,2,1,3));
                hidden=mm(a.reshape_2d(ctx,z,512,n),".w3",512,512);
            } else {
                hidden=mm(activate(mm(x,".up",c,c*4)),".down",c*4,c);
            }
            auto f=a.add(ctx,hidden,skip);
            auto residual=last ? mm(f,".sk",32,4) : mul(f,".as",c);
            a.build_forward_expand(g,residual);
            const int count=vit?n:s.at("count").get<int>();
            const int tokens=vit?n:64,heads=c/32;
            if (count<n || count>300000 || count%tokens || (vit && n>96))
                throw std::runtime_error("Invalid attention extent "+key);
            // Reorder once before all three zero-bias projections.
            auto z=vit?f:gather(f,".idx",count);
            if (!vit && s.at("masked").get<bool>()) z=mul(z,".valid",1,count);
            const bool regular=!vit && !s.at("masked").get<bool>();
            if ((combined || attention==L"pack") && regular) {
                if (count!=n || w%8 || h%8) throw std::runtime_error("Invalid unmasked geometry");
                // Verify the stored map before replacing the gather with a regular transpose.
                for (int i=0;i<n;++i) {
                    uint32_t index;
                    std::memcpy(&index,raw.data()+uploads.back().begin+i*4,4);
                    int j=i/64;
                    if (index!=uint32_t((j/(w/8)*8+(i/8)%8)*w+j%(w/8)*8+i%8))
                        throw std::runtime_error("Non-regular window map");
                }
                auto tiles=a.reshape_4d(ctx,f,c*8,w/8,8,h/8);
                z=a.reshape_2d(ctx,a.cont(ctx,a.permute(ctx,tiles,0,2,1,3)),c,n);
            }
            if ((attention==L"half" || attention==L"selective") && c==32) z=a.cast(ctx,z,H);
            auto q=mm(z,".q",c,c),k=mm(z,".k",c,c),v=mm(z,".v",c,c);
            for (Handle t:{q,k,v}) a.build_forward_expand(g,t);
            auto norm=[&](Handle t) {
                return a.reshape_2d(ctx,a.l2_norm(ctx,a.reshape_2d(ctx,t,32,count*heads),1.e-6f),c,count);
            };
            // Only the single-head spatial blocks can safely reuse one
            // positional prior for all windows along the heads dimension.
            const bool window_heads=heads==1 && attention!=L"batch";
            int group=window_heads ? count/tokens : 1;
            if (attention==L"group" && window_heads) {
                group=std::min(64,group);
                while ((count/tokens)%group) --group;
            }
            geometry.push_back({{"block",key},{"channels",c},{"tokens",tokens},{"heads",heads},
                                {"windows",count/tokens},{"packed_heads",group},{"scale_channels",c},
                                {"prior",vit?0:64*64*heads},{"padded",count-n}});
            auto layout=[&](Handle t) {
                if (window_heads) return a.reshape_4d(ctx,t,32,tokens,group,count/tokens/group);
                t=a.reshape_4d(ctx,t,32,heads,tokens,count/tokens);
                if (heads==1) return a.reshape_4d(ctx,t,32,tokens,1,count/tokens);
                auto y=a.permute(ctx,t,0,2,1,3);
                return (combined || attention==L"strided") ? y : a.cont(ctx,y);
            };
            float scale=1.f;
            auto temperature=weight(key+".temperature",F,c);
            if (attention==L"scale" && heads==1) {
                const auto base=raw.data()+uploads.back().begin;
                std::memcpy(&scale,base,4);
                for (int i=1;i<c;++i) if (std::memcmp(base,base+i*4,4)!=0)
                    throw std::runtime_error("Non-uniform temperature");
                q=layout(norm(q));
            } else q=layout(a.mul(ctx,norm(q),temperature));
            k=layout(a.cast(ctx,norm(k),H));
            v=layout(a.cast(ctx,v,H));
            auto mask=vit?nullptr:weight(key+".mask",H,64,64,heads);
            Handle att;
            if (window_heads && (attention==L"plain" || attention==L"bias")) {
                auto scores=a.mul_mat(ctx,k,q);
                Handle probs;
                if (attention==L"bias") {
                    // Signed HTP rejects the masked softmax for these windows.
                    // Add the same F16 prior in FP32, then normalize independent
                    // 64-key rows with the ordinary 2D unmasked kernel.
                    auto biased=a.add(ctx,scores,a.cast(ctx,mask,F));
                    auto flat=a.reshape_2d(ctx,biased,tokens,count);
                    probs=a.reshape_3d(ctx,a.soft_max_ext(ctx,flat,nullptr,1.f,0.f),
                                       tokens,tokens,count/tokens);
                } else {
                    probs=a.soft_max_ext(ctx,scores,mask,1.f,0.f);
                }
                auto vt=a.cont(ctx,a.permute(ctx,v,1,0,2,3));
                att=a.mul_mat(ctx,vt,probs);
            } else {
                att=a.flash_attn_ext(ctx,q,k,v,mask,scale,0.f,0.f);
                if (window_heads && (!direct || (combined && regular))) att=a.cont(ctx,a.permute(ctx,att,0,2,1,3));
            }
            auto packed=a.reshape_2d(ctx,att,c,count);
            Handle spatial=packed;
            if (combined && regular) {
                weight(key+".inverse",I,n);
                for (int i=0;i<n;++i) {
                    uint32_t index;
                    std::memcpy(&index,raw.data()+uploads.back().begin+i*4,4);
                    if (index!=uint32_t(((i/w/8)*(w/8)+(i%w)/8)*64+((i/w)%8)*8+i%8))
                        throw std::runtime_error("Non-regular inverse map");
                }
                auto tiles=a.reshape_4d(ctx,packed,c*8,8,w/8,h/8);
                spatial=a.reshape_2d(ctx,a.cont(ctx,a.permute(ctx,tiles,0,2,1,3)),c,n);
            } else if (!vit) spatial=gather(packed,".inverse",n,direct?group:1);
            x=a.add(ctx,mm(spatial,".out",c,last?4:c),residual);
            if (last) c=4;
        } else throw std::runtime_error("Invalid stage");
        a.build_forward_expand(g,x);
        boundaries.emplace_back(a.graph_n_nodes(g),key);
    }
    if (c!=4 || !skips.empty() || w*h!=pixels || blocks+12!=int(steps.size()) ||
        a.nbytes(x)!=size_t(pixels)*16 || uploads.size()!=size_t(reader.get_n_tensors(file)))
        throw std::runtime_error("Incomplete output graph");
    a.set_output(x);
    int nodes=a.graph_n_nodes(g),boundary=0;
    Json rejected=Json::array();
    for (int i=0;i<nodes;i++) {
        while (i>=boundaries[boundary].first) ++boundary;
        auto node=a.graph_node(g,i);
        if (!a.backend_dev_supports_op(dev,node))
            rejected.push_back({{"index",i},{"step",boundaries[boundary].second},{"op",a.op_desc(node)}});
    }
    Json result={{"attention",std::string(attention.begin(),attention.end())},
                 {"geometry",geometry},{"kernel",arch},{"blocks",blocks},{"nodes",nodes},{"unsupported",rejected},
                 {"width",w},{"height",h},{"dispatches",0}};
    if (!rejected.empty()) return result;
    params.buf=checked(a.backend_alloc_ctx_tensors(params.ctx,backend),"weights allocation");
    scratch.alloc=checked(a.gallocr_new(a.backend_get_default_buffer_type(backend)),"network allocator");
    if (!a.gallocr_alloc_graph(scratch.alloc,g)) throw std::runtime_error("activation allocation");
    result["persistent_bytes"]=a.backend_buffer_get_size(params.buf);
    result["intermediate_bytes"]=a.gallocr_get_buffer_size(scratch.alloc,0);
    if (!plan) for (auto& u:uploads) a.backend_tensor_set(u.t,raw.data()+u.begin,0,u.size);
    std::vector<uint8_t>().swap(raw);
    auto compute=[&]{
        if (a.backend_graph_compute(backend,g)!=0) throw std::runtime_error("network compute failed");
    };
    result["dispatches"]=1;
    if (plan) {
        compute();
        result["simulated"]=true;
        return result;
    }
    auto elapsed=[](auto start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
    result["setup_ms"]=elapsed(loadStart);
    auto upload=Clock::now();
    a.backend_tensor_set(in,input.data(),0,input.size()*4);
    result["input_ms"]=elapsed(upload);
    compute();
    std::vector<double> times;
    for (int i=0;i<runs;++i) {
        auto start=Clock::now();
        compute();
        times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
    }
    output.resize(pixels*4);
    auto download=Clock::now();
    a.backend_tensor_get(x,output.data(),0,output.size()*4);
    result["output_ms"]=elapsed(download);
    for (float val:output) if (!std::isfinite(val)) throw std::runtime_error("nonfinite output");
    std::sort(times.begin(),times.end());
    result["resident_ms"]={{"median",(times[(runs-1)/2]+times[runs/2])/2},
                           {"p95",times[(95*runs-1)/100]},{"runs",runs}};
    return result;
}
