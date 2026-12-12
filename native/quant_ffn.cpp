// Contiguous native quantized FFN. No float fallback and no intermediate APP tensors.
#include "qnn_gate.hpp"
#include <sstream>
#include <thread>
#include <atomic>
#include <arm_neon.h>
#include <mutex>
struct SafePower:PowerLog{std::mutex m;void poll(){std::lock_guard<std::mutex>l(m);PowerLog::poll();}void mark(const std::string&s){std::lock_guard<std::mutex>l(m);PowerLog::mark(s);}void save(const fs::path&p){std::lock_guard<std::mutex>l(m);PowerLog::save(p);}};
static uint32x4_t quant4(const float*p,float scale,int zp,int cap){auto a=vld1q_f32(p);auto s=vdupq_n_f64(scale),z=vdupq_n_f64(zp),zero=vdupq_n_f64(0),top=vdupq_n_f64(cap);auto cv=[&](float32x2_t x){auto v=vaddq_f64(vrndnq_f64(vdivq_f64(vcvt_f64_f32(x),s)),z);return vmovn_u64(vcvtq_u64_f64(vminq_f64(vmaxq_f64(v,zero),top)));};return vcombine_u32(cv(vget_low_f32(a)),cv(vget_high_f32(a)));}
static void pack(const std::vector<float>&x,std::vector<uint8_t>&out,int bits,float s,int zp){for(size_t i=0;i<x.size();i+=8){auto v=vcombine_u16(vmovn_u32(quant4(x.data()+i,s,zp,(1<<bits)-1)),vmovn_u32(quant4(x.data()+i+4,s,zp,(1<<bits)-1)));if(bits==16)vst1q_u16((uint16_t*)out.data()+i,v);else vst1_u8(out.data()+i,vmovn_u16(v));}}
static void unpack(const std::vector<uint8_t>&x,std::vector<float>&out,int bits,float s,int zp){for(size_t i=0;i<out.size();i++)out[i]=(float)((double)(bits==16?((const uint16_t*)x.data())[i]:x[i])-zp)*(double)s;}
struct QT {std::string name,file;int role,bits,sign,zp;float scale;std::vector<uint32_t>dims;std::vector<uint8_t>data;Qnn_Tensor_t t=QNN_TENSOR_INIT;};
struct QuantQnn {
 QNN_INTERFACE_VER_TYPE api{};Qnn_BackendHandle_t backend=nullptr;Qnn_ContextHandle_t context=nullptr;Qnn_GraphHandle_t graph=nullptr;HMODULE dll=nullptr;Meta meta;std::vector<std::unique_ptr<QT>>ts;fs::path outputPath;std::ofstream trace;int objectIndex=0;
 QuantQnn(fs::path sdk,fs::path folder,fs::path out){
  outputPath=out;trace.open(out/"events.tsv");architecture(meta);double start=now_ms();SetDllDirectoryA(sdk.string().c_str());dll=LoadLibraryA((sdk/"QnnHtp.dll").string().c_str());if(!dll)throw std::runtime_error("QnnHtp load "+std::to_string(GetLastError()));
  auto get=(decltype(&QnnInterface_getProviders))GetProcAddress(dll,"QnnInterface_getProviders");const QnnInterface_t**p=nullptr;uint32_t count=0;qcheck(get(&p,&count),"providers");bool found=false;
  for(uint32_t i=0;i<count;i++)if(p[i]->apiVersion.coreApiVersion.major==QNN_API_VERSION_MAJOR&&p[i]->apiVersion.coreApiVersion.minor>=QNN_API_VERSION_MINOR){api=p[i]->QNN_INTERFACE_VER_NAME;found=true;break;}if(!found)throw std::runtime_error("API mismatch");
  qcheck(api.backendCreate(nullptr,nullptr,&backend),"backendCreate");const char*build=nullptr;if(api.backendGetBuildId(&build)==QNN_SUCCESS)meta.text("build",build);qcheck(api.contextCreate(backend,nullptr,nullptr,&context),"contextCreate");qcheck(api.graphCreate(context,"adapted_quant_ffn",nullptr,&graph),"graphCreate");meta.number("backend_context_ms",now_ms()-start);
  std::ifstream tensors(folder/"tensors.txt");std::string line;
  while(std::getline(tensors,line)){if(line.empty())continue;auto v=std::make_unique<QT>();uint32_t r;std::istringstream s(line);s>>v->name>>v->role>>v->bits>>v->sign>>v->scale>>v->zp>>r;v->dims.resize(r);for(auto&d:v->dims)s>>d;s>>v->file;if(!s)throw std::runtime_error("bad tensor record");
   auto&t=v->t.v1;t.name=v->name.c_str();t.type=v->role==1?QNN_TENSOR_TYPE_APP_WRITE:v->role==2?QNN_TENSOR_TYPE_APP_READ:v->role==3?QNN_TENSOR_TYPE_STATIC:QNN_TENSOR_TYPE_NATIVE;
   t.dataType=v->bits==16?QNN_DATATYPE_UFIXED_POINT_16:v->sign?QNN_DATATYPE_SFIXED_POINT_8:QNN_DATATYPE_UFIXED_POINT_8;
   t.quantizeParams.encodingDefinition=QNN_DEFINITION_DEFINED;t.quantizeParams.quantizationEncoding=QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;t.quantizeParams.scaleOffsetEncoding.scale=v->scale;t.quantizeParams.scaleOffsetEncoding.offset=-v->zp;
   t.rank=r;t.dimensions=v->dims.data();t.memType=QNN_TENSORMEMTYPE_RAW;
   if(v->role==3){v->data=readbytes(folder/v->file);t.clientBuf.data=v->data.data();t.clientBuf.dataSize=(uint32_t)v->data.size();}
   qcheck(api.tensorCreateGraphTensor(graph,&v->t),v->name.c_str());ts.push_back(std::move(v));
  }
  std::ifstream ops(folder/"ops.txt");std::ofstream placement(out/"submitted_ops.csv");placement<<"name,type,validation_status,add_status\n";
  while(std::getline(ops,line)){if(line.empty())continue;std::string name,type;int ni,id;std::istringstream s(line);s>>name>>type>>ni;std::vector<Qnn_Tensor_t>in;for(int i=0;i<ni;i++){s>>id;in.push_back(ts.at(id)->t);}s>>id;auto output=ts.at(id)->t;
   Qnn_OpConfig_t cfg=QNN_OPCONFIG_INIT;cfg.v1.name=name.c_str();cfg.v1.packageName="qti.aisw";cfg.v1.typeName=type.c_str();cfg.v1.numOfInputs=(uint32_t)in.size();cfg.v1.inputTensors=in.data();cfg.v1.numOfOutputs=1;cfg.v1.outputTensors=&output;
   Qnn_Param_t keep=QNN_PARAM_INIT;if(type=="FullyConnected"&&output.v1.rank==4){keep.paramType=QNN_PARAMTYPE_SCALAR;keep.name="keep_dims";keep.scalarParam.dataType=QNN_DATATYPE_BOOL_8;keep.scalarParam.bool8Value=1;cfg.v1.numOfParams=1;cfg.v1.params=&keep;}
   auto valid=api.backendValidateOpConfig(backend,cfg);auto add=valid==QNN_SUCCESS?api.graphAddNode(graph,cfg):valid;placement<<name<<","<<type<<","<<valid<<","<<add<<"\n";placement.flush();qcheck(valid,name.c_str());qcheck(add,type.c_str());
  }
  meta.text("placement","Only QnnHtp backend loaded; all intermediates NATIVE. No CPU/GPU backend or fallback.");meta.text("precision","Native affine quantized tensors; QNN default graph config. Accumulator implementation opaque.");
 }
 void event(std::ofstream&f,const char*phase,QnnProfile_EventId_t id,int depth){if(depth>12)return;QnnProfile_EventData_t e=QNN_PROFILE_EVENT_DATA_INIT;qcheck(api.profileGetEventData(id,&e),"event");f<<phase<<","<<depth<<","<<e.type<<","<<e.unit<<","<<e.value<<","<<csvquote(e.identifier?e.identifier:"")<<"\n";
  QnnProfile_ExtendedEventData_t ex=QNN_PROFILE_EXTENDED_EVENT_DATA_INIT;auto st=api.profileGetExtendedEventData(id,&ex);std::string file="-";uint32_t type=e.type,unit=e.unit;uint64_t timestamp=0,value=e.value;std::string label=e.identifier?e.identifier:"";
  if(st==QNN_SUCCESS){type=ex.v1.type;unit=ex.v1.unit;timestamp=ex.v1.timestamp;if(ex.v1.identifier)label=ex.v1.identifier;if(unit==QNN_PROFILE_EVENTUNIT_OBJECT){auto&o=ex.v1.backendOpaqueObject;file=std::to_string(objectIndex++)+"_"+(o.fileName?fs::path(o.fileName).filename().string():"object.bin");std::ofstream b(outputPath/file,std::ios::binary);b.write((const char*)o.opaqueObject.data,o.opaqueObject.len);}}
  trace<<phase<<"\t"<<depth<<"\t"<<type<<"\t"<<unit<<"\t"<<value<<"\t"<<timestamp<<"\t"<<label<<"\t"<<file<<"\n";trace.flush();const QnnProfile_EventId_t*sub=nullptr;uint32_t n=0;qcheck(api.profileGetSubEvents(id,&sub,&n),"subevents");for(uint32_t i=0;i<n;i++)event(f,phase,sub[i],depth+1);}
 void dump(std::ofstream&f,const char*phase,Qnn_ProfileHandle_t p){const QnnProfile_EventId_t*ids=nullptr;uint32_t count=0;qcheck(api.profileGetEvents(p,&ids,&count),"events");for(uint32_t i=0;i<count;i++)event(f,phase,ids[i],0);}
 ~QuantQnn(){if(context)api.contextFree(context,nullptr);if(backend)api.backendFree(backend);}
};
int main(int argc,char**argv){if(argc!=6&&argc!=7)return 2;fs::path folder=fs::absolute(argv[1]),out=fs::absolute(argv[2]),sdk=fs::absolute(argv[3]);int loops=atoi(argv[4]);bool diagnostic=atoi(argv[5]),hostfed=argc==7;fs::create_directories(out);Meta status;SafePower power;std::atomic<bool>done{false};std::thread monitor([&]{while(!done){power.poll();std::this_thread::sleep_for(std::chrono::milliseconds(100));}});
 try{power.mark("build");QuantQnn q(sdk,folder,out);std::ofstream events(out/"events.csv");events<<"phase,depth,type,unit,value,identifier\n";Qnn_ProfileHandle_t prof=nullptr;
  auto enableTrace=[&](Qnn_ProfileHandle_t p){QnnProfile_Config_t c=QNN_PROFILE_CONFIG_INIT;c.option=QNN_PROFILE_CONFIG_OPTION_ENABLE_OPTRACE;c.enableOptrace=1;const QnnProfile_Config_t*cs[]={&c,nullptr};qcheck(q.api.profileSetConfig(p,cs),"enable optrace");};
  if(diagnostic){qcheck(q.api.profileCreate(q.backend,QNN_PROFILE_LEVEL_DETAILED,&prof),"profile create");enableTrace(prof);}double start=now_ms();power.mark("finalize");qcheck(q.api.graphFinalize(q.graph,prof,nullptr),"finalize");q.meta.number("finalize_ms",now_ms()-start);if(prof){q.dump(events,"finalize",prof);q.api.profileFree(prof);prof=nullptr;}
  Qnn_ContextBinarySize_t binarySize=0;auto binaryStatus=q.api.contextGetBinarySize(q.context,&binarySize);q.meta.number("context_binary_size_status",binaryStatus);if(binaryStatus==QNN_SUCCESS){std::vector<uint8_t>b(binarySize);Qnn_ContextBinarySize_t written=0;auto st=q.api.contextGetBinary(q.context,b.data(),binarySize,&written);q.meta.number("context_binary_status",st);if(st==QNN_SUCCESS){b.resize(written);writevec(out/"context.bin",b);}}
  std::vector<Qnn_Tensor_t>inputs,outputs;std::vector<std::vector<uint8_t>>inputData,outputData;
  for(auto&v:q.ts)if(v->role==1){inputData.push_back(readbytes(folder/v->file));inputs.push_back(gate_buffer(v->t,inputData.back().data(),inputData.back().size()));}else if(v->role==2){size_t n=1;for(auto d:v->dims)n*=d;outputData.emplace_back(n*v->bits/8);outputs.push_back(gate_buffer(v->t,outputData.back().data(),outputData.back().size()));}
  auto execute=[&](Qnn_ProfileHandle_t p){qcheck(q.api.graphExecute(q.graph,inputs.data(),inputs.size(),outputs.data(),outputs.size(),p,nullptr),"execute");};
  power.mark("first_execute");start=now_ms();execute(nullptr);q.meta.number("first_execute_ms",now_ms()-start);power.mark("warmup");for(int i=0;i<5;i++)execute(nullptr);
  QT*inputTensor=nullptr,*outputTensor=nullptr;for(auto&v:q.ts){if(v->role==1)inputTensor=v.get();if(v->role==2)outputTensor=v.get();}std::vector<float>raw,decoded;if(hostfed){raw=readvec<float>(folder/"input.f32",inputData[0].size()*8/inputTensor->bits);decoded.resize(outputData[0].size()*8/outputTensor->bits);}
  std::ofstream timing(out/"timing.csv");timing<<"index,pack_ms,api_completion_ms,dequant_ms,total_ms\n";power.mark("steady_profile_off");for(int i=0;i<loops;i++){double begin=now_ms();if(hostfed)pack(raw,inputData[0],inputTensor->bits,inputTensor->scale,inputTensor->zp);double submitted=now_ms();execute(nullptr);double completed=now_ms();if(hostfed)unpack(outputData[0],decoded,outputTensor->bits,outputTensor->scale,outputTensor->zp);double end=now_ms();timing<<i<<","<<submitted-begin<<","<<completed-submitted<<","<<end-completed<<","<<end-begin<<"\n";}
  if(hostfed){writevec(out/"host_packed.bin",inputData[0]);writevec(out/"host_dequant.f32",decoded);q.meta.text("host_boundary","ARM64 NEON input RNE in F64 with clipping; output affine F64 product -> F32. Every timed hostfed call includes both conversions, all RAW driver transfers, and the entire FFN.");}
  for(size_t i=0;i<outputData.size();i++)writevec(out/("output"+std::to_string(i)+".bin"),outputData[i]);q.meta.save(out/"metadata.json");
  power.mark("profile_outside_steady");for(int i=0;i<(diagnostic?1:5);i++){qcheck(q.api.profileCreate(q.backend,diagnostic?QNN_PROFILE_LEVEL_DETAILED:QNN_PROFILE_LEVEL_BASIC,&prof),"execute profile");if(diagnostic)enableTrace(prof);auto st=q.api.graphExecute(q.graph,inputs.data(),inputs.size(),outputs.data(),outputs.size(),prof,nullptr);if(st!=QNN_SUCCESS){q.meta.number("diagnostic_profile_error",st);q.api.profileFree(prof);break;}q.dump(events,"execute",prof);q.api.profileFree(prof);}
  for(size_t i=0;i<outputData.size();i++)writevec(out/("output"+std::to_string(i)+".bin"),outputData[i]);
  q.meta.number("steady_executions",loops);q.meta.number("inputs",inputs.size());q.meta.number("outputs",outputs.size());q.meta.text("timing_scope","RAW client buffers: API includes driver copies/transfers and section execution; host quantization/dequantization separately measured in Python. No diagnostic intermediate outputs.");q.meta.save(out/"metadata.json");status.text("status","completed");
 }catch(const std::exception&e){status.text("status","failed");status.text("error",e.what());fprintf(stderr,"%s\n",e.what());}
 done=true;monitor.join();power.mark("end");power.save(out/"power.csv");status.save(out/"status.json");return status.v["status"]==quote("completed")?0:2;
}
