#pragma once
#include "probe_common.hpp"
#include "qnn_dep_check.hpp"
#include <QnnInterface.h>
#include <HTP/QnnHtpGraph.h>
#include <deque>
#include <memory>
inline void qcheck(Qnn_ErrorHandle_t e,const char*label){if(e!=QNN_SUCCESS)throw std::runtime_error(std::string(label)+" QNN="+std::to_string((uint64_t)e));}
struct GateTensor {
 std::string name;std::vector<uint32_t>dims;std::vector<uint16_t>data;Qnn_Tensor_t t=QNN_TENSOR_INIT;
};
struct GateQnn {
 QNN_INTERFACE_VER_TYPE api{};Qnn_BackendHandle_t backend=nullptr;Qnn_ContextHandle_t context=nullptr;Qnn_GraphHandle_t graph=nullptr;HMODULE dll;Meta meta;
 std::vector<std::unique_ptr<GateTensor>> tensors;
 GateQnn(const fs::path&sdk,const char*name){
  architecture(meta);double start=now_ms();dll=qnn_dep_check::load_runtime(fs::absolute(sdk),L"QnnHtp.dll");if(!dll)throw std::runtime_error("QnnHtp load "+std::to_string(GetLastError()));
  auto get=(decltype(&QnnInterface_getProviders))GetProcAddress(dll,"QnnInterface_getProviders");if(!get)throw std::runtime_error("QNN providers missing");
  const QnnInterface_t** providers=nullptr;uint32_t count=0;qcheck(get(&providers,&count),"providers");bool found=false;
  for(uint32_t i=0;i<count;i++)if(providers[i]->apiVersion.coreApiVersion.major==QNN_API_VERSION_MAJOR&&providers[i]->apiVersion.coreApiVersion.minor>=QNN_API_VERSION_MINOR){api=providers[i]->QNN_INTERFACE_VER_NAME;meta.number("backend_id",providers[i]->backendId);meta.text("provider",providers[i]->providerName?providers[i]->providerName:"");found=true;break;}
  if(!found)throw std::runtime_error("QNN API mismatch");qcheck(api.backendCreate(nullptr,nullptr,&backend),"backendCreate");const char*build=nullptr;if(api.backendGetBuildId(&build)==QNN_SUCCESS)meta.text("build",build);qcheck(api.contextCreate(backend,nullptr,nullptr,&context),"contextCreate");
  meta.number("context_and_backend_ms",now_ms()-start);QnnHtpGraph_CustomConfig_t precision=QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;precision.option=QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION;precision.precision=QNN_PRECISION_FLOAT16;
  QnnGraph_Config_t config=QNN_GRAPH_CONFIG_INIT;config.option=QNN_GRAPH_CONFIG_OPTION_CUSTOM;config.customConfig=&precision;const QnnGraph_Config_t* configs[]={&config,nullptr};qcheck(api.graphCreate(context,name,configs,&graph),"graphCreate");
  meta.text("placement","QnnHtp.dll only; no CPU backend/fallback; F16 graph requested, internal precision unknown");meta.text("performance_policy","SDK defaults; no explicit core/bus vote or Windows power changes");
 }
 Qnn_Tensor_t tensor(const std::string&name,std::vector<uint32_t>dims,Qnn_TensorType_t type){
  auto p=std::make_unique<GateTensor>();p->name=name;p->dims=dims;p->t.v1.name=p->name.c_str();p->t.v1.type=type;p->t.v1.dataType=QNN_DATATYPE_FLOAT_16;p->t.v1.rank=(uint32_t)dims.size();p->t.v1.dimensions=p->dims.data();p->t.v1.memType=QNN_TENSORMEMTYPE_RAW;
  qcheck(api.tensorCreateGraphTensor(graph,&p->t),name.c_str());auto t=p->t;tensors.push_back(std::move(p));return t;
 }
 Qnn_Tensor_t constant(const std::string&name,float value){
  auto p=std::make_unique<GateTensor>();p->name=name;p->dims={1,1};p->data={float_half(value)};p->t.v1.name=p->name.c_str();p->t.v1.type=QNN_TENSOR_TYPE_STATIC;p->t.v1.dataType=QNN_DATATYPE_FLOAT_16;p->t.v1.rank=2;p->t.v1.dimensions=p->dims.data();p->t.v1.memType=QNN_TENSORMEMTYPE_RAW;p->t.v1.clientBuf.data=p->data.data();p->t.v1.clientBuf.dataSize=2;
  qcheck(api.tensorCreateGraphTensor(graph,&p->t),name.c_str());auto t=p->t;tensors.push_back(std::move(p));return t;
 }
 void node(const char*name,const char*type,std::vector<Qnn_Tensor_t>in,Qnn_Tensor_t out){Qnn_OpConfig_t cfg=QNN_OPCONFIG_INIT;cfg.v1.name=name;cfg.v1.packageName="qti.aisw";cfg.v1.typeName=type;cfg.v1.numOfInputs=(uint32_t)in.size();cfg.v1.inputTensors=in.data();cfg.v1.numOfOutputs=1;cfg.v1.outputTensors=&out;qcheck(api.backendValidateOpConfig(backend,cfg),name);qcheck(api.graphAddNode(graph,cfg),type);}
 void finalize(){double start=now_ms();qcheck(api.graphFinalize(graph,nullptr,nullptr),"graphFinalize");meta.number("finalize_ms",now_ms()-start);}
 void execute(std::vector<Qnn_Tensor_t>in,Qnn_Tensor_t out,Qnn_ProfileHandle_t profile=nullptr){qcheck(api.graphExecute(graph,in.data(),(uint32_t)in.size(),&out,1,profile,nullptr),"graphExecute");}
 void event(std::ofstream&f,int run,QnnProfile_EventId_t id,int depth){if(depth>8)return;QnnProfile_EventData_t e=QNN_PROFILE_EVENT_DATA_INIT;qcheck(api.profileGetEventData(id,&e),"profile event");f<<run<<","<<depth<<","<<e.unit<<","<<e.value<<","<<csvquote(e.identifier?e.identifier:"")<<"\n";const QnnProfile_EventId_t* sub=nullptr;uint32_t count=0;qcheck(api.profileGetSubEvents(id,&sub,&count),"subevents");for(uint32_t i=0;i<count;i++)event(f,run,sub[i],depth+1);}
 void profile(const fs::path&path,std::vector<Qnn_Tensor_t>in,Qnn_Tensor_t out){std::ofstream f(path);f<<"run,depth,unit,value,identifier\n";for(int i=0;i<30;i++){Qnn_ProfileHandle_t p=nullptr;qcheck(api.profileCreate(backend,QNN_PROFILE_LEVEL_BASIC,&p),"profileCreate");execute(in,out,p);const QnnProfile_EventId_t* ids=nullptr;uint32_t count=0;qcheck(api.profileGetEvents(p,&ids,&count),"profileGetEvents");for(uint32_t j=0;j<count;j++)event(f,i,ids[j],0);qcheck(api.profileFree(p),"profileFree");}}
 ~GateQnn(){if(context)api.contextFree(context,nullptr);if(backend)api.backendFree(backend);}
};
inline Qnn_Tensor_t gate_buffer(Qnn_Tensor_t t,void*data,size_t bytes){t.v1.clientBuf.data=data;t.v1.clientBuf.dataSize=(uint32_t)bytes;return t;}
