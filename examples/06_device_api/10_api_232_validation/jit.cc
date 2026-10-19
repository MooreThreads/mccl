/* Runtime-compiled C device API against the runtime-selected DevComm layout.
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0 */
#include <mpi.h>
#include <mtrtc.h>
#include <musa.h>
#include <mccl_device/host.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CHECK(x) do { int checkResult = int(x); if (checkResult) { fprintf(stderr,"line %d %s: %d\n",__LINE__,#x,checkResult); MPI_Abort(MPI_COMM_WORLD,checkResult); } } while (0)

const char* source = R"(
#include <mccl_device.h>
extern "C" __global__ void jitGin(mcclDevComm const* dc, mcclWindow_t win, int* result) {
  mcclCoopAny coop(mcclCoopCta{});
  alignas(mcclGin_C) unsigned char space[sizeof(mcclGin_C)];
  auto* gin = reinterpret_cast<mcclGin_C*>(space);
  mcclGin_C_init(gin, MCCL_GIN_BACKEND_MASK_ALL, *dc, 0);
  mcclTeam world = mcclTeamWorld(*dc);
  int next = (world.rank + 1) % world.nRanks;
  mcclGinPutValue_v2(gin, world, next, win, 0, 100 + world.rank, 8, true, 0,
    mcclGinSignalInc, 1, coop, false, nullptr, musa::thread_scope_thread,
    musa::thread_scope_device, mcclGinOptFlagsDefault);
  mcclGinWaitSignal(gin, coop, 0, 1, 64, musa::memory_order_acquire);
  if (threadIdx.x == 0) {
    uint64_t value = *static_cast<uint64_t*>(mcclGetLocalPointer(win, 0));
    *result = value == 100 + (world.rank + world.nRanks - 1) % world.nRanks ? 0 : 1;
  }
}
)";

int main(int argc,char** argv) {
  MPI_Init(&argc,&argv);
  int rank,n; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&n);
  if(argc!=2) { fprintf(stderr,"usage: jit_validation /absolute/path/to/mccl/build/include\n"); MPI_Abort(MPI_COMM_WORLD,1); }
  MPI_Comm local; MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
  int localRank; MPI_Comm_rank(local,&localRank); CHECK(musaSetDevice(localRank));
  mcclUniqueId id; if(!rank) CHECK(mcclGetUniqueId(&id)); MPI_Bcast(&id,sizeof(id),MPI_BYTE,0,MPI_COMM_WORLD);
  mcclComm_t comm; CHECK(mcclCommInitRank(&comm,n,id,rank));
  mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
  CHECK(mcclCommQueryProperties(comm,&props));
  mcclDevCommRequirements req = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.useRuntimeVersion=true; req.ginConnectionType=MCCL_GIN_CONNECTION_FULL;
  req.ginContextCount=1; req.ginSignalCount=1;
  req.worldGinBarrierCount=1;
  req.lsaBarrierCount=1;
  std::vector<unsigned char> hostComm(props.devCommRuntimeVersionSize);
  auto* dc=reinterpret_cast<mcclDevComm*>(hostComm.data()); CHECK(mcclDevCommCreate(comm,&req,dc));
  void* memory; mcclWindow_t win; CHECK(mcclMemAlloc(&memory,65536)); CHECK(musaMemset(memory,0,65536));
  CHECK(mcclCommWindowRegister(comm,memory,65536,&win,0));
  void* deviceComm; int* result; CHECK(musaMalloc(&deviceComm,hostComm.size())); CHECK(musaMalloc(&result,sizeof(int)));
  CHECK(musaMemcpy(deviceComm,hostComm.data(),hostComm.size(),musaMemcpyHostToDevice));
  CHECK(musaMemset(result,0,sizeof(int)));

  MUmodule module; MUfunction kernel;
#ifdef MCCL_TEST_IR
  CHECK(muModuleLoad(&module,argv[1]));
  CHECK(muModuleGetFunction(&kernel,module,"irGin"));
#else
  mtrtcProgram program; CHECK(mtrtcCreateProgram(&program,source,"jit_gin.cu",0,nullptr,nullptr));
  std::string include=std::string("-I")+argv[1];
  std::string doca=include+"/mccl_device/gin/gdaki";
  const char* options[]={"--gpu-architecture=mp_31","-std=c++17",include.c_str(),doca.c_str(),"-I/usr/local/musa/include/cccl"};
  auto rc=mtrtcCompileProgram(program,sizeof(options)/sizeof(*options),options);
  size_t logSize; CHECK(mtrtcGetProgramLogSize(program,&logSize)); std::vector<char> log(logSize);
  CHECK(mtrtcGetProgramLog(program,log.data())); if(logSize>1) fprintf(stderr,"%s\n",log.data()); CHECK(rc);
  size_t binSize; CHECK(mtrtcGetFatBinSize(program,&binSize)); std::vector<char> bin(binSize);
  CHECK(mtrtcGetFatBin(program,bin.data())); CHECK(mtrtcDestroyProgram(&program));
  CHECK(muModuleLoadData(&module,bin.data()));
  CHECK(muModuleGetFunction(&kernel,module,"jitGin"));
#endif
  void* args[]={&deviceComm,&win,&result};
  MPI_Barrier(MPI_COMM_WORLD);
  CHECK(muLaunchKernel(kernel,1,1,1,64,1,1,0,nullptr,args,nullptr));
  CHECK(musaDeviceSynchronize()); int errors; CHECK(musaMemcpy(&errors,result,sizeof(int),musaMemcpyDeviceToHost));
  if(errors) fprintf(stderr,"rank %d: %d device validation failures\n", rank, errors);
  int totalErrors; MPI_Allreduce(&errors,&totalErrors,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
  if(totalErrors) MPI_Abort(MPI_COMM_WORLD,2);
#ifdef MCCL_TEST_IR
  if(!rank) printf("PASS external bitcode / C v2 GIN / CoopAny / all-context + LSA barrier wrappers / ReduceCopy 12 types\n");
#else
  if(!rank) printf("PASS MTRTC JIT / runtime-size DevComm / C v2 putValue+signal / CoopAny / %zu-byte module\n",binSize);
#endif
  CHECK(muModuleUnload(module)); CHECK(musaFree(result)); CHECK(musaFree(deviceComm));
  CHECK(mcclCommWindowDeregister(comm,win)); CHECK(mcclMemFree(memory));
  CHECK(mcclDevCommDestroy(comm,dc)); CHECK(mcclCommDestroy(comm));
  MPI_Comm_free(&local); MPI_Finalize();
}
