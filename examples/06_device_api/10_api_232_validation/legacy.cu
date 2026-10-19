/* Build with the unmodified develop-2bcab267 headers, run against the new library.
 * Copyright (c) 2026 Moore Threads Technology Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0 */
#include <mpi.h>
#include <mccl_device.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#define CHECK(x) do { if (int(x) != 0) { fprintf(stderr,"failure line %d: %s\n",__LINE__,#x); MPI_Abort(MPI_COMM_WORLD,1); } } while (0)
__global__ void oldKernel(mcclDevComm dc, mcclWindow_t win, int* errors) {
  mcclCoopCta coop;
  int* p = static_cast<int*>(mcclGetLocalPointer(win,0));
  if (threadIdx.x==0) p[0]=dc.rank+7;
  mcclLsaBarrierSession<mcclCoopCta> bar(coop,dc,mcclTeamTagLsa{},0);
  bar.sync(coop,musa::memory_order_acq_rel);
  if (threadIdx.x==0) for (int i=0;i<dc.lsaSize;++i)
    if (*static_cast<int*>(mcclGetLsaPointer(win,0,i))!=dc.rank-dc.lsaRank+i+7) ++*errors;
}
__global__ void oldGinKernel(mcclDevComm dc, mcclWindow_t win, int* errors) {
  mcclCoopCta coop;
  mcclGin gin(dc, 0);
  auto team = mcclTeamWorld(dc);
  gin.putValue(team, (dc.rank + 1) % dc.nRanks, win, 0,
               uint64_t(100 + dc.rank), mcclGin_SignalInc{0}, coop);
  gin.waitSignal(coop, 0, 1);
  gin.flush(coop);
  if (threadIdx.x == 0 && *static_cast<uint64_t*>(mcclGetLocalPointer(win, 0)) !=
      uint64_t(100 + (dc.rank + dc.nRanks - 1) % dc.nRanks)) ++*errors;
}
int main(int argc,char** argv) {
  MPI_Init(&argc,&argv);
  int rank,n; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&n);
  bool ginTest = argc > 1 && !strcmp(argv[1],"gin");
  MPI_Comm local; MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
  int localRank; MPI_Comm_rank(local,&localRank);
  CHECK(musaSetDevice(localRank)); mcclUniqueId id;
  if (!rank) CHECK(mcclGetUniqueId(&id)); MPI_Bcast(&id,sizeof(id),MPI_BYTE,0,MPI_COMM_WORLD);
  mcclComm_t comm; CHECK(mcclCommInitRank(&comm,n,id,rank));
  struct { mcclCommProperties props; uint64_t guard[8]; } query;
  memset(&query,0xA5,sizeof(query)); query.props=MCCL_COMM_PROPERTIES_INITIALIZER;
  CHECK(mcclCommQueryProperties(comm,&query.props));
  for(auto v:query.guard) if(v!=0xA5A5A5A5A5A5A5A5ULL) MPI_Abort(MPI_COMM_WORLD,2);
  if(query.props.rank!=rank || !query.props.deviceApiSupport) MPI_Abort(MPI_COMM_WORLD,3);
  void* ptr; mcclWindow_t win; CHECK(mcclMemAlloc(&ptr,4096));
  CHECK(mcclCommWindowRegister(comm,ptr,4096,&win,0));
  mcclDevCommRequirements req=MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER; req.lsaBarrierCount=1;
  if (ginTest) {
    req.ginConnectionType = MCCL_GIN_CONNECTION_FULL;
    req.ginContextCount = 1; req.ginSignalCount = 1;
  }
  struct { mcclDevComm dc; uint64_t guard[8]; } output;
  memset(&output,0xA5,sizeof(output)); CHECK(mcclDevCommCreate(comm,&req,&output.dc));
  for(auto v:output.guard) if(v!=0xA5A5A5A5A5A5A5A5ULL) MPI_Abort(MPI_COMM_WORLD,4);
  // A changed layout can fit inside the old buffer yet still corrupt fields.
  // Check old offsets before launching, including with MCCL_DEV_API_JIT=1.
  if(output.dc.rank!=rank || output.dc.nRanks!=n || output.dc.lsaSize<1 ||
     output.dc.lsaBarrier.nBarriers!=1 || output.dc.abortFlag==nullptr)
    MPI_Abort(MPI_COMM_WORLD,6);
  if(ginTest && (output.dc.ginSignalCount!=1 || output.dc.ginContextCount<1))
    MPI_Abort(MPI_COMM_WORLD,7);
  int* errors; CHECK(musaMalloc(&errors,sizeof(int))); CHECK(musaMemset(errors,0,sizeof(int)));
  if (ginTest) oldGinKernel<<<1,64>>>(output.dc,win,errors);
  else oldKernel<<<1,64>>>(output.dc,win,errors);
  CHECK(musaGetLastError()); CHECK(musaDeviceSynchronize());
  int e; CHECK(musaMemcpy(&e,errors,sizeof(int),musaMemcpyDeviceToHost)); if(e) MPI_Abort(MPI_COMM_WORLD,5);
  auto copied=output.dc; CHECK(mcclDevCommDestroy(comm,&copied));
  CHECK(mcclCommWindowDeregister(comm,win)); CHECK(mcclMemFree(ptr)); CHECK(musaFree(errors)); CHECK(mcclCommDestroy(comm));
  if(!rank) printf("PASS old headers / old AOT %s kernel / properties and DevComm canaries / copied-object destroy / DEV_API_JIT=%s\n",ginTest?"GIN":"LSA",getenv("MCCL_DEV_API_JIT")?getenv("MCCL_DEV_API_JIT"):"unset");
  MPI_Comm_free(&local);
  MPI_Finalize();
}
