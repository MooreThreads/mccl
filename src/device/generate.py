#!/usr/bin/env python3
#
# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

import os
import sys
import shutil

# Order of redops, tys, protos, algos must match src/include/device.h
all_colls =  ["Broadcast","Reduce","AllGather","ReduceScatter","AllReduce","SendRecv"]
all_redops = ["Sum","Prod","MinMax","PreMulSum","SumPostDiv"]
all_tys =    ["i8","u8","i32","u32","i64","u64","f16","f32","f64","bf16","f8e4m3","f8e5m2"]
all_protos = ["LL","LL128","SIMPLE"]
all_algos =  ["TREE","RING","COLLNET_DIRECT","COLLNET_CHAIN","MTLS","MTLS_TREE","PAT"]

################################################################################
# The first command line argument is the path to the directory to generate and
# populate.

gensrc = sys.argv[1]

if os.path.exists(gensrc):
  for name in os.listdir(gensrc):
    path = os.path.join(gensrc, name)
    if os.path.isfile(path):
      os.remove(path)
    elif os.path.isdir(path):
      shutil.rmtree(path)
else:
  os.mkdir(gensrc)

################################################################################
# The second  command line argument is used as a regex to filter the functions
# which make it into libmccl. This is helpful for reducing the binary when
# developing device code. The regex supports non-space containing globs '*',
# parentheses '(x)', and union 'a|b'. The string representing the function has
# one of the forms:
#
# SendRecv
# (AllGather|Broadcast) <algo> <proto>
# (AlLReduce|Reduce|ReduceScatter) <redop> <type> <algo> <proto>
#
# The possible values for redop, type, algo, proto can be found in the all_<foo>
# lists at the top of this file.
#
# Since the Makefile forwards this from the ONLY_FUNCS variable, useful command
# line examples are given:
"""
# Only send/recv:
make ONLY_FUNCS="SendRecv"

# Only non-reductions:
make ONLY_FUNCS="AllGather * *|Broadcast * *|SendRecv"

# Only AllReduce sum f32 (but all algos, protos)
make ONLY_FUNCS="AllReduce Sum f32 * *"

# Only AllReduce minmax i32 MTLS (but all protos)
make ONLY_FUNCS="AllReduce MinMax i32 MTLS *"

# AllReduce sum <all floats> RING LL128
make ONLY_FUNCS="AllReduce Sum f32 RING LL128"
"""

# Paste all non-None arguments together with `sep`.
def paste(sep, *args):
  return sep.join(x for x in args if x is not None)

func_pattern = sys.argv[2:3]
if func_pattern and func_pattern[0]:
  import re
  func_pattern = func_pattern[0]
  func_pattern = func_pattern.replace("*", "[^ ]*")
  func_pattern += "$"
  def func_filter(*fn):
    return None is not re.match(func_pattern, paste(" ", *fn), flags=re.IGNORECASE)
else:
  def func_filter(coll, redop, ty, algo, proto):
    return True

################################################################################

algos_of_coll = {
  "AllGather":     ["RING","COLLNET_DIRECT","MTLS","PAT"],
  "AllReduce":     ["TREE","RING","COLLNET_DIRECT","COLLNET_CHAIN","MTLS","MTLS_TREE"],
  "Broadcast":     ["RING"],
  "Reduce":        ["RING"],
  "ReduceScatter": ["RING","COLLNET_DIRECT","MTLS","PAT"],
  "SendRecv":      [None]
}

coll_camel_to_lower = {
  "AllGather":     "all_gather",
  "AllReduce":     "all_reduce",
  "Broadcast":     "broadcast",
  "Reduce":        "reduce",
  "ReduceScatter": "reduce_scatter",
  "SendRecv":      "sendrecv"
}
coll_lower_to_camel = {coll_camel_to_lower[x]: x for x in coll_camel_to_lower}

################################################################################

# Returns pair of minimum required values for (MUSART_VERSION, __MUSA_ARCH__)
# or None if function is never supported. Note that (0, 0) encodes universal
# support.
def required_musa(coll, redop, ty, algo, proto):
  musart, arch = 0, 0
  # kernels mapped to by coll="Nop" functions have coll="Generic"
  if coll in ("SendRecv", "Generic", "Nop"): return (musart, arch)

  if proto!="SIMPLE" and algo not in ("RING","TREE"): return None

  if coll in ("AllReduce","Reduce","ReduceScatter"):
    if redop=="SumPostDiv" and ty[0] not in ("i","u"): return None
    if ty=="bf16": musart = max(musart, 39300)
    if ty.startswith("f8"):
      musart = max(musart, 39380)
      arch = max(arch, 310)

  if "MTLS" in algo:
    if coll in ("AllReduce","Reduce","ReduceScatter"):
      # Must match mcclMtlsSupported() in src/include/device.h
      mtls_ok = ((ty in ("i32","u32","i64","u64") and redop in ("Sum","MinMax")) or
                 (ty in ("f32","f64") and redop=="Sum") or
                 (ty in ("f16","bf16") and redop in ("Sum","MinMax")))
      if not mtls_ok: return None
    musart = max(musart, 40310)
    arch = max(arch, 610)

  return (musart, arch)

# Maps functions to the chosen representative for the equivalence class it
# belongs to. For instance (sum, signed int) maps to (sum, unsigned int).
def equivalent_primary(coll, redop, ty, algo, proto):
  if coll in ("AllReduce", "Reduce", "ReduceScatter"):
    # map signed integer sum/prod to unsigned
    if redop in ("Prod","PreMulSum","SumPostDiv") and ty[0]=="i":
      if redop == "SumPostDiv" and ty[1] == "8":
        return (coll, redop, ty, algo, proto)
      else:
        return (coll, redop, "u"+ty[1:], algo, proto)
    # map signed integer min/max to unsigned for non-MTLS
    if redop=="MinMax" and ty[0]=="i" and ("MTLS" not in algo):
      return (coll, redop, "u"+ty[1:], algo, proto)
  return (coll, redop, ty, algo, proto)

# Map to another func representing the best kernel to use. Every distinct value
# returned will instantiate a mcclDevKernel specialized to run this func
# without function call overhead.
def best_kernel(coll, redop, ty, algo, proto):
  def best(coll, redop, ty, algo, proto):
    # Modify this logic to control how many kernels are specialized.
    # if coll=="Nop": return ("Generic", None, None, None, None)
    # if coll=="SendRecv": return ("SendRecv", None, None, None, None)
    # if coll in ("AllGather","Broadcast"): return (coll, None, None, "RING", "LL")
    # return (coll, "Sum", ty, ("TREE" if algo=="TREE" else "RING"), "LL")
    return (coll, redop, ty, algo, proto)
  # Need to ensure kernel is specialize for a primary function
  kfn = equivalent_primary(*best(coll, redop, ty, algo, proto))
  # And isn't filtered out.
  if not func_filter(*kfn): return ("Generic", None, None, None, None)
  return kfn

# Order rows are enumerated must match formula of `mcclDevFuncId()`:
def enumerate_func_rows():
  yield ("SendRecv", None, None, None, None)
  for coll in ("AllGather", "Broadcast"):
    algos = algos_of_coll[coll]
    for algo in algos:
      for proto in all_protos:
        yield (coll, None, None, algo, proto)
  for coll in ("AllReduce", "Reduce", "ReduceScatter"):
    algos = algos_of_coll[coll]
    for redop in all_redops:
      for ty in all_tys:
        for algo in algos:
          for proto in all_protos:
            yield (coll, redop, ty, algo, proto)

################################################################################

def is_built(coll, redop, ty, algo, proto):
  built = required_musa(coll, redop, ty, algo, proto)
  built = built and func_filter(coll, redop, ty, algo, proto)
  return built

# Returns None if required_musa(...) is None.
# Returns the coll="Nop" function if developer has filtered it out.
# Otherwise just returns func it was given.
def validate(coll, redop, ty, algo, proto):
  valid = required_musa(coll, redop, ty, algo, proto)
  built = valid and func_filter(coll, redop, ty, algo, proto)
  if built: return (coll, redop, ty, algo, proto)
  if valid: return ("Nop", None, None, None, None)
  return None

# Corresponds to mcclDevFuncRowToId[]
func_rows = [validate(*fn) for fn in enumerate_func_rows()]

# Corresponds to mcclDevFuncTable[]
primary_funcs = sorted(set(equivalent_primary(*fn) for fn in func_rows if fn is not None))

# primary_to_index[primary_funcs[i]] == i
primary_to_index = {fn: i for (i,fn) in zip(range(len(primary_funcs)), primary_funcs)}

kernel_funcs = sorted(set(best_kernel(*fn) for fn in primary_funcs))

################################################################################

# Generate <gensrc>/device_table.cu
with open(os.path.join(gensrc, "device_table.cu"), "w") as f:
  out = f.write
  out('#include "common.h"\n')
  out("\n")

  for fn in primary_funcs:
    sym = paste("_", "mcclDevFunc", *fn)
    musart, arch = required_musa(*fn)
    if (musart, arch) != (0, 0):
      out("#if MUSART_VERSION >= %d && __MUSA_ARCH__ >= %d\n" % (musart, arch))
    out("__device__ void %s();\n" % sym)
    if (musart, arch) != (0, 0):
      out("#endif\n")
  out("\n")

  out("__device__ mcclDevFuncPtr_t const mcclDevFuncTable[] = {\n");
  index = 0
  for fn in primary_funcs:
    sym = paste("_", "mcclDevFunc", *fn)
    musart, arch = required_musa(*fn)
    if (musart, arch) != (0, 0):
      out("#if MUSART_VERSION >= %d && __MUSA_ARCH__ >= %d\n" % (musart ,arch))
    out("/*%4d*/ %s,\n" % (index, sym))
    if (musart, arch) != (0, 0):
      out("#else\n" "/*%4d*/ nullptr,\n" "#endif\n" % index)
    index += 1
  out("nullptr};\n")
  out("\n")

  out("// Workaround for https://reviews.llvm.org/D55580\n"
      "__device__ void mcclWorkaroundClangD55580() {}\n")

# Generate <gensrc>/host_table.cc
with open(os.path.join(gensrc, "host_table.cc"), "w") as f:
  out = f.write
  out('#include "device.h"\n')
  out("\n")

  out("extern int const mcclDevFuncIdCount = %d;\n" % len(primary_funcs))

  # The mapping from function rows to valid primary function ids.
  out("extern int const mcclDevFuncRowToId[] = {\n")
  index = 0
  for fn in func_rows:
    fn_id, comment = -1, ""
    if fn is not None:
      fn_id = primary_to_index[equivalent_primary(*fn)]
      comment = " // " + paste(" ", *fn)
    out("/*%4d*/ %d,%s\n" % (index, fn_id, comment))
    index += 1
  out("-1};\n")
  out("\n")

  # Specialized unregistered-P2P kernel: deeper unroll is profitable on mp32
  # SIMPLE copies, while registered/LL/Scatter plans keep the generic kernel.
  has_p2p_copy8 = ("SendRecv", None, None, None, None) in primary_funcs
  if has_p2p_copy8:
    out("__global__ void mcclDevKernel_P2pCopy8(mcclDevKernelArgs4K const);\n")
    out("__global__ void mcclDevKernel_P2pGather6(mcclDevKernelArgs4K const);\n")
    out("extern void* const mcclDevKernelP2pCopy8 = (void*)mcclDevKernel_P2pCopy8;\n")
    out("extern void* const mcclDevKernelP2pGather6 = (void*)mcclDevKernel_P2pGather6;\n")
  else:
    out("extern void* const mcclDevKernelP2pCopy8 = nullptr;\n")
    out("extern void* const mcclDevKernelP2pGather6 = nullptr;\n")
  # Forward declarations of kernels.
  for kfn in kernel_funcs:
    musart, _ = required_musa(*kfn)
    sym = paste("_", "mcclDevKernel", *kfn)
    if musart != 0: out("#if MUSART_VERSION >= %d\n" % musart)
    # __global__ below gets removed by the host compiler, which results in
    # Coverity diagnosing a specifiers inconsistency.
    out("// coverity[declaration]\n")
    out("__global__ void %s(mcclDevKernelArgs4K const);\n" % sym)
    if musart != 0: out("#endif\n")
  out("\n")

  # List of all kernel function pointers.
  out("extern int const mcclDevKernelCount = %d;\n" % (len(kernel_funcs)+2*int(has_p2p_copy8)))
  out("void* mcclDevKernelList[] = {\n")
  index = 0
  for kfn in kernel_funcs:
    musart, _ = required_musa(*kfn)
    sym = paste("_", "mcclDevKernel", *kfn)
    if musart != 0: out("#if MUSART_VERSION >= %d\n" % musart)
    out("/*%4d*/ (void*)%s,\n" % (index, sym));
    if musart != 0: out("#else\n" "/*%4d*/ nullptr,\n" "#endif\n" % index)
    index += 1
  if has_p2p_copy8: out("(void*)mcclDevKernel_P2pCopy8,\n(void*)mcclDevKernel_P2pGather6,\n")
  out("nullptr};\n")
  out("\n")

  out("int mcclDevKernelRequirements[] = {\n")
  for index,kfn in enumerate(kernel_funcs):
    musart,_ = required_musa(*kfn)
    sym = paste("_", "mcclDevKernel", *kfn)
    out("  %7d, /*%4d %s*/\n" % (musart or 0, index, sym));
  if has_p2p_copy8: out("0,\n0,\n")
  out("};\n")
  out("\n")

  # Maps primary id to kernel function pointer.
  out("extern void* const mcclDevKernelForFunc[] = {\n")
  index = 0
  for fn in primary_funcs:
    kfn = best_kernel(*fn)
    sym = paste("_", "mcclDevKernel", *kfn)
    musart, _ = required_musa(*kfn)
    if musart != 0: out("#if MUSART_VERSION >= %d\n" % musart)
    out("/*%4d*/ (void*)%s,\n" % (index, sym))
    if musart != 0: out("#else\n" "/*%4d*/ nullptr,\n" "#endif\n" % index)
    index += 1
  out("nullptr};\n")
  out("\n")

  # Does the prior map use an explicitly specialized kernel.
  out("extern bool const mcclDevKernelForFuncIsSpecialized[] = {\n")
  index = 0
  for fn in primary_funcs:
    kfn = best_kernel(*fn)
    specialized = "1" if fn == kfn else "0"
    out("/*%4d*/ %s,\n" % (index, specialized))
    index += 1
  out("0};\n")

# Maps to .cu filename which implements this func. The only constraint is that
# "coll" is reflected in the name: formally that no two funcs having different
# coll's map to the same filename.
def impl_filename(coll, redop, ty, algo, proto):
  return "%s.cu" % paste("_", coll_camel_to_lower[coll], redop and redop.lower(), ty)

# Partition the functions and kernels to the .cu filenames. The partition is
# a dictionary mapping filename to (coll, func-tuple list)
def partition_by_name(fns):
  ans = {}
  for fn in fns:
    name = impl_filename(*fn)
    coll = fn[0]
    if name not in ans:
      ans[name] = (coll, [])
    ans[name][1].append(fn)
  return ans

name_to_funcs = partition_by_name(fn for fn in primary_funcs if fn[0]!="Nop")
name_to_kernels = partition_by_name(kfn for kfn in kernel_funcs if kfn[0]!="Generic")

files = ""
for name in sorted(name_to_funcs.keys()):
    files += name + ";"
if has_p2p_copy8: files += "p2p_copy8.cu;p2p_gather6.cu;"
files += "device_table.cu;"
files += "host_table.cc"

# Do not print files when running make
if os.environ.get("MCCL_USE_CMAKE", "0") == "1":
    print(files)

# Generate <gensrc>/rules.mk
with open(os.path.join(gensrc, "rules.mk"), "w") as f:
  out = f.write
  impl_names = sorted(name_to_funcs.keys())
  if has_p2p_copy8: impl_names.extend(["p2p_copy8.cu", "p2p_gather6.cu"])
  names = impl_names + ["device_table.cu"]
  out("LIB_OBJS_GEN = $(patsubst %,$(OBJDIR)/genobj/%.o,{names})\n"
      .format(names=" ".join(names)))
  out("\n")
  dev_gen_host = names + ['host_table.cc']
  f.write("LIB_OBJS_DEV_GEN_HOST = $(patsubst %,$(OBJDIR)/genobj//%.host,{dev_gen_host})\n"
          .format(dev_gen_host=" ".join(dev_gen_host)))
  for host_file_name in dev_gen_host:
    f.write(
      "$(OBJDIR)/genobj//{host_file_name}.host: $(OBJDIR)/gensrc/ $(OBJDIR)/genobj//{host_file_name}.d\n"

      "\t" "$(call COMPILE_HOST,$@,$(OBJDIR)/gensrc//{host_file_name})\n"
      "\n"
      .format(host_file_name=host_file_name)
    )

  # For each <coll>_<op>_<ty>.cu compile to a .cu.o file. Notice the dependencies
  # come from the suffix-erased file (e.g. 'gensrc/all_reduce.cu')
  for name in impl_names:
    coll = "SendRecv" if name in ("p2p_copy8.cu", "p2p_gather6.cu") else name_to_funcs[name][0]
    out(
      "$(OBJDIR)/genobj/{name}.o: $(OBJDIR)/gensrc $(OBJDIR)/genobj/{lower_coll}.cu.d\n"
      "\t" "$(call COMPILE,$@,$(OBJDIR)/gensrc/{name})\n"
      "\n"
      .format(name=name, lower_coll=coll_camel_to_lower[coll])
    )

# Add the suffix-erased .cu's which are used only for dependency scraping.
for coll in set(coll for (coll,_,_,_,_) in primary_funcs if coll!="Nop"):
  name = impl_filename(coll, None, None, None, None)
  if name not in name_to_funcs:
    name_to_funcs[name] = (coll, [])

redop_to_cxx = {
  None: "FuncCopy",
  "Sum": "FuncSum",
  "Prod": "FuncProd",
  "MinMax": "FuncMinMax",
  "PreMulSum": "FuncPreMulSum",
  "SumPostDiv": "FuncSumPostDiv"
}

ty_to_cxx = {
  None: "int8_t",
  "i8": "int8_t",
  "u8": "uint8_t",
  "i32": "int32_t",
  "u32": "uint32_t",
  "i64": "int64_t",
  "u64": "uint64_t",
  "f16": "half",
  "f32": "float",
  "f64": "double",
  "bf16": "__mt_bfloat16",
  "f8e4m3": "__mt_fp8_e4m3",
  "f8e5m2": "__mt_fp8_e5m2"
}

# Generate each <gensrc>/<impl>.cu:
for name in name_to_funcs.keys():
  (coll, fns) = name_to_funcs[name]
  with open(os.path.join(gensrc, name), "w") as f:
    out = f.write
    out(
      '#include "common.h"\n'
      '#include "{lower_coll}.h"\n'
      .format(lower_coll=coll_camel_to_lower[coll])
    )

    (_, kfns) = name_to_kernels.get(name) or (None, [])
    for kfn in kfns:
      (coll, redop, ty, algo, proto) = kfn
      sym = paste("_", coll, redop, ty, algo, proto)
      fn_id = primary_to_index[kfn]
      musart, arch = required_musa(*kfn)
      s = "DEFINE_mcclDevKernel({sym}, mcclFunc{coll}, {redop_cxx}, {ty_cxx}, MCCL_ALGO_{algo}, MCCL_PROTO_{proto}, {fn_id})\n"
      if (musart, arch) != (0, 0):
        # Add conditional compilation logic around s. If MUSART_VERSION is satisfactory
        # we must compile a kernel regardless of __MUSA_ARCH__ since the host code has
        # to link against some stub.
        s = "#if MUSART_VERSION >= {musart}\n" \
            "  #if __MUSA_ARCH__ < {arch}\n" \
            "    DEFINE_mcclDevKernel_nop({sym}, mcclFunc{coll}, {redop_cxx}, {ty_cxx}, MCCL_ALGO_{algo}, MCCL_PROTO_{proto}, {fn_id})\n" \
            "  #else\n" \
            "    " + s + \
            "  #endif\n" \
            "#endif\n"
      out(s.format(
        musart=musart, arch=arch, sym=sym, coll=coll,
        redop_cxx=redop_to_cxx[redop], ty_cxx=ty_to_cxx[ty],
        algo=(algo or "RING"), proto=(proto or "SIMPLE"), fn_id=fn_id
      ))

    for fn in fns:
      (coll, redop, ty, algo, proto) = fn
      sym = paste("_", coll, redop, ty, algo, proto)
      musart, arch = required_musa(*fn)
      if (musart, arch) != (0, 0):
        out("#if MUSART_VERSION >= %d && __MUSA_ARCH__ >= %d\n" % (musart, arch))
      out(
        "DEFINE_mcclDevFunc({sym}, mcclFunc{coll}, {redop_cxx}, {ty_cxx}, MCCL_ALGO_{algo}, MCCL_PROTO_{proto})\n"
        .format(sym=sym, coll=coll, redop_cxx=redop_to_cxx[redop], ty_cxx=ty_to_cxx[ty],
                algo=(algo or "RING"), proto=(proto or "SIMPLE"))
      )
      if (musart, arch) != (0, 0):
        out("#endif\n")
if has_p2p_copy8:
  with open(os.path.join(gensrc, "p2p_copy8.cu"), "w") as f:
    out = f.write
    out('#include "common.h"\n#include "sendrecv.h"\n')
    copy8_id = primary_to_index[("SendRecv", None, None, None, None)]
    out("__global__ __launch_bounds__(MCCL_MAX_NTHREADS) void mcclDevKernel_P2pCopy8(mcclDevKernelArgs4K MCCL_GRID_CONSTANT const args4K) {\n")
    out("#if __MUSA_ARCH__ == 320\n  constexpr int copyUnroll = 8;\n#else\n  constexpr int copyUnroll = 4;\n#endif\n")
    out("  mcclKernelMain<%d, RunWorkBatchP2p<int8_t, FuncCopy<int8_t>, copyUnroll>>(args4K);\n}\n" % copy8_id)

if has_p2p_copy8:
  with open(os.path.join(gensrc, "p2p_gather6.cu"), "w") as f:
    f.write('#include "common.h"\n#include "sendrecv.h"\n')
    f.write("__global__ __launch_bounds__(MCCL_MAX_NTHREADS) void mcclDevKernel_P2pGather6(mcclDevKernelArgs4K MCCL_GRID_CONSTANT const args4K) {\n")
    f.write("#if __MUSA_ARCH__ == 320\n  constexpr int gatherUnroll = 6;\n#else\n  constexpr int gatherUnroll = 4;\n#endif\n")
    f.write("  mcclKernelMain<%d, RunWorkBatchP2p<int8_t, FuncCopy<int8_t>, gatherUnroll>>(args4K);\n}\n" % copy8_id)
