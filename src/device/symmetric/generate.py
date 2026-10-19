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

def paste(sep, *args):
  return sep.join(args)

indents = 0
def emitln(f, lines):
  global indents
  for ln in ((lines,) if isinstance(lines, str) else lines):
    f.write('  '*indents + ln + '\n')

def indent(s):
  return '\n'.join('  '+l for l in s.splitlines())

class Rec(object):
  def __init__(me, **kw):
    me.__dict__.update(kw)
  def __eq__(x, y):
    if len(x) != len(y): return False
    for k in x:
      if k not in y: return False
      if x[k] != y[k]: return False
    return True
  def __hash__(me):
    h = 0
    for k in me.__dict__:
      h += hash((k, me.__dict__[k]))
    return h

################################################################################
# Edit this region for introducing new algos etc

reductions = ["AllReduce","ReduceScatter"]
all_reds = ["sum"]
all_tys = ["f32","f16","bf16","f8e4m3","f8e5m2"]

gin_algos = ["RailA2A_LsaLD", "RailA2A_LsaLDMC", "RailRing_LsaSTMC"]

mtls_algos_by_coll = {
  "AllReduce": ["AGxLLMC_R","RSxLDMC_AGxSTMC"],
  "AllGather": ["RailRing_LsaSTMC"],
  "ReduceScatter": ["LDMC", "RailA2A_LsaLDMC"]
}
ldmc_algos = ["RSxLDMC_AGxSTMC", "LDMC", "RailA2A_LsaLDMC"]

coll_to_lower = {
  "AllGather": "all_gather",
  "AllReduce": "all_reduce",
  "ReduceScatter": "reduce_scatter"
}

red_to_mcclDevRedOp = {
  "sum": "mcclDevSum"
}
red_to_Func = {
  "sum": "FuncSum"
}

ty_to_mcclDataType = {
  "f32": "mcclFloat32",
  "f16": "mcclFloat16",
  "bf16": "mcclBfloat16",
  "f8e4m3": "mcclFloat8e4m3",
  "f8e5m2": "mcclFloat8e5m2"
}
ty_to_cxxtype = {
  "f32": "float",
  "f16": "half",
  "bf16": "__mt_bfloat16",
  "f8e4m3": "__mt_fp8_e4m3",
  "f8e5m2": "__mt_fp8_e5m2"
}

def enumerate_kernels():
  for algo in ["LL","LLMC","ST","STMC","RailRing_LsaSTMC"]:
    yield Rec(coll="AllGather", algo=algo)
  for red in all_reds:
    for ty in all_tys:
      for algo in ["AGxLL_R","AGxLLMC_R","RSxLD_AGxST","RSxLDMC_AGxSTMC"]:
        yield Rec(coll="AllReduce", algo=algo, red=red, ty=ty)
      for algo in ["LL","LD","LDMC","RailA2A_LsaLD","RailA2A_LsaLDMC"]:
        yield Rec(coll="ReduceScatter", algo=algo, red=red, ty=ty)

def required_musa(k):
  # Plain peer-pointer kernels use native MUSA LD/ST, not CUDA SM60 instructions.
  # Multicast and GIN retain their independent capability gates below.
  plain = k.algo in ("RSxLD_AGxST", "ST", "LD")
  musart, arch, specific_sms = (0, 310, None) if plain else (0, 600, None)
  is_mtls = k.algo in mtls_algos_by_coll.get(k.coll, [])
  if is_mtls:
    musart = max(musart, 40310)
    arch = 610
  if k.coll in reductions:
    if k.ty == "bf16":
      musart = max(musart, 39300)
    if k.ty.startswith("f8"):
      musart = max(musart, 39380)
      arch = 610
      if k.algo in ldmc_algos:
        musart = 40370
        arch = None
        specific_sms = ["100a", "101a", "100f", "101f", "120a", "121a"]
  if k.algo == "RailRing_LsaSTMC" or (k.algo == "RailA2A_LsaLD" and k.ty == "f32" and k.red == "sum"):
    musart, arch, specific_sms = 0, 310, None
  return (musart, arch, specific_sms)

################################################################################

def kernel_fbase(k):
  base = coll_to_lower[k.coll]
  return base + ('_gin' if k.algo in gin_algos else '')

def kernel_fname(k):
  base = kernel_fbase(k)
  if k.coll in reductions:
    if k.algo in ldmc_algos and k.ty.startswith('f8'):
      return paste('_', base, k.red, k.ty, k.algo) + '.cu'
    else:
      return paste('_', base, k.red, k.ty) + '.cu'
  else:
    return base + '.cu'

def kernel_gencode(k):
  if k.coll in reductions and k.algo in ldmc_algos and k.ty.startswith('f8'):
    return "$(MCC_GENCODE_LDMC_FP8)"
  else:
    return "$(MCC_GENCODE)"

def kernel_cname(k):
  if k.coll in reductions:
    return paste("_", "mcclSymkDevKernel", k.coll, k.algo, k.red, k.ty)
  else:
    return paste("_", "mcclSymkDevKernel", k.coll, k.algo)

def kernel_conds(k):
  musart, arch, specific_sms = required_musa(k)
  if musart == 0 and arch == 0: return (None, None)

  musart_cond = "MUSART_VERSION >= %d"%musart
  if not specific_sms:
    arch_cond = "__MUSA_ARCH__ >= %d"%arch
  else:
    arch_cond = " || ".join(["0"] + ["MCCL_MUSA_ARCH_%sSPECIFIC==%d"%("FAMILY_" if sm[-1] == "f" else "", 10*int(sm.replace('a', '').replace('f', ''))) for sm in specific_sms])
  return musart_cond, arch_cond

def instantiate(k):
  musart_cond, arch_cond = kernel_conds(k)
  if (musart_cond, arch_cond) == (None, None):
    form_red_ty = (
      "__global__ void {cname}(mcclSymkDevWorkArgs4K MCCL_GRID_CONSTANT const args4K) {{\n"
      "  mcclSymkRun_{id}<{red}, {ty}>(&args4K.args);\n"
      "}}"
    )
    form = (
      "__global__ void {cname}(mcclSymkDevWorkArgs4K MCCL_GRID_CONSTANT const args4K) {{\n"
      "  mcclSymkRun_{id}(&args4K.args);\n"
      "}}"
    )
  else:
    form_red_ty = (
      "#if {musart_cond}\n"
      "  __global__ void {cname}(mcclSymkDevWorkArgs4K MCCL_GRID_CONSTANT const args4K) {{\n"
      "    #if {arch_cond}\n"
      "      mcclSymkRun_{id}<{red}, {ty}>(&args4K.args);\n"
      "    #endif\n"
      "  }}\n"
      "#endif"
    )
    form = (
      "#if {musart_cond}\n"
      "  __global__ void {cname}(mcclSymkDevWorkArgs4K MCCL_GRID_CONSTANT const args4K) {{\n"
      "    #if {arch_cond}\n"
      "      mcclSymkRun_{id}(&args4K.args);\n"
      "    #endif\n"
      "  }}\n"
      "#endif"
    )

  id = k.coll+'_'+k.algo
  cname = kernel_cname(k)
  if k.coll in reductions:
    inst = form_red_ty.format(cname=cname, id=id, red=red_to_Func[k.red], ty=ty_to_cxxtype[k.ty], musart_cond=musart_cond, arch_cond=arch_cond)
  else:
    inst = form.format(cname=cname, id=id, musart_cond=musart_cond, arch_cond=arch_cond)
  return inst

def prototype(k):
  musart_cond, arch_cond = kernel_conds(k)
  if musart_cond is None:
    form = "__global__ void {cname}(mcclSymkDevWorkArgs4K const);"
  else:
    form = (
      "#if {musart_cond}\n"
      "  __global__ void {cname}(mcclSymkDevWorkArgs4K const);\n"
      "#else\n"
      "  constexpr void* {cname} = nullptr;\n"
      "#endif"
    )
  return form.format(cname=kernel_cname(k), musart_cond=musart_cond)

################################################################################

def partition(vals, keyfn):
  ans = {}
  for x in vals:
    k = keyfn(x)
    if k not in ans:
      ans[k] = []
    ans[k].append(x)
  return ans


kernels_by_file = partition(enumerate_kernels(), lambda k: (kernel_fname(k), kernel_fbase(k)))

# Add dependency only files (e.g. allreduce.cu)
for fbase in set(kernel_fbase(k) for k in enumerate_kernels()):
  fname = fbase+'.cu'
  if (fname, fbase) not in kernels_by_file:
    kernels_by_file[fname, fbase] = []

files_to_print = ""
# Generate each kernel instantiation file
for (fname, fbase), ks in kernels_by_file.items():
  files_to_print += fname + ";"
  with open(os.path.join(gensrc, fname), "w") as f:
    emitln(f, '#include "sym_kernels.h"')
    emitln(f, '#include "symmetric/kernel.cuh"')
    emitln(f, '#include "symmetric/{fbase}.cuh"'.format(fbase=fbase))
    for k in ks:
      emitln(f, instantiate(k))

# Generate <gensrc>/sym_kernels_host.cc
with open(os.path.join(gensrc, "sym_kernels_host.cc"), "w") as f:
  emitln(f, '#include "sym_kernels.h"')
  emitln(f, '#include "device.h"')
  emitln(f, '')

  for k in enumerate_kernels():
    emitln(f, prototype(k))
  emitln(f, '')

  emitln(f, 'extern int const mcclSymkKernelCount = %d;' % len(list(enumerate_kernels())))
  emitln(f, 'void* mcclSymkKernelList[] = {')
  for k in enumerate_kernels():
    emitln(f, '(void*){cname},'.format(cname=kernel_cname(k)))
  emitln(f, 'nullptr};')
  emitln(f, '')

  emitln(f, 'int mcclSymkKernelRequirements[] = {')
  for index,k in enumerate(enumerate_kernels()):
    musart, _, _ = required_musa(k)
    sym = kernel_cname(k)
    emitln(f, '  %7d, /*%4d %s*/' % (musart or 0, index, sym));
  emitln(f, '};')
  emitln(f, '')

  emitln(f, 'void* mcclSymkGetKernelPtr(mcclSymkKernelId id, int red, mcclDataType_t ty) {')
  indents += 1
  emitln(f, 'switch (id) {')
  emitln(f, 'default: return nullptr;')
  for (coll, algo), coll_algo_ks in partition(enumerate_kernels(), lambda k: (k.coll, k.algo)).items():
    emitln(f, 'case mcclSymkKernelId_'+coll+'_'+algo+':')
    indents += 1
    if len(coll_algo_ks) == 1:
      emitln(f, 'return (void*)&'+kernel_cname(coll_algo_ks[0])+';')
    else:
      emitln(f, 'switch ((mcclDevRedOp_t)red) {')
      emitln(f, 'default: return nullptr;')
      for red, coll_algo_red_ks in partition(coll_algo_ks, lambda k: k.red).items():
        emitln(f, 'case '+red_to_mcclDevRedOp[red]+':')
        indents += 1
        emitln(f, 'switch (ty) {')
        emitln(f, 'default: return nullptr;')
        for k in coll_algo_red_ks:
          emitln(f, 'case '+ty_to_mcclDataType[k.ty]+': return (void*)'+kernel_cname(k)+';')
        emitln(f, '}')
        indents -= 1
      emitln(f, '}')
    indents -=1
  emitln(f, '}')
  indents -= 1
  emitln(f, '}')

# Generate <gensrc>/rules.mk
files_to_print += "rules.mk;"
files_to_print += "sym_kernels_host.cc;"

if os.environ.get("MCCL_USE_CMAKE", "0") == "1":
    print(files_to_print)

with open(os.path.join(gensrc, "rules.mk"), "w") as f:
  inst_names = sorted(set(kernel_fname(k) for k in enumerate_kernels()))
  names = inst_names
  f.write("LIB_OBJS_SYM_GEN = $(patsubst %,$(OBJDIR)/genobj/symmetric/%.o,{names})\n"
          .format(names=" ".join(names)))
  f.write("\n")
  sym_gen_host = names + ['sym_kernels_host.cc']
  f.write("LIB_OBJS_SYM_GEN_HOST = $(patsubst %,$(OBJDIR)/genobj/symmetric/%.host,{sym_gen_host})\n"
          .format(sym_gen_host=" ".join(sym_gen_host)))
  for host_file_name in sym_gen_host:
    f.write(
      "$(OBJDIR)/genobj/symmetric/{host_file_name}.host: $(OBJDIR)/gensrc/symmetric $(OBJDIR)/genobj/symmetric/{host_file_name}.d\n"

      "\t" "$(call COMPILE_HOST,$@,$(OBJDIR)/gensrc/symmetric/{host_file_name})\n"
      "\n"
      .format(host_file_name=host_file_name)
    )

  inst_names = sorted(set((kernel_fbase(k), kernel_fname(k), kernel_gencode(k)) for k in enumerate_kernels()))
  for fbase, name, gencode in inst_names:
    f.write(
      "$(OBJDIR)/genobj/symmetric/{name}.o: $(OBJDIR)/gensrc/symmetric $(OBJDIR)/genobj/symmetric/{fbase}.cu.d\n"
      "\t" "$(call COMPILE_SYM,$@,$(OBJDIR)/gensrc/symmetric/{name},{gencode})\n"
      "\n"
      .format(name=name, fbase=fbase, gencode=gencode)
    )
