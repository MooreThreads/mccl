/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "core.h"
#include "graph.h"
#include "topo.h"
#include "comm.h"
#include "mccl.h"
#include "mtmlwrap.h"
#include "coll_net.h"
#include "transport.h"
#include <sys/stat.h>
#include <dirent.h>
#include <fcntl.h>
#include "cpuset.h"
#include "bootstrap.h"
#include <algorithm>
#include <mutex>

#define BUSID_SIZE (sizeof("0000:00:00.0"))
#define BUSID_REDUCED_SIZE (sizeof("0000:00"))

const char* topoNodeTypeStr[] = { "GPU", "PCI", "NVS", "CPU", "NIC", "NET", "GIN" };
const char* topoLinkTypeStr[] = { "LOC", "MTL", "",    "C2C", "PCI",    "",    "",    "",    "", "SYS", "NET" };
const char* topoPathTypeStr[] = { "LOC", "MTL", "NVB", "C2C", "PIX", "PXB", "P2C", "PXN", "PHB", "SYS", "NET", "DIS" };

/******************************************************************/
/******************* Graph Creation Functions *********************/
/******************************************************************/

// Get an int64 from a PCI path. For example, sys/class/pci0000:00/0000:00:02.0/0000:02:00.0/ will return 0x000002000.
mcclResult_t pciPathToInt64(char* path, int offset, int minOffset, int64_t* id) {
  char* str = path+offset;
  // Remove trailing "/"
  if (*str == '/') str--;
  // Find next /
  while (*str != '/') str--;
  str++;
  int64_t numid;
  MCCLCHECK(busIdToInt64(str, &numid));
  // Ignore subdevice because those should use the same PCI link so we want to merge nodes.
  numid -= numid & 0xf;
  *id = numid;
  return mcclSuccess;
}

static mcclResult_t findLocalCpu(struct mcclTopoNode* node, struct mcclTopoNode** cpu, struct mcclTopoNode* from) {
  *cpu = NULL;
  if (node->type == CPU) {
    *cpu = node;
    return mcclSuccess;
  }
  for (int l=0; l<node->nlinks; l++) {
    // Go up the PCI tree to find the CPU. Follow only PCI switches.
    if (node->links[l].type == LINK_PCI
	&& node->links[l].remNode != from
	&& (node->links[l].remNode->type == PCI
	    || node->links[l].remNode->type == CPU)) {
      MCCLCHECK(findLocalCpu(node->links[l].remNode, cpu, node));
    }
    if (*cpu != NULL) return mcclSuccess;
  }
  return mcclSuccess;
}

int interCpuBw = 0;
int cpuPciBw = 0;

static mcclResult_t mcclTopoGetInterCpuBw(struct mcclTopoNode* cpu, float* bw) {
  *bw = LOC_BW;
  if (cpu->cpu.arch == MCCL_TOPO_CPU_ARCH_POWER) {
    *bw = P9_BW;
    return mcclSuccess;
  }
  if (cpu->cpu.arch == MCCL_TOPO_CPU_ARCH_ARM) {
    *bw = ARM_BW;
    return mcclSuccess;
  }
  if (cpu->cpu.arch == MCCL_TOPO_CPU_ARCH_X86 && cpu->cpu.vendor == MCCL_TOPO_CPU_VENDOR_INTEL) {
    *bw =
      cpu->cpu.model == MCCL_TOPO_CPU_MODEL_INTEL_ERP ? ERP_QPI_BW :
      cpu->cpu.model == MCCL_TOPO_CPU_MODEL_INTEL_SRP ? SRP_QPI_BW :
      cpu->cpu.model == MCCL_TOPO_CPU_MODEL_INTEL_SKL ? SKL_QPI_BW :
      BDW_QPI_BW;
  }
  if (cpu->cpu.arch == MCCL_TOPO_CPU_ARCH_X86 && cpu->cpu.vendor == MCCL_TOPO_CPU_VENDOR_AMD) {
    *bw = AMD_BW;
  }
  if (cpu->cpu.arch == MCCL_TOPO_CPU_ARCH_X86 && cpu->cpu.vendor == MCCL_TOPO_CPU_VENDOR_ZHAOXIN) {
    *bw = cpu->cpu.model ==  MCCL_TOPO_CPU_MODEL_YONGFENG ? YONGFENG_ZPI_BW : ZPI_BW;
  }
  return mcclSuccess;
}

enum mcclMtLinkDeviceType {
  mcclMtLinkDeviceUnknown,
  mcclMtLinkDeviceGpu,
  mcclMtLinkDeviceSwitch,
  mcclMtLinkDeviceBridge, // IBM/Power MTLink bridge (Device 04ea)
};

mcclResult_t mcclTopoGetNode(struct mcclTopoSystem* system, struct mcclTopoNode** node, int type, uint64_t id) {
  for (int i=0; i<system->nodes[type].count; i++) {
    if (system->nodes[type].nodes[i].id == id) {
      *node = system->nodes[type].nodes+i;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoCreateNode(struct mcclTopoSystem* system, struct mcclTopoNode** node, int type, uint64_t id) {
  if (system->nodes[type].count == MCCL_TOPO_MAX_NODES) {
    WARN("Error : tried to create too many nodes of type %d", type);
    return mcclInternalError;
  }
  struct mcclTopoNode* n = system->nodes[type].nodes+system->nodes[type].count;
  system->nodes[type].count++;
  n->type = type;
  n->id = id;
  if (type == GPU) {
    n->gpu.dev = MCCL_TOPO_UNDEF;
    n->gpu.rank = MCCL_TOPO_UNDEF;
    n->gpu.musaCompCap = MCCL_TOPO_UNDEF;
  } else if (type == CPU) {
    n->cpu.arch = MCCL_TOPO_UNDEF;
    n->cpu.vendor = MCCL_TOPO_UNDEF;
    n->cpu.model = MCCL_TOPO_UNDEF;
  } else if (type == NET || type == GIN) {
    n->net.asic = 0ULL;
    n->net.port = MCCL_TOPO_UNDEF;
    n->net.bw = 0.0;
    n->net.latency = 0.0;
  }
  *node = n;
  return mcclSuccess;
}

mcclResult_t mcclTopoRemoveNode(struct mcclTopoSystem* system, int type, int index) {
  struct mcclTopoNode* delNode = system->nodes[type].nodes+index;
  for (int t=0; t<MCCL_TOPO_NODE_TYPES; t++) {
    free(delNode->paths[t]);
    for (int n=0; n<system->nodes[t].count; n++) {
      struct mcclTopoNode* node = system->nodes[t].nodes+n;
      if (node == delNode) continue;
      for (int l=0; l<node->nlinks; l++) {
        while (l<node->nlinks && node->links[l].remNode == delNode) {
          memmove(node->links+l, node->links+l+1, (node->nlinks-l-1)*sizeof(struct mcclTopoLink));
          node->nlinks--;
        }
        if (l<node->nlinks && node->links[l].remNode->type == type && node->links[l].remNode >= delNode) {
          node->links[l].remNode--;
        }
      }
    }
  }
  memmove(delNode, delNode+1, (system->nodes[type].count-index-1)*sizeof(struct mcclTopoNode));
  system->nodes[type].count--;
  return mcclSuccess;
}

mcclResult_t mcclTopoConnectNodes(struct mcclTopoNode* node, struct mcclTopoNode* remNode, int type, float bw) {
  // Aggregate links into higher bw for MTLink
  struct mcclTopoLink* link;
  for (link = node->links; link - node->links != MCCL_TOPO_MAX_LINKS && link->remNode; link++) {
    if (link->remNode == remNode && link->type == type) break;
  }
  if (link - node->links == MCCL_TOPO_MAX_LINKS) {
    WARN("Error : too many Topo links (max %d)", MCCL_TOPO_MAX_LINKS);
    return mcclInternalError;
  }
  if (link->remNode == NULL) node->nlinks++;
  link->type = type;
  link->remNode = remNode;
  link->bw += bw;

  // Sort links in BW descending order
  struct mcclTopoLink linkSave;
  memcpy(&linkSave, link, sizeof(struct mcclTopoLink));
  while (link != node->links) {
    if ((link-1)->bw >= linkSave.bw) break;
    memcpy(link, link-1, sizeof(struct mcclTopoLink));
    link--;
  }
  memcpy(link, &linkSave, sizeof(struct mcclTopoLink));
  return mcclSuccess;
}

// BCM Gen4 Switches present themselves as a two-level hierarchical switch
// even though they're supposed to sustain full BW across all ports.
// Flatten the switch as this extra level can break the search and make
// MCCL take wrong topology decisions.
int getBcmGen(uint64_t id, int level) {
  if ((id & 0xfffffffffffff000) == 0x1000c0101000a000) return 4;
  if ((id & 0xfffffffffffff000) == (0x1000c03010000000 | level*0x1000)) return 5;
  return 0;
}
mcclResult_t mcclTopoFlattenBcmSwitches(struct mcclTopoSystem* system) {
  mcclResult_t ret = mcclSuccess;
  for (int s=0; s<system->nodes[PCI].count; s++) {
    struct mcclTopoNode* pciSwitch = system->nodes[PCI].nodes+s;
    int gen = getBcmGen(pciSwitch->pci.device, 0);
    // Flatten Gen4 PEX switches in base mode
    if (gen) {
      // Find sub switches with the same device ID.
      int64_t* subSwIds;
      MCCLCHECK(mcclCalloc(&subSwIds, pciSwitch->nlinks));
      int subs = 0;
      for (int l=0; l<pciSwitch->nlinks; l++) {
        struct mcclTopoNode* sub = pciSwitch->links[l].remNode;
        // Only fuse sub switches with the same device ID.
        if (sub->type != PCI || getBcmGen(sub->pci.device, 1) != gen) continue;
        // Save sub switch for later
        subSwIds[subs++] = sub->id;
        // Remove link to that sub switch
        memmove(pciSwitch->links+l, pciSwitch->links+l+1, (pciSwitch->nlinks-l-1)*(sizeof(struct mcclTopoLink)));
        pciSwitch->nlinks--;
        // Don't increase l for the next iteration as we just shifted all links by one.
        l--;
      }

      for (int s=0; s<subs; s++) {
        // Find sub switch (system->nodes[PCI].nodes is changing every time we remove a node)
        int index;
        MCCLCHECKGOTO(mcclTopoIdToIndex(system, PCI, subSwIds[s], &index), ret, fail);
        struct mcclTopoNode* sub = system->nodes[PCI].nodes+index;
        // Connect all sub PCI devices to the parent switch
        for (int l=0; l<sub->nlinks; l++) {
          struct mcclTopoNode* remNode = sub->links[l].remNode;
          if (remNode == pciSwitch) continue;
          // Add link from parent PCI switch -> PCI device
          if (pciSwitch->nlinks == MCCL_TOPO_MAX_LINKS) {
            WARN("Error : too many Topo links (max %d)", MCCL_TOPO_MAX_LINKS);
            ret = mcclInternalError;
            goto fail;
          }
          memcpy(pciSwitch->links+pciSwitch->nlinks, sub->links+l, sizeof(struct mcclTopoLink));
          pciSwitch->nlinks++;
          // Update link from PCI device -> parent PCI switch
          for (int rl=0; rl<remNode->nlinks; rl++) {
            if (remNode->links[rl].remNode == sub) {
              remNode->links[rl].remNode = pciSwitch;
              break;
            }
          }
        }
        MCCLCHECKGOTO(mcclTopoRemoveNode(system, PCI, index), ret, fail);
      }
      // Set subdevice to 0xffff to make sure we don't merge this switch again.
      pciSwitch->pci.device |= 0xffff;
      free(subSwIds);
      // Restart, as system->nodes[PCI].nodes has changed.
      s = -1;  // Will be incremented to 0 in the next loop iteration
      continue;
fail:
      free(subSwIds);
      return ret;
    }
  }
  return ret;
}

mcclResult_t mcclTopoConnectCpus(struct mcclTopoSystem* system) {
  // And connect all CPU nodes together
  for (int n=0; n<system->nodes[CPU].count; n++) {
    struct mcclTopoNode* cpu1 = system->nodes[CPU].nodes+n;
    for (int p=0; p<system->nodes[CPU].count; p++) {
      struct mcclTopoNode* cpu2 = system->nodes[CPU].nodes+p;
      if (n == p || (MCCL_TOPO_ID_SYSTEM_ID(cpu1->id) != MCCL_TOPO_ID_SYSTEM_ID(cpu2->id))) continue;
      float bw;
      MCCLCHECK(mcclTopoGetInterCpuBw(cpu1, &bw));
      MCCLCHECK(mcclTopoConnectNodes(cpu1, cpu2, LINK_SYS, bw));
    }
  }
  return mcclSuccess;
}

static mcclResult_t mcclTopoPrintRec(struct mcclTopoNode* node, struct mcclTopoNode* prevNode, char* line, int offset) {
  if (node->type == GPU) {
    sprintf(line+offset, "%s/%lx-%lx (%d)", topoNodeTypeStr[node->type], MCCL_TOPO_ID_SYSTEM_ID(node->id), MCCL_TOPO_ID_LOCAL_ID(node->id), node->gpu.rank);
  } else if (node->type == CPU) {
    sprintf(line+offset, "%s/%lx-%lx (%d/%d/%d)", topoNodeTypeStr[node->type], MCCL_TOPO_ID_SYSTEM_ID(node->id), MCCL_TOPO_ID_LOCAL_ID(node->id), node->cpu.arch, node->cpu.vendor, node->cpu.model);
  } else if (node->type == PCI) {
    sprintf(line+offset, "%s/%lx-%lx (%lx)", topoNodeTypeStr[node->type], MCCL_TOPO_ID_SYSTEM_ID(node->id), MCCL_TOPO_ID_LOCAL_ID(node->id), node->pci.device);
  } else {
    sprintf(line+offset, "%s/%lx-%lx", topoNodeTypeStr[node->type], MCCL_TOPO_ID_SYSTEM_ID(node->id), MCCL_TOPO_ID_LOCAL_ID(node->id));
  }
  INFO(MCCL_GRAPH, "%s", line);
  for (int i=0; i<offset; i++) line[i] = ' ';

  for (int l=0; l<node->nlinks; l++) {
    struct mcclTopoLink* link = node->links+l;
    if (link->type == LINK_LOC) {
      sprintf(line+offset, "+ %s[%2.1f] - %s/%lx-%lx", topoLinkTypeStr[link->type], link->bw, topoNodeTypeStr[link->remNode->type], MCCL_TOPO_ID_SYSTEM_ID(link->remNode->id), MCCL_TOPO_ID_LOCAL_ID(link->remNode->id));
      INFO(MCCL_GRAPH, "%s", line);
    } else if (link->type != LINK_PCI || link->remNode != prevNode) {
      sprintf(line+offset, "+ %s[%2.1f] - ", topoLinkTypeStr[link->type], link->bw);
      int nextOffset = strlen(line);
      if (link->type == LINK_PCI) {
        MCCLCHECK(mcclTopoPrintRec(link->remNode, node, line, nextOffset));
      } else {
        if (link->remNode->type == NET || link->remNode->type == GIN) {
          sprintf(line+nextOffset, "%s/%lx-%lx (%d/%lx/%d/%f)", topoNodeTypeStr[link->remNode->type], MCCL_TOPO_ID_SYSTEM_ID(link->remNode->id), MCCL_TOPO_ID_LOCAL_ID(link->remNode->id), link->remNode->net.collSupport, link->remNode->net.asic, link->remNode->net.port, link->remNode->net.bw);
        } else {
          sprintf(line+nextOffset, "%s/%lx-%lx", topoNodeTypeStr[link->remNode->type], MCCL_TOPO_ID_SYSTEM_ID(link->remNode->id), MCCL_TOPO_ID_LOCAL_ID(link->remNode->id));
        }
        INFO(MCCL_GRAPH, "%s", line);
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoPrint(struct mcclTopoSystem* s) {
  INFO(MCCL_GRAPH, "=== System : maxBw %2.1f totalBw %2.1f ===", s->maxBw, s->totalBw);
  char line[1024];
  for (int n=0; n<s->nodes[CPU].count; n++) MCCLCHECK(mcclTopoPrintRec(s->nodes[CPU].nodes+n, NULL, line, 0));
  INFO(MCCL_GRAPH, "==========================================");
  MCCLCHECK(mcclTopoPrintPaths(s));
  return mcclSuccess;
}

static mcclResult_t mcclTopoSort(struct mcclTopoNode* node, struct mcclTopoNode* upNode) {
  // Shift all links to have upLink as last link
  if (upNode) {
    int l=0;
    while (node->links[l].remNode != upNode) l++;
    struct mcclTopoLink upLink;
    memcpy(&upLink, node->links+l, sizeof(struct mcclTopoLink));
    while (node->links[l+1].remNode) {
      memcpy(node->links+l, node->links+l+1, sizeof(struct mcclTopoLink));
      l++;
    }
    memcpy(node->links+l, &upLink, sizeof(struct mcclTopoLink));
  }

  // Recursively sort the PCI tree
  for (int l=0; l<node->nlinks; l++) {
    struct mcclTopoLink* link = node->links+l;
    if (link->type == LINK_PCI && link->remNode != upNode) MCCLCHECK(mcclTopoSort(link->remNode, node));
  }
  return mcclSuccess;
}

// We want the graph to be organized to ease/accelerate traversal :
// 1. MTLinks (already the case)
// 2. PCI down
// 3. PCI up
// 4. SYS (already the case)
mcclResult_t mcclTopoSortSystem(struct mcclTopoSystem* system) {
  for (int n=0; n<system->nodes[CPU].count; n++) MCCLCHECK(mcclTopoSort(system->nodes[CPU].nodes+n, NULL));
  return mcclSuccess;
}

mcclResult_t mcclTopoAddNet(struct mcclXmlNode* xmlNet, struct mcclTopoSystem* system, struct mcclTopoNode* nic, int systemId) {
  int dev;
  MCCLCHECK(xmlGetAttrInt(xmlNet, "dev", &dev));

  int64_t netId = MCCL_TOPO_ID(systemId, dev);
  struct mcclTopoNode* net;
  MCCLCHECK(mcclTopoCreateNode(system, &net, NET, netId));
  net->net.dev = dev;
  const char* str;
  // if not guid is present use the net->id unique id instead, which will be unique within the node/MTLD
  MCCLCHECK(xmlGetAttr(xmlNet, "guid", &str));
  net->net.asic = (str) ? strtoull(str, NULL, 16) : netId;


  int mbps;
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlNet, "speed", &mbps, 0), MCCL_GRAPH);
  if (mbps <= 0) mbps = 10000; // Some NICs define speed = -1
  net->net.bw = mbps / 8000.0;
  mcclResult_t ret;
  NOWARN(ret = xmlGetAttrFloat(xmlNet, "latency", &net->net.latency), MCCL_GRAPH);
  if (ret != mcclSuccess) net->net.latency = 0;
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlNet, "port", &net->net.port, 0), MCCL_GRAPH);
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlNet, "gdr", &net->net.gdrSupport, 0), MCCL_GRAPH);
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlNet, "maxconn", &net->net.maxChannels, MAXCHANNELS), MCCL_GRAPH);
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlNet, "coll", &net->net.collSupport, 0), MCCL_GRAPH);

  // build the PCI id using the parent PCI link
  uint64_t hacc[2] = {1, 1};
  const char* busId = NULL;
  struct mcclXmlNode* parent = xmlNet->parent;
  while (parent != NULL && strcmp(parent->name, "pci") != 0) parent = parent->parent;
  if (parent) MCCLCHECK(xmlGetAttr(parent, "busid", &busId));
  // If we fail to find the PCIe path, we use the GUID instead.
  if (busId) eatHash(hacc, busId, strlen(busId));
  else eatHash(hacc, &net->net.asic);
  net->net.pciId = digestHash(hacc);

  MCCLCHECK(mcclTopoConnectNodes(nic, net, LINK_NET, net->net.bw));
  MCCLCHECK(mcclTopoConnectNodes(net, nic, LINK_NET, net->net.bw));
  return mcclSuccess;
}

static mcclResult_t mcclTopoAddGin(struct mcclXmlNode* xmlGin, struct mcclTopoSystem* system,
                                  struct mcclTopoNode* nic, int systemId) {
  int dev;
  MCCLCHECK(xmlGetAttrInt(xmlGin, "dev", &dev));
  int64_t ginId = MCCL_TOPO_ID(systemId, dev);
  struct mcclTopoNode* gin;
  MCCLCHECK(mcclTopoCreateNode(system, &gin, GIN, ginId));
  gin->net.dev = dev;

  const char* str;
  MCCLCHECK(xmlGetAttr(xmlGin, "guid", &str));
  gin->net.asic = str ? strtoull(str, NULL, 16) : ginId;
  int mbps;
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlGin, "speed", &mbps, 0), MCCL_GRAPH);
  if (mbps <= 0) mbps = 10000;
  gin->net.bw = mbps / 8000.0;
  MCCLCHECKNOWARN(xmlGetAttrIntDefault(xmlGin, "port", &gin->net.port, 0), MCCL_GRAPH);

  MCCLCHECK(mcclTopoConnectNodes(nic, gin, LINK_NET, gin->net.bw));
  MCCLCHECK(mcclTopoConnectNodes(gin, nic, LINK_NET, gin->net.bw));
  return mcclSuccess;
}

mcclResult_t mcclTopoAddNic(struct mcclXmlNode* xmlNic, struct mcclTopoSystem* system, struct mcclTopoNode* nic, int systemId) {
  for (int s=0; s<xmlNic->nSubs; s++) {
    struct mcclXmlNode* xmlNet = xmlNic->subs[s];
    bool net = strcmp(xmlNet->name, "net") == 0;
    bool gin = strcmp(xmlNet->name, "gin") == 0;
    if (!net && !gin) continue;
    int index;
    MCCLCHECK(xmlGetAttrIndex(xmlNet, "dev", &index));
    // This means that the "dev" attribute wasn't set on this net xml node. That means it should not be added to the system topology graph
    if (index == -1) continue;
    if (net) MCCLCHECK(mcclTopoAddNet(xmlNet, system, nic, systemId));
    if (gin) MCCLCHECK(mcclTopoAddGin(xmlNet, system, nic, systemId));
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoAddGpu(struct mcclXmlNode* xmlGpu, struct mcclTopoSystem* system, struct mcclTopoNode* gpu) {
  MCCLCHECK(xmlGetAttrInt(xmlGpu, "sm", &gpu->gpu.musaCompCap));
  MCCLCHECK(xmlGetAttrInt(xmlGpu, "rank", &gpu->gpu.rank));
  MCCLCHECK(xmlGetAttrInt(xmlGpu, "dev", &gpu->gpu.dev));
  MCCLCHECK(xmlGetAttrInt(xmlGpu, "gdr", &gpu->gpu.gdrSupport));
  // Do not go any further, mtlinks will be added in a second pass
  return mcclSuccess;
}

#define PCI_BRIDGE_DEVICE_CLASS "0x060400"

struct kvDict kvDictPciClass[] = { { PCI_BRIDGE_DEVICE_CLASS, PCI }, {"0x080100", /*CX8 data direct*/PCI}, { "0x068000", NVS }, { "0x068001", CPU }, { "0x03", GPU }, { "0x02", NIC }, { NULL, PCI /* Default fallback value */ } };
struct kvDict kvDictPciGen[] = {
  { "2.5 GT/s", 15 }, { "5 GT/s", 30 }, { "8 GT/s", 60 }, { "16 GT/s", 120 }, { "32 GT/s", 240 }, /* Kernel 5.6 and earlier */
  { "2.5 GT/s PCIe", 15 }, { "5.0 GT/s PCIe", 30 }, { "8.0 GT/s PCIe", 60 }, { "16.0 GT/s PCIe", 120 }, { "32.0 GT/s PCIe", 240 }, { "64.0 GT/s PCIe", 480 },
  { NULL, 60 /* Default fallback */ } }; // x100 Mbps per lane
mcclResult_t mcclTopoAddPci(struct mcclXmlNode* xmlPci, struct mcclTopoSystem* system, struct mcclTopoNode* parent, int systemId, int numaId) {
  const char* str;

  int type;
  MCCLCHECK(xmlGetAttrStr(xmlPci, "class", &str));
  MCCLCHECK(kvConvertToInt(str, &type, kvDictPciClass));

  int64_t busId;
  MCCLCHECK(xmlGetAttrStr(xmlPci, "busid", &str));
  MCCLCHECK(busIdToInt64(str, &busId));

  struct mcclTopoNode* node = NULL;
  struct mcclXmlNode* xmlGpu = NULL;
  MCCLCHECK(xmlGetSub(xmlPci, "gpu", &xmlGpu));
  if (xmlGpu != NULL) {
    type = GPU;
    int index;
    MCCLCHECK(xmlGetAttrIndex(xmlGpu, "rank", &index));
    if (index == -1) return mcclSuccess;
    MCCLCHECK(mcclTopoCreateNode(system, &node, type, MCCL_TOPO_ID(systemId, busId)));
    MCCLCHECK(mcclTopoAddGpu(xmlGpu, system, node));
  }
  struct mcclXmlNode* xmlNic = NULL;
  MCCLCHECK(xmlGetSub(xmlPci, "nic", &xmlNic));
  if (xmlNic != NULL) {
    type = NIC;
    // Ignore sub device ID and merge multi-port NICs into one PCI device.
    struct mcclTopoNode* nicNode = NULL;
    int64_t localNicId = MCCL_TOPO_LOCAL_NIC_ID(numaId, busId);
    int64_t id = MCCL_TOPO_ID(systemId, localNicId);
    MCCLCHECK(mcclTopoGetNode(system, &nicNode, type, id));
    if (nicNode == NULL) {
      MCCLCHECK(mcclTopoCreateNode(system, &nicNode, type, id));
      node = nicNode; // Connect it to parent later on
    }
    MCCLCHECK(mcclTopoAddNic(xmlNic, system, nicNode, systemId));
  } else if (type == PCI) {
    MCCLCHECK(mcclTopoCreateNode(system, &node, type, MCCL_TOPO_ID(systemId, busId)));
    MCCLCHECK(xmlGetAttr(xmlPci, "vendor", &str));
    if (str) node->pci.device += strtol(str, NULL, 0) << 48;
    MCCLCHECK(xmlGetAttr(xmlPci, "device", &str));
    if (str) node->pci.device += strtol(str, NULL, 0) << 32;
    MCCLCHECK(xmlGetAttr(xmlPci, "subsystem_vendor", &str));
    if (str) node->pci.device += strtol(str, NULL, 0) << 16;
    MCCLCHECK(xmlGetAttr(xmlPci, "subsystem_device", &str));
    if (str) node->pci.device += strtol(str, NULL, 0);

    for (int s=0; s<xmlPci->nSubs; s++) {
      struct mcclXmlNode* xmlSubPci = xmlPci->subs[s];
      if (strcmp(xmlSubPci->name, "pcilink") != 0) { // PCI links will be added later
        MCCLCHECK(mcclTopoAddPci(xmlSubPci, system, node, systemId, numaId));
      }
    }
  }

  if (node) {
    int width, speed;
    MCCLCHECK(xmlGetAttrInt(xmlPci, "link_width", &width));
    MCCLCHECK(xmlGetAttrStr(xmlPci, "link_speed", &str));

    // Manage cases where speed was not indicated in /sys
    if (width == 0) width = 16;
    MCCLCHECK(kvConvertToInt(str, &speed, kvDictPciGen)); // Values in 100Mbps, per lane (we want GB/s in the end)

    MCCLCHECK(mcclTopoConnectNodes(node, parent, LINK_PCI, width*speed/80.0));
    MCCLCHECK(mcclTopoConnectNodes(parent, node, LINK_PCI, width*speed/80.0));
  }
  return mcclSuccess;
}

struct kvDict kvDictCpuArch[] = { { "x86_64", MCCL_TOPO_CPU_ARCH_X86 }, { "arm64", MCCL_TOPO_CPU_ARCH_ARM }, { "ppc64", MCCL_TOPO_CPU_ARCH_POWER }, { NULL, 0 } };
struct kvDict kvDictCpuVendor[] = { { "GenuineIntel", MCCL_TOPO_CPU_VENDOR_INTEL }, { "AuthenticAMD", MCCL_TOPO_CPU_VENDOR_AMD }, { "CentaurHauls", MCCL_TOPO_CPU_VENDOR_ZHAOXIN }, { "  Shanghai  ", MCCL_TOPO_CPU_VENDOR_ZHAOXIN }, { NULL, 0 } };

mcclResult_t mcclGetSystemId(struct mcclTopoSystem* system, struct mcclXmlNode* xmlCpu, int* systemIdPtr) {
  const char* hostHashStr;
  MCCLCHECK(xmlGetAttr(xmlCpu, "host_hash", &hostHashStr));
  uint64_t hostHash = hostHashStr ? strtoull(hostHashStr, NULL, 16) : 0;
  int systemId;
  for (systemId=0; systemId<system->nHosts; systemId++) if (system->hostHashes[systemId] == hostHash) break;
  if (systemId == system->nHosts) system->hostHashes[system->nHosts++] = hostHash;
  *systemIdPtr = systemId;
  return mcclSuccess;
}


mcclResult_t mcclTopoAddCpu(struct mcclXmlNode* xmlCpu, struct mcclTopoSystem* system) {
  int numaId;
  MCCLCHECK(xmlGetAttrInt(xmlCpu, "numaid", &numaId));
  int systemId;
  MCCLCHECK(mcclGetSystemId(system, xmlCpu, &systemId));
  struct mcclTopoNode* cpu;
  MCCLCHECK(mcclTopoCreateNode(system, &cpu, CPU, MCCL_TOPO_ID(systemId, numaId)));
  const char* str;
  MCCLCHECK(xmlGetAttr(xmlCpu, "affinity", &str));
  if (str != NULL) {
    MCCLCHECK(mcclStrToCpuset(str, &cpu->cpu.affinity));
  }

  MCCLCHECK(xmlGetAttrStr(xmlCpu, "arch", &str));
  MCCLCHECK(kvConvertToInt(str, &cpu->cpu.arch, kvDictCpuArch));
  if (cpu->cpu.arch == MCCL_TOPO_CPU_ARCH_X86) {
    MCCLCHECK(xmlGetAttrStr(xmlCpu, "vendor", &str));
    MCCLCHECK(kvConvertToInt(str, &cpu->cpu.vendor, kvDictCpuVendor));
    if (cpu->cpu.vendor == MCCL_TOPO_CPU_VENDOR_INTEL) {
      int familyId, modelId;
      MCCLCHECK(xmlGetAttrInt(xmlCpu, "familyid", &familyId));
      MCCLCHECK(xmlGetAttrInt(xmlCpu, "modelid", &modelId));
      cpu->cpu.model =
        (familyId == 6 && modelId >= 0xCF) ? MCCL_TOPO_CPU_MODEL_INTEL_ERP :
        (familyId == 6 && modelId >= 0x8F) ? MCCL_TOPO_CPU_MODEL_INTEL_SRP :
        (familyId == 6 && modelId >= 0x55) ? MCCL_TOPO_CPU_MODEL_INTEL_SKL :
        MCCL_TOPO_CPU_MODEL_INTEL_BDW;
    } else if (cpu->cpu.vendor == MCCL_TOPO_CPU_VENDOR_ZHAOXIN) {
      int familyId, modelId;
      MCCLCHECK(xmlGetAttrInt(xmlCpu, "familyid", &familyId));
      MCCLCHECK(xmlGetAttrInt(xmlCpu, "modelid", &modelId));
      if (familyId == 7 && modelId == 0x5B) cpu->cpu.model = MCCL_TOPO_CPU_MODEL_YONGFENG;
    }
  }
  for (int s=0; s<xmlCpu->nSubs; s++) {
    struct mcclXmlNode* node = xmlCpu->subs[s];
    if (strcmp(node->name, "pci") == 0) MCCLCHECK(mcclTopoAddPci(node, system, cpu, systemId, numaId));
    if (strcmp(node->name, "nic") == 0) {
      struct mcclTopoNode* nic = NULL;
      int64_t localNicId = MCCL_TOPO_LOCAL_NIC_ID(numaId, 0);
      int64_t id = MCCL_TOPO_ID(systemId, localNicId);
      MCCLCHECK(mcclTopoGetNode(system, &nic, NIC, id));
      if (nic == NULL) {
        MCCLCHECK(mcclTopoCreateNode(system, &nic, NIC, id));
        MCCLCHECK(mcclTopoConnectNodes(cpu, nic, LINK_PCI, LOC_BW));
        MCCLCHECK(mcclTopoConnectNodes(nic, cpu, LINK_PCI, LOC_BW));
      }
      MCCLCHECK(mcclTopoAddNic(node, system, nic, systemId));
    }
  }
  return mcclSuccess;
}

// 1 for bond, 0 for 400G, 2 for 200G, 3 for Jingneng multi-node adaptation.
MCCL_PARAM(TopoEnhance, "TOPO_ENHANCE", 0);

static thread_local bool topoEnhanceJingnengActive = false;

static bool mcclTopoEnhanceUsesJingnengModel() {
  return mcclParamTopoEnhance() == 3 && topoEnhanceJingnengActive;
}

static bool mcclTopoEnhanceUsesHgModel() {
  int enhance = mcclParamTopoEnhance();
  return enhance == 2 || mcclTopoEnhanceUsesJingnengModel();
}

mcclResult_t mcclTopoAddMtLinks(struct mcclXmlNode* node, struct mcclTopoSystem* system, const char* parentBusId, int systemId, float multi) {
  if (strcmp(node->name, "mtlink") == 0) {
    struct mcclTopoNode* gpu = NULL;
    int64_t pBusId;
    MCCLCHECK(busIdToInt64(parentBusId, &pBusId));
    pBusId = MCCL_TOPO_ID(systemId, pBusId);
    MCCLCHECK(mcclTopoGetNode(system, &gpu, GPU, pBusId));
    if (gpu == NULL) {
      WARN("Add MTLink error : could not find GPU %lx", pBusId);
      return mcclInternalError;
    }
    int count;
    MCCLCHECK(xmlGetAttrInt(node, "count", &count));
    const char* targetClass;
    MCCLCHECK(xmlGetAttrStr(node, "tclass", &targetClass));
    int targetType;
    MCCLCHECK(kvConvertToInt(targetClass, &targetType, kvDictPciClass));
    struct mcclTopoNode* remote = NULL;
    if (targetType == GPU) {
      // MTL P2P connection to another GPU
      const char* target;
      MCCLCHECK(xmlGetAttrStr(node, "target", &target));
      int64_t busId;
      MCCLCHECK(busIdToInt64(target, &busId));
      MCCLCHECK(mcclTopoGetNode(system, &remote, GPU, MCCL_TOPO_ID(systemId, busId)));
    } else if (targetType == CPU) {
      // MTL connection to the local CPU
      MCCLCHECK(findLocalCpu(gpu, &remote, NULL));
    } else {
      if (system->nodes[NVS].count == 0) {
        MCCLCHECK(mcclTopoCreateNode(system, &remote, NVS, 0));
      } else {
        remote = system->nodes[NVS].nodes;
      }
    }
    if (remote) {
      float mtlBw = mcclTopoMTLinkBw(gpu->gpu.musaCompCap) * multi;
      MCCLCHECK(mcclTopoConnectNodes(gpu, remote, LINK_MTL, count*mtlBw));
      if (remote->type != GPU) {
        MCCLCHECK(mcclTopoConnectNodes(remote, gpu, LINK_MTL, count*mtlBw));
      }
    }
  } else {
    if (strcmp(node->name, "cpu") == 0) {
      MCCLCHECK(mcclGetSystemId(system, node, &systemId));
    }
    const char* busId;
    MCCLCHECK(xmlGetAttr(node, "busid", &busId));
    for (int s=0; s<node->nSubs; s++) {
      MCCLCHECK(mcclTopoAddMtLinks(node->subs[s], system, busId ? busId : parentBusId, systemId, multi));
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoAddPciLinks(struct mcclXmlNode* node, struct mcclTopoSystem* system, const char* parentBusId, int systemId) {
  if (strcmp(node->name, "pcilink") == 0) {
    struct mcclTopoNode* pci = NULL;
    int64_t pBusId;
    MCCLCHECK(busIdToInt64(parentBusId, &pBusId));
    pBusId = MCCL_TOPO_ID(systemId, pBusId);
    MCCLCHECK(mcclTopoGetNode(system, &pci, PCI, pBusId));
    if (pci == NULL) {
      WARN("Add PCI Link error : could not find PCI SW %lx", pBusId);
      return mcclInternalError;
    }
    struct mcclTopoNode* remote = NULL;
    const char* target;
    MCCLCHECK(xmlGetAttrStr(node, "target", &target));
    int64_t busId;
    MCCLCHECK(busIdToInt64(target, &busId));
    MCCLCHECK(mcclTopoGetNode(system, &remote, PCI, MCCL_TOPO_ID(systemId, busId)));
    if (remote) MCCLCHECK(mcclTopoConnectNodes(pci, remote, LINK_LOC, LOC_BW));
  } else {
    if (strcmp(node->name, "cpu") == 0) {
      MCCLCHECK(mcclGetSystemId(system, node, &systemId));
    }
    const char* busId;
    MCCLCHECK(xmlGetAttr(node, "busid", &busId));
    for (int s=0; s<node->nSubs; s++) {
      MCCLCHECK(mcclTopoAddPciLinks(node->subs[s], system, busId ? busId : parentBusId, systemId));
    }
  }
  return mcclSuccess;
}


mcclResult_t mcclTopoAddC2c(struct mcclXmlNode* node, struct mcclTopoSystem* system, const char* parentBusId, int systemId) {
  if (strcmp(node->name, "c2c") == 0) {
    struct mcclTopoNode* gpu = NULL;
    int64_t pBusId;
    MCCLCHECK(busIdToInt64(parentBusId, &pBusId));
    pBusId = MCCL_TOPO_ID(systemId, pBusId);
    MCCLCHECK(mcclTopoGetNode(system, &gpu, GPU, pBusId));
    if (gpu == NULL) {
      WARN("Add MTLink error : could not find GPU %lx", pBusId);
      return mcclInternalError;
    }
    int count = 0;
    MCCLCHECK(xmlGetAttrInt(node, "count", &count));
    int bw = 0;
    MCCLCHECK(xmlGetAttrInt(node, "bw", &bw));
    double c2cBw = (bw*count)/1000.0;
    struct mcclTopoNode* cpu = NULL;
    MCCLCHECK(findLocalCpu(gpu, &cpu, NULL));
    if (cpu == NULL) return mcclSuccess;
    MCCLCHECK(mcclTopoConnectNodes(gpu, cpu, LINK_C2C, c2cBw));
    MCCLCHECK(mcclTopoConnectNodes(cpu, gpu, LINK_C2C, c2cBw));
  } else {
    if (strcmp(node->name, "cpu") == 0) {
      MCCLCHECK(mcclGetSystemId(system, node, &systemId));
    }
    const char* busId;
    MCCLCHECK(xmlGetAttr(node, "busid", &busId));
    for (int s=0; s<node->nSubs; s++) {
      MCCLCHECK(mcclTopoAddC2c(node->subs[s], system, busId ? busId : parentBusId, systemId));
    }
  }
  return mcclSuccess;
}

static void mcclTopoScaleGpuPciBw(struct mcclTopoSystem* system, float factor) {
  for (int n = 0; n < system->nodes[GPU].count; n++) {
    struct mcclTopoNode* gpu = system->nodes[GPU].nodes + n;
    for (int l = 0; l < gpu->nlinks; l++) {
      if (gpu->links[l].type != LINK_PCI) continue;
      gpu->links[l].bw *= factor;
      struct mcclTopoNode* parentNode = gpu->links[l].remNode;
      if (parentNode == nullptr) continue;
      for (int rl = 0; rl < parentNode->nlinks; rl++) {
        if (parentNode->links[rl].remNode == gpu &&
            parentNode->links[rl].type == LINK_PCI) {
          parentNode->links[rl].bw *= factor;
          break;
        }
      }
      break;
    }
  }
}

mcclResult_t mcclTopoGetSystemFromXml(struct mcclXml* xml, struct mcclTopoSystem** topoSystem, const uint64_t localHostHash) {
  MCCLCHECK(mcclCalloc(topoSystem, 1));
  struct mcclTopoSystem* system = *topoSystem;
  struct mcclXmlNode* topNode;
  MCCLCHECK(xmlFindTag(xml, "system", &topNode));
  for (int s=0; s<topNode->nSubs; s++) {
    struct mcclXmlNode* node = topNode->subs[s];
    if (strcmp(node->name, "cpu") == 0) MCCLCHECK(mcclTopoAddCpu(node, *topoSystem));
  }

  int systemId = 0;
  while (systemId < system->nHosts && system->hostHashes[systemId] != localHostHash) systemId++;
  system->systemId = systemId;
  if(systemId == system->nHosts){
    WARN("localHostHash = 0x%lx not found in the list of system hostHashes",localHostHash);
    return mcclInvalidArgument;
  }
  
  float multi = (mcclParamTopoEnhance() == 1 || mcclTopoEnhanceUsesHgModel()) ? 0.5 : 1;
  MCCLCHECK(mcclTopoAddMtLinks(topNode, *topoSystem, NULL, 0, multi));
  MCCLCHECK(mcclTopoAddC2c(topNode, *topoSystem, NULL, 0));
  MCCLCHECK(mcclTopoAddPciLinks(topNode, *topoSystem, NULL, 0));

  MCCLCHECK(mcclTopoFlattenBcmSwitches(*topoSystem));
  MCCLCHECK(mcclTopoConnectCpus(*topoSystem));
  MCCLCHECK(mcclTopoSortSystem(*topoSystem));
  // For Jingneng HG multi-node modeling, halve GPU-to-PCI bandwidth alongside
  // MTLink so two 24 GB/s channels per 400G NIC split across both GPUs in each
  // normalized two-GPU affinity group rather than replaying onto one GPU.
  if (mcclTopoEnhanceUsesJingnengModel()) {
    mcclTopoScaleGpuPciBw(*topoSystem, 0.5f);
  }

  return mcclSuccess;
}

MCCL_PARAM(TopoDumpFileRank, "TOPO_DUMP_FILE_RANK", 0);

// Only set values if not already set
static mcclResult_t xmlInitAttrInt(struct mcclXmlNode* node, const char* attrName, const int value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
    snprintf(node->attrs[index].value, MAX_STR_LEN, "%d", value);
  }
  return mcclSuccess;
}
static mcclResult_t xmlInitAttrUint64(struct mcclXmlNode* node, const char* attrName, const uint64_t value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
    snprintf(node->attrs[index].value, MAX_STR_LEN, "0x%lx", value);
  }
  return mcclSuccess;
}
static mcclResult_t xmlInitAttrFloat(struct mcclXmlNode* node, const char* attrName, const float value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
    snprintf(node->attrs[index].value, MAX_STR_LEN, "%f", value);
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoRefreshBcmP2pLinks(void) {
  //refresh the switch topology by reading the link below
  FILE *fp = fopen("/sys/kernel/pci_switch_link/refresh_switch_toplogy", "r");
  if (fp != NULL) {
    int tmp;
    size_t r = fread(&tmp, sizeof(tmp), 1, fp);
    if (r != 1)
      INFO(MCCL_GRAPH, "Failed to read refresh_switch_toplogy");
    fclose(fp);
  }
  return mcclSuccess;
}

// This is just checking for direct descendence
int mcclTopoCheckPix(mcclXmlNode* common, mcclXmlNode** nodes, int nNodes) {
  const char* tempBusId;
  // If the common parent isn't a pci switch, then this isn't PIX
  MCCLCHECK(xmlGetAttrStr(common, "busid", &tempBusId));
  if (tempBusId == NULL) return 0;
  TRACE(MCCL_GRAPH, "Checking pix for busid=%s", tempBusId);

  // All the nodes must have a "nic" which is a parent, and then a pci node (busid) which must be a child of the "common"
  for (int i = 0; i < nNodes; i++) {
    mcclXmlNode* node = nodes[i];
    if (strcmp(node->name, "net") == 0) {
      node = node->parent;
      if (node == NULL) return 0;
      if (strcmp(node->name, "nic") == 0) {
        node = node->parent;
        if (node == NULL) return 0;
        // All nodes must descend from the same first level pci switch
        if (strcmp(node->name, "pci") == 0) {
          TRACE(MCCL_GRAPH, "Comparing parent of node=%p to common=%p", node->parent, common);
          if (node->parent != common) return 0;
        }
      }
    }
  }

  return 1;
}

#define MCCL_TOPO_XML_DEPTH_MAX 256
typedef struct xmlNodeStack {
  mcclXmlNode* elems[MCCL_TOPO_XML_DEPTH_MAX];
  int tail;

  mcclXmlNode* top() {
    if (!empty()) {
      return elems[tail - 1];
    } else {
      return NULL;
    }
  }

  mcclXmlNode* pop() {
    mcclXmlNode* node = top();
    if (node) {
      tail--;
    }
    return node;
  }

  void push(mcclXmlNode* node) {
    if (tail < MCCL_TOPO_XML_DEPTH_MAX) {
      elems[tail++] = node;
    }
  }

  bool empty() {
    return tail == 0;
  }

} xmlNodeStack;

mcclResult_t mcclFindFirstPciParent(mcclXmlNode** parent) {
  mcclXmlNode* newParent = *parent;
  while (strcmp(newParent->name, "pci") != 0) {
    newParent = newParent->parent;
    if (newParent == nullptr) return mcclSuccess;
    if (strcmp(newParent->name, "system") == 0) return mcclSuccess;
  }
  *parent = newParent;
  return mcclSuccess;
}

// 1. Find the common parent xmlNode between the given set of nodes
mcclResult_t mcclTopoGetPath(mcclXmlNode** nodes, int nNodes, int* path, mcclXmlNode** parent) {
  // Track a stack of parents per-net node being merged
  xmlNodeStack* parents;
  MCCLCHECK(mcclCalloc(&parents, nNodes));
  // Find the common parent
  mcclXmlNode* common = NULL;

  if (nNodes == 1) {
    common = nodes[0];
    *path = PATH_LOC;
    goto out;
  }

  for (int i = 0; i < nNodes; i++) {
    mcclXmlNode* temp;
    temp = nodes[i];
    while (temp) {
      parents[i].push(temp);
      temp = strcmp(temp->name, "system") == 0 ? NULL : temp->parent;
    }
  }

  common = NULL;
  int c;
  c = 1;
  while (c && !parents[0].empty()) {
    mcclXmlNode* temp = parents[0].top();
    for (int i = 1; i < nNodes; i++) {
      if (!parents[i].empty()) {
        c &= (temp == parents[i].top());
      } else {
        c = 0;
        break;
      }
    }

    if (c) {
      common = temp;
      if (common == NULL) TRACE(MCCL_GRAPH, "COMMON IS NULL");
      for (int i = 0; i < nNodes; i++) {
        parents[i].pop();
      }
    // Check multi-port while we still have the mismatched parents
    // For multi-port to be true, all parents (peers) must have the busId attribute with all but the last character matching
    } else {
      int multiPort = 1;
      const char* tempBusId;

      MCCLCHECK(xmlGetAttr(temp, "busid", &tempBusId));
      if (tempBusId) {
        for (int i = 1; i < nNodes; i++) {
          if (!parents[i].empty()) {
            const char* busId;
            MCCLCHECK(xmlGetAttr(parents[i].top(), "busid", &busId));
            if (busId) {
              if (strlen(busId) != strlen(tempBusId)) {
                multiPort = 0;
                break;
              }
              if (strncmp(busId, tempBusId, strlen(busId)-1) != 0) {
                multiPort = 0;
                break;
              }
            } else {
              multiPort = 0;
              break;
            }
          }
        }
      } else {
        multiPort = 0;
      }

      if (multiPort) {
        *path = PATH_PORT;
        goto out;
      }
    }
  }

  if (common == NULL) {
    *path = PATH_DIS;
  } else if (strcmp(common->name,"system") == 0) {
    *path = PATH_SYS;
  } else if (strcmp(common->name, "cpu") == 0) {
    *path = PATH_PHB;
  } else if (strcmp(common->name, "nic") == 0) {
    *path = PATH_PORT;
  } else if (strcmp(common->name, "net") == 0) {
    *path = PATH_PORT;
  } else if (mcclTopoCheckPix(common, nodes, nNodes)) {
    *path = PATH_PIX;
  } else {
    *path = PATH_PXB;
  }

out:
  mcclFindFirstPciParent(&common);
  *parent = common;
  free(parents);
  return mcclSuccess;
}

mcclResult_t mcclTopoMakeUniqueBusId(struct mcclXml* xml, char* busId, struct mcclXmlNode** pciNode, struct mcclXmlNode* parent) {
  int i = 0;
  int64_t rBusId;
  MCCLCHECK(busIdToInt64(busId, &rBusId));
  // Try to find an unused busid - MCCL expects leaf busid to be unique
  while (i < 100) {
    rBusId++;
    TRACE(MCCL_GRAPH, "Trying to make new busId %lx", rBusId);
    int64ToBusId(rBusId, busId);
    struct mcclXmlNode* temp = NULL;
    MCCLCHECK(xmlFindTagKv(xml, "pci", &temp, "busid", busId));
    if (temp == NULL) {
      MCCLCHECK(xmlAddNode(xml, parent, "pci", pciNode));
      MCCLCHECK(xmlSetAttr(*pciNode, "busid", busId));
      TRACE(MCCL_GRAPH, "Made new busId %lx", rBusId);
      return mcclSuccess;
    }
    TRACE(MCCL_GRAPH, "Conflicting busId %lx", rBusId);
    i++;
  }

  WARN("TOPO/NET : Couldn't generate unique busId after %d tries", i);
  return mcclInternalError;
}

mcclResult_t mcclTopoMakePciParent(struct mcclXml* xml, struct mcclXmlNode** parent, struct mcclXmlNode* physNetNode) {
  struct mcclXmlNode* newBusId = NULL;
  struct mcclXmlNode* pci = physNetNode->parent;
  if (pci) {
    pci = pci->parent;
    if (pci) {
      if (strcmp(pci->name, "pci") == 0) {
        char busId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
        memset(busId, 0, sizeof(busId));
        const char* originalBusId;
        // Seed busId with the current NIC 0's busId to make discovering a unique hash quicker
        MCCLCHECK(xmlGetAttrStr(pci, "busid", &originalBusId));
        snprintf(busId, sizeof(busId), "%s", originalBusId);
        MCCLCHECK(mcclTopoMakeUniqueBusId(xml, busId, &newBusId, *parent));
        for (int i = 0; i < pci->nAttrs; i++) {
          MCCLCHECK(xmlSetAttr(newBusId, pci->attrs[i].key, pci->attrs[i].value));
        }
        MCCLCHECK(xmlSetAttr(newBusId, "busid", busId));
        *parent = newBusId;
      }
    }
  }

  if (newBusId == NULL) {
    const char* name;
    MCCLCHECK(xmlGetAttr(physNetNode, "name", &name));
    WARN("TOPO/NET : Can't find busId of child 0 %s", name);
    return mcclInternalError;
  }

  return mcclSuccess;
}

mcclResult_t mcclTopoMakeVnic(struct mcclXml* xml, struct mcclTopoNetInfo* netInfo, mcclNetVDeviceProps_t* vProps, struct mcclXmlNode** physNetNodes) {
  if (vProps->ndevs > MCCL_NET_MAX_DEVS_PER_NIC) {
    WARN("TOPO/NET : Tried to merge too many NICs. %d > %d", vProps->ndevs, MCCL_NET_MAX_DEVS_PER_NIC);
    return mcclInternalError;
  }

  // Don't make vNics of size 1
  if (vProps->ndevs == 1) {
    TRACE(MCCL_GRAPH, "TOPO/NET : Skipping vNic of size 1");
    return mcclSuccess;
  }

  // Trigger the merge, then get the new device's properties
  int vDevIndex = 0;
  mcclResult_t ret;
  NOWARN(ret = netInfo->makeVDevice(&vDevIndex, vProps), MCCL_GRAPH|MCCL_INIT|MCCL_NET);
  if (ret != mcclSuccess) {
    INFO(MCCL_GRAPH|MCCL_INIT|MCCL_NET, "TOPO/NET : Tried merging multiple devices together and failed. vProps={ndevs=%d, devs=[%d %d %d %d]}. Set MCCL_NET_MERGE_LEVEL=LOC to disable NIC fusion.",
      vProps->ndevs, vProps->devs[0], vProps->devs[1], vProps->devs[2], vProps->devs[3]);
    return ret;
  }

  // Mark original NICs as keep="0" in the topology
  for (int i = 0; i < vProps->ndevs; i++) {
    int dev = vProps->devs[i];
    struct mcclXmlNode* netNode = physNetNodes[dev];
    MCCLCHECK(xmlSetAttrInt(netNode, "keep", 0));
  }

  INFO(MCCL_GRAPH, "TOPO/NET : Made vNic %d", vDevIndex);
  return mcclSuccess;
}

mcclResult_t mcclTopoForceMerge(struct mcclXml* xml, struct mcclTopoNetInfo* netInfo, int* placedDevs, mcclNetProperties_t* propsList, struct mcclXmlNode** physNetNodes, int nPhysDevs) {
  mcclResult_t ret = mcclSuccess;
  const char* str = netInfo->forceMerge;
  INFO(MCCL_ENV | MCCL_NET, "TOPO/NET : Force-fusing NICs using MCCL_NET_FORCE_MERGE=%s", str);
  char* ncStr;
  MCCLCHECK(mcclCalloc(&ncStr, strlen(str)+1));
  strcpy(ncStr, str);
  char* semi_token;
  char* semi = strtok_r(ncStr, ";", &semi_token);
  while (semi) {
    TRACE(MCCL_NET, "Fusing %s", semi);
    struct netIf userIfs[MCCL_NET_MAX_DEVS_PER_NIC];
    int nUserIfs = parseStringList(semi, userIfs, MCCL_NET_MAX_DEVS_PER_NIC);
    if (nUserIfs == 0) {
      INFO(MCCL_NET, "NET/IB : Invalid MCCL_NET_FORCE_MERGE specified %s. Couldn't parse substring %s. Please provide a semicolon-delimited list of comma-delimited NIC groups.",
        ncStr, semi);
      continue;
    }

    mcclNetVDeviceProps_t vProps = {0};
    for (int d = 0; d < nPhysDevs; d++) {
      if (matchIfList(propsList[d].name, propsList[d].port, userIfs, nUserIfs, 1)) {
        vProps.devs[vProps.ndevs++] = d;
      }
    }

    if (vProps.ndevs != nUserIfs) {
      WARN("TOPO/NET : Only matched %d devices, %d requested from %s",
        vProps.ndevs, nUserIfs, semi);
      ret = mcclInvalidUsage;
      goto fail;
    }

    if (vProps.ndevs > MCCL_NET_MAX_DEVS_PER_NIC) {
      WARN("Specified fused NIC %s which has too many devices (%d). Max %d", semi, vProps.ndevs, MCCL_NET_MAX_DEVS_PER_NIC);
      ret = mcclInvalidUsage;
      goto fail;
    }

    ret = mcclTopoMakeVnic(xml, netInfo, &vProps, physNetNodes);
    if (ret == mcclSuccess) {
      // Only set that a device is "placed" after successfully making a vNic (it's possible to exit before this)
      for (int i = 0; i < vProps.ndevs; i++) {
        placedDevs[vProps.devs[i]] = 1;
      }
    } else {
      WARN("TOPO/NET : Could not force merge NICs %s. Please specify a valid MCCL_NET_FORCE_MERGE string.", semi);
      ret = mcclInvalidUsage;
      goto fail;
    }

    semi = strtok_r(NULL, ";", &semi_token);;
  }

exit:
  free(ncStr);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclTopoAutoMerge(struct mcclXml* xml, struct mcclTopoNetInfo* netInfo, int* placedDevs, mcclNetProperties_t* propsList, struct mcclXmlNode** physNetNodes, int nPhysDevs) {
  // Compute the path type between each device
  int* paths = NULL;
  mcclResult_t res = mcclSuccess;
  mcclCalloc(&paths, nPhysDevs*nPhysDevs);
  TRACE(MCCL_GRAPH, "Allocated %d paths", nPhysDevs*nPhysDevs);
  for (int i = 0; i < nPhysDevs; i++) {
    for (int j = 0; j < nPhysDevs; j++) {
      struct mcclXmlNode* nodes[2];
      nodes[0] = physNetNodes[i];
      nodes[1] = physNetNodes[j];
      struct mcclXmlNode* parent;
      MCCLCHECKGOTO(mcclTopoGetPath(nodes, 2, &paths[i*nPhysDevs + j], &parent), res, out);
    }
  }

  // Place all remaining physical devices into a virtual device given the mergeLevel criteria
  for (int i = 0; i < nPhysDevs; i++) {
    // Select the first unplaced device "i" as the root
    if (placedDevs[i] == 0) {
      // Init a new vDevice
      mcclNetVDeviceProps_t vProps;
      vProps = {0};
      vProps.devs[vProps.ndevs++] = i;
      placedDevs[i] = 1;
      TRACE(MCCL_GRAPH, "Placed dev %d", i);

      // Select each unplaced device "j" which is at most "mergeLevel" distance from "i", but not equal to "i"
      // (Don't merge the same device with itself)
      for (int j = 0; j < nPhysDevs; j++) {
        if (paths[i*nPhysDevs + j] <= netInfo->mergeLevel &&
        placedDevs[j] == 0 && j != i) {
          vProps.devs[vProps.ndevs++] = j;
          placedDevs[j] = 1;
          TRACE(MCCL_GRAPH, "Placed dev %d path=%d", j, paths[i*nPhysDevs + j] );
        }
        if (vProps.ndevs == MCCL_NET_MAX_DEVS_PER_NIC) break;
      }

      if (vProps.ndevs > MCCL_NET_MAX_DEVS_PER_NIC) {
        WARN("TOPO/NET : Tried to merge too many NICs. %d > %d", vProps.ndevs, MCCL_NET_MAX_DEVS_PER_NIC);
        return mcclInternalError;
      }

      mcclResult_t ret = mcclTopoMakeVnic(xml, netInfo, &vProps, physNetNodes);

      // Merging failed.
      // Mark all as unplaced and increase their distance to disconnected (PATH_DIS)
      // Set i to 0 to restart the automatic merging process and ensure all are placed
      if (ret != mcclSuccess) {
        INFO(MCCL_GRAPH|MCCL_INIT|MCCL_NET, "Marking physical devices as unplaced, increasing distance and restarting search.");
        placedDevs[i] = 0;
        TRACE(MCCL_GRAPH, "Setting dev %d as unplaced, keeping distance -> self as PATH_LOC", i);
        for (int k = 1; k < vProps.ndevs; k++) {
          int dev = vProps.devs[k];
          placedDevs[dev] = 0;
          paths[i*nPhysDevs + dev] = PATH_DIS;
          paths[dev*nPhysDevs + i] = PATH_DIS;
          TRACE(MCCL_GRAPH, "Setting dev %d as unplaced, setting distance -> %d as PATH_DIS", dev, i);
        }
        i = 0;
      }
    }
  }

out:
  free(paths);
  return res;
}

struct kvDict nicPathKvList[] = {
  { "LOC",  PATH_LOC },
  { "PORT", PATH_PORT },
  { "PIX",  PATH_PIX },
  { "PXB",  PATH_PXB },
  { "P2C",  PATH_P2C },
  { "PXN",  PATH_PXN },
  { "PHB",  PATH_PHB },
  { "SYS",  PATH_SYS },
  { NULL, 0 }
};


mcclResult_t mcclTopoFindLinkWidthRec(mcclXmlNode* node, mcclXmlNode** physNetNodes, int ndevs, int* foundPhysNet, int* linkWidth) {
  int myLinkWidth = 0;
  if (strcmp(node->name, "pci") == 0) {
    MCCLCHECK(xmlGetAttrInt(node, "link_width", &myLinkWidth));
#ifdef ENABLE_TRACE
    const char *busidAttr, *linkAttr;
    MCCLCHECK(xmlGetAttrStr(node, "busid", &busidAttr));
    MCCLCHECK(xmlGetAttr(node, "link_width", &linkAttr));
    TRACE(MCCL_GRAPH, "Found link_width (%s)=%d for busid=%s", linkAttr, myLinkWidth, busidAttr);
#endif
  }

  *foundPhysNet = 0;
  // Detect if a physical child is found. This information will be propagated up the stack.
  int devId = 0;
  while (devId < ndevs && !(*foundPhysNet)) *foundPhysNet = (node == physNetNodes[devId++]);

  int totalChildLinkWidth = 0;
  for (int i = 0; i < node->nSubs; i++) {
    mcclXmlNode* child = node->subs[i];
    int found = 0;
    int tempLinkWidth = 0;
    MCCLCHECK(mcclTopoFindLinkWidthRec(child, physNetNodes, ndevs, &found, &tempLinkWidth));
    if (found) {
      *foundPhysNet = 1;
      totalChildLinkWidth += tempLinkWidth;
    }
  }

  if (*foundPhysNet == 0) {
    // No child NICs were found, do not accrue any detected link_width
    *linkWidth = 0;
    INFO(MCCL_GRAPH, "Did not find child net device. Returning link_width=%d totalChildLinkWidth=%d", *linkWidth, totalChildLinkWidth);
  } else if (totalChildLinkWidth == 0) {
    // If A child NIC was found but no link_width was detected among children, assign the link_width to mine (I am the first pci node right above the physNetNode).
    *linkWidth = myLinkWidth;
    INFO(MCCL_GRAPH, "Found child net device for %s. Returning link_width=%d totalChildLinkWidth=%d", node->name, *linkWidth, totalChildLinkWidth);
  } else {
  // Standard recursive accrual of link_width. The link_width is either the bottleneck of this PCI node's width or the sum of its children's width.
    *linkWidth = myLinkWidth > 0 ? std::min(myLinkWidth, totalChildLinkWidth) : totalChildLinkWidth;
    INFO(MCCL_GRAPH, "Found child net device for %s. Returning link_width=%d totalChildLinkWidth=%d", node->name, *linkWidth, totalChildLinkWidth);
  }

  return mcclSuccess;
}

// DFS over nodes under common parent
// Exclude link widths of non-physNetNodes chains
mcclResult_t mcclTopoFindLinkWidth(mcclXmlNode* parent, mcclXmlNode** physNetNodes, int ndevs, int* linkWidth) {
  *linkWidth = 0;
  for (int i = 0; i < parent->nSubs; i++) {
    mcclXmlNode* child = parent->subs[i];
    int foundPhysNet = 0;
    int childLinkWidth = 0;
    MCCLCHECK(mcclTopoFindLinkWidthRec(child, physNetNodes, ndevs, &foundPhysNet, &childLinkWidth));
    if (foundPhysNet) {
      *linkWidth += childLinkWidth;
    }
  }

  return mcclSuccess;
}

mcclResult_t mcclTopoWidenLinks(mcclXmlNode** physNetNodes, int ndevs, mcclXmlNode* parent) {
  int sumLinkWidth = 0;
  MCCLCHECK(mcclTopoFindLinkWidth(parent, physNetNodes, ndevs, &sumLinkWidth));
  for (int i = 0; i < ndevs; i++) {
    mcclXmlNode* temp = physNetNodes[i];
    while (temp != parent) {
      if (strcmp(temp->name, "pci") == 0) {
        MCCLCHECK(xmlSetAttrInt(temp, "link_width", sumLinkWidth));
        TRACE(MCCL_GRAPH, "Set link_width to %d for node %s", sumLinkWidth, temp->name);
      }
      temp = temp->parent;
    }
  }

  if (strcmp(parent->name, "pci") == 0) {
    MCCLCHECK(xmlSetAttrInt(parent, "link_width", sumLinkWidth));
    TRACE(MCCL_GRAPH, "Set link_width to %d for node %s", sumLinkWidth, parent->name);
  }

  return mcclSuccess;
}

mcclResult_t mcclTopoGetVNicParent(struct mcclXml* xml, const char* tagName,
                                  mcclResult_t (*getProperties)(int, mcclNetProperties_t*),
                                  mcclNetVDeviceProps_t* vProps, mcclXmlNode** parent) {
  mcclNetProperties_t props[MCCL_NET_MAX_DEVS_PER_NIC];
  mcclXmlNode* physNetNodes[MCCL_NET_MAX_DEVS_PER_NIC];
  for (int i = 0; i < vProps->ndevs; i++) {
    MCCLCHECK(getProperties(vProps->devs[i], props + i));
    struct mcclXmlNode* physNetNode;
    MCCLCHECK(xmlFindTagKv(xml, tagName, &physNetNode, "name", props[i].name));
    physNetNodes[i] = physNetNode;
    TRACE(MCCL_GRAPH, "Re-found physical mcclNet node %d %s", i,  props[i].name);
  }

  int path = PATH_LOC;
  MCCLCHECK(mcclTopoGetPath(physNetNodes, vProps->ndevs, &path, parent));
  if (path == PATH_PHB || path == PATH_PXB || path == PATH_PIX) {
    INFO(MCCL_GRAPH, "Widening links");
    MCCLCHECK(mcclTopoWidenLinks(physNetNodes, vProps->ndevs, *parent));
  }

  if (*parent) {
    if (strcmp((*parent)->name, "pci") == 0) {
      // Compare PCI class here to avoid MCCL WARN when the "class" attribute doesn't exist
      const char* c;
      MCCLCHECK(xmlGetAttrStr(*parent, "class", &c));
      if (c && strcmp(c, PCI_BRIDGE_DEVICE_CLASS) == 0) {
        // If the common parent is a PCI switch, we must reparent the new NIC under a made up pci device with a unique busid
        MCCLCHECK(mcclTopoMakePciParent(xml, parent, physNetNodes[0]));
      }
    } else if (strcmp((*parent)->name, "cpu") == 0) {
      // If the common parent is a PCI switch, we must reparent the new NIC under a made up pci device with a unique busid
      MCCLCHECK(mcclTopoMakePciParent(xml, parent, physNetNodes[0]));
    }
  }

  TRACE(MCCL_GRAPH, "Selected parent %s with path %d", (*parent)->name, path);
  return mcclSuccess;
}

mcclResult_t mcclTopoMakeVNics(struct mcclXml* xml, struct mcclTopoNetInfo* netInfo, int physicalDevs) {
  int* placedDevs = NULL;
  struct mcclXmlNode** physNetNodes = NULL;
  mcclNetProperties_t* props = NULL;
  mcclResult_t res = mcclSuccess;
  if (physicalDevs == 0) return mcclSuccess;

  MCCLCHECK(mcclCalloc(&physNetNodes, physicalDevs));
  MCCLCHECK(mcclCalloc(&placedDevs, physicalDevs));
  MCCLCHECK(mcclCalloc(&props, physicalDevs));
  for (int i = 0; i < physicalDevs; i++) {
    MCCLCHECKGOTO(netInfo->getProperties(i, props + i), res, out);
    struct mcclXmlNode* physNetNode;
    MCCLCHECKGOTO(xmlFindTagKv(xml, "net", &physNetNode, "name", props[i].name), res, out);
    physNetNodes[i] = physNetNode;
    TRACE(MCCL_GRAPH, "Found physical mcclNet node %d %s", i,  props[i].name);
  }

  if (netInfo->forceMerge) MCCLCHECKGOTO(mcclTopoForceMerge(xml, netInfo, placedDevs, props, physNetNodes, physicalDevs), res, out);
  MCCLCHECKGOTO(mcclTopoAutoMerge(xml, netInfo, placedDevs, props, physNetNodes, physicalDevs), res, out);

out:
  free(physNetNodes);
  free(props);
  if (placedDevs) free(placedDevs);
  return res;
}

static mcclResult_t mcclTopoPopulateNics(mcclXml* xml, int startIndex, int endIndex, struct mcclTopoNetInfo* netInfo, int virtualNics) {
  const char* tagName = netInfo->gin ? "gin" : "net";
  for (int n = startIndex; n < endIndex; n++) {
    mcclNetProperties_t props;
    MCCLCHECK(netInfo->getProperties(n, &props));
    struct mcclXmlNode* netNode = NULL;
    struct mcclXmlNode* parent = NULL;
    if (virtualNics) {
      struct mcclXmlNode* net = NULL;
      MCCLCHECK(xmlFindTagKv(xml, tagName, &net, "name", props.name));
      // In the event of multithreaded use case, we need to re-discover the shared parent of the given devices for this vNIC
      // Only run this if the net doesn't exist locally - this may alter the XML state
      if (net == NULL) MCCLCHECK(mcclTopoGetVNicParent(xml, tagName, netInfo->getProperties, &props.vProps, &parent));
    }

    MCCLCHECK(mcclTopoFillNetType(xml, tagName, props.pciPath, props.name, &netNode, parent));

    const char* colAttr;
    MCCLCHECK(xmlGetAttr(netNode, "coll", &colAttr));

    MCCLCHECK(xmlSetAttrInt(netNode, "keep", 1));
    int dev;
    xmlGetAttrIntDefault(netNode, "dev", &dev, -1);
    if (dev != -1 && dev != n) INFO(MCCL_GRAPH, "TOPO/NET : Changing %s dev index from %d to %d", netInfo->name, dev, n);
    MCCLCHECK(xmlSetAttrInt(netNode, "dev", n));
    MCCLCHECK(xmlInitAttrInt(netNode, "latency", props.latency));
    MCCLCHECK(xmlInitAttrInt(netNode, "speed", props.speed));
    MCCLCHECK(xmlInitAttrInt(netNode, "port", props.port));
    MCCLCHECK(xmlInitAttrUint64(netNode, "guid", props.guid));
    MCCLCHECK(xmlInitAttrInt(netNode, "maxconn", props.maxComms));
    bool gdrSupport = (props.ptrSupport & MCCL_PTR_MUSA) || (netInfo->dmaBufSupport && (props.ptrSupport & MCCL_PTR_DMABUF));
    INFO(MCCL_NET,"NET/%s : GPU Direct RDMA %s for HCA %d '%s'", netInfo->name, gdrSupport ? "Enabled" : "Disabled", n, props.name);
    MCCLCHECK(xmlInitAttrInt(netNode, "gdr", gdrSupport));
    // Only set coll if it's not 0
    if (netInfo->coll) MCCLCHECK(xmlInitAttrInt(netNode, "coll", netInfo->coll));

    const char* keepAttr;
    MCCLCHECK(xmlGetAttr(netNode, "coll", &colAttr));
    MCCLCHECK(xmlGetAttr(netNode, "keep", &keepAttr));
    INFO(MCCL_GRAPH, "mcclTopoPopulateNics : Filled %s device %d '%s' in topo with pciPath=%s keep=%s coll=%s",
      tagName, n, props.name, props.pciPath, keepAttr, colAttr);
  }

  return mcclSuccess;
}

static mcclResult_t mcclTopoHideGinVnicMembers(mcclXml* xml, struct mcclTopoNetInfo* gin,
                                               int nPhysicalDevs, int nDevs) {
  for (int dev = nPhysicalDevs; dev < nDevs; dev++) {
    mcclNetProperties_t vProps = {};
    MCCLCHECK(gin->getProperties(dev, &vProps));
    if (vProps.vProps.ndevs <= 1) {
      WARN("TOPO/GIN : device %d follows virtual devices but has %d physical members",
           dev, vProps.vProps.ndevs);
      return mcclInternalError;
    }
    for (int member = 0; member < vProps.vProps.ndevs; member++) {
      const int physicalDev = vProps.vProps.devs[member];
      if (physicalDev < 0 || physicalDev >= nPhysicalDevs) {
        WARN("TOPO/GIN : merged device %d has invalid physical member %d", dev, physicalDev);
        return mcclInternalError;
      }
      mcclNetProperties_t physicalProps = {};
      MCCLCHECK(gin->getProperties(physicalDev, &physicalProps));
      mcclXmlNode* physicalGin = NULL;
      MCCLCHECK(xmlFindTagKv(xml, "gin", &physicalGin, "name", physicalProps.name));
      if (physicalGin == NULL) {
        WARN("TOPO/GIN : could not find physical member %d '%s' of merged device %d",
             physicalDev, physicalProps.name, dev);
        return mcclInternalError;
      }
      // Match NCCL's plugin-view semantics: once a physical device belongs to
      // a vNIC, only the logical vNIC participates in topology selection for
      // that plugin. The XML node remains available while the vNIC's common
      // parent is resolved, then normal topology trimming removes it.
      MCCLCHECK(xmlSetAttrInt(physicalGin, "dev", -1));
      MCCLCHECK(xmlSetAttrInt(physicalGin, "keep", 0));
      INFO(MCCL_GRAPH,
           "TOPO/GIN : hid physical device %d '%s' behind merged device %d '%s'",
           physicalDev, physicalProps.name, dev, vProps.name);
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoProcessGin(mcclXml* xml, struct mcclTopoNetInfo* gin) {
  int nDevs = 0;
  if (gin == nullptr || gin->devices == nullptr || gin->getProperties == nullptr) return mcclInvalidArgument;
  MCCLCHECK(gin->devices(&nDevs));
  if (nDevs <= 0) return mcclSuccess;

  // IB exposes physical devices first and appends vNICs created by the NET
  // topology pass. GDAKI exposes only singleton physical devices.
  int nPhysicalDevs = nDevs;
  for (int dev = 0; dev < nDevs; dev++) {
    mcclNetProperties_t props = {};
    MCCLCHECK(gin->getProperties(dev, &props));
    if (props.vProps.ndevs > 1) {
      nPhysicalDevs = dev;
      break;
    }
    if (props.vProps.ndevs != 1) {
      WARN("TOPO/GIN : physical device %d has invalid member count %d", dev, props.vProps.ndevs);
      return mcclInternalError;
    }
  }

  MCCLCHECK(mcclTopoPopulateNics(xml, 0, nPhysicalDevs, gin, /*virtualNics=*/false));
  if (nPhysicalDevs < nDevs) {
    MCCLCHECK(mcclTopoHideGinVnicMembers(xml, gin, nPhysicalDevs, nDevs));
    MCCLCHECK(mcclTopoPopulateNics(xml, nPhysicalDevs, nDevs, gin, /*virtualNics=*/true));
  }
  return mcclSuccess;
}

// Calls to network plugin APIs should be protected. This function should be called inside a per-process lock.
mcclResult_t mcclTopoProcessNet(mcclXml* xml, const char* dumpXmlFile, struct mcclTopoNetInfo* net) {
  bool usePhysicalDevices = (dumpXmlFile || net->makeVDevice == NULL);
  int nPhysicalNics, nVirtualNics;
  MCCLCHECK(net->getDevCount(net->netPluginIndex, &nPhysicalNics, &nVirtualNics));
  // List the physical devices in the topo
  MCCLCHECK(mcclTopoPopulateNics(xml, 0, nPhysicalNics, net, /*virtual=*/false));
  if (!usePhysicalDevices) {
    // Virtual devices are only created once per network
    if (nVirtualNics == MCCL_UNDEF_DEV_COUNT) {
      MCCLCHECK(mcclTopoMakeVNics(xml, net, nPhysicalNics));
      // Update the number of virtual devices both locally and in the state tracking the plugin.
      // Note: 0 is a valid number of virtual devices
      int nDevs;
      MCCLCHECK(net->devices(&nDevs));
      nVirtualNics = nDevs - nPhysicalNics;
      MCCLCHECK(net->setVirtDevCount(net->netPluginIndex, nVirtualNics));
    }
    // populate the virtual devices if any
    if (nVirtualNics > 0) {
      MCCLCHECK(mcclTopoPopulateNics(xml, nPhysicalNics, nPhysicalNics + nVirtualNics, net, /*virtual=*/true));
    }
  }

  return mcclSuccess;
}

mcclResult_t mcclTopoGetFusionEnv(int* mergeLevel, const char** forceMerge) {
  if (forceMerge) *forceMerge = mcclGetEnv("MCCL_NET_FORCE_MERGE");
  const char* mergeLevelEnv = mcclGetEnv("MCCL_NET_MERGE_LEVEL");
  if (mergeLevelEnv) {
    kvConvertToInt(mergeLevelEnv, mergeLevel, nicPathKvList);
  } else {
    *mergeLevel = PATH_PORT;
  }
  return mcclSuccess;
}

static std::mutex netMutex;
static const int nNICNuma = 2;
static const int nGPUNuma = 2;


static mcclResult_t mcclFindClosestNic(mcclXmlNode* gpuNode, mcclXmlNode** nicNodes, int numNic, mcclXmlNode** closestNicNode) {
  auto getNodeBusId = [](mcclXmlNode* node) -> int64_t {
    const char* busId_str = nullptr;
    MCCLCHECK(xmlGetAttrStr(node, "busid", &busId_str));
    int64_t busId;
    MCCLCHECK(busIdToInt64(busId_str, &busId));
    return busId;
  };
  int64_t gpuBusId = getNodeBusId(gpuNode);
  uint64_t minDistance = UINT64_MAX;
  for (int i = 0; i < numNic; i++) {
    int64_t nicBusId = getNodeBusId(nicNodes[i]);
    if ((std::abs(gpuBusId - nicBusId) < minDistance) && (nicBusId < gpuBusId)) {
      minDistance = std::abs(gpuBusId - nicBusId);
      *closestNicNode = nicNodes[i];
    }
  };
  return mcclSuccess;
}

static mcclResult_t mcclTopoEnhanceBondNic(struct mcclXml* xml) {
  mcclXmlNode* sysNode = xml->nodes;

  for (int nNuma = 0; nNuma < sysNode->nSubs; nNuma++) {
    mcclXmlNode* numaNode = sysNode->subs[nNuma];
    mcclXmlNode* gpuNodes[nGPUNuma] = {nullptr};
    mcclXmlNode* removeSws[nGPUNuma] = {nullptr};
    mcclXmlNode* containNicSws[nNICNuma] = {nullptr};

    int nGPU = 0;
    int nNic = 0;
    for (int i = 0; i < numaNode->nSubs; i++) {
      mcclXmlNode* switchNode = numaNode->subs[i];
      const char* switchClass = nullptr;
      MCCLCHECK(xmlGetAttrStr(switchNode, "class", &switchClass));

      if (strcmp(switchClass, "0x060400") == 0) {
        for (int j = 0; j < switchNode->nSubs; j++) {
          mcclXmlNode* elemNode = switchNode->subs[j];
          const char* elemClass = nullptr;

          MCCLCHECK(xmlGetAttrStr(elemNode, "class", &elemClass));

          if (strcmp(elemClass, "0x030200") == 0 && switchNode->nSubs == 1) {
            gpuNodes[nGPU] = elemNode;
            removeSws[nGPU++] = switchNode;
          }

          if (strcmp(elemClass, "0x020000") == 0) {
            containNicSws[nNic++] = switchNode;
          }
        }
      }
    }

    for (int i = 0; i < nGPU; i++) {
      mcclXmlNode* closestNicNode = nullptr;
      MCCLCHECK(mcclFindClosestNic(gpuNodes[i], containNicSws, nNic, &closestNicNode));
      if (closestNicNode != nullptr) {
        xmlMoveNode(xml, closestNicNode, gpuNodes[i]);
        xmlRemoveNode(removeSws[i]);
      }
    }
  }

  return mcclSuccess;
}

struct mcclJingnengNic {
  mcclXmlNode* net;
  mcclXmlNode* nicPci;
  const char* netName;
  int netDev;
  int localGpu;
};

static bool mcclTopoJingnengPciMatches(mcclXmlNode* node, const char* pciClass,
                                       const char* vendor, const char* device) {
  const char* value = nullptr;
  if (node == nullptr || strcmp(node->name, "pci") != 0) return false;
  if (xmlGetAttrStr(node, "class", &value) != mcclSuccess || value == nullptr ||
      strcasecmp(value, pciClass) != 0) return false;
  if (xmlGetAttrStr(node, "vendor", &value) != mcclSuccess || value == nullptr ||
      strcasecmp(value, vendor) != 0) return false;
  if (xmlGetAttrStr(node, "device", &value) != mcclSuccess || value == nullptr ||
      strcasecmp(value, device) != 0) return false;
  return true;
}

static mcclXmlNode* mcclTopoJingnengFirstPci(mcclXmlNode* node) {
  while (node != nullptr && strcmp(node->name, "pci") != 0) node = node->parent;
  return node;
}

static mcclXmlNode* mcclTopoJingnengSwitchParent(mcclXmlNode* node) {
  mcclXmlNode* pci = mcclTopoJingnengFirstPci(node);
  if (pci == nullptr || pci->parent == nullptr ||
      strcmp(pci->parent->name, "pci") != 0) return nullptr;
  return pci->parent;
}

static bool mcclTopoJingnengIsCandidateGpu(mcclXmlNode* node) {
  return node != nullptr && strcmp(node->name, "gpu") == 0 &&
         mcclTopoJingnengPciMatches(node->parent, "0x030200", "0x1ed5", "0x0400");
}

static bool mcclTopoJingnengIsCandidateNet(mcclXmlNode* node) {
  if (node == nullptr || strcmp(node->name, "net") != 0 || node->parent == nullptr ||
      strcmp(node->parent->name, "nic") != 0) return false;
  if (!mcclTopoJingnengPciMatches(node->parent->parent, "0x020000", "0x15b3", "0x1021")) {
    return false;
  }
  const char* gdr = nullptr;
  const char* speed = nullptr;
  xmlGetAttrStr(node, "gdr", &gdr);
  xmlGetAttrStr(node, "speed", &speed);
  return gdr != nullptr && atoi(gdr) == 1 && speed != nullptr && atol(speed) >= 400000;
}

static mcclResult_t mcclTopoJingnengCollectNode(
    mcclXmlNode* node, mcclXmlNode** gpuNodes, int* gpuDevs,
    mcclXmlNode** gpuByDev, int* gpuCount, mcclXmlNode** nicNets,
    int* nicCount) {
  if (mcclTopoJingnengIsCandidateGpu(node)) {
    if (*gpuCount == MCCL_TOPO_MAX_NODES) return mcclInternalError;
    int dev;
    MCCLCHECK(xmlGetAttrInt(node, "dev", &dev));
    if (dev < 0 || dev >= MCCL_TOPO_MAX_NODES || gpuByDev[dev] != nullptr) {
      WARN("JINGNENG topology: invalid or duplicate GPU dev %d", dev);
      return mcclInternalError;
    }
    gpuNodes[*gpuCount] = node;
    gpuDevs[*gpuCount] = dev;
    gpuByDev[dev] = node;
    (*gpuCount)++;
  } else if (mcclTopoJingnengIsCandidateNet(node)) {
    if (*nicCount == MCCL_TOPO_MAX_NODES) return mcclInternalError;
    nicNets[(*nicCount)++] = node;
  }
  for (int s = 0; s < node->nSubs; s++) {
    MCCLCHECK(mcclTopoJingnengCollectNode(node->subs[s], gpuNodes, gpuDevs,
                                         gpuByDev, gpuCount, nicNets, nicCount));
  }
  return mcclSuccess;
}

// Normalize the in-memory topology for the two Jingneng head boards. The
// physical topology has one PCI-local GPU per CX-7 NIC; graph search needs the
// measured two-GPU affinity groups to avoid selecting only GPU 0/1/6/7.
static mcclResult_t mcclTopoAdaptJingneng(struct mcclXml* xml, bool* adapted = nullptr) {
  if (adapted != nullptr) *adapted = false;
  mcclXmlNode* gpuNodes[MCCL_TOPO_MAX_NODES] = {nullptr};
  mcclXmlNode* gpuByDev[MCCL_TOPO_MAX_NODES] = {nullptr};
  mcclXmlNode* nicNets[MCCL_TOPO_MAX_NODES] = {nullptr};
  int gpuDevs[MCCL_TOPO_MAX_NODES] = {0};
  int gpuCount = 0;
  int nicCount = 0;

  MCCLCHECK(mcclTopoJingnengCollectNode(xml->nodes, gpuNodes, gpuDevs, gpuByDev,
                                       &gpuCount, nicNets, &nicCount));

  if (nicCount == 0 || gpuCount != nicCount*2) {
    INFO(MCCL_GRAPH|MCCL_ENV,
         "JINGNENG topology: no matching layout (gpus=%d nics=%d), keeping physical topology",
         gpuCount, nicCount);
    return mcclSuccess;
  }

  mcclJingnengNic nics[MCCL_TOPO_MAX_NODES];
  for (int n = 0; n < nicCount; n++) {
    mcclXmlNode* switchParent = mcclTopoJingnengSwitchParent(nicNets[n]);
    if (switchParent == nullptr) {
      WARN("JINGNENG topology: NIC has no PCI switch parent");
      return mcclSuccess;
    }
    nics[n].net = nicNets[n];
    nics[n].nicPci = nicNets[n]->parent->parent;
    MCCLCHECK(xmlGetAttrStr(nicNets[n], "name", &nics[n].netName));
    MCCLCHECK(xmlGetAttrInt(nicNets[n], "dev", &nics[n].netDev));
    nics[n].localGpu = -1;
    int localCount = 0;
    for (int g = 0; g < gpuCount; g++) {
      if (mcclTopoJingnengSwitchParent(gpuNodes[g]) == switchParent) {
        nics[n].localGpu = gpuDevs[g];
        localCount++;
      }
    }
    if (localCount != 1) {
      INFO(MCCL_GRAPH|MCCL_ENV,
           "JINGNENG topology: NIC dev=%d has %d direct GPUs, expected one before normalization",
           nics[n].netDev, localCount);
      return mcclSuccess;
    }
  }

  std::sort(nics, nics + nicCount,
            [](const mcclJingnengNic& a, const mcclJingnengNic& b) {
              return a.localGpu < b.localGpu;
            });

  bool zte = true;
  bool huaqin = (nicCount % 2) == 0;
  int half = nicCount/2;
  for (int i = 0; i < nicCount; i++) {
    zte &= nics[i].localGpu == i*2;
    int expected = i < half ? i : gpuCount-half+(i-half);
    huaqin &= nics[i].localGpu == expected;
  }
  const char* head = zte ? "ZTE" : huaqin ? "HUAQIN" : nullptr;
  if (head == nullptr) {
    INFO(MCCL_GRAPH|MCCL_ENV,
         "JINGNENG topology: local GPU signature is not a known Jingneng head, keeping physical topology");
    return mcclSuccess;
  }

  bool localUsed[MCCL_TOPO_MAX_NODES] = {false};
  for (int i = 0; i < nicCount; i++) {
    if (nics[i].localGpu < 0 || nics[i].localGpu >= MCCL_TOPO_MAX_NODES) return mcclInternalError;
    localUsed[nics[i].localGpu] = true;
  }

  int remaining[MCCL_TOPO_MAX_NODES] = {0};
  int remainingCount = 0;
  for (int g = 0; g < MCCL_TOPO_MAX_NODES; g++) {
    if (gpuByDev[g] != nullptr && !localUsed[g]) remaining[remainingCount++] = g;
  }
  if (remainingCount != nicCount) {
    WARN("JINGNENG topology: remaining GPU count %d does not match NIC count %d",
         remainingCount, nicCount);
    return mcclSuccess;
  }

  for (int i = 0; i < nicCount; i++) {
    mcclXmlNode* extraGpuPci = gpuByDev[remaining[i]]->parent;
    mcclXmlNode* targetParent = nics[i].nicPci->parent;
    mcclXmlNode* sourceParent = extraGpuPci->parent;
    if (targetParent == nullptr || sourceParent == nullptr ||
        strcmp(targetParent->name, "pci") != 0) return mcclInternalError;
    if (sourceParent != targetParent && targetParent->nSubs == MAX_SUBS) {
      WARN("JINGNENG topology: target PCI switch has no room for GPU %d", remaining[i]);
      return mcclSuccess;
    }
  }

  for (int i = 0; i < nicCount; i++) {
    mcclXmlNode* extraGpuPci = gpuByDev[remaining[i]]->parent;
    mcclXmlNode* targetParent = nics[i].nicPci->parent;
    mcclXmlNode* sourceParent = extraGpuPci->parent;
    if (sourceParent != targetParent) {
      MCCLCHECK(xmlMoveNode(xml, targetParent, extraGpuPci));
      if (sourceParent->nSubs == 0) MCCLCHECK(xmlRemoveNode(sourceParent));
    }
    INFO(MCCL_GRAPH|MCCL_ENV,
         "JINGNENG topology: detected %s head, NIC %s dev=%d -> GPUs %d,%d",
         head, nics[i].netName, nics[i].netDev, nics[i].localGpu, remaining[i]);
  }

  if (adapted != nullptr) *adapted = true;
  return mcclSuccess;
}

static bool mcclTopoJingnengReadSysHexAttr(const char* dirPath, const char* attrFile,
                                           unsigned long* valueOut) {
  char attrPath[PATH_MAX];
  int n = snprintf(attrPath, sizeof(attrPath), "%s/%s", dirPath, attrFile);
  if (n <= 0 || static_cast<size_t>(n) >= sizeof(attrPath)) return false;
  FILE* fp = fopen(attrPath, "r");
  if (fp == nullptr) return false;
  char buf[64] = {0};
  bool ok = fgets(buf, sizeof(buf), fp) != nullptr;
  fclose(fp);
  if (!ok) return false;
  char* end = nullptr;
  errno = 0;
  unsigned long val = strtoul(buf, &end, 0);
  if (errno != 0 || end == buf) return false;
  *valueOut = val;
  return true;
}

static mcclResult_t mcclTopoJingnengCopyMissingGpuFromXml(
    struct mcclXml* dstXml, struct mcclXmlNode* srcGpuPci, bool* addedAny) {
  const char* gpuBusId = nullptr;
  MCCLCHECK(xmlGetAttrStr(srcGpuPci, "busid", &gpuBusId));
  struct mcclXmlNode* existingPci = nullptr;
  MCCLCHECK(xmlFindTagKv(dstXml, "pci", &existingPci, "busid", gpuBusId));
  if (existingPci != nullptr) return mcclSuccess;

  struct mcclXmlNode* chain[MCCL_TOPO_XML_DEPTH_MAX];
  int depth = 0;
  for (struct mcclXmlNode* anc = srcGpuPci->parent;
       anc != nullptr && strcmp(anc->name, "system") != 0;
       anc = anc->parent) {
    if (depth >= MCCL_TOPO_XML_DEPTH_MAX) return mcclInternalError;
    chain[depth++] = anc;
  }

  struct mcclXmlNode* dstCur = nullptr;
  MCCLCHECK(xmlFindTag(dstXml, "system", &dstCur));
  if (dstCur == nullptr) return mcclInternalError;

  for (int i = depth - 1; i >= 0; --i) {
    struct mcclXmlNode* srcAnc = chain[i];
    struct mcclXmlNode* dstNext = nullptr;
    if (strcmp(srcAnc->name, "cpu") == 0) {
      const char* numaId = nullptr;
      MCCLCHECK(xmlGetAttrStr(srcAnc, "numaid", &numaId));
      MCCLCHECK(xmlGetSubKv(dstCur, "cpu", &dstNext, "numaid", numaId));
    } else if (strcmp(srcAnc->name, "pci") == 0) {
      const char* ancBusId = nullptr;
      MCCLCHECK(xmlGetAttrStr(srcAnc, "busid", &ancBusId));
      MCCLCHECK(xmlFindTagKv(dstXml, "pci", &dstNext, "busid", ancBusId));
    } else {
      return mcclInternalError;
    }

    if (dstNext == nullptr) {
      if (dstXml->maxIndex == dstXml->maxNodes || dstCur->nSubs == MAX_SUBS) {
        return mcclInternalError;
      }
      dstNext = dstXml->nodes + dstXml->maxIndex++;
      *dstNext = *srcAnc;
      dstNext->parent = dstCur;
      dstNext->nSubs = 0;
      dstCur->subs[dstCur->nSubs++] = dstNext;
    }
    dstCur = dstNext;
  }

  MCCLCHECK(xmlAddTree(dstXml, dstCur, srcGpuPci));
  struct mcclXmlNode* addedGpu = nullptr;
  MCCLCHECK(xmlGetSub(dstCur->subs[dstCur->nSubs - 1], "gpu", &addedGpu));
  if (addedGpu != nullptr) {
    MCCLCHECK(xmlUnsetAttr(addedGpu, "rank"));
    MCCLCHECK(xmlUnsetAttr(addedGpu, "keep"));
  }
  *addedAny = true;
  return mcclSuccess;
}

static mcclResult_t mcclTopoJingnengBackfillFromXmlNode(
    struct mcclXml* dstXml, struct mcclXmlNode* srcNode, bool* addedAny) {
  if (srcNode == nullptr) return mcclSuccess;
  if (mcclTopoJingnengIsCandidateGpu(srcNode)) {
    MCCLCHECK(mcclTopoJingnengCopyMissingGpuFromXml(dstXml, srcNode->parent, addedAny));
    return mcclSuccess;
  }
  for (int s = 0; s < srcNode->nSubs; ++s) {
    MCCLCHECK(mcclTopoJingnengBackfillFromXmlNode(dstXml, srcNode->subs[s], addedAny));
  }
  return mcclSuccess;
}

static mcclResult_t mcclTopoJingnengMarkParticipatingKeep(struct mcclXmlNode* node) {
  if (node == nullptr) return mcclSuccess;
  if (strcmp(node->name, "gpu") == 0) {
    int rankIdx = -1;
    MCCLCHECK(xmlGetAttrIndex(node, "rank", &rankIdx));
    if (rankIdx != -1) {
      MCCLCHECK(xmlSetAttrInt(node, "keep", 1));
    }
  } else if (strcmp(node->name, "net") == 0 || strcmp(node->name, "gin") == 0) {
    int devIdx = -1;
    MCCLCHECK(xmlGetAttrIndex(node, "dev", &devIdx));
    if (devIdx != -1) {
      MCCLCHECK(xmlSetAttrInt(node, "keep", 1));
    }
  }
  for (int s = 0; s < node->nSubs; ++s) {
    MCCLCHECK(mcclTopoJingnengMarkParticipatingKeep(node->subs[s]));
  }
  return mcclSuccess;
}

// Run Jingneng detection and normalization after intra-node XML fusion:
// 1. For full-node multi-process communicators (including one visible GPU per
//    process via MUSA_VISIBLE_DEVICES), XML fusion has already gathered all
//    participating local GPUs.
// 2. For cross-node subset communicators (e.g. same-GPU PP with 1 local rank),
//    temporarily backfill non-participating local physical GPUs (without rank),
//    normalize the 8-GPU/4-NIC Jingneng head layout, and then trim the
//    non-participating GPUs so only communicator ranks remain under their
//    normalized NIC PCI switches.
static mcclResult_t mcclTopoNormalizeJingnengPostFusion(
    struct mcclXml* xml, const char* xmlTopoFile, bool* adapted,
    const struct mcclXml* refFullXml = nullptr,
    const char* sysPciDir = "/sys/bus/pci/devices") {
  if (adapted != nullptr) *adapted = false;

  mcclXmlNode* gpuNodes[MCCL_TOPO_MAX_NODES] = {nullptr};
  mcclXmlNode* gpuByDev[MCCL_TOPO_MAX_NODES] = {nullptr};
  mcclXmlNode* nicNets[MCCL_TOPO_MAX_NODES] = {nullptr};
  int gpuDevs[MCCL_TOPO_MAX_NODES] = {0};
  int gpuCount = 0;
  int nicCount = 0;
  MCCLCHECK(mcclTopoJingnengCollectNode(xml->nodes, gpuNodes, gpuDevs, gpuByDev,
                                       &gpuCount, nicNets, &nicCount));

  bool addedTemporaryGpus = false;
  if (nicCount > 0 && gpuCount < nicCount * 2) {
    if (refFullXml != nullptr) {
      MCCLCHECK(mcclTopoJingnengBackfillFromXmlNode(
          xml, const_cast<mcclXmlNode*>(refFullXml->nodes), &addedTemporaryGpus));
    } else if (xmlTopoFile != nullptr) {
      struct mcclXml* fileXml = nullptr;
      MCCLCHECK(xmlAlloc(&fileXml, MCCL_TOPO_XML_MAX_NODES));
      mcclResult_t loadRet = mcclTopoGetXmlFromFile(xmlTopoFile, fileXml, 1);
      if (loadRet == mcclSuccess && fileXml->maxIndex > 0) {
        struct mcclXmlNode* cpuNode = nullptr;
        loadRet = xmlFindTag(fileXml, "cpu", &cpuNode);
        while (loadRet == mcclSuccess && cpuNode != nullptr) {
          loadRet = xmlSetAttrLong(cpuNode, "host_hash", getHostHash());
          if (loadRet == mcclSuccess) {
            loadRet = xmlFindNextTag(fileXml, "cpu", cpuNode, &cpuNode);
          }
        }
        if (loadRet == mcclSuccess) {
          loadRet = mcclTopoJingnengBackfillFromXmlNode(xml, fileXml->nodes, &addedTemporaryGpus);
        }
      }
      free(fileXml);
      MCCLCHECK(loadRet);
    } else {
      int localGpuCount = 0;
      if (musaGetDeviceCount(&localGpuCount) == musaSuccess) {
        for (int d = 0; d < localGpuCount; ++d) {
          int64_t busId64 = 0;
          char busIdStr[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
          if (getBusId(d, &busId64) != mcclSuccess) continue;
          MCCLCHECK(int64ToBusId(busId64, busIdStr));
          struct mcclXmlNode* existingPci = nullptr;
          MCCLCHECK(xmlFindTagKv(xml, "pci", &existingPci, "busid", busIdStr));
          if (existingPci != nullptr) continue;
          struct mcclXmlNode* gpuNode = nullptr;
          MCCLCHECK(mcclTopoFillGpu(xml, busIdStr, &gpuNode));
          addedTemporaryGpus = true;
        }
      }

      memset(gpuNodes, 0, sizeof(gpuNodes));
      memset(gpuByDev, 0, sizeof(gpuByDev));
      memset(nicNets, 0, sizeof(nicNets));
      gpuCount = 0;
      nicCount = 0;
      MCCLCHECK(mcclTopoJingnengCollectNode(xml->nodes, gpuNodes, gpuDevs, gpuByDev,
                                           &gpuCount, nicNets, &nicCount));

      // Fallback to sysfs PCI scan when MUSA_VISIBLE_DEVICES hides local GPUs
      // from musaGetDeviceCount() in a cross-node subset communicator (e.g. PP).
      if (nicCount > 0 && gpuCount < nicCount * 2 && sysPciDir != nullptr) {
        DIR* dir = opendir(sysPciDir);
        if (dir != nullptr) {
          struct dirent* entry = nullptr;
          while ((entry = readdir(dir)) != nullptr) {
            if (entry->d_name[0] == '.') continue;
            char devDir[PATH_MAX];
            int n = snprintf(devDir, sizeof(devDir), "%s/%s", sysPciDir, entry->d_name);
            if (n <= 0 || static_cast<size_t>(n) >= sizeof(devDir)) continue;
            unsigned long pciClass = 0, vendor = 0, device = 0;
            if (!mcclTopoJingnengReadSysHexAttr(devDir, "class", &pciClass) ||
                !mcclTopoJingnengReadSysHexAttr(devDir, "vendor", &vendor) ||
                !mcclTopoJingnengReadSysHexAttr(devDir, "device", &device)) {
              continue;
            }
            if (pciClass != 0x030200UL || vendor != 0x1ed5UL || device != 0x0400UL) continue;
            int64_t busId64 = 0;
            char busIdStr[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
            if (busIdToInt64(entry->d_name, &busId64) != mcclSuccess) continue;
            MCCLCHECK(int64ToBusId(busId64, busIdStr));
            struct mcclXmlNode* existingPci = nullptr;
            MCCLCHECK(xmlFindTagKv(xml, "pci", &existingPci, "busid", busIdStr));
            if (existingPci != nullptr) continue;
            mtmlDevice_t probeDev = nullptr;
            if (mcclMtmlDeviceGetHandleByPciBusId(busIdStr, &probeDev) != mcclSuccess) continue;
            struct mcclXmlNode* gpuNode = nullptr;
            if (mcclTopoFillGpu(xml, busIdStr, &gpuNode) == mcclSuccess) {
              addedTemporaryGpus = true;
            }
          }
          closedir(dir);
        }
      }
    }
  }

  MCCLCHECK(mcclTopoAdaptJingneng(xml, adapted));

  if (addedTemporaryGpus) {
    MCCLCHECK(mcclTopoJingnengMarkParticipatingKeep(xml->nodes));
    MCCLCHECK(mcclTopoTrimXml(xml));
  }

  return mcclSuccess;
}


mcclResult_t mcclTopoGetSystem(struct mcclComm* comm, struct mcclTopoSystem** system, const char* dumpXmlFile) {
  mcclResult_t ret = mcclSuccess;
  struct mcclXml* xml;
  char* mem = NULL;
  int* localRanks = NULL;
  struct mcclXml* rankXml;
  int localRank = -1, nLocalRanks = 0;
  struct mcclTopoNetInfo netInfo = {0};
  const int topoEnhance = mcclParamTopoEnhance();
  bool useJingnengNetTopology = false;
  MCCLCHECK(xmlAlloc(&xml, MCCL_TOPO_XML_MAX_NODES));
  const char* xmlTopoFile = mcclGetEnv("MCCL_TOPO_FILE");
  if (xmlTopoFile) {
    INFO(MCCL_ENV, "MCCL_TOPO_FILE set by environment to %s", xmlTopoFile);
    MCCLCHECKGOTO(mcclTopoGetXmlFromFile(xmlTopoFile, xml, 1), ret, fail);
  } else {
    // Try default XML topology location
    MCCLCHECKGOTO(mcclTopoGetXmlFromFile("/var/run/mthreads-topologyd/virtualTopology.xml", xml, 0), ret, fail);
  }
  // Fixup the cpu's host_hashes.
  struct mcclXmlNode* node;
  // Update every cpu node's host_hash attribute since those are not
  // intended to be preserved from the XML files that have been read.
  MCCLCHECKGOTO(xmlFindTag(xml, "cpu", &node), ret, fail);
  while (node != nullptr) {
    MCCLCHECKGOTO(xmlSetAttrLong(node, "host_hash", getHostHash()), ret, fail);
    MCCLCHECKGOTO(xmlFindNextTag(xml, "cpu", node, &node), ret, fail);
  }
  if (xml->maxIndex == 0) {
    // Create top tag
    struct mcclXmlNode* top;
    MCCLCHECKGOTO(xmlAddNode(xml, NULL, "system", &top), ret, fail);
    MCCLCHECKGOTO(xmlSetAttrInt(top, "version", MCCL_TOPO_XML_VERSION), ret, fail);
  }

  MCCLCHECKGOTO(mcclTopoRefreshBcmP2pLinks(), ret, fail);

  // Jingneng GPU-NIC normalization is needed for cross-node communicators,
  // but it must not rewrite the physical topology used by single-node groups.
  topoEnhanceJingnengActive = false;
  if (topoEnhance == 3) {
    const auto localHost = comm->peerInfo[comm->rank].hostHash;
    for (int r = 0; r < comm->nRanks; ++r) {
      if (comm->peerInfo[r].hostHash != localHost) {
        useJingnengNetTopology = true;
        break;
      }
    }
  }

  // Detect only the GPU managed by this process.  We'll get any others through XML fusion.
  char busId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
  MCCLCHECKGOTO(int64ToBusId(comm->peerInfo[comm->rank].busId, busId), ret, fail);
  MCCLCHECKGOTO(mcclTopoFillGpu(xml, busId, &node), ret, fail);
  if (node) {
    MCCLCHECKGOTO(xmlSetAttrInt(node, "keep", 1), ret, fail);
    MCCLCHECKGOTO(xmlSetAttrInt(node, "rank", comm->rank), ret, fail);
    MCCLCHECKGOTO(xmlInitAttrInt(node, "gdr", comm->peerInfo[comm->rank].gdrSupport), ret, fail);
  }

  // Auto-detect NICs if needed. net/collnet share the same xml/graph nodes,
  // so we start with collnet so that it has precedence.
  {
      std::lock_guard<std::mutex> lock(netMutex);
      INFO(MCCL_GRAPH, "TOPO/NET : Importing network plugins to topology");
      if (collNetSupport(comm)) {
        netInfo.coll = 1;
        netInfo.netPluginIndex = comm->netPluginIndex;
        netInfo.dmaBufSupport = comm->dmaBufSupport;
        netInfo.getDevCount = mcclCollNetGetDevCount;
        netInfo.setVirtDevCount = mcclCollNetSetVirtDevCount;
        netInfo.name = comm->mcclCollNet->name;
        netInfo.getProperties = comm->mcclCollNet->getProperties;
        netInfo.makeVDevice = comm->mcclCollNet->makeVDevice;
        netInfo.devices = comm->mcclCollNet->devices;
        MCCLCHECK(mcclTopoGetFusionEnv(&netInfo.mergeLevel, &netInfo.forceMerge));
        MCCLCHECKGOTO(mcclTopoProcessNet(xml, dumpXmlFile, &netInfo), ret, fail);
      }

      netInfo.coll = 0;
      netInfo.gin = 0;
      netInfo.netPluginIndex = comm->netPluginIndex;
      netInfo.dmaBufSupport = comm->dmaBufSupport;
      netInfo.getDevCount = mcclNetGetDevCount;
      netInfo.setVirtDevCount = mcclNetSetVirtDevCount;
      netInfo.name = comm->mcclNet->name;
      netInfo.getProperties = comm->mcclNet->getProperties;
      netInfo.makeVDevice = comm->mcclNet->makeVDevice;
      netInfo.devices = comm->mcclNet->devices;
      MCCLCHECK(mcclTopoGetFusionEnv(&netInfo.mergeLevel, &netInfo.forceMerge));
      MCCLCHECKGOTO(mcclTopoProcessNet(xml, dumpXmlFile, &netInfo), ret, fail);

      if (comm->sharedRes->ginState.mcclGin != nullptr &&
          comm->sharedRes->ginState.mcclGin->devices != nullptr &&
          comm->sharedRes->ginState.mcclGin->getProperties != nullptr) {
        netInfo = {};
        netInfo.gin = 1;
        netInfo.name = comm->sharedRes->ginState.mcclGin->name;
        netInfo.getProperties = comm->sharedRes->ginState.mcclGin->getProperties;
        netInfo.devices = comm->sharedRes->ginState.mcclGin->devices;
        MCCLCHECKGOTO(mcclTopoProcessGin(xml, &netInfo), ret, fail);
      }
  }

  // Remove XML branches which don't have a node with keep="1" (typically when importing a topology)
  MCCLCHECKGOTO(mcclTopoTrimXml(xml), ret, fail);

  // XML topo fusion.
  if (comm->MNMTL) {
    // MNMTL clique support
    nLocalRanks = comm->clique.size;
    localRank = comm->cliqueRank;
    localRanks = comm->clique.ranks;
  } else {
    // Intra-node fusion.  Much of the comm is not initialized yet at this point so we need to do our own calculations.
    MCCLCHECKGOTO(mcclCalloc(&localRanks, comm->nRanks), ret, fail);
    for (int i = 0; i < comm->nRanks; i++) {
      if (comm->peerInfo[i].hostHash == comm->peerInfo[comm->rank].hostHash) {
        if (i == comm->rank)
          localRank = nLocalRanks;
        localRanks[nLocalRanks++] = i;
      }
    }
  }
  MCCLCHECKGOTO(mcclCalloc(&mem, nLocalRanks * xmlMemSize(MCCL_TOPO_XML_MAX_NODES)), ret, fail);
  rankXml = (struct mcclXml*)(mem+xmlMemSize(MCCL_TOPO_XML_MAX_NODES)*localRank);
  memcpy(rankXml, xml, xmlMemSize(MCCL_TOPO_XML_MAX_NODES));
  MCCLCHECKGOTO(mcclTopoConvertXml(rankXml, (uintptr_t)xml->nodes, 1), ret, fail);
  // nLocalRanks can't actually be 0, or we wouldn't be running at all...
  // coverity[divide_by_zero]
  MCCLCHECKGOTO(bootstrapIntraNodeAllGather(comm->bootstrap, localRanks, localRank, nLocalRanks, mem, xmlMemSize(MCCL_TOPO_XML_MAX_NODES)), ret, fail);
  if (comm->MNMTL) {
    // Ensure that we have enough room when fusing topos from multiple nodes.
    free(xml);
    xml = NULL;
    MCCLCHECKGOTO(xmlAlloc(&xml, nLocalRanks*MCCL_TOPO_XML_MAX_NODES), ret, fail);
  } else {
    // In the intra-node case there's no need to enlarge the topo xml.
    xml->maxIndex = 0;
  }
  for (int i = 0; i < nLocalRanks; i++) {
    struct mcclXml* peerXml = (struct mcclXml*)(mem+xmlMemSize(MCCL_TOPO_XML_MAX_NODES)*i);
    MCCLCHECKGOTO(mcclTopoConvertXml(peerXml, (uintptr_t)peerXml->nodes, 0), ret, fail);
    MCCLCHECKGOTO(mcclTopoFuseXml(xml, peerXml), ret, fail);
  }
  if (mcclParamTopoEnhance() == 1) {
    MCCLCHECKGOTO(mcclTopoEnhanceBondNic(xml), ret, fail);
  } else if (useJingnengNetTopology) {
    bool jingnengAdapted = false;
    MCCLCHECKGOTO(mcclTopoNormalizeJingnengPostFusion(xml, xmlTopoFile, &jingnengAdapted), ret, fail);
    topoEnhanceJingnengActive = jingnengAdapted;
  }

  if (dumpXmlFile && comm->rank == mcclParamTopoDumpFileRank()) {
    INFO(MCCL_ENV, "MCCL_TOPO_DUMP_FILE set by environment to %s", dumpXmlFile);
    MCCLCHECKGOTO(mcclTopoDumpXmlToFile(dumpXmlFile, xml), ret, fail);
  }

  // Only update our topo tracking structure if we aren't dumping (separate steps)
  if (dumpXmlFile == NULL) MCCLCHECKGOTO(mcclTopoGetSystemFromXml(xml, system, getHostHash()), ret, fail);

exit:
  topoEnhanceJingnengActive = false;
  if (!comm->MNMTL && localRanks) free(localRanks);
  if (mem) free(mem);
  free(xml);
  return ret;
fail:
  goto exit;
}

mcclResult_t mcclTopoGetLocal(struct mcclTopoSystem* system, int type, int index, int resultType,
                                     int locals[MCCL_TOPO_MAX_NODES], int* localCount, int* pathType) {
  int minType = PATH_DIS;
  float maxBw = 0;
  int count = 0;
  struct mcclTopoLinkList* paths = system->nodes[type].nodes[index].paths[resultType];
  if (paths == NULL) { *localCount = 0; return mcclSuccess; }
  for (int i=0; i<system->nodes[resultType].count; i++) {
    if (paths[i].bw > maxBw || (paths[i].bw == maxBw && paths[i].type < minType)) {
      maxBw = paths[i].bw;
      minType = paths[i].type;
      if (pathType) *pathType = minType;
      count = 0;
    }
    if (paths[i].bw == maxBw && paths[i].type == minType) {
      if (count == MCCL_TOPO_MAX_NODES) {
        WARN("Error : ran out of room to store found nodes in mcclTopoGetLocal."
             " Filled %d of type %d, starting from index %d of type %d.",
             MCCL_TOPO_MAX_NODES, resultType, index, type);
        return mcclInternalError;
      }
      locals[count++] = i;
    }
  }
  *localCount = count;
  return mcclSuccess;
}

mcclResult_t getLocalNetCountByBw(struct mcclTopoSystem* system, int gpu, int *count) {
  int localNetCount = 0, netCountByBw = 0;
  int localNets[MCCL_TOPO_MAX_NODES];
  float totalNetBw = 0, gpuBw = 0;

  for (int l=0; l<system->nodes[GPU].nodes[gpu].nlinks; l++) {
    //assuming BW to CPU reflects the GPU bandwidth via P2P or C2C
    //caveat, this could be wrong if there is a PCIe switch,
    //and a narrower link to the CPU
    if (system->nodes[GPU].nodes[gpu].links[l].remNode->type == CPU) {
       gpuBw = system->nodes[GPU].nodes[gpu].links[l].bw;
    }
  }

  MCCLCHECK(mcclTopoGetLocal(system, GPU, gpu, NET, localNets, &localNetCount, NULL));
  for (int l=0; (l < localNetCount) && (totalNetBw < gpuBw); l++, netCountByBw++) {
     totalNetBw += system->nodes[GPU].nodes[gpu].paths[NET][localNets[l]].bw;
  }
  *count = netCountByBw;

  return mcclSuccess;
}

static int netDevsPolicyNum = -1;
static enum netDevsPolicy netDevsPolicy = NETDEVS_POLICY_UNDEF;
static void getNetDevsPolicyOnce() {
  const char* envStr = mcclGetEnv("MCCL_NETDEVS_POLICY");
  if (envStr) {
    if (strcasecmp(envStr, "AUTO") == 0) {
      netDevsPolicy = NETDEVS_POLICY_AUTO;
    } else if (strcasecmp(envStr, "ALL") == 0) {
      netDevsPolicy = NETDEVS_POLICY_ALL;
    } else if (strncasecmp(envStr, "MAX:", strlen("MAX:")) == 0) {
      int envNum = atoi(envStr + strlen("MAX:"));
      if (envNum > 0) {
        netDevsPolicy = NETDEVS_POLICY_MAX;
        netDevsPolicyNum = envNum;
      }
    }
    if (netDevsPolicy == NETDEVS_POLICY_UNDEF)
      INFO(MCCL_ENV, "Unable to recognize MCCL_NETDEVS_POLICY=%s, using MCCL_NETDEVS_POLICY_AUTO instead.", envStr);
    else
      INFO(MCCL_ENV, "MCCL_NETDEVS_POLICY set by environment to %s", envStr);
  }
  if (netDevsPolicy == NETDEVS_POLICY_UNDEF) netDevsPolicy = NETDEVS_POLICY_AUTO;
}

mcclResult_t mcclTopoGetNetDevsPolicy(enum netDevsPolicy* policy, int* policyNum) {
  static pthread_once_t onceNetDevsPolicy = PTHREAD_ONCE_INIT;
  pthread_once(&onceNetDevsPolicy, getNetDevsPolicyOnce);
  if (netDevsPolicy == NETDEVS_POLICY_MAX && netDevsPolicyNum <= 0) {
    WARN("Invalid number of network devices = %d for policy MAX", netDevsPolicyNum);
    return mcclInternalError;
  }
  if (policy) *policy = netDevsPolicy;
  if (policyNum && netDevsPolicyNum >= 0) *policyNum = netDevsPolicyNum;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetLocalNet(struct mcclTopoSystem* system, int rank, int channelId, int64_t* id, int* dev) {
  int gpu;
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &gpu, /*showWarn=*/true));

  int localNets[MCCL_TOPO_MAX_NODES];
  int localNetCount;
  MCCLCHECK(mcclTopoGetLocal(system, GPU, gpu, NET, localNets, &localNetCount, NULL));
  if (localNetCount==0) {
    WARN("Could not find any local path from gpu %d to net.", gpu);
    return mcclInternalError;
  }

  int netsPerGpu = 0;
  int policyCount = 0;
  enum netDevsPolicy policy;
  MCCLCHECK(mcclTopoGetNetDevsPolicy(&policy, &policyCount));
  if (policy == NETDEVS_POLICY_AUTO) {
    int localGpus[MCCL_TOPO_MAX_NODES];
    int localGpuCount;
    MCCLCHECK(mcclTopoGetLocal(system, NET, localNets[0], GPU, localGpus, &localGpuCount, NULL));
    netsPerGpu = DIVUP(localNetCount, localGpuCount);
  } else if (policy == NETDEVS_POLICY_ALL) {
    netsPerGpu = localNetCount;
  } else if (policy == NETDEVS_POLICY_MAX) {
    netsPerGpu = std::min(policyCount, localNetCount);
  } else {
    WARN("Unknown netDevs policy");
    return mcclInternalError;
  }

  int net = system->nodes[GPU].nodes[gpu].gpu.dev;
  if (isPow2(localNetCount)) net = mirrorBits(net, localNetCount);
  net += channelId%(netsPerGpu);
  if (id) *id = system->nodes[NET].nodes[localNets[net%localNetCount]].id;
  if (dev) *dev = system->nodes[NET].nodes[localNets[net%localNetCount]].net.dev;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetLocalNets(struct mcclTopoSystem* system, int rank, int64_t* localNets, int* localNetCount) {
  int gpu;
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &gpu, /*showWarn=*/true));
  int localNetIndexes[MCCL_TOPO_MAX_NODES];
  MCCLCHECK(mcclTopoGetLocal(system, GPU, gpu, NET, localNetIndexes, localNetCount, NULL));

  if (*localNetCount == 0) {
    WARN("Could not find any local path from gpu %d to net.", gpu);
    return mcclInternalError;
  }
  // Convert index to ids
  for (int n=0; n<*localNetCount; n++) localNets[n] = system->nodes[NET].nodes[localNetIndexes[n]].id;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetLocalGinDev(struct mcclTopoSystem* system, int rank, int channelId, int* dev) {
  int gpu;
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &gpu, /*showWarn=*/true));

  int localGins[MCCL_TOPO_MAX_NODES];
  int localGinCount = 0;
  MCCLCHECK(mcclTopoGetLocal(system, GPU, gpu, GIN, localGins, &localGinCount, NULL));
  if (localGinCount == 0) {
    WARN("Could not find any local path from gpu %d to GIN device.", gpu);
    return mcclInternalError;
  }

  // Keep GIN selection independent from NET virtual-device ordering. The
  // channel number only rotates over equally local devices in the GIN plugin
  // namespace.
  int gin = system->nodes[GPU].nodes[gpu].gpu.dev;
  if (isPow2(localGinCount)) gin = mirrorBits(gin, localGinCount);
  gin += channelId;
  *dev = system->nodes[GIN].nodes[localGins[gin % localGinCount]].net.dev;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetLocalGinDevs(struct mcclComm* comm, int* localGinDevs, int* localGinCount) {
  *localGinCount = 0;
  for (int c=0; c<MCCL_TOPO_MAX_NODES; c++) {
    MCCLCHECK(mcclTopoGetLocalGinDev(comm->topo, comm->rank, c, localGinDevs+c));
    if (c > 0 && localGinDevs[c] == localGinDevs[0]) {
      *localGinCount = c;
      break;
    }
  }
  if (*localGinCount == 0) *localGinCount = MCCL_TOPO_MAX_NODES;

  for (int c=0; c<*localGinCount; c++) {
    INFO(MCCL_GRAPH, "TOPO/GIN : rank %d local device %d pluginDev=%d",
         comm->rank, c, localGinDevs[c]);
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoGetLocalGpu(struct mcclTopoSystem* system, int64_t netId, int* gpuIndex) {
  mcclResult_t ret = mcclSuccess;
  int netIndex;
  MCCLCHECK(mcclTopoIdToIndex(system, NET, netId, &netIndex));

  int localGpus[MCCL_TOPO_MAX_NODES];
  int localGpuCount;
  MCCLCHECK(mcclTopoGetLocal(system, NET, netIndex, GPU, localGpus, &localGpuCount, NULL));

  int foundGpu = -1;
  for (int c=0; c<MAXCHANNELS; c++) {
    for (int lg=0; lg<localGpuCount; lg++) {
      int g = localGpus[lg];
      struct mcclTopoNode* gpu = system->nodes[GPU].nodes+g;
      int64_t id;
      MCCLCHECK(mcclTopoGetLocalNet(system, gpu->gpu.rank, c, &id, NULL));
      if (netId == id) {
        foundGpu = g;
        goto exit;
      }
    }
  }
exit:
  *gpuIndex = foundGpu;
  return ret;
}

/****************************/
/* External query functions */
/****************************/

mcclResult_t mcclTopoCpuType(struct mcclTopoSystem* system, int* arch, int* vendor, int* model) {
  *arch = system->nodes[CPU].nodes[0].cpu.arch;
  *vendor = system->nodes[CPU].nodes[0].cpu.vendor;
  *model = system->nodes[CPU].nodes[0].cpu.model;
  return mcclSuccess;
}

MCCL_PARAM(IgnoreCpuAffinity, "IGNORE_CPU_AFFINITY", 0);

mcclResult_t mcclTopoGetCpuAffinity(struct mcclTopoSystem* system, int rank, cpu_set_t* affinity) {
  struct mcclTopoNode* cpu = NULL, *gpu = NULL;
  int gpuIndex, cpuIndex;
  MCCLCHECK(mcclTopoRankToIndex(system, rank, &gpuIndex, /*showWarn=*/true));
  MCCLCHECK(mcclGetLocalCpu(system, gpuIndex, &cpuIndex));
  gpu = system->nodes[GPU].nodes+gpuIndex;
  cpu = system->nodes[CPU].nodes+cpuIndex;

  // Query the CPU affinity set we were provided
  cpu_set_t mask;
  SYSCHECK(sched_getaffinity(0, sizeof(cpu_set_t), &mask), "sched_getaffinity");

  // Get the affinity of the CPU close to our GPU.
  cpu_set_t cpuMask = cpu->cpu.affinity;

  // Get the final affinity
  cpu_set_t finalMask;
  if (mcclParamIgnoreCpuAffinity())
    // Ignore the CPU affinity set and use the GPU one instead
    finalMask = cpuMask;
  else
    // Use a subset of the GPU affinity set
    CPU_AND(&finalMask, &mask, &cpuMask);

  memcpy(affinity, &finalMask, sizeof(cpu_set_t));

  // display the final affinity
  char msg[1024] = "";
  snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), "Affinity for GPU %d is ", gpu->gpu.dev);
  if (CPU_COUNT(&finalMask)) {
    (void)mcclCpusetToRangeStr(&finalMask, msg + strlen(msg), sizeof(msg) - strlen(msg));
  } else {
    snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), "empty, ignoring");
  }
  snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), ". (GPU affinity = ");
  (void)mcclCpusetToRangeStr(&cpuMask, msg + strlen(msg), sizeof(msg) - strlen(msg));
  if (!mcclParamIgnoreCpuAffinity()) {
    snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), " ; CPU affinity = ");
    (void)mcclCpusetToRangeStr(&mask, msg + strlen(msg), sizeof(msg) - strlen(msg));
  }
  snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), ").");
  INFO(MCCL_INIT, "%s: %s", __func__, msg);
  return mcclSuccess;
}

mcclResult_t mcclTopoGetGpuCount(struct mcclTopoSystem* system, int* count) {
  *count = system->nodes[GPU].count;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetNetCount(struct mcclTopoSystem* system, int* count) {
  *count = system->nodes[NET].count;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetNvsCount(struct mcclTopoSystem* system, int* count) {
  *count = system->nodes[NVS].count;
  return mcclSuccess;
}

mcclResult_t mcclTopoGetCompCap(struct mcclTopoSystem* system, int* ccMin, int* ccMax) {
  if (system->nodes[GPU].count == 0) return mcclInternalError;
  int min, max;
  min = max = system->nodes[GPU].nodes[0].gpu.musaCompCap;
  for (int g=1; g<system->nodes[GPU].count; g++) {
    min = std::min(min, system->nodes[GPU].nodes[g].gpu.musaCompCap);
    max = std::max(max, system->nodes[GPU].nodes[g].gpu.musaCompCap);
  }
  if (ccMin) *ccMin = min;
  if (ccMax) *ccMax = max;
  return mcclSuccess;
}
