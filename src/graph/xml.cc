/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <ctype.h>
#include <float.h>
#include "core.h"
#include "mtmlwrap.h"
#include "xml.h"
#if defined(__x86_64__)
#include <cpuid.h>
#endif

// Arbitrarily large number for constructing virtual topology string
#define MCCL_MAX_XML_DEPTH 1024

// MTLink slot count per MUSA compute capability (major*10+minor).
// Exact-match lookup; unknown architectures get 0 (detection disabled)
// with a WARN so they get registered here. Table order is irrelevant: to
// support a future SM arch, just add a row anywhere.
struct MtLinkSlotsEntry {
  int smArch;
  int maxMtLinks;
};
static const struct MtLinkSlotsEntry mtLinkSlotsTable[] = {
  { 31, 14 },
  { 32, 24 },  // S6000 (MT3 link)
};

static int mcclTopoMaxMtLinks(int sm) {
  for (unsigned i = 0; i < sizeof(mtLinkSlotsTable)/sizeof(mtLinkSlotsTable[0]); ++i) {
    if (sm == mtLinkSlotsTable[i].smArch) return mtLinkSlotsTable[i].maxMtLinks;
  }
  WARN("Unknown MUSA compute capability %d for MTLink detection; add it to mtLinkSlotsTable", sm);
  return 0;
}

/*******************/
/* XML File Parser */
/*******************/

mcclResult_t xmlGetChar(FILE* file, char* c) {
  if (fread(c, 1, 1, file) == 0) {
    WARN("XML Parse : Unexpected EOF");
    return mcclInternalError;
  }
  return mcclSuccess;
}

mcclResult_t xmlGetValue(FILE* file, char* value, char* last) {
  char c;
  MCCLCHECK(xmlGetChar(file, &c));
  if (c != '"' && c != '\'') {
#if INT_OK
    int o = 0;
    do {
      value[o] = c;
      if (o == MAX_STR_LEN-1) {
        value[o] = '\0';
        WARN("Error : value %s too long (max %d)", value, MAX_STR_LEN);
        return mcclInternalError;
      }
      o++;
      MCCLCHECK(xmlGetChar(file, &c));
    } while (c >= '0' && c <= '9');
    value[o] = '\0';
    *last = c;
    return mcclSuccess;
#else
    WARN("XML Parse : Expected (double) quote.");
    return mcclInternalError;
#endif
  }
  int o = 0;
  char quote = c;  // Remember which quote type we started with
  do {
    MCCLCHECK(xmlGetChar(file, &c));
    value[o] = c;
    if (o == MAX_STR_LEN-1) {
      value[o] = '\0';
      WARN("Error : value %s too long (max %d)", value, MAX_STR_LEN);
      return mcclInternalError;
    }
    o++;
  } while (c != quote);
  value[o-1] = '\0';
  MCCLCHECK(xmlGetChar(file, last));
  return mcclSuccess;
}

mcclResult_t xmlGetToken(FILE* file, char* name, char* value, char* last) {
  char c;
  char* ptr = name;
  int o = 0;
  do {
    MCCLCHECK(xmlGetChar(file, &c));
    if (c == '=') {
      ptr[o] = '\0';
      if (value == NULL) {
        WARN("XML Parse : Unexpected value with name %s", ptr);
        return mcclInternalError;
      }
      return xmlGetValue(file, value, last);
    }
    ptr[o] = c;
    if (o == MAX_STR_LEN-1) {
      ptr[o] = '\0';
      WARN("Error : name %s too long (max %d)", ptr, MAX_STR_LEN);
      return mcclInternalError;
    }
    o++;
  } while (c != ' ' && c != '>' && c != '/' && c != '\n' && c != '\r');
  ptr[o-1] = '\0';
  *last = c;
  return mcclSuccess;
}

// Shift the 3-chars string by one char and append c at the end
#define SHIFT_APPEND(s, c) do { s[0]=s[1]; s[1]=s[2]; s[2]=c; } while(0)
mcclResult_t xmlSkipComment(FILE* file, char* start, char next) {
  // Start from something neutral with \0 at the end.
  char end[4] = "...";

  // Inject all trailing chars from previous reads. We don't need
  // to check for --> here because there cannot be a > in the name.
  for (int i=0; i<strlen(start); i++) SHIFT_APPEND(end, start[i]);
  SHIFT_APPEND(end, next);

  // Stop when we find "-->"
  while (strcmp(end, "-->") != 0) {
    int c;
    if (fread(&c, 1, 1, file) != 1) {
      WARN("XML Parse error : unterminated comment");
      return mcclInternalError;
    }
    SHIFT_APPEND(end, c);
  }
  return mcclSuccess;
}

mcclResult_t xmlGetNode(FILE* file, struct mcclXmlNode* node) {
  node->type = NODE_TYPE_NONE;
  char c = ' ';
  while (c == ' ' || c == '\n' || c == '\r') {
    if (fread(&c, 1, 1, file) == 0) return mcclSuccess;
  }
  if (c != '<') {
    WARN("XML Parse error : expecting '<', got '%c'", c);
    return mcclInternalError;
  }
  // Read XML element name
  MCCLCHECK(xmlGetToken(file, node->name, NULL, &c));

  // Check for comments
  if (strncmp(node->name, "!--", 3) == 0) {
    MCCLCHECK(xmlSkipComment(file, node->name+3, c));
    return xmlGetNode(file, node);
  }

  // Check for closing tag
  if (node->name[0] == '\0' && c == '/') {
    node->type = NODE_TYPE_CLOSE;
    // Re-read the name, we got '/' in the first call
    MCCLCHECK(xmlGetToken(file, node->name, NULL, &c));
    if (c != '>') {
      WARN("XML Parse error : unexpected trailing %c in closing tag %s", c, node->name);
      return mcclInternalError;
    }
    return mcclSuccess;
  }

  node->type = NODE_TYPE_OPEN;

  // Get Attributes
  int a = 0;
  while (c == ' ') {
    MCCLCHECK(xmlGetToken(file, node->attrs[a].key, node->attrs[a].value, &c));
    if (a == MAX_ATTR_COUNT) {
      INFO(MCCL_GRAPH, "XML Parse : Ignoring extra attributes (max %d)", MAX_ATTR_COUNT);
      // Actually we need to still consume the extra attributes so we have an extra one.
    } else a++;
  }
  node->nAttrs = a;
  if (c == '/') {
    node->type = NODE_TYPE_SINGLE;
    char str[MAX_STR_LEN];
    MCCLCHECK(xmlGetToken(file, str, NULL, &c));
  }
  if (c != '>') {
    WARN("XML Parse : expected >, got '%c'", c);
    return mcclInternalError;
  }
  return mcclSuccess;
}

typedef mcclResult_t (*xmlHandlerFunc_t)(FILE*, struct mcclXml*, struct mcclXmlNode*);

struct xmlHandler {
  const char * name;
  xmlHandlerFunc_t func;
};

mcclResult_t xmlLoadSub(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head, struct xmlHandler handlers[], int nHandlers) {
  if (head && head->type == NODE_TYPE_SINGLE) return mcclSuccess;
  while (1) {
    if (xml->maxIndex == xml->maxNodes) {
      WARN("Error : XML parser is limited to %d nodes", xml->maxNodes);
      return mcclInternalError;
    }
    struct mcclXmlNode* node = xml->nodes+xml->maxIndex;
    memset(node, 0, sizeof(struct mcclXmlNode));
    MCCLCHECK(xmlGetNode(file, node));
    if (node->type == NODE_TYPE_NONE) {
      if (head) {
        WARN("XML Parse : unterminated %s", head->name);
        return mcclInternalError;
      } else {
        // All done
        return mcclSuccess;
      }
    }
    if (head && node->type == NODE_TYPE_CLOSE) {
      if (strcmp(node->name, head->name) != 0) {
        WARN("XML Mismatch : %s / %s", head->name, node->name);
        return mcclInternalError;
      }
      return mcclSuccess;
    }
    int found = 0;
    for (int h=0; h<nHandlers; h++) {
      if (strcmp(node->name, handlers[h].name) == 0) {
        if (head) {
          if (head->nSubs == MAX_SUBS) {
            WARN("Error : XML parser is limited to %d subnodes", MAX_SUBS);
            return mcclInternalError;
          }
          head->subs[head->nSubs++] = node;
        }
        node->parent = head;
        node->nSubs = 0;
        xml->maxIndex++;
        MCCLCHECK(handlers[h].func(file, xml, node));
        found = 1;
        break;
      }
    }
    if (!found) {
      if (nHandlers) INFO(MCCL_GRAPH, "Ignoring element %s", node->name);
      MCCLCHECK(xmlLoadSub(file, xml, node, NULL, 0));
    }
  }
}

/**************/
/* XML Writer */
/**************/

// exp == 1 -- serialize; exp == 0 -- deserialize
mcclResult_t mcclTopoConvertXml(struct mcclXml* xml, uintptr_t base, int exp) {
  for (int n = 0; n < xml->maxIndex; n++) {
    struct mcclXmlNode *node = &xml->nodes[n];

    // For "parent", we shift the base by 1 so that we can distinguish actual
    // NULL pointers from pointers pointing to the first node.
    if (node->parent)
      node->parent = (struct mcclXmlNode *) (exp ? ((uintptr_t)node->parent - base + 1) : (base - 1 + (uintptr_t)node->parent));

    for (int s = 0; s < node->nSubs; s++) {
      node->subs[s] = (struct mcclXmlNode *) (exp ? ((uintptr_t)node->subs[s] - base) : (base + (uintptr_t)node->subs[s]));
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoDumpXmlRec(int indent, FILE* file, struct mcclXmlNode* node) {
  for (int i=0; i<indent; i++) fprintf(file, " ");
  fprintf(file, "<%s", node->name);

  for (int a=0; a<node->nAttrs; a++) {
    fprintf(file, " %s=\"%s\"", node->attrs[a].key, node->attrs[a].value);
  }
  if (node->nSubs == 0) {
    fprintf(file, "/>\n");
  } else {
    fprintf(file, ">\n");
    for (int s=0; s<node->nSubs; s++) {
      MCCLCHECK(mcclTopoDumpXmlRec(indent+2, file, node->subs[s]));
    }
    for (int i=0; i<indent; i++) fprintf(file, " ");
    fprintf(file, "</%s>\n", node->name);
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoDumpXmlToFile(const char* xmlTopoFile, struct mcclXml* xml) {
  FILE* file = fopen(xmlTopoFile, "w");
  if (file == NULL) {
    INFO(MCCL_GRAPH|MCCL_ENV, "Unable to open %s, not dumping topology.", xmlTopoFile);
    return mcclSuccess;
  }
  MCCLCHECK(mcclTopoDumpXmlRec(0, file, xml->nodes));
  fclose(file);
  return mcclSuccess;
}

static mcclResult_t xmlTopoFuseXmlRecursive(struct mcclXml* dst, struct mcclXmlNode* dstParent, struct mcclXmlNode* srcParent) {
  for (int i = 0; i < srcParent->nSubs; i++) {
    struct mcclXmlNode* srcNode = srcParent->subs[i];
    struct mcclXmlNode* dstNode;
    MCCLCHECK(xmlFindNode(dstParent, srcNode, &dstNode));
    if (dstNode == NULL) {
      MCCLCHECK(xmlAddTree(dst, dstParent, srcNode));
    } else {
      MCCLCHECK(xmlTopoFuseXmlRecursive(dst, dstNode, srcNode));
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoFuseXml(struct mcclXml* dst, struct mcclXml* src) {
  struct mcclXmlNode* topNodeDst;
  MCCLCHECK(xmlFindTag(dst, "system", &topNodeDst));

  if (topNodeDst == NULL) {
    xmlAddTree(dst, NULL, src->nodes);
    return mcclSuccess;
  }

  struct mcclXmlNode* topNodeSrc;
  MCCLCHECK(xmlFindTag(src, "system", &topNodeSrc));

  MCCLCHECK(xmlTopoFuseXmlRecursive(dst, topNodeDst, topNodeSrc));

  return mcclSuccess;
}


/****************************************/
/* Parser rules for our specific format */
/****************************************/

mcclResult_t mcclTopoXmlLoadMtlink(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  MCCLCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadPciLink(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  MCCLCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadC2c(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  MCCLCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return mcclSuccess;
}
mcclResult_t mcclTopoXmlLoadGpu(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  struct xmlHandler handlers[] = { { "mtlink", mcclTopoXmlLoadMtlink }, { "c2c", mcclTopoXmlLoadC2c } };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 2));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadNet(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  MCCLCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadNic(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  struct xmlHandler handlers[] = {
    { "net", mcclTopoXmlLoadNet },
    { "gin", mcclTopoXmlLoadNet }
  };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 2));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadPci(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  struct xmlHandler handlers[] = { { "pci", mcclTopoXmlLoadPci }, { "gpu", mcclTopoXmlLoadGpu }, { "nic", mcclTopoXmlLoadNic}, { "pcilink", mcclTopoXmlLoadPciLink} };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 4));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadCpu(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  struct xmlHandler handlers[] = { { "pci", mcclTopoXmlLoadPci }, { "nic", mcclTopoXmlLoadNic } };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 2));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlLoadSystem(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  int version;
  MCCLCHECK(xmlGetAttrInt(head, "version", &version));
  if (version != MCCL_TOPO_XML_VERSION) {
    WARN("XML Topology has wrong version %d, %d needed", version, MCCL_TOPO_XML_VERSION);
    return mcclInvalidUsage;
  }
  const char* name;
  MCCLCHECK(xmlGetAttr(head, "name", &name));
  if (name != NULL) INFO(MCCL_GRAPH, "Loading topology %s", name);
  else INFO(MCCL_GRAPH, "Loading unnamed topology");

  struct xmlHandler handlers[] = { { "cpu", mcclTopoXmlLoadCpu } };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 1));
  return mcclSuccess;
}

mcclResult_t mcclTopoGetXmlFromFile(const char* xmlTopoFile, struct mcclXml* xml, int warn) {
  FILE* file = fopen(xmlTopoFile, "r");
  if (file == NULL) {
    if (warn) {
      INFO(MCCL_GRAPH|MCCL_ENV, "Could not open XML topology file %s : %s", xmlTopoFile, strerror(errno));
    }
    return mcclSuccess;
  }
  INFO(MCCL_GRAPH, "Loading topology file %s", xmlTopoFile);
  struct xmlHandler handlers[] = { { "system", mcclTopoXmlLoadSystem } };
  xml->maxIndex = 0;
  MCCLCHECK(xmlLoadSub(file, xml, NULL, handlers, 1));
  fclose(file);
  return mcclSuccess;
}

/**********************/
/* XML creation       */
/* from autodetection */
/**********************/

#define BUSID_SIZE (sizeof("0000:00:00.0"))
#define BUSID_REDUCED_SIZE (sizeof("0000:00"))
static void memcpylower(char* dst, const char* src, const size_t size) {
  for (int i=0; i<size; i++) dst[i] = tolower(src[i]);
}
static mcclResult_t getPciPath(const char* busId, char** path) {
  char busPath[] = "/sys/class/pci_bus/0000:00/../../0000:00:00.0";
  memcpylower(busPath+sizeof("/sys/class/pci_bus/")-1, busId, BUSID_REDUCED_SIZE-1);
  memcpylower(busPath+sizeof("/sys/class/pci_bus/0000:00/../../")-1, busId, BUSID_SIZE-1);
  *path = realpath(busPath, NULL);
  if (*path == NULL) {
    WARN("Could not find real path of %s, busId:%s", busPath, busId);
    return mcclSystemError;
  }
  return mcclSuccess;
}

#include <dirent.h>
static mcclResult_t getBcmLinks(const char* busId, int* nlinks, char** peers) {
  *nlinks = 0;
  *peers = NULL;
  char dirPath[] = "/sys/kernel/pci_switch_link/virtual_switch_links/0000:00:00.0";
  memcpylower(dirPath+sizeof("/sys/kernel/pci_switch_link/virtual_switch_links/")-1, busId, BUSID_SIZE-1);
  DIR *dir = opendir(dirPath);
  if (dir) {
    struct dirent* file;
    while ((file = readdir(dir)) != NULL) {
      if (strlen(file->d_name) != BUSID_SIZE-1) continue;
      char* path;
      if (getPciPath(file->d_name, &path) == mcclSystemError) continue;
      free(path);
      MCCLCHECK(mcclRealloc(peers, (*nlinks)*BUSID_SIZE, ((*nlinks)+1)*BUSID_SIZE));
      memcpy((*peers)+BUSID_SIZE*(*nlinks)++, file->d_name, BUSID_SIZE);
    }
    closedir(dir);
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoGetStrFromSys(const char* path, const char* fileName, char* strValue) {
  char filePath[PATH_MAX];
  snprintf(filePath, sizeof(filePath), "%s/%s", path, fileName);
  int offset = 0;
  FILE* file;
  if ((file = fopen(filePath, "r")) != NULL) {
    while (feof(file) == 0 && ferror(file) == 0 && offset < MAX_STR_LEN) {
      int len = fread(strValue+offset, 1, MAX_STR_LEN-offset, file);
      offset += len;
    }
    fclose(file);
  }
  if (offset == 0) {
    strValue[0] = '\0';
    INFO(MCCL_GRAPH, "Topology detection : could not read %s, ignoring", filePath);
  } else {
    strValue[offset-1] = '\0';
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoSetAttrFromSys(struct mcclXmlNode* pciNode, const char* path, const char* fileName, const char* attrName) {
  char strValue[MAX_STR_LEN];
  MCCLCHECK(mcclTopoGetStrFromSys(path, fileName, strValue));
  if (strValue[0] != '\0') { MCCLCHECK(xmlSetAttr(pciNode, attrName, strValue)); }
  TRACE(MCCL_GRAPH, "Read from sys %s/%s -> %s=%s", path, fileName, attrName, strValue);
  return mcclSuccess;
}

mcclResult_t mcclTopoGetXmlFromCpu(struct mcclXmlNode* cpuNode, struct mcclXml* xml) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(cpuNode, "affinity", &index));
  if (index == -1) {
    const char* numaId;
    MCCLCHECK(xmlGetAttr(cpuNode, "numaid", &numaId));
    if (numaId == NULL) {
      WARN("GetXmlFromCpu : could not find CPU numa ID.");
      return mcclInternalError;
    }
    // Set affinity
    char cpumaskPath[] = "/sys/devices/system/node/node000000";
    snprintf(cpumaskPath, sizeof(cpumaskPath), "/sys/devices/system/node/node%s", numaId);
    MCCLCHECK(mcclTopoSetAttrFromSys(cpuNode, cpumaskPath, "cpumap", "affinity"));
  }

  MCCLCHECK(xmlGetAttrIndex(cpuNode, "arch", &index));
  if (index == -1) {
    // Fill CPU type / vendor / model
#if defined(__PPC__)
    MCCLCHECK(xmlSetAttr(cpuNode, "arch", "ppc64"));
#elif defined(__aarch64__)
    MCCLCHECK(xmlSetAttr(cpuNode, "arch", "arm64"));
#elif defined(__x86_64__)
    MCCLCHECK(xmlSetAttr(cpuNode, "arch", "x86_64"));
#endif
  }

#if defined(__x86_64__)
  MCCLCHECK(xmlGetAttrIndex(cpuNode, "vendor", &index));
  if (index == -1) {
    union {
      struct {
        // CPUID 0 String register order
        uint32_t ebx;
        uint32_t edx;
        uint32_t ecx;
      };
      char vendor[12];
    } cpuid0;

    unsigned unused;
    __cpuid(0, unused, cpuid0.ebx, cpuid0.ecx, cpuid0.edx);
    char vendor[13];
    strncpy(vendor, cpuid0.vendor, 12);
    vendor[12] = '\0';
    MCCLCHECK(xmlSetAttr(cpuNode, "vendor", vendor));
  }

  MCCLCHECK(xmlGetAttrIndex(cpuNode, "familyid", &index));
  if (index == -1) {
    union {
      struct {
        unsigned steppingId:4;
        unsigned modelId:4;
        unsigned familyId:4;
        unsigned processorType:2;
        unsigned resv0:2;
        unsigned extModelId:4;
        unsigned extFamilyId:8;
        unsigned resv1:4;
      };
      uint32_t val;
    } cpuid1;
    unsigned unused;
    __cpuid(1, cpuid1.val, unused, unused, unused);
    int familyId = cpuid1.familyId + (cpuid1.extFamilyId << 4);
    int modelId = cpuid1.modelId + (cpuid1.extModelId << 4);
    MCCLCHECK(xmlSetAttrInt(cpuNode, "familyid", familyId));
    MCCLCHECK(xmlSetAttrInt(cpuNode, "modelid", modelId));
  }
#endif
  return mcclSuccess;
}

mcclResult_t mcclTopoGetPciNode(struct mcclXml* xml, const char* busId, struct mcclXmlNode** pciNode) {
  MCCLCHECK(xmlFindTagKv(xml, "pci", pciNode, "busid", busId));
  if (*pciNode == NULL) {
    MCCLCHECK(xmlAddNode(xml, NULL, "pci", pciNode));
    MCCLCHECK(xmlSetAttr(*pciNode, "busid", busId));
  }
  return mcclSuccess;
}

// Check whether a string is in BDF format or not.
// BDF (Bus-Device-Function) is "BBBB:BB:DD.F" where B, D and F are hex digits.
// There can be trailing chars.
int isHex(char c) { return ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')); }
int checkBDFFormat(char* bdf) {
  if (strlen(bdf) != 12) return 0;
  if ((bdf[4] != ':') || (bdf[7] != ':') || (bdf[10] != '.')) return 0;
  if ((isHex(bdf[0]) == 0) || (isHex(bdf[1]) == 0) || (isHex(bdf[2]) == 0) || (isHex(bdf[3]) == 0) ||
      (isHex(bdf[5]) == 0) || (isHex(bdf[6]) == 0) || (isHex(bdf[8]) == 0) || (isHex(bdf[9]) == 0) ||
      (isHex(bdf[11]) == 0)) return 0;
  return 1;
}

mcclResult_t mcclTopoGetXmlFromSys(struct mcclXmlNode* pciNode, struct mcclXml* xml) {
  // Fill info, then parent
  const char* busId;
  MCCLCHECK(xmlGetAttr(pciNode, "busid", &busId));
  char* path = NULL;
  NOWARN(getPciPath(busId, &path), MCCL_GRAPH);

  if (path) {
    MCCLCHECK(mcclTopoSetAttrFromSys(pciNode, path, "class", "class"));
  }
  int index;
  MCCLCHECKNOWARN(xmlGetAttrIndex(pciNode, "vendor", &index), MCCL_GRAPH);
  if (index == -1) {
    if (path) NOWARN(mcclTopoSetAttrFromSys(pciNode, path, "vendor", "vendor"), MCCL_GRAPH);
  }
  MCCLCHECKNOWARN(xmlGetAttrIndex(pciNode, "device", &index), MCCL_GRAPH);
  if (index == -1) {
    if (path) NOWARN(mcclTopoSetAttrFromSys(pciNode, path, "device", "device"), MCCL_GRAPH);
  }
  MCCLCHECKNOWARN(xmlGetAttrIndex(pciNode, "subsystem_vendor", &index), MCCL_GRAPH);
  if (index == -1) {
    if (path) NOWARN(mcclTopoSetAttrFromSys(pciNode, path, "subsystem_vendor", "subsystem_vendor"), MCCL_GRAPH);
  }
  MCCLCHECKNOWARN(xmlGetAttrIndex(pciNode, "subsystem_device", &index), MCCL_GRAPH);
  if (index == -1) {
    if (path) NOWARN(mcclTopoSetAttrFromSys(pciNode, path, "subsystem_device", "subsystem_device"), MCCL_GRAPH);
  }
  MCCLCHECK(xmlGetAttrIndex(pciNode, "link_speed", &index));
  if (index == -1) {
    if (path) {
      char deviceSpeedStr[MAX_STR_LEN];
      float deviceSpeed = FLT_MAX;
      MCCLCHECK(mcclTopoGetStrFromSys(path, "max_link_speed", deviceSpeedStr));
      sscanf(deviceSpeedStr, "%f GT/s", &deviceSpeed);
      char portSpeedStr[MAX_STR_LEN];
      float portSpeed = FLT_MAX;
      MCCLCHECK(mcclTopoGetStrFromSys(path, "../max_link_speed", portSpeedStr));
      sscanf(portSpeedStr, "%f GT/s", &portSpeed);
      MCCLCHECK(xmlSetAttr(pciNode, "link_speed", portSpeed < deviceSpeed ? portSpeedStr : deviceSpeedStr));
    } else {
      MCCLCHECK(xmlSetAttr(pciNode, "link_speed", ""));
    }
  }
  MCCLCHECK(xmlGetAttrIndex(pciNode, "link_width", &index));
  if (index == -1) {
    if (path) {
      char strValue[MAX_STR_LEN];
      MCCLCHECK(mcclTopoGetStrFromSys(path, "max_link_width", strValue));
      int deviceWidth = strtol(strValue, NULL, 0);
      MCCLCHECK(mcclTopoGetStrFromSys(path, "../max_link_width", strValue));
      int portWidth = strtol(strValue, NULL, 0);
      MCCLCHECK(xmlSetAttrInt(pciNode, "link_width", std::min(deviceWidth,portWidth)));
    } else {
      MCCLCHECK(xmlSetAttr(pciNode, "link_width", ""));
    }
  }

  const char* vendor;
  MCCLCHECK(xmlGetAttr(pciNode, "vendor", &vendor));
  if (vendor != NULL && strcmp(vendor, "0x1000") == 0) { // BCM switch, look for P2P connections
    int nlinks;
    char* peers = NULL;
    MCCLCHECK(getBcmLinks(busId, &nlinks, &peers));
    for (int l=0; l<nlinks; l++) {
      char* target = peers+l*BUSID_SIZE;
      struct mcclXmlNode* linkNode;
      MCCLCHECK(xmlGetSubKv(pciNode, "pcilink", &linkNode, "target", target));
      if (linkNode == NULL) {
        MCCLCHECK(xmlAddNode(xml, pciNode, "pcilink", &linkNode));
        MCCLCHECK(xmlSetAttr(linkNode, "target", target));
      }
    }
    free(peers);
  }

  struct mcclXmlNode* parent = pciNode->parent;
  if (parent == NULL) {
    if (path) {
      // Save that for later in case next step is a CPU
      char numaIdStr[MAX_STR_LEN];
      MCCLCHECK(mcclTopoGetStrFromSys(path, "numa_node", numaIdStr));

      // Go up one level in the PCI tree. Rewind two "/" and follow the upper PCI
      // switch, or stop if we reach a CPU root complex.
      int slashCount = 0;
      int parentOffset;
      for (parentOffset = strlen(path)-1; parentOffset>0; parentOffset--) {
        if (path[parentOffset] == '/') {
          slashCount++;
          path[parentOffset] = '\0';
          int start = parentOffset - 1;
          while (start>0 && path[start] != '/') start--;
          // Check whether the parent path looks like "BBBB:BB:DD.F" or not.
          if (checkBDFFormat(path+start+1) == 0) {
            // This a CPU root complex. Create a CPU tag and stop there.
            struct mcclXmlNode* topNode;
            MCCLCHECK(xmlFindTag(xml, "system", &topNode));
            MCCLCHECK(xmlGetSubKv(topNode, "cpu", &parent, "numaid", numaIdStr));
            if (parent == NULL) {
              MCCLCHECK(xmlAddNode(xml, topNode, "cpu", &parent));
              MCCLCHECK(xmlSetAttrLong(parent, "host_hash", getHostHash()));
              MCCLCHECK(xmlSetAttr(parent, "numaid", numaIdStr));
            }
          } else if (slashCount == 2) {
            // Continue on the upper PCI switch
            for (int i = strlen(path)-1; i>0; i--) {
              if (path[i] == '/') {
                MCCLCHECK(xmlFindTagKv(xml, "pci", &parent, "busid", path+i+1));
                if (parent == NULL) {
                  MCCLCHECK(xmlAddNode(xml, NULL, "pci", &parent));
                  MCCLCHECK(xmlSetAttr(parent, "busid", path+i+1));
                }
                break;
              }
            }
          }
        }
        if (parent) break;
      }
    } else {
      // No information on /sys, attach GPU to unknown CPU
      MCCLCHECK(xmlFindTagKv(xml, "cpu", &parent, "numaid", "-1"));
      if (parent == NULL) {
        struct mcclXmlNode* topNode;
        MCCLCHECK(xmlFindTag(xml, "system", &topNode));
        MCCLCHECK(xmlAddNode(xml, topNode, "cpu", &parent));
        MCCLCHECK(xmlSetAttrLong(parent, "host_hash", getHostHash()));
        MCCLCHECK(xmlSetAttr(parent, "numaid", "-1"));
        MCCLCHECK(mcclTopoGetXmlFromCpu(parent, xml));
      }
    }
    pciNode->parent = parent;
    // Keep PCI sub devices ordered by PCI Bus ID (Issue #820)
    // Coverity complains about dereferenced parent being NULL
    // but this can never happen.
    // coverity[var_deref_op]
    int subIndex = parent->nSubs;
    const char* newBusId;
    MCCLCHECK(xmlGetAttrStr(pciNode, "busid", &newBusId));
    for (int s=0; s<parent->nSubs; s++) {
      const char* busId;
      MCCLCHECK(xmlGetAttr(parent->subs[s], "busid", &busId));
      if (busId != NULL && strcmp(newBusId, busId) < 0) { subIndex = s; break; }
    }
    if (parent->nSubs == MAX_SUBS) {
      WARN("Error : XML parser is limited to %d subnodes", MAX_SUBS);
      return mcclInternalError;
    }
    for (int s = parent->nSubs; s > subIndex; s--) parent->subs[s] = parent->subs[s-1];
    parent->subs[subIndex] = pciNode;
    parent->nSubs++;
  }
  if (strcmp(parent->name, "pci") == 0) {
    MCCLCHECK(mcclTopoGetXmlFromSys(parent, xml));
  } else if (strcmp(parent->name, "cpu") == 0) {
    MCCLCHECK(mcclTopoGetXmlFromCpu(parent, xml));
  }
  free(path);
  return mcclSuccess;
}

mcclResult_t mcclTopoGetXmlFromGpu(struct mcclXmlNode* pciNode, mtmlDevice_t mtmlDev, struct mcclXml* xml, struct mcclXmlNode** gpuNodeRet) {
  struct mcclXmlNode* gpuNode = NULL;
  MCCLCHECK(xmlGetSub(pciNode, "gpu", &gpuNode));
  if (gpuNode == NULL) MCCLCHECK(xmlAddNode(xml, pciNode, "gpu", &gpuNode));

  int index = -1;

  int dev = -1;
  MCCLCHECK(xmlGetAttrIndex(gpuNode, "dev", &index));
  if (index == -1) {
    MCCLCHECK(mcclMtmlDeviceGetIndex(mtmlDev, (unsigned int*)&dev));
    MCCLCHECK(xmlSetAttrInt(gpuNode, "dev", dev));
  }
  MCCLCHECK(xmlGetAttrInt(gpuNode, "dev", &dev));
  if (dev == -1) { *gpuNodeRet = NULL; return mcclSuccess; }

  MCCLCHECK(xmlGetAttrIndex(gpuNode, "sm", &index));
  if (index == -1) {
    int musaMajor, musaMinor;
    if (mtmlDev == NULL) {
      musaDeviceProp devProp;
      MUSACHECK(musaGetDeviceProperties(&devProp, dev));
      musaMajor = devProp.major; musaMinor = devProp.minor;
    } else {
      MCCLCHECK(mcclMtmlDeviceGetMusaComputeCapability(mtmlDev, &musaMajor, &musaMinor));
    }
    MCCLCHECK(xmlSetAttrInt(gpuNode, "sm", musaMajor*10+musaMinor));
  }
  int sm;
  MCCLCHECK(xmlGetAttrInt(gpuNode, "sm", &sm));

  struct mcclXmlNode* mtlNode = NULL;
  MCCLCHECK(xmlGetSub(gpuNode, "mtlink", &mtlNode));
  if (mtlNode == NULL) {
    // MTML MTLink detection
    int maxMtLinks = mcclTopoMaxMtLinks(sm);
    INFO(MCCL_GRAPH, "Scanning %d MTLink slots for MUSA compute capability %d", maxMtLinks, sm);

    if (maxMtLinks > 0 && mtmlDev == NULL) {
      INFO(MCCL_GRAPH, "No MTML device handle. Skipping mtlink detection.");
      maxMtLinks = 0;
    }

    for (int l=0; l<maxMtLinks; ++l) {
      // Check whether we can use this MTLink for P2P
      unsigned canP2P;
      if ((mcclMtmlDeviceGetMtLinkCapability(mtmlDev, l, MTML_MTLINK_CAP_P2P_SUPPORTED, &canP2P) != mcclSuccess) || !canP2P) continue;

      // Make sure the Mtlink is up. The previous call should have trained the link.
      mtmlEnableState_t isActive = MTML_FEATURE_DISABLED;
#if MUSART_VERSION >= 39380
      if (sm >= 90) {
        mtmlFieldValue_t fv;
        fv.fieldId = MTML_FI_DEV_MTLINK_GET_STATE;
        fv.scopeId = l;
        // fv.value will contain NV_FEATURE_ENABLED or NV_FEATURE_DISABLED
        if ((mcclMtmlDeviceGetFieldValues(mtmlDev, 1, &fv) == mcclSuccess) && (fv.mtmlReturn == MTML_SUCCESS))
          isActive = (mtmlEnableState_t) fv.value.uiVal;
      } else /* FALLTHRU to GetMtLinkState if before SM90 */
#endif
      {
        (void) mcclMtmlDeviceGetMtLinkState(mtmlDev, l, &isActive);
      }
      if (isActive != MTML_FEATURE_ENABLED) continue;

      // Try to figure out what's on the other side of the MTLink
      mtmlPciInfo_t remoteProc;
      if (mcclMtmlDeviceGetMtLinkRemotePciInfo(mtmlDev, l, &remoteProc) != mcclSuccess) continue;

      // Make a lower case copy of the bus ID for calling mcclDeviceType
      // PCI system path is in lower case
      char* p = remoteProc.busId;
      char lowerId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
      for (int c=0; c<MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE; c++) {
        lowerId[c] = tolower(p[c]);
        if (p[c] == 0) break;
      }
      INFO(MCCL_INIT, "MTLink %d target busId %s", l, lowerId);
      MCCLCHECK(xmlGetSubKv(gpuNode, "mtlink", &mtlNode, "target", lowerId));
      if (mtlNode == NULL) {
        MCCLCHECK(xmlAddNode(xml, gpuNode, "mtlink", &mtlNode));
        MCCLCHECK(xmlSetAttr(mtlNode, "target", lowerId));
        MCCLCHECK(xmlSetAttrInt(mtlNode, "count", 1));
      } else {
        int count;
        MCCLCHECK(xmlGetAttrInt(mtlNode, "count", &count));
        MCCLCHECK(xmlSetAttrInt(mtlNode, "count", count+1));
      }
    }
  }
#if MUSART_VERSION >= 39380
  struct mcclXmlNode* c2cNode = NULL;
  MCCLCHECK(xmlGetSub(gpuNode, "c2c", &c2cNode));
  if (c2cNode == NULL) {
      if (sm >= 90) {
        int c2cLinksCount = 0;
        mtmlFieldValue_t fv;
        fv.fieldId = MTML_FI_DEV_C2C_LINK_COUNT;
        if ((mcclMtmlDeviceGetFieldValues(mtmlDev, 1, &fv) == mcclSuccess) && (fv.mtmlReturn == MTML_SUCCESS)) {
          c2cLinksCount = fv.value.uiVal;
          int bw = 0;
	  int count = 0;
          for (int l=0; l<c2cLinksCount; l++) {
            mtmlFieldValue_t fvs[2];
            fvs[0].fieldId = MTML_FI_DEV_C2C_LINK_GET_STATUS;
            fvs[0].scopeId = l;
            fvs[1].fieldId = MTML_FI_DEV_C2C_LINK_GET_MAX_BW;
            fvs[1].scopeId = l;
            if ((mcclMtmlDeviceGetFieldValues(mtmlDev, 2, fvs) == mcclSuccess) &&
                (fvs[0].mtmlReturn == MTML_SUCCESS) &&
                (fvs[0].value.uiVal == 1) &&
                (fvs[1].mtmlReturn == MTML_SUCCESS)) {
              bw = fvs[1].value.uiVal;
	      count++;
            }
          }
          if (count > 0) {
            MCCLCHECK(xmlAddNode(xml, gpuNode, "c2c", &c2cNode));
            MCCLCHECK(xmlSetAttrInt(c2cNode, "bw", bw));
            MCCLCHECK(xmlSetAttrInt(c2cNode, "count", count));
          }
        }
      }
  }
#endif
  // Fill target classes
  for (int s=0; s<gpuNode->nSubs; s++) {
    struct mcclXmlNode* sub = gpuNode->subs[s];
    if (strcmp(sub->name, "mtlink") != 0) continue;
    int index;
    MCCLCHECK(xmlGetAttrIndex(sub, "tclass", &index));
    if (index == -1) {
      const char* busId;
      MCCLCHECK(xmlGetAttr(sub, "target", &busId));
      char* path;
      INFO(MCCL_INIT, "Filling MTLink target class for busId %s", busId);
      NOWARN(getPciPath(&busId[4], &path), MCCL_GRAPH);
      if (path == NULL || strcmp(busId, "fffffff:ffff:ff") == 0) {
        // Remote MTLink device is not visible inside this VM. Assume MTSwitch.
        MCCLCHECK(xmlSetAttr(sub, "tclass", "0x068000"));
      } else {
        MCCLCHECK(mcclTopoSetAttrFromSys(sub, path, "class", "tclass"));
        free(path);
      }
    }
  }
  *gpuNodeRet = gpuNode;
  return mcclSuccess;
}

mcclResult_t mcclTopoFillGpu(struct mcclXml* xml, const char* busId, struct mcclXmlNode** gpuNode) {
  struct mcclXmlNode* node;
  MCCLCHECK(mcclTopoGetPciNode(xml, busId, &node));
  MCCLCHECK(xmlSetAttrIfUnset(node, "class", "0x03"));
  MCCLCHECK(mcclTopoGetXmlFromSys(node, xml));
  mtmlDevice_t mtmlDev;
  MCCLCHECK(mcclMtmlDeviceGetHandleByPciBusId(busId, &mtmlDev));
  MCCLCHECK(mcclTopoGetXmlFromGpu(node, mtmlDev, xml, gpuNode));
  return mcclSuccess;
}

// Returns the subsystem name of a path, i.e. the end of the path
// where sysPath/subsystem points to.
mcclResult_t mcclTopoGetSubsystem(const char* sysPath, char* subSys) {
  char subSysPath[PATH_MAX];
  snprintf(subSysPath, sizeof(subSysPath), "%s/subsystem", sysPath);
  char* path = realpath(subSysPath, NULL);
  if (path == NULL) {
    subSys[0] = '\0';
  } else {
    int offset;
    for (offset = strlen(path); offset > 0 && path[offset] != '/'; offset--);
    strcpy(subSys, path+offset+1);
    free(path);
  }
  return mcclSuccess;
}

mcclResult_t mcclTopoFillNetType(struct mcclXml* xml, const char* type, const char* pciPath,
                                const char* netName, struct mcclXmlNode** netNode,
                                struct mcclXmlNode* forceParent) {
  MCCLCHECK(xmlFindTagKv(xml, type, netNode, "name", netName));

  if (*netNode != NULL) return mcclSuccess;

  struct mcclXmlNode* parent = NULL;
  if (forceParent) {
    parent = forceParent;
  } else {
    const char* pciSysPath = pciPath;
    if (pciSysPath) {
      char subSystem[PATH_MAX];
      MCCLCHECK(mcclTopoGetSubsystem(pciSysPath, subSystem));
      // This is not a PCI device (virtual, usb, ...).
      if (strcmp(subSystem, "pci") != 0 && !forceParent) {
        INFO(MCCL_NET | MCCL_GRAPH, "Topology detection: network path (name = %s) %s is not a PCI device (%s). Attaching to first CPU", netName, pciSysPath, subSystem);
        pciSysPath = NULL;
      }
    }

    if (pciSysPath) {
      int offset;
      for (offset = strlen(pciSysPath) - 1; pciSysPath[offset] != '/'; offset--);
      char busId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
      strcpy(busId, pciSysPath + offset + 1);
      MCCLCHECK(mcclTopoGetPciNode(xml, busId, &parent));
      MCCLCHECK(xmlSetAttrIfUnset(parent, "class", "0x02"));
      MCCLCHECK(mcclTopoGetXmlFromSys(parent, xml));
    } else {
      // Virtual NIC, no PCI device, attach to first CPU
      MCCLCHECK(xmlFindTag(xml, "cpu", &parent));
    }
  }

  struct mcclXmlNode* nicNode = NULL;
  MCCLCHECK(xmlGetSub(parent, "nic", &nicNode));
  if (nicNode == NULL) {
    MCCLCHECK(xmlAddNode(xml, parent, "nic", &nicNode));
  }

  // We know that this net does not exist yet (we searched for it at the
  // beginning of this function), so we can add it.
  MCCLCHECK(xmlAddNode(xml, nicNode, type, netNode));
  MCCLCHECK(xmlSetAttr(*netNode, "name", netName));
  return mcclSuccess;
}

mcclResult_t mcclTopoFillNet(struct mcclXml* xml, const char* pciPath, const char* netName,
                            struct mcclXmlNode** netNode, struct mcclXmlNode* forceParent) {
  return mcclTopoFillNetType(xml, "net", pciPath, netName, netNode, forceParent);
}

mcclResult_t mcclTopoTrimXmlRec(struct mcclXmlNode* node, int* keep) {
  const char* str;
  MCCLCHECK(xmlGetAttr(node, "keep", &str));
  if (str && strcmp(str, "1") == 0) {
    MCCLCHECK(xmlUnsetAttr(node, "keep"));
    *keep = 1;
  } else {
    // Copy nSubs and subs as they could change as we trim recursively.
    struct mcclXmlNode* subs[MAX_SUBS];
    int nSubs = node->nSubs;
    memcpy(subs, node->subs, node->nSubs*sizeof(struct mcclXmlNode*));
    *keep = 0;
    for (int s=0; s<nSubs; s++) {
      int k = 0;
      MCCLCHECK(mcclTopoTrimXmlRec(subs[s], &k));
      *keep += k;
    }
    // Remove node if it has no children and no keep attribute
    if (*keep == 0 && // Trim PCI switches, CPUs with no used GPU/NIC under them, or pruned NICs
        (strcmp(node->name, "pci") == 0 || strcmp(node->name, "cpu") == 0 ||
         strcmp(node->name, "nic") == 0 || strcmp(node->name, "net") == 0 ||
         strcmp(node->name, "gin") == 0)) {
#ifdef ENABLE_TRACE
      const char* name;
      const char* busid;
      MCCLCHECK(xmlGetAttr(node, "name", &name));
      MCCLCHECK(xmlGetAttr(node, "busid", &busid));
      TRACE(MCCL_GRAPH, "Removing node %s %s %s\n", node->name, name, busid);
#endif
      MCCLCHECK(xmlRemoveNode(node));
    }
  }
  return mcclSuccess;
}
mcclResult_t mcclTopoTrimXml(struct mcclXml* xml) {
  int keep = 0;
  MCCLCHECK(mcclTopoTrimXmlRec(xml->nodes, &keep));
  return mcclSuccess;
}

/**************************************************/
/* Parser rules for the user-defined graph search */
/**************************************************/

mcclResult_t mcclTopoXmlGraphLoadGpu(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  MCCLCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlGraphLoadNet(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  MCCLCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlGraphLoadChannel(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  struct xmlHandler handlers[] = { { "net", mcclTopoXmlGraphLoadNet }, { "gpu", mcclTopoXmlGraphLoadGpu } };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 2));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlGraphLoadGraph(FILE* file, struct mcclXml* xml, struct mcclXmlNode* head) {
  struct xmlHandler handlers[] = { { "channel", mcclTopoXmlGraphLoadChannel } };
  MCCLCHECK(xmlLoadSub(file, xml, head, handlers, 1));
  return mcclSuccess;
}

mcclResult_t mcclTopoXmlGraphLoadGraphs(FILE* file, struct mcclXml* xmlGraph, struct mcclXmlNode* head) {
  int version;
  MCCLCHECK(xmlGetAttrInt(head, "version", &version));
  if (version != MCCL_GRAPH_XML_VERSION) {
    WARN("XML Graph has wrong version %d, %d needed", version, MCCL_GRAPH_XML_VERSION);
    return mcclInvalidUsage;
  }
  const char* name;
  MCCLCHECK(xmlGetAttr(head, "name", &name));
  if (name != NULL) INFO(MCCL_GRAPH, "Loading graphs for topology %s", name);
  else INFO(MCCL_GRAPH, "Loading graphs");

  struct xmlHandler handlers[] = { { "graph", mcclTopoXmlGraphLoadGraph } };
  MCCLCHECK(xmlLoadSub(file, xmlGraph, head, handlers, 1));
  return mcclSuccess;
}

mcclResult_t mcclTopoGetXmlGraphFromFile(const char* xmlGraphFile, struct mcclXml* xml) {
  FILE* file = fopen(xmlGraphFile, "r");
  if (file == NULL) {
    int openErrno = errno;
    MCCL_ERROR_EVENT(MCCL_DOMAIN_FILESYSTEM,
                     "XML graph open failed path=%s errno=%d error=%s",
                     xmlGraphFile, openErrno, strerror(openErrno));
    return mcclSystemError;
  }
  struct xmlHandler handlers[] = { { "graphs", mcclTopoXmlGraphLoadGraphs } };
  xml->maxIndex = 0;
  MCCLCHECK(xmlLoadSub(file, xml, NULL, handlers, 1));
  fclose(file);
  return mcclSuccess;
}
