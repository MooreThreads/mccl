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

#ifndef XML_H_
#define XML_H_

#include "mccl.h"
#include "debug.h"
#include "checks.h"
#include "alloc.h"
#include <stdlib.h>

// A few constraints to make the implementation easy
#define MAX_STR_LEN 255
#define MAX_ATTR_COUNT 16
#define MAX_SUBS 128

#define NODE_TYPE_NONE 0
#define NODE_TYPE_OPEN 1
#define NODE_TYPE_CLOSE 2
#define NODE_TYPE_SINGLE 3

struct mcclXmlNode {
  char name[MAX_STR_LEN+1];
  struct {
    char key[MAX_STR_LEN+1];
    char value[MAX_STR_LEN+1];
  } attrs[MAX_ATTR_COUNT+1]; // Need an extra one to consume extra params
  int nAttrs;
  int type;
  struct mcclXmlNode* parent;
  struct mcclXmlNode* subs[MAX_SUBS];
  int nSubs;
};

struct mcclXml {
  int maxIndex, maxNodes;
  struct mcclXmlNode nodes[1];
};

/* File functions */
#define MCCL_TOPO_XML_VERSION 1
mcclResult_t mcclTopoGetXmlFromFile(const char* xmlTopoFile, struct mcclXml* xml, int warn);
mcclResult_t mcclTopoDumpXmlToFile(const char* xmlTopoFile, struct mcclXml* xml);
#define MCCL_GRAPH_XML_VERSION 1
mcclResult_t mcclTopoGetXmlGraphFromFile(const char* xmlGraphFile, struct mcclXml* xml);

/* Auto-detect functions */
mcclResult_t mcclTopoFillGpu(struct mcclXml* xml, const char* busId, struct mcclXmlNode** gpuNode);
mcclResult_t mcclTopoFillNetType(struct mcclXml* xml, const char* type, const char* pciPath,
                                const char* netName, struct mcclXmlNode** netNode,
                                struct mcclXmlNode* forceParent=NULL);
mcclResult_t mcclTopoFillNet(struct mcclXml* xml, const char* pciPath, const char* netName, struct mcclXmlNode** netNode, struct mcclXmlNode* forceParent=NULL);

/* Remove unneeded parts */
mcclResult_t mcclTopoTrimXml(struct mcclXml* xml);

/* Fuse multiple system XMLs into one, skipping duplicate entries */
mcclResult_t mcclTopoFuseXml(struct mcclXml* dst, struct mcclXml* src);
/* Relocate pointers in XML to (de-)serialize the structure */
mcclResult_t mcclTopoConvertXml(struct mcclXml* xml, uintptr_t base, int exp);

/**************/
/* XML Struct */
/* Functions  */
/**************/

static size_t xmlMemSize(int maxNodes) {
  return offsetof(struct mcclXml, nodes) + sizeof(struct mcclXmlNode)*maxNodes;
}
static mcclResult_t xmlAlloc(struct mcclXml** xml, int maxNodes) {
  char* mem;
  MCCLCHECK(mcclCalloc(&mem, xmlMemSize(maxNodes)));
  *xml = (struct mcclXml*)mem;
  (*xml)->maxNodes = maxNodes;
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrIndex(struct mcclXmlNode* node, const char* attrName, int* index) {
  *index = -1;
  const int nAttrs = node->nAttrs;
  for (int a=0; a<nAttrs; a++) {
    if (strncmp(node->attrs[a].key, attrName, MAX_STR_LEN) == 0) {
      *index = a;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlGetAttr(struct mcclXmlNode* node, const char* attrName, const char** value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  *value = index == -1 ? NULL : node->attrs[index].value;
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrStr(struct mcclXmlNode* node, const char* attrName, const char** value) {
  MCCLCHECK(xmlGetAttr(node, attrName, value));
  if (*value == NULL) {
    WARN("Attribute %s of node %s not found", attrName, node->name);
    return mcclInternalError;
  }
  return mcclSuccess;
}
static mcclResult_t xmlGetAttrInt(struct mcclXmlNode* node, const char* attrName, int* value) {
  const char* str;
  MCCLCHECK(xmlGetAttrStr(node, attrName, &str));
  *value = strtol(str, NULL, 0);
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrIntDefault(struct mcclXmlNode* node, const char* attrName, int* value, int defaultValue) {
  const char* str;
  MCCLCHECK(xmlGetAttr(node, attrName, &str));
  *value = str ? strtol(str, NULL, 0) : defaultValue;
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrUint64(struct mcclXmlNode* node, const char* attrName, uint64_t* value) {
  const char* str;
  MCCLCHECK(xmlGetAttrStr(node, attrName, &str));
  *value = strtoull(str, NULL, 0);
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrUint64Default(struct mcclXmlNode* node, const char* attrName, uint64_t* value, uint64_t defaultValue) {
  const char* str;
  MCCLCHECK(xmlGetAttr(node, attrName, &str));
  *value = str ? strtoull(str, NULL, 0) : defaultValue;
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrLong(struct mcclXmlNode* node, const char* attrName, int64_t* value) {
  const char* str;
  MCCLCHECK(xmlGetAttrStr(node, attrName, &str));
  *value = strtol(str, NULL, 0);
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrFloat(struct mcclXmlNode* node, const char* attrName, float* value) {
  const char* str;
  MCCLCHECK(xmlGetAttrStr(node, attrName, &str));
  *value = strtof(str, NULL);
  return mcclSuccess;
}

static mcclResult_t xmlGetAttrFloatDefault(struct mcclXmlNode* node, const char* attrName, float* value, float defaultValue) {
  const char* str;
  MCCLCHECK(xmlGetAttr(node, attrName, &str));
  *value = str ? strtof(str, NULL) : defaultValue;
  return mcclSuccess;
}

static mcclResult_t xmlFindTag(struct mcclXml* xml, const char* tagName, struct mcclXmlNode** node) {
  *node = NULL;
  for (int i=0; i<xml->maxIndex; i++) {
    struct mcclXmlNode* n = xml->nodes+i;
    if (strcmp(n->name, tagName) == 0) {
      *node = n;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlFindNextTag(struct mcclXml* xml, const char* tagName, struct mcclXmlNode* prev, struct mcclXmlNode** node) {
  *node = NULL;
  for (int i=prev-xml->nodes+1; i<xml->maxIndex; i++) {
    struct mcclXmlNode* n = xml->nodes+i;
    if (strcmp(n->name, tagName) == 0) {
      *node = n;
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlFindTagKv(struct mcclXml* xml, const char* tagName, struct mcclXmlNode** node, const char* attrName, const char* attrValue) {
  *node = NULL;
  for (int i=0; i<xml->maxIndex; i++) {
    struct mcclXmlNode* n = xml->nodes+i;
    if (strcmp(n->name, tagName) == 0) {
      const char* value;
      MCCLCHECK(xmlGetAttr(n, attrName, &value));
      if (value && strcmp(value, attrValue) == 0) {
        *node = n;
        return mcclSuccess;
      }
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlFindNode(struct mcclXmlNode* parentNode, struct mcclXmlNode* searchNode, struct mcclXmlNode** node) {
  *node = NULL;
  // Search for the node at the current level only.
  for (int i=0; i<parentNode->nSubs; i++) {
    struct mcclXmlNode* n = parentNode->subs[i];
    if (strcmp(n->name, searchNode->name) == 0 && n->type == searchNode->type && n->nAttrs == searchNode->nAttrs) {
      int a;
      // Ensure that all the attributes are the same.
      for (a=0; a<searchNode->nAttrs; a++) {
        const char* val;
        MCCLCHECK(xmlGetAttr(n, searchNode->attrs[a].key, &val));
        if (!val || strcmp(val, searchNode->attrs[a].value))
          break;
      }
      if (a == searchNode->nAttrs) {
        *node = n;
        return mcclSuccess;
      }
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlSetAttr(struct mcclXmlNode* node, const char* attrName, const char* value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  strncpy(node->attrs[index].value, value, MAX_STR_LEN);
  node->attrs[index].value[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlPrintNodeRecursive(struct mcclXmlNode* node, const char* name) {
  while (node) {
    char line[1024*8];
    int cursor = 0;
    snprintf(line, sizeof(line), "<name=%s", node->name);
    for (int i = 0; i < node->nAttrs; i++) {
      cursor = strlen(line);
      snprintf(line + cursor, sizeof(line) - cursor, " %s=%s", node->attrs[i].key, node->attrs[i].value);
    }
    cursor = strlen(line);
    snprintf(line + cursor, sizeof(line) - cursor, ">");
    INFO(MCCL_GRAPH, "%s", line);
    node = node->parent;
  }
  return mcclSuccess;
}


static mcclResult_t xmlSetAttrIfUnset(struct mcclXmlNode* node, const char* attrName, const char* value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index != -1) return mcclSuccess;
  index = node->nAttrs++;
  strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
  node->attrs[index].key[MAX_STR_LEN] = '\0';
  strncpy(node->attrs[index].value, value, MAX_STR_LEN);
  node->attrs[index].value[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlSetAttrInt(struct mcclXmlNode* node, const char* attrName, const int value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  snprintf(node->attrs[index].value, MAX_STR_LEN, "%d", value);
  return mcclSuccess;
}

static mcclResult_t xmlSetAttrFloat(struct mcclXmlNode* node, const char* attrName, const float value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  snprintf(node->attrs[index].value, MAX_STR_LEN, "%g", value);
  return mcclSuccess;
}

static mcclResult_t xmlSetAttrLong(struct mcclXmlNode* node, const char* attrName, const int64_t value) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) {
    index = node->nAttrs++;
    strncpy(node->attrs[index].key, attrName, MAX_STR_LEN);
    node->attrs[index].key[MAX_STR_LEN] = '\0';
  }
  snprintf(node->attrs[index].value, MAX_STR_LEN, "%#lx", value);
  return mcclSuccess;
}

static mcclResult_t xmlUnsetAttr(struct mcclXmlNode* node, const char* attrName) {
  int index;
  MCCLCHECK(xmlGetAttrIndex(node, attrName, &index));
  if (index == -1) return mcclSuccess;
  for (int i=index+1; i<node->nAttrs; i++) {
    strcpy(node->attrs[i-1].key, node->attrs[i].key);
    strcpy(node->attrs[i-1].value, node->attrs[i].value);
  }
  node->nAttrs--;
  return mcclSuccess;
}

static mcclResult_t xmlGetSub(struct mcclXmlNode* node, const char* subName, struct mcclXmlNode** sub) {
  *sub = NULL;
  for (int s=0; s<node->nSubs; s++) {
    if (strcmp(node->subs[s]->name, subName) == 0) {
      *sub = node->subs[s];
      return mcclSuccess;
    }
  }
  return mcclSuccess;
}

static mcclResult_t xmlGetSubKv(struct mcclXmlNode* node, const char* subName, struct mcclXmlNode** sub, const char* attrName, const char* attrValue) {
  *sub = NULL;
  for (int s=0; s<node->nSubs; s++) {
    struct mcclXmlNode* subNode = node->subs[s];
    if (strcmp(subNode->name, subName) == 0) {
      const char* value;
      MCCLCHECK(xmlGetAttr(subNode, attrName, &value));
      if (value && strcmp(value, attrValue) == 0) {
        *sub = node->subs[s];
        return mcclSuccess;
      }
    }
  }
  return mcclSuccess;
}
static mcclResult_t xmlGetSubKvInt(struct mcclXmlNode* node, const char* subName, struct mcclXmlNode** sub, const char* attrName, const int attrValue) {
  char strValue[10];
  snprintf(strValue, 10, "%d", attrValue);
  MCCLCHECK(xmlGetSubKv(node, subName, sub, attrName, strValue));
  return mcclSuccess;
}

static mcclResult_t xmlAddNode(struct mcclXml* xml, struct mcclXmlNode* parent, const char* subName, struct mcclXmlNode** sub) {
  if (xml->maxIndex == xml->maxNodes) {
    WARN("Error : too many XML nodes (max %d)", xml->maxNodes);
    return mcclInternalError;
  }
  struct mcclXmlNode* s = xml->nodes+xml->maxIndex++;
  s->nSubs = 0;
  s->nAttrs = 0;
  *sub = s;
  s->parent = parent;
  if (parent) {
    if (parent->nSubs == MAX_SUBS) {
      WARN("Error : too many XML subnodes (max %d)", MAX_SUBS);
      return mcclInternalError;
    }
    parent->subs[parent->nSubs++] = s;
  }
  strncpy(s->name, subName, MAX_STR_LEN);
  s->name[MAX_STR_LEN] = '\0';
  return mcclSuccess;
}

static mcclResult_t xmlRemoveNode(struct mcclXmlNode* node) {
  node->type = NODE_TYPE_NONE;
  struct mcclXmlNode* parent = node->parent;
  if (parent == NULL) return mcclSuccess;
  int shift = 0;
  for (int s=0; s<parent->nSubs; s++) {
    if (parent->subs[s] == node) shift = 1;
    else if (shift) parent->subs[s-1] = parent->subs[s];
  }
  parent->nSubs--;
  return mcclSuccess;
}

static mcclResult_t xmlMoveNode(struct mcclXml* xml, struct mcclXmlNode* parent,
  struct mcclXmlNode* node) {
  xmlRemoveNode(node);
  parent->subs[parent->nSubs++] = node;
  node->parent = parent;
  return mcclSuccess;
}

static mcclResult_t xmlAddTree(struct mcclXml* dst, struct mcclXmlNode* parent, struct mcclXmlNode* srcNode) {
  if (dst->maxIndex == dst->maxNodes) {
    WARN("Error : too many XML nodes (max %d)", dst->maxNodes);
    return mcclInternalError;
  }
  struct mcclXmlNode* dstNode = dst->nodes+dst->maxIndex++;
  *dstNode = *srcNode;
  dstNode->parent = parent;
  if (parent) {
    if (parent->nSubs == MAX_SUBS) {
      WARN("Error : too many XML subnodes (max %d)", MAX_SUBS);
      return mcclInternalError;
    }
    parent->subs[parent->nSubs++] = dstNode;
  }
  dstNode->nSubs = 0;
  // Recursively copy the subtree(s)
  for (int i=0; i<srcNode->nSubs; i++)
    MCCLCHECK(xmlAddTree(dst, dstNode, srcNode->subs[i]));
  return mcclSuccess;
}


// Dictionary for STR -> INT conversions. No dictionary size information,
// there needs to be a last element with str == NULL.
struct kvDict {
  const char* str;
  int value;
};

static mcclResult_t kvConvertToInt(const char* str, int* value, struct kvDict* dict) {
  struct kvDict* d = dict;
  while (d->str) {
    if (strncmp(str, d->str, strlen(d->str)) == 0) {
      *value = d->value;
      return mcclSuccess;
    }
    d++;
  }
  INFO(MCCL_GRAPH, "KV Convert to int : could not find value of '%s' in dictionary, falling back to %d", str, d->value);
  *value = d->value;
  return mcclSuccess;
}
static mcclResult_t kvConvertToStr(int value, const char** str, struct kvDict* dict) {
  struct kvDict* d = dict;
  while (d->str) {
    if (value == d->value) {
      *str = d->str;
      return mcclSuccess;
    }
    d++;
  }
  WARN("KV Convert to str : could not find value %d in dictionary", value);
  return mcclInternalError;
}

#endif
