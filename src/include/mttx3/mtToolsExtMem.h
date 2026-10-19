/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2009-2020  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

#include "mtToolsExt.h"

#ifndef NVTOOLSEXTV3_MEM_V1
#define NVTOOLSEXTV3_MEM_V1

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

#define MTTX_EXT_MODULEID_MEM 1

/* \cond SHOW_HIDDEN
 * \brief A compatibility ID value used in structures and initialization to
 * identify version differences.
 */
#define MTTX_EXT_COMPATID_MEM 0x0102

/* \cond SHOW_HIDDEN
 * \brief This value is returned by functions that return `mttxMemHeapHandle_t`,
 * if a tool is not attached.
 */
#define MTTX_MEM_HEAP_HANDLE_NO_TOOL ((mttxMemHeapHandle_t)(intptr_t)-1)

/* \cond SHOW_HIDDEN
 * \brief This value is returned by functions that return `mttxMemRegionHandle_t`
 * if a tool is not attached.
 */
#define MTTX_MEM_REGION_HANDLE_NO_TOOL ((mttxMemRegionHandle_t)(intptr_t)-1)

/* \cond SHOW_HIDDEN
 * \brief This value is returned by functions that return `mttxMemPermissionsHandle_t`
 * if a tool is not attached.
 */
#define MTTX_MEM_PERMISSIONS_HANDLE_NO_TOOL ((mttxMemPermissionsHandle_t)-1)


/* \cond SHOW_HIDDEN
 * \brief This should not be used and is considered an error but defined to
 * detect an accidental use of zero or NULL.
 */
#define MTTX_MEM_HEAP_USAGE_UNKNOWN 0x0


/* \cond SHOW_HIDDEN
 * \brief This should not be used and is considered an error but defined to
 * detect an accidental use of zero or NULL.
 */
#define MTTX_MEM_TYPE_UNKNOWN 0x0


/*  ------------------------------------------------------------------------- */
/** \defgroup MEMORY Memory
 * See page \ref PAGE_MEMORY.
 * @{
 */

/**
 * \brief To indicate the full process virtual address space as a heap for
 * functions where a mttxMemHeapHandle_t is accepted.
 *
 * The heap by default is always read-write-execute permissions without creating regions.
 * Regions created in this heap have read-write access by default but not execute.
 */
#define MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE ((mttxMemHeapHandle_t)0)

/** \brief This heap is a sub-allocator.
 *
 * Heap created with this usage should not be accessed by the user until regions are registered.
 * Regions from a heap with this usage have read-write access by default but not execute.
 */
#define MTTX_MEM_HEAP_USAGE_TYPE_SUB_ALLOCATOR 0x1

/**
 * \brief This is a heap of memory that has an explicit layout.
 *
 * The layout could be static or dynamic (calculated). This often represents an algorithm's
 * structures that are packed together. By default this heap is assumed to be accessible for
 * scopes where the memory is naturally accessible by hardware. Regions may be use to further
 * annotate or restrict access. A tool may have an option to be more strict, but special
 * consideration must be made for `MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE`.
 *
 * The behavior of this usage is similar to MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE but
 * a tool can use it to track special behaviors and reservation.
 *
 * Memory in a heap with this usage has read-write permissions by default but not execute without
 * creating regions. Regions created in this heap have the same default permission access.
 */
#define MTTX_MEM_HEAP_USAGE_TYPE_LAYOUT 0x2


/**
 * \brief Standard process userspace virtual addresses for linear allocations.
 *
 * APIs that map into this space, such as MUSA UVA should use this type.
 *
 * Relevant functions: musaMalloc, musaMallocManaged, musaHostAlloc, musaMallocHost
 * MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE is supported
 *
 * mttxMemHeapRegister receives a heapDesc of type mttxMemVirtualRangeDesc_t
 */
#define MTTX_MEM_TYPE_VIRTUAL_ADDRESS 0x1


/**
 * \brief To indicate you are modifying permissions to the process-wide
 * full virtual address space.
 *
 * This is a companion object to `MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE`.
 */
#define MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE ((mttxMemPermissionsHandle_t)0)

#define MTTX_MEM_PERMISSIONS_CREATE_FLAGS_NONE 0x0
#define MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_READ 0x1
#define MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_WRITE 0x2
#define MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_ATOMIC 0x4


/* \cond SHOW_HIDDEN
 * \brief Forward declaration of opaque memory heap structure.
 */
struct mttxMemHeap_v1;
typedef struct mttxMemHeap_v1 mttxMemHeap_t;

/** \brief A handle returned by a tool to represent a memory heap. */
typedef mttxMemHeap_t* mttxMemHeapHandle_t;

/* \cond SHOW_HIDDEN
 * \brief Forward declaration of opaque memory heap structure.
 */
struct mttxMemRegion_v1;
typedef struct mttxMemRegion_v1 mttxMemRegion_t;

/** \brief A handle returned by a tool to represent a memory region. */
typedef mttxMemRegion_t* mttxMemRegionHandle_t;

/** \brief A reference to a memory region (by pointer or handle).
 * Which member of the union will be determined by a type or flag field outside.
 */
typedef union mttxMemRegionRef_t
{
    void const* pointer;
    mttxMemRegionHandle_t handle;
} mttxMemRegionRef_t;

/* \cond SHOW_HIDDEN
 * \brief Forward declaration of opaque memory permissions structure
 */
struct mttxMemPermissions_v1;
typedef struct mttxMemPermissions_v1 mttxMemPermissions_t;

/** \brief A handle returned by a tool to represent a memory permissions mask. */
typedef mttxMemPermissions_t* mttxMemPermissionsHandle_t;


typedef struct mttxMemVirtualRangeDesc_v1
{
    size_t  size;
    void const*  ptr;
} mttxMemVirtualRangeDesc_v1 ;
typedef mttxMemVirtualRangeDesc_v1 mttxMemVirtualRangeDesc_t;


/** \brief structure to describe a heap in process virtual memory. */
typedef struct mttxMemHeapDesc_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */
    uint32_t reserved0;

    /** \brief Usage characteristics of the heap
     *
     * Usage characteristics help tools like memcheckers, santiizer,
     * as well as other debugging and profiling tools to determine some
     * special behaviors they should apply to the heap and it's regions.
     * The value follows the convention MTTX_MEM_HEAP_USAGE_*
     *
     * Default Value is 0, which is invalid.
     */
    uint32_t usage;

    /** \brief Memory type characteristics of the heap
     *
     * The 'type' indicates how to interpret the ptr field of the heapDesc.
     * This is intended to support many additional types of memory, beyond
     * standard process virtual memory, such as API specific memory only
     * addressed by handles or multi-dimensional memory requiring more complex
     * descriptions to handle features like strides, tiling, or interlace.
     *
     * The values conforms to MTTX_MEM_TYPE_*
     *
     * The value in the field 'type' identifies the descriptor type that will
     * be in the field 'typeSpecificDesc'.  'typeSpecificDesc' is void* because
     * it is extensible.  Example usage is if type is MTTX_MEM_TYPE_VIRTUAL_ADDRESS,
     * then typeSpecificDesc points to a mttxMemVirtualRangeDesc_t.
     *
     * Default Value is 0, which is invalid.
     */
    uint32_t type;

    /** \brief size of the heap memory descriptor pointed to by typeSpecificDesc
     *
     * Default Value is 0 which is invalid.
     */
    size_t typeSpecificDescSize;

    /** \brief Pointer to the heap memory descriptor
     *
     * The value in the field 'type' identifies the descriptor type that will
     * be in the field 'typeSpecificDesc'.  'typeSpecificDesc' is void* because
     * it is extensible.  Example usage is if type is MTTX_MEM_TYPE_VIRTUAL_ADDRESS,
     * then typeSpecificDesc points to a mttxMemVirtualRangeDesc_t.
     *
     * Default Value is 0, which is invalid.
     */
    void const* typeSpecificDesc;

    /** \brief ID of the category the event is assigned to.
     *
     * A category is a user-controlled ID that can be used to group
     * events.  The tool may use category IDs to improve filtering or
     * enable grouping of events in the same category. The functions
     * \ref ::mttxNameCategoryA or \ref ::mttxNameCategoryW can be used
     * to name a category.
     *
     * Default Value is 0.
     */
    uint32_t category;

    /** \brief Message type specified in this attribute structure.
     *
     * Defines the message format of the attribute structure's \ref MESSAGE_FIELD
     * "message" field.
     *
     * Default Value is `MTTX_MESSAGE_UNKNOWN`.
     */
    uint32_t messageType;            /* mttxMessageType_t */

    /** \brief Message assigned to this attribute structure. \anchor MESSAGE_FIELD
     *
     * The text message that is attached to an event.
     */
    mttxMessageValue_t message;

} mttxMemHeapDesc_v1 ;
typedef mttxMemHeapDesc_v1 mttxMemHeapDesc_t;

/**
 * \brief Create a memory heap to represent a object or range of memory that will be further
 * sub-divided into regions.
 *
 * The handle used to addrss the heap will depend on the heap's type.  Where the heap is virtual
 * memory accessible, the addrss of the heap's memory itself is it's handle. This will likewise
 * be returned from the function.
 *
 * For more advanced types, where the heap is not virtual memory accessible the tools may be
 * responsible for returning a void const * that that uniquely identifies the object. Please see
 * the description of each heap type for more details on whether this is expected to be a uniquely
 * generated by the tool or otherwise.
 */
MTTX_DECLSPEC mttxMemHeapHandle_t MTTX_API mttxMemHeapRegister(
    mttxDomainHandle_t domain,
    mttxMemHeapDesc_t const* desc);

 /** \brief Destroy a memory heap. */
MTTX_DECLSPEC void MTTX_API mttxMemHeapUnregister(
    mttxDomainHandle_t domain,
    mttxMemHeapHandle_t heap);/* MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE is not supported */

/**
 * \brief Reset the memory heap wipes out any changes, as if it were a fresh heap.
 *
 * This includes invalidating all regions and their handles.
 */
MTTX_DECLSPEC void MTTX_API mttxMemHeapReset(
    mttxDomainHandle_t domain,
    mttxMemHeapHandle_t heap); /* MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE is supported */

/**
 * \brief Register a region of memory inside of a heap.
 *
 * The heap refers the the heap within which the region resides. This can be from
 * `mttxMemHeapRegister`, `MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE`, or one provided
 * from other extension API.
 *
 * The regionType arg will define which type is used in regionDescArray.
 * The most commonly used type is `MTTX_MEM_TYPE_VIRTUAL_ADDRESS`.
 * In this case regionDescElements is an array of `mttxMemVirtualRangeDesc_t`.
 *
 * The regionCount arg is how many element are in regionDescArray and regionHandleArrayOut.
 *
 * The regionHandleArrayOut arg points to an array where the tool will provide region handles. If
 * a pointer is provided, it is expected to have regionCount elements. This pointer can be NULL if
 * regionType is MTTX_MEM_TYPE_VIRTUAL_ADDRESS. In this case, the user can use the pointer to the
 * virtual memory to reference the region in other related functions which accept nvtMemRegionRef_t.
 */
typedef struct mttxMemRegionsRegisterBatch_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */

    uint32_t regionType; /* MTTX_MEM_TYPE_* */

    mttxMemHeapHandle_t heap;

    size_t regionCount;
    size_t regionDescElementSize;
    void const* regionDescElements; /* This will also become the handle for this region. */
    mttxMemRegionHandle_t* regionHandleElementsOut; /* This will also become the handle for this region. */

} mttxMemRegionsRegisterBatch_v1;
typedef mttxMemRegionsRegisterBatch_v1 mttxMemRegionsRegisterBatch_t;

 /** \brief Register a region of memory inside of a heap of linear process virtual memory
 */
MTTX_DECLSPEC void MTTX_API mttxMemRegionsRegister(
    mttxDomainHandle_t domain,
    mttxMemRegionsRegisterBatch_t const* desc);



/**
 * \brief Register a region of memory inside of a heap.
 *
 * The heap refers the the heap within which the region resides.
 * This can be from mttxMemHeapRegister, MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE, or
 * one provided from other extension API.
 *
 * The regionType arg will define which type is used in regionDescArray.
 * The most commonly used type is MTTX_MEM_TYPE_VIRTUAL_ADDRESS.
 *
 * The regionCount arg is how many element are in regionDescArray and regionHandleArrayOut.
 *
 * The regionHandleArrayOut arg points to an array where the tool will provide region handles. If
 * a pointer if provided, it is expected to have regionCount elements. This pointer can be NULL if
 * regionType is MTTX_MEM_TYPE_VIRTUAL_ADDRESS. In this case, the user can use the pointer to the
 * virtual memory to reference the region in other related functions which accept nvtMemRegionRef_t.
 */
typedef struct mttxMemRegionsResizeBatch_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */

    uint32_t regionType; /* MTTX_MEM_TYPE_* */

    size_t regionDescCount;
    size_t regionDescElementSize;
    void const* regionDescElements; /* This will also become the handle for this region. */

} mttxMemRegionsResizeBatch_v1;
typedef mttxMemRegionsResizeBatch_v1 mttxMemRegionsResizeBatch_t;

 /** \brief Register a region of memory inside of a heap of linear process virtual memory
 */
MTTX_DECLSPEC void MTTX_API mttxMemRegionsResize(
    mttxDomainHandle_t domain,
    mttxMemRegionsResizeBatch_t const* desc);


#define MTTX_MEM_REGION_REF_TYPE_UNKNOWN 0x0
#define MTTX_MEM_REGION_REF_TYPE_POINTER 0x1
#define MTTX_MEM_REGION_REF_TYPE_HANDLE 0x2

/**
 * \brief Register a region of memory inside of a heap.
 *
 * The heap refers the the heap within which the region resides.
 * This can be from mttxMemHeapRegister, `MTTX_MEM_HEAP_HANDLE_PROCESS_WIDE`, or
 * one provided from other extension API.
 *
 * The regionType arg will define which type is used in `regionDescArray`.
 * The most commonly used type is MTTX_MEM_TYPE_VIRTUAL_ADDRESS.
 *
 * The regionCount arg is how many element are in regionDescArray and regionHandleArrayOut.
 *
 * The regionHandleArrayOut arg points to an array where the tool will provide region handles.
 * If a pointer if provided, it is expected to have regionCount elements.
 * This pointer can be NULL if regionType is MTTX_MEM_TYPE_VIRTUAL_ADDRESS.  In this case,
 * the user can use the pointer to the virtual memory to reference the region in other
 * related functions which accept a nvtMemRegionRef_t.
 */
typedef struct mttxMemRegionsUnregisterBatch_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */

    uint32_t refType; /* MTTX_MEM_REGION_REF_TYPE_* */

    size_t refCount; /* count of elements in refArray */
    size_t refElementSize;
    mttxMemRegionRef_t const* refElements; /* This will also become the handle for this region. */

} mttxMemRegionsUnregisterBatch_v1;
typedef mttxMemRegionsUnregisterBatch_v1 mttxMemRegionsUnregisterBatch_t;

/**
 * \brief Unregistration for regions of process virtual memory
 *
 * This is not necessary if the mttx heap destroy function has been called that
 * contains this object.
 */
MTTX_DECLSPEC void MTTX_API mttxMemRegionsUnregister(
    mttxDomainHandle_t domain,
    mttxMemRegionsUnregisterBatch_t const* desc);

typedef struct mttxMemRegionNameDesc_v1
{
    uint32_t regionRefType; /* MTTX_MEM_REGION_REF_TYPE_* */
    uint32_t nameType; /* mttxMessageType_t */

    mttxMemRegionRef_t region;
    mttxMessageValue_t name;

    uint32_t category;
    uint32_t reserved0;
} mttxMemRegionNameDesc_v1;
typedef mttxMemRegionNameDesc_v1 mttxMemRegionNameDesc_t;


typedef struct mttxMemRegionsNameBatch_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */

    uint32_t reserved0;

    size_t regionCount;
    size_t regionElementSize;
    mttxMemRegionNameDesc_t const* regionElements;
    size_t reserved1;
} mttxMemRegionsNameBatch_v1 ;
typedef mttxMemRegionsNameBatch_v1 mttxMemRegionsNameBatch_t;


 /** \brief Name or rename a region. */
MTTX_DECLSPEC void MTTX_API mttxMemRegionsName(
    mttxDomainHandle_t domain,
    mttxMemRegionsNameBatch_t const* desc);

/** \brief There are no permissions for this memory. */
#define MTTX_MEM_PERMISSIONS_REGION_FLAGS_NONE 0x0

/** \brief The memory is readable. */
#define MTTX_MEM_PERMISSIONS_REGION_FLAGS_READ 0x1

/** \brief The memory is writable. */
#define MTTX_MEM_PERMISSIONS_REGION_FLAGS_WRITE 0x2

/** \brief The memory is for atomic RW. */
#define MTTX_MEM_PERMISSIONS_REGION_FLAGS_ATOMIC 0x4

/**
 * \brief The memory access permissions are reset for a region.
 *
 * This is as if never set, rather than documented defaults.  As as result any flags
 * indicating how unspecified regions are handle will affect this area.
 *
 * This should not be used with READ, WRITE, nor ATOMIC, as those flags would have no effect.
 */
#define MTTX_MEM_PERMISSIONS_REGION_FLAGS_RESET 0x8


typedef struct mttxMemPermissionsAssignRegionDesc_v1
{
    uint32_t flags; /* MTTX_MEM_PERMISSIONS_REGION_FLAGS_* */
    uint32_t regionRefType; /* MTTX_MEM_REGION_REF_TYPE_* */
    mttxMemRegionRef_t region;

} mttxMemPermissionsAssignRegionDesc_v1 ;
typedef mttxMemPermissionsAssignRegionDesc_v1 mttxMemPermissionsAssignRegionDesc_t;


typedef struct mttxMemPermissionsAssignBatch_v1
{
    uint16_t extCompatID; /* Set to MTTX_EXT_COMPATID_MEM */
    uint16_t structSize; /* Size of the structure. */

    uint32_t reserved0;

    mttxMemPermissionsHandle_t permissions;

    size_t regionCount;
    size_t regionElementSize;
    mttxMemPermissionsAssignRegionDesc_t const* regionElements;

    size_t reserved1;
} mttxMemPermissionsAssignBatch_v1 ;
typedef mttxMemPermissionsAssignBatch_v1 mttxMemPermissionsAssignBatch_t;


 /** \brief Change the permissions of a region of process virtual memory. */
MTTX_DECLSPEC void MTTX_API mttxMemPermissionsAssign(
    mttxDomainHandle_t domain,
    mttxMemPermissionsAssignBatch_t const* desc);


/**
 * \brief Create a permissions object for fine grain thread-local control in
 * multi-threading scenarios
 *
 * Unlike the global permissions object (MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE), a new
 * permissions object is empty. There are no regions registered to it, so more memory is accessible
 * if bound(bind) without calls to mttxMemPermissionsSetAccess* first. The permissions are not
 * active until mttxMemPermissionsBind. See `mttxMemPermissionsBind` for more details.
 *
 * Use the flags MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_* to control  how the regions in
 * this permission object will interact with global permissions when bound. You may choose to
 * either replace global memory regions setting or overlay on top of them. The most common uses are
 * as follows:
 *     * To limit tools to validate writing exclusively specified in this object but inherit all
 *       global read access regions use `MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_WRITE`
 *     * To limit tools to validate both read & write permissions exclusively specified in this
 *        object use MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_READ
 *                   & MTTX_MEM_PERMISSIONS_CREATE_FLAGS_EXCLUDE_GLOBAL_WRITE
 *
 * Also see `mttxMemPermissionsBind` & `mttxMemPermissionsSetAccess*`.
 */
MTTX_DECLSPEC mttxMemPermissionsHandle_t MTTX_API mttxMemPermissionsCreate(
    mttxDomainHandle_t domain,
    int32_t creationflags); /* MTTX_MEM_PERMISSIONS_CREATE_FLAGS_* */

/**
 * \brief Destroy the permissions object.
 *
 * If bound(bind), destroy will also unbind it.
 */
MTTX_DECLSPEC void MTTX_API mttxMemPermissionsDestroy(
    mttxDomainHandle_t domain,
    mttxMemPermissionsHandle_t permissionsHandle); /* only supported on objects from mttxMemPermissionsCreate */

/** \brief Reset the permissions object back to its created state. */
MTTX_DECLSPEC void MTTX_API mttxMemPermissionsReset(
    mttxDomainHandle_t domain,
    mttxMemPermissionsHandle_t permissionsHandle);
/* MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE and other special handles are supported */


#define MTTX_MEM_PERMISSIONS_BIND_FLAGS_NONE 0x0

 /** \brief Upon binding, with the thread, exclude parent scope write regions instead of overlaying on top of them.
  *
   * EX A developer may chose to first prevent all writes except the ones specified to avoid
  * OOB writes, since there are typically less regions written to than read from.
 **/
#define MTTX_MEM_PERMISSIONS_BIND_FLAGS_STRICT_WRITE 0x2

 /** \brief Upon binding, with the thread, exclude parent scope read regions instead of overlaying on top of them.
  *
  * EX After eliminating any errors when applying strict writes, a developer may then choose to
  * annotate and enforce strict reads behaviors in segments of code.
 **/
#define MTTX_MEM_PERMISSIONS_BIND_FLAGS_STRICT_READ 0x1

 /** \brief Upon binding, with the thread, exclude parent scope atomic RW regions instead of overlaying on top of them.
  *
  * EX After eliminating any errors from read and write, a developer may chose to ensure
  * that atomics are in their own region, removing standard read/write, and replacing with
  * this strict atomic only access.  This way they know that conventional reads or writes
  * will not cause unepected issues.
 **/
#define MTTX_MEM_PERMISSIONS_BIND_FLAGS_STRICT_ATOMIC 0x4


#define MTTX_MEM_PERMISSIONS_BIND_SCOPE_UNKNOWN 0x0

 /** \brief Bind to thread scope.  In this case, tools should validate that local thread's
  * execution is honoring the permissions as well as the state of MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE
  * at the time of binding.  If this is not bound then MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE should be
  * used to validate the memory.
  *
  * Not all tools will support every scope, such a GPU sanitizer.
 **/
#define MTTX_MEM_PERMISSIONS_BIND_SCOPE_CPU_THREAD 0x1

/**
 * \brief Bind to MUSA stream scope.
 *
 * In this case, work enqueued to a MUSA stream should be validated by the tool,
 * when it executes, that it respect the permission of the permission at the point
 * of binding, as well as the appropriate mttxMemMusaGetDevicePermissions at the
 * time of binding. If this is not bound then mttxMemMusaGetDevicePermissions at
 * the time of stream enqueue should be used to validate the memory.
 *
 * This could apply to work done either on the GPU like a kernel launch or to
 * CPU based callbacks like musaStreamAddCallback if the tools supports it.
 *
 * Binding is applies locally to a CPU thread so that if N CPU threads are enqueing
 * work to the same stream (like the default stream) that there cannot be a race
 * condition between thread binding vs launching their work. IE users should
 * expect the permissions bound in the thread to be honored by the proceeding
 * work (launches, copies, etc) invoked from in the CPU thread until unbound.
 */
#define MTTX_MEM_PERMISSIONS_BIND_SCOPE_MUSA_STREAM 0x2


/**
 * \brief Bind the permissions object into a particular scope on the caller thread
 *
 * Permissions do not take affect until binding. Binding permissions is a thread local
 * activity that overrides global behaviors.  This is to avoid multi-threaded race conditions,
 *
 * The scope dictates what type of processing it applies to, and when in some cases.
 * EX1: MTTX_MEM_PERMISSIONS_BIND_SCOPE_CPU_THREAD applies to CPU code accessing memory while bound.
 * EX2: MTTX_MEM_PERMISSIONS_BIND_SCOPE_MUSA_STREAM applies to MUSA streams, and the permissions
 * must be recorded and applied when the work in the stream dequeues to executes.  In this case
 * it could be GPU or CPU, if the tool support both.
 *
 * Bind can be called again on the same object and thread to take any updates to the
 * specified permission object or the inherited properties.
 *
 * Bind flags support changing how the binding process inherits region access control.
 * In the case of thread scope this is MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE and from MUSA_STREAM
 * this is mttxMemMusaGetDevicePermissions.  Choosing stricter modes allows the user to
 * further reduce the access with less work, since memory by default, behaves as natural
 * until the MTTX annotations instructs a tool to treat it anther way.  See strict flags
 * for more details.
 *
 * Also see mttxMemPermissionsUnbind
 */
MTTX_DECLSPEC void MTTX_API mttxMemPermissionsBind(
    mttxDomainHandle_t domain,
    mttxMemPermissionsHandle_t permissions, /* special object like MTTX_MEM_PERMISSIONS_HANDLE_PROCESS_WIDE are not supported */
    uint32_t bindScope, /* MTTX_MEM_PERMISSIONS_BIND_SCOPE_* */
    uint32_t bindFlags); /* MTTX_MEM_PERMISSIONS_BIND_FLAGS_* */

/**
 * \brief Unbind the permissions object bound to the caller thread.
 *
 * Upon unbind, the thread local permissions for a scope are restored to the default
 * behavior defined by the scope.
 */
MTTX_DECLSPEC void MTTX_API mttxMemPermissionsUnbind(
    mttxDomainHandle_t domain,
    uint32_t bindScope);

/** @} */ /*END defgroup*/

typedef enum NvtxExtMemCallbackId
{
    /* CBID 0 is invalid */
    MTTX3EXT_CBID_mttxMemHeapRegister                  = 1,
    MTTX3EXT_CBID_mttxMemHeapUnregister                = 2,
    MTTX3EXT_CBID_mttxMemHeapReset                     = 3,
    MTTX3EXT_CBID_mttxMemRegionsRegister               = 4,
    MTTX3EXT_CBID_mttxMemRegionsResize                 = 5,
    MTTX3EXT_CBID_mttxMemRegionsUnregister             = 6,
    MTTX3EXT_CBID_mttxMemRegionsName                   = 7,
    MTTX3EXT_CBID_mttxMemPermissionsAssign             = 8,
    MTTX3EXT_CBID_mttxMemPermissionsCreate             = 9,
    MTTX3EXT_CBID_mttxMemPermissionsDestroy            = 10,
    MTTX3EXT_CBID_mttxMemPermissionsReset              = 11,
    MTTX3EXT_CBID_mttxMemPermissionsBind               = 12,
    MTTX3EXT_CBID_mttxMemPermissionsUnbind             = 13,

    /* 14-16 in nvtExtImplMemMusaRt1.h */
    MTTX3EXT_CBID_mttxMemMusaGetProcessWidePermissions = 14,
    MTTX3EXT_CBID_mttxMemMusaGetDeviceWidePermissions  = 15,
    MTTX3EXT_CBID_mttxMemMusaSetPeerAccess             = 16,

    MTTX3EXT_CBID_MEM_FN_NUM                           = 17
} NvtxExtMemCallbackId;

#ifdef __GNUC__
#pragma GCC visibility push(internal)
#endif

/* Extension types are required for the implementation and the MTTX handler. */
#define MTTX_EXT_TYPES_GUARD /* Ensure other headers cannot be included directly */
#include "mttxDetail/mttxExtTypes.h"
#undef MTTX_EXT_TYPES_GUARD

#ifndef MTTX_NO_IMPL
/* Ensure other headers cannot be included directly */
#define MTTX_EXT_IMPL_MEM_GUARD
#include "mttxDetail/mttxExtImplMem_v1.h"
#undef MTTX_EXT_IMPL_MEM_GUARD
#endif /*MTTX_NO_IMPL*/

#ifdef __GNUC__
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* NVTOOLSEXTV3_MEM_V1 */
