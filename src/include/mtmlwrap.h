/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef MCCL_MTMLWRAP_H_
#define MCCL_MTMLWRAP_H_

#include "mccl.h"

//#define MCCL_MTML_DIRECT 1
#ifndef MCCL_MTML_DIRECT
#define MCCL_MTML_DIRECT 0
#endif

#if MCCL_MTML_DIRECT
#include "mtml.h"
#else
// Dynamically handle dependencies on MTML

/* Extracted from mtml.h */

#define MTML_API_VERSION            12

#define MTML_STRUCT_VERSION(data, ver) (unsigned int)(sizeof(mtml ## data ## _v ## ver ## _t) | \
                                                      (ver << 24U))

typedef struct MtmlDevice* mtmlDevice_t;
#define MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE   32

typedef enum mtmlEnableState_enum
{
    MTML_FEATURE_DISABLED    = 0,     //!< Feature disabled
    MTML_FEATURE_ENABLED     = 1      //!< Feature enabled
} mtmlEnableState_t;

typedef enum mtmlMtLinkCapability_enum
{
    MTML_MTLINK_CAP_P2P_SUPPORTED = 0,     // P2P over MTLink is supported
    MTML_MTLINK_CAP_SYSMEM_ACCESS = 1,     // Access to system memory is supported
    MTML_MTLINK_CAP_P2P_ATOMICS   = 2,     // P2P atomics are supported
    MTML_MTLINK_CAP_SYSMEM_ATOMICS= 3,     // System memory atomics are supported
    MTML_MTLINK_CAP_SLI_BRIDGE    = 4,     // SLI is supported over this link
    MTML_MTLINK_CAP_VALID         = 5,     // Link is supported on this device
    // should be last
    MTML_MTLINK_CAP_COUNT
} mtmlMtLinkCapability_t;

typedef enum {
  MTML_MTLINK_CAP_STATUS_NOT_SUPPORTED = 0,
  MTML_MTLINK_CAP_STATUS_OK
} mtmlMtLinkCapStatus_t;


typedef enum mtmlReturn_enum
{
    MTML_SUCCESS = 0,                   //!< The operation was successful
    MTML_ERROR_UNINITIALIZED = 1,       //!< MTML was not first initialized with mtmlInit()
    MTML_ERROR_INVALID_ARGUMENT = 2,    //!< A supplied argument is invalid
    MTML_ERROR_NOT_SUPPORTED = 3,       //!< The requested operation is not available on target device
    MTML_ERROR_NO_PERMISSION = 4,       //!< The current user does not have permission for operation
    MTML_ERROR_ALREADY_INITIALIZED = 5, //!< Deprecated: Multiple initializations are now allowed through ref counting
    MTML_ERROR_NOT_FOUND = 6,           //!< A query to find an object was unsuccessful
    MTML_ERROR_INSUFFICIENT_SIZE = 7,   //!< An input argument is not large enough
    MTML_ERROR_INSUFFICIENT_POWER = 8,  //!< A device's external power cables are not properly attached
    MTML_ERROR_DRIVER_NOT_LOADED = 9,   //!< Moore Threads driver is not loaded
    MTML_ERROR_TIMEOUT = 10,            //!< User provided timeout passed
    MTML_ERROR_IRQ_ISSUE = 11,          //!< Moore Threads Kernel detected an interrupt issue with a GPU
    MTML_ERROR_LIBRARY_NOT_FOUND = 12,  //!< MTML Shared Library couldn't be found or loaded
    MTML_ERROR_FUNCTION_NOT_FOUND = 13, //!< Local version of MTML doesn't implement this function
    MTML_ERROR_CORRUPTED_INFOROM = 14,  //!< infoROM is corrupted
    MTML_ERROR_GPU_IS_LOST = 15,        //!< The GPU has fallen off the bus or has otherwise become inaccessible
    MTML_ERROR_RESET_REQUIRED = 16,     //!< The GPU requires a reset before it can be used again
    MTML_ERROR_OPERATING_SYSTEM = 17,   //!< The GPU control device has been blocked by the operating system/cgroups
    MTML_ERROR_LIB_RM_VERSION_MISMATCH = 18,   //!< RM detects a driver/library version mismatch
    MTML_ERROR_IN_USE = 19,             //!< An operation cannot be performed because the GPU is currently in use
    MTML_ERROR_UNKNOWN = 999            //!< An internal driver error occurred
} mtmlReturn_t;

typedef struct mtmlPciInfo_st
{
    char busId[MTML_DEVICE_PCI_BUS_ID_BUFFER_SIZE]; //!< The tuple domain:bus:device.function PCI identifier (&amp; NULL terminator)
    unsigned int domain;             //!< The PCI domain on which the device's bus resides, 0 to 0xffff
    unsigned int bus;                //!< The bus on which the device resides, 0 to 0xff
    unsigned int device;             //!< The device's id on the bus, 0 to 31
    unsigned int pciDeviceId;        //!< The combined 16-bit device id and 16-bit vendor id

    // Added in MTML 2.285 API
    unsigned int pciSubSystemId;     //!< The 32-bit Sub System Device ID

    // Moore Threads reserved for internal use only
    unsigned int reserved0;
    unsigned int reserved1;
    unsigned int reserved2;
    unsigned int reserved3;
} mtmlPciInfo_t;

/* P2P Capability Index Status*/
typedef enum mtmlGpuP2PStatus_enum
{
    MTML_P2P_STATUS_OK     = 0,
    MTML_P2P_STATUS_CHIPSET_NOT_SUPPORED,
    MTML_P2P_STATUS_GPU_NOT_SUPPORTED,
    MTML_P2P_STATUS_IOH_TOPOLOGY_NOT_SUPPORTED,
    MTML_P2P_STATUS_DISABLED_BY_REGKEY,
    MTML_P2P_STATUS_NOT_SUPPORTED,
    MTML_P2P_STATUS_UNKNOWN
} mtmlGpuP2PStatus_t;

/* P2P Capability Index*/
typedef enum mtmlGpuP2PCapsIndex_enum
{
    MTML_P2P_CAPS_INDEX_READ = 0,
    MTML_P2P_CAPS_INDEX_WRITE,
    MTML_P2P_CAPS_INDEX_MTLINK,
    MTML_P2P_CAPS_INDEX_ATOMICS,
    MTML_P2P_CAPS_INDEX_PROP,
    MTML_P2P_CAPS_INDEX_UNKNOWN
} mtmlGpuP2PCapsIndex_t;

/**
 * Represents the type for sample value returned
 */
typedef enum mtmlValueType_enum
{
    MTML_VALUE_TYPE_DOUBLE = 0,
    MTML_VALUE_TYPE_UNSIGNED_INT = 1,
    MTML_VALUE_TYPE_UNSIGNED_LONG = 2,
    MTML_VALUE_TYPE_UNSIGNED_LONG_LONG = 3,
    MTML_VALUE_TYPE_SIGNED_LONG_LONG = 4,

    // Keep this last
    MTML_VALUE_TYPE_COUNT
}mtmlValueType_t;


/**
 * Union to represent different types of Value
 */
typedef union mtmlValue_st
{
    double dVal;                    //!< If the value is double
    unsigned int uiVal;             //!< If the value is unsigned int
    unsigned long ulVal;            //!< If the value is unsigned long
    unsigned long long ullVal;      //!< If the value is unsigned long long
    signed long long sllVal;        //!< If the value is signed long long
}mtmlValue_t;

/**
 * Field Identifiers.
 *
 * All Identifiers pertain to a device. Each ID is only used once and is guaranteed never to change.
 */

/* MTLink Speed */
#define MTML_FI_DEV_MTLINK_SPEED_MBPS_COMMON 90  //!< Common MTLink Speed in MBps for active links
#define MTML_FI_DEV_MTLINK_LINK_COUNT        91  //!< Number of MTLinks present on the device

/**
 * Remote device MTLink ID
 *
 * Link ID needs to be specified in the scopeId field in mtmlFieldValue_t.
 */
#define MTML_FI_DEV_MTLINK_REMOTE_MTLINK_ID     146 //!< Remote device MTLink ID

/**
 * MTSwitch: connected MTLink count
 */
#define MTML_FI_DEV_NVSWITCH_CONNECTED_LINK_COUNT   147  //!< Number of MTLinks connected to MTSwitch

#define MTML_FI_DEV_MTLINK_GET_SPEED                  164
#define MTML_FI_DEV_MTLINK_GET_STATE                  165
#define MTML_FI_DEV_MTLINK_GET_VERSION                166

#define MTML_FI_DEV_C2C_LINK_COUNT                    170 //!< Number of C2C Links present on the device
#define MTML_FI_DEV_C2C_LINK_GET_STATUS               171 //!< C2C Link Status 0=INACTIVE 1=ACTIVE
#define MTML_FI_DEV_C2C_LINK_GET_MAX_BW               172 //!< C2C Link Speed in MBps for active links

#define MTML_FI_MAX 173 //!< One greater than the largest field ID defined above

/**
 * Information for a Field Value Sample
 */
typedef struct mtmlFieldValue_st
{
    unsigned int fieldId;       //!< ID of the MTML field to retrieve. This must be set before any call that uses this struct. See the constants starting with MTML_FI_ above.
    unsigned int scopeId;       //!< Scope ID can represent data used by MTML depending on fieldId's context. For example, for MTLink throughput counter data, scopeId can represent linkId.
    long long timestamp;        //!< CPU Timestamp of this value in microseconds since 1970
    long long latencyUsec;      //!< How long this field value took to update (in usec) within MTML. This may be averaged across several fields that are serviced by the same driver call.
    mtmlValueType_t valueType;  //!< Type of the value stored in value
    mtmlReturn_t mtmlReturn;    //!< Return code for retrieving this value. This must be checked before looking at value, as value is undefined if mtmlReturn != MTML_SUCCESS
    mtmlValue_t value;          //!< Value for this field. This is only valid if mtmlReturn == MTML_SUCCESS
} mtmlFieldValue_t;


#define MTML_GPU_FABRIC_UUID_LEN 16

#define MTML_GPU_FABRIC_STATE_NOT_SUPPORTED 0
#define MTML_GPU_FABRIC_STATE_NOT_STARTED   1
#define MTML_GPU_FABRIC_STATE_IN_PROGRESS   2
#define MTML_GPU_FABRIC_STATE_COMPLETED     3

typedef unsigned char mtmlGpuFabricState_t;

typedef struct {
    unsigned char        clusterUuid[MTML_GPU_FABRIC_UUID_LEN]; //!< Uuid of the cluster to which this GPU belongs
    mtmlReturn_t         status;                                //!< Error status, if any. Must be checked only if state returns "complete".
    unsigned int         cliqueId;                              //!< ID of the fabric clique to which this GPU belongs
    mtmlGpuFabricState_t state;                                 //!< Current state of GPU registration process
} mtmlGpuFabricInfo_t;

#define MTML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_NOT_SUPPORTED 0
#define MTML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_TRUE          1
#define MTML_GPU_FABRIC_HEALTH_MASK_DEGRADED_BW_FALSE         2

#define MTML_GPU_FABRIC_HEALTH_MASK_SHIFT_DEGRADED_BW 0
#define MTML_GPU_FABRIC_HEALTH_MASK_WIDTH_DEGRADED_BW 0x11

/**
 * GPU Fabric Health Status Mask for various fields can be obtained
 * using the below macro.
 * Ex - MTML_GPU_FABRIC_HEALTH_GET(var, _DEGRADED_BW)
 */
#define MTML_GPU_FABRIC_HEALTH_GET(var, type)             \
    (((var) >> MTML_GPU_FABRIC_HEALTH_MASK_SHIFT##type) & \
     (MTML_GPU_FABRIC_HEALTH_MASK_WIDTH##type))

/**
 * GPU Fabric Health Status Mask for various fields can be tested
 * using the below macro.
 * Ex - MTML_GPU_FABRIC_HEALTH_TEST(var, _DEGRADED_BW, _TRUE)
 */
#define MTML_GPU_FABRIC_HEALTH_TEST(var, type, val) \
    (MTML_GPU_FABRIC_HEALTH_GET(var, type) ==       \
     MTML_GPU_FABRIC_HEALTH_MASK##type##val)

/**
* GPU Fabric information (v2).
*
* Version 2 adds the \ref mtmlGpuFabricInfo_v2_t.version field
* to the start of the structure, and the \ref mtmlGpuFabricInfo_v2_t.healthMask
* field to the end. This structure is not backwards-compatible with
* \ref mtmlGpuFabricInfo_t.
*/
typedef struct {
    unsigned int         version;                               //!< Structure version identifier (set to \ref mtmlGpuFabricInfo_v2)
    unsigned char        clusterUuid[MTML_GPU_FABRIC_UUID_LEN]; //!< Uuid of the cluster to which this GPU belongs
    mtmlReturn_t         status;                                //!< Error status, if any. Must be checked only if state returns "complete".
    unsigned int         cliqueId;                              //!< ID of the fabric clique to which this GPU belongs
    mtmlGpuFabricState_t state;                                 //!< Current state of GPU registration process
    unsigned int         healthMask;                            //!< GPU Fabric health Status Mask
} mtmlGpuFabricInfo_v2_t;

typedef mtmlGpuFabricInfo_v2_t mtmlGpuFabricInfoV_t;

/**
* Version identifier value for \ref mtmlGpuFabricInfo_v2_t.version.
*/
#define mtmlGpuFabricInfo_v2 MTML_STRUCT_VERSION(GpuFabricInfo, 2)

/**
 * Structure to store platform information (v2)
 */
typedef struct
{
    unsigned int version;                       //!< the API version number
    unsigned char ibGuid[16];                   //!< Infiniband GUID reported by platform (for Blackwell, ibGuid is 8 bytes so indices 8-15 are zero)
    unsigned char chassisSerialNumber[16];      //!< Serial number of the chassis containing this GPU (for Blackwell it is 13 bytes so indices 13-15 are zero)
    unsigned char slotNumber;                   //!< The slot number in the chassis containing this GPU (includes switches)
    unsigned char trayIndex;                    //!< The tray index within the compute slots in the chassis containing this GPU (does not include switches)
    unsigned char hostId;                       //!< Index of the node within the slot containing this GPU
    unsigned char peerType;                     //!< Platform indicated MTLink-peer type (e.g. switch present or not)
    unsigned char moduleId;                     //!< ID of this GPU within the node
} mtmlPlatformInfo_v2_t;

typedef mtmlPlatformInfo_v2_t mtmlPlatformInfo_t;
#define mtmlPlatformInfo_v2 MTML_STRUCT_VERSION(PlatformInfo, 2)

/**
 * Confidential Compute Feature Status values
 */
#define MTML_CC_SYSTEM_FEATURE_DISABLED 0
#define MTML_CC_SYSTEM_FEATURE_ENABLED  1

typedef struct mtmlConfComputeSystemState_st {
    unsigned int environment;
    unsigned int ccFeature;
    unsigned int devToolsMode;
} mtmlConfComputeSystemState_t;

/**
 * Confidential Compute Multigpu mode values
 */
#define MTML_CC_SYSTEM_MULTIGPU_NONE 0
#define MTML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE 1
#define MTML_CC_SYSTEM_MULTIGPU_MTLE 2

/**
 * Confidential Compute System settings
 */
typedef struct {
    unsigned int version;
    unsigned int environment;
    unsigned int ccFeature;
    unsigned int devToolsMode;
    unsigned int multiGpuMode;
} mtmlSystemConfComputeSettings_v1_t;

typedef mtmlSystemConfComputeSettings_v1_t mtmlSystemConfComputeSettings_t;
#define mtmlSystemConfComputeSettings_v1 MTML_STRUCT_VERSION(SystemConfComputeSettings, 1)

/* End of mtml.h */
#endif // MCCL_MTML_DIRECT

constexpr int mcclMtmlMaxDevices = 32;
struct mcclMtmlDeviceInfo {
  mtmlDevice_t handle;
  int computeCapabilityMajor, computeCapabilityMinor;
};
struct mcclMtmlDevicePairInfo {
  mtmlGpuP2PStatus_t p2pStatusRead, p2pStatusWrite;
};
extern int mcclMtmlDeviceCount;
extern mcclMtmlDeviceInfo mcclMtmlDevices[mcclMtmlMaxDevices];
extern mcclMtmlDevicePairInfo mcclMtmlDevicePairs[mcclMtmlMaxDevices][mcclMtmlMaxDevices];

struct mcclMtmlCCStatus {
    bool CCEnabled;
    bool multiGpuProtectedPCIE;
    bool multiGpuMTLE;
};

typedef struct MtmlLibrary MtmlLibrary;

// All mcclMtmlFoo() functions call mcclMtmlEnsureInitialized() implicitly.
// Outsiders need only call it if they want to inspect the mcclMtml global
// tables above.
mcclResult_t mcclMtmlEnsureInitialized(MtmlLibrary** mtmlLib);

mcclResult_t mcclMtmlDeviceGetHandleByPciBusId(const char* pciBusId, mtmlDevice_t* device);
mcclResult_t mcclMtmlDeviceGetIndex(const mtmlDevice_t device, unsigned int* index);
mcclResult_t mcclMtmlDeviceGetHandleByIndex(unsigned int index, mtmlDevice_t *device);
mcclResult_t mcclMtmlDeviceGetMtLinkState(mtmlDevice_t device, unsigned int link, mtmlEnableState_t *isActive);
mcclResult_t mcclMtmlDeviceGetMtLinkRemotePciInfo(mtmlDevice_t device, unsigned int link, mtmlPciInfo_t *pci);
mcclResult_t mcclMtmlDeviceGetMtLinkCapability(mtmlDevice_t device, unsigned int link, mtmlMtLinkCapability_t capability, unsigned int *capResult);
mcclResult_t mcclMtmlDeviceGetMusaComputeCapability(mtmlDevice_t device, int* major, int* minor);
mcclResult_t mcclMtmlDeviceGetP2PStatus(mtmlDevice_t device1, mtmlDevice_t device2, mtmlGpuP2PCapsIndex_t p2pIndex, mtmlGpuP2PStatus_t* p2pStatus);
mcclResult_t mcclMtmlDeviceGetFieldValues(mtmlDevice_t device, int valuesCount, mtmlFieldValue_t *values);
mcclResult_t mcclMtmlDeviceGetGpuFabricInfoV(mtmlDevice_t device, mtmlGpuFabricInfoV_t* gpuFabricInfo, const char* pciBusId = nullptr);
mcclResult_t mcclMtmlDeviceGetPlatformInfo(mtmlDevice_t device, mtmlPlatformInfo_t *plaformInfo);
mcclResult_t mcclMtmlGetCCStatus(struct mcclMtmlCCStatus *status);

#endif // End include guard
