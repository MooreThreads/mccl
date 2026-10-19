/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL are Copyright (c) 2025-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
* Copyright 2009-2022  NVIDIA Corporation.  All rights reserved.
*
* Licensed under the Apache License v2.0 with LLVM Exceptions.
* See https://llvm.org/LICENSE.txt for license information.
* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
*/

/** \file nvToolsExt.h
 */

/* ========================================================================= */
/** \mainpage
 * \tableofcontents
 * \section INTRODUCTION Introduction
 *
 * The NVIDIA Tools Extension library is a set of functions that a
 * developer can use to provide additional information to tools.
 * The additional information is used by the tool to improve
 * analysis and visualization of data.
 *
 * The library introduces close to zero overhead if no tool is
 * attached to the application.  The overhead when a tool is
 * attached is specific to the tool.
 *
 * \section INITIALIZATION_SECTION Initialization
 *
 * Typically the tool's library that plugs into NVTX is indirectly
 * loaded via enviromental properties that are platform specific.
 * For some platform or special cases, the user may be required
 * to instead explicity initialize instead though.   This can also
 * be helpful to control when the API loads a tool's library instead
 * of what would typically be the first function call to emit info.
 * For these rare case, see \ref INITIALIZATION for additional information.
 *
 * \section MARKERS_AND_RANGES Markers and Ranges
 *
 * Markers and ranges are used to describe events at a specific time (markers)
 * or over a time span (ranges) during the execution of the application
 * respectively.
 *
 * \subsection MARKERS Markers
 *
 * Markers denote specific moments in time.
 *
 *
 * See \ref DOMAINS and \ref EVENT_ATTRIBUTES for additional information on
 * how to specify the domain.
 *
 * \subsection THREAD_RANGES Thread Ranges
 *
 * Thread ranges denote nested time ranges. Nesting is maintained per thread
 * per domain and does not require any additional correlation mechanism. The
 * duration of a thread range is defined by the corresponding pair of
 * nvtxRangePush* to nvtxRangePop API calls.
 *
 * See \ref DOMAINS and \ref EVENT_ATTRIBUTES for additional information on
 * how to specify the domain.
 *
 * \subsection PROCESS_RANGES Process Ranges
 *
 * Process ranges denote a time span that can expose arbitrary concurrency, as
 * opposed to thread ranges that only support nesting. In addition the range
 * start event can happen on a different thread than the end marker. For the
 * correlation of a start/end pair an unique correlation ID is used that is
 * returned from the start API call and needs to be passed into the end API
 * call.
 *
 * \subsection EVENT_ATTRIBUTES Event Attributes
 *
 * \ref MARKERS_AND_RANGES can be annotated with various attributes to provide
 * additional information for an event or to guide the tool's visualization of
 * the data. Each of the attributes is optional and if left unused the
 * attributes fall back to a default value. The attributes include:
 * - color
 * - category
 *
 * To specify any attribute other than the text message, the \ref
 * EVENT_ATTRIBUTE_STRUCTURE "Event Attribute Structure" must be used.
 *
 * \section DOMAINS Domains
 *
 * Domains enable developers to scope annotations. By default all events and
 * annotations are in the default domain. Additional domains can be registered.
 * This allows developers to scope markers, ranges, and resources names to
 * avoid conflicts.
 *
 * The function ::nvtxDomainCreateA or ::nvtxDomainCreateW is used to create
 * a named domain.
 *
 * Each domain maintains its own
 * - categories
 * - thread range stacks
 * - registered strings
 *
 * The function ::nvtxDomainDestroy marks the end of the domain. Destroying
 * a domain unregisters and destroys all objects associated with it such as
 * registered strings, resource objects, named categories, and started ranges.
 *
 * \section RESOURCE_NAMING Resource Naming
 *
 * This section covers calls that allow to annotate objects with user-provided
 * names in order to allow for a better analysis of complex trace data. All of
 * the functions take the handle or the ID of the object to name and the name.
 * The functions can be called multiple times during the execution of an
 * application, however, in that case it is implementation dependent which
 * name will be reported by the tool.
 *
 * \subsection CATEGORY_NAMING Category Naming
 *
 * Some function in this library support associating an integer category
 * to enable filtering and sorting.  The category naming functions allow
 * the application to associate a user friendly name with the integer
 * category.  Support for domains have been added in NVTX_VERSION_2 to
 * avoid collisions when domains are developed independantly.
 *
 * \subsection RESOURCE_OBJECTS Resource Objects
 *
 * Resource objects are a generic mechanism for attaching data to an application
 * resource.  The identifier field makes the association to a pointer or handle,
 * while the type field helps provide deeper understanding of the identifier as
 * well as enabling differentiation in cases where handles generated by different
 * APIs may collide.  The resource object may also have an associated message to
 * associate with the application resource, enabling further annotation of this
 * object and how it is used.
 *
 * The resource object was introduced in NVTX_VERSION_2 to supersede existing naming
 * functions and allow the application resource identified by those functions to be
 * associated to a domain.  The other naming functions are still supported for backward
 * compatibility but will be associated only to the default domain.
 *
 * \subsection RESOURCE_NAMING_OS Resource Naming
 *
 * Some operating system resources creation APIs do not support providing a user friendly
 * name, such as some OS thread creation APIs.  This API support resource naming though
 * both through resource objects and functions following the pattern
 * nvtxName[RESOURCE_TYPE][A|W](identifier, name).  Resource objects introduced in NVTX_VERSION 2
 * supersede the other functions with a a more general method of assigning names to OS resources,
 * along with associating them to domains too.  The older nvtxName* functions are only associated
 * with the default domain.
 * \section EXTENSIONS Optional Extensions
 * Optional extensions will either appear within the existing sections the extend or appear
 * in the "Related Pages" when they introduce new concepts.
 */

 /**
 * Tools Extension API version
 */

#if defined(MTTX_VERSION) && MTTX_VERSION < 3
#error "Trying to #include MTTX version 3 in a source file where an older MTTX version has already been included.  If you are not directly using MTTX (the Moore Threads Tools Extension library), you are getting this error because libraries you are using have included different versions of MTTX.  Suggested solutions are: (1) reorder #includes so the newest MTTX version is included first, (2) avoid using the conflicting libraries in the same .c/.cpp file, or (3) update the library using the older MTTX version to use the newer version instead."
#endif

/* Header guard */
#if !defined(MTTX_VERSION)
#define MTTX_VERSION 3

#if defined(_MSC_VER)
#define MTTX_API __stdcall
#define MTTX_INLINE_STATIC __inline static
#else /*defined(__GNUC__)*/
#define MTTX_API
#if defined(__cplusplus) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L)
#define MTTX_INLINE_STATIC inline static
#else
#define MTTX_INLINE_STATIC __inline__ static
#endif
#endif /* Platform */

#if defined(MTTX_NO_IMPL)
/* When omitting implementation, avoid declaring functions inline */
/* without definitions, since this causes compiler warnings. */
#define MTTX_DECLSPEC
#elif defined(MTTX_EXPORT_API)
/* Allow overriding definition of MTTX_DECLSPEC when exporting API. */
/* Default is empty, meaning non-inline with external linkage. */
#if !defined(MTTX_DECLSPEC)
#define MTTX_DECLSPEC
#endif
#else
/* Normal MTTX usage defines the MTTX API inline with static */
/* (internal) linkage. */
#define MTTX_DECLSPEC MTTX_INLINE_STATIC
#endif

#include "mttxDetail/mttxLinkOnce.h"

#define MTTX_VERSIONED_IDENTIFIER_L3(NAME, VERSION) NAME##_v##VERSION
#define MTTX_VERSIONED_IDENTIFIER_L2(NAME, VERSION) MTTX_VERSIONED_IDENTIFIER_L3(NAME, VERSION)
#define MTTX_VERSIONED_IDENTIFIER(NAME) MTTX_VERSIONED_IDENTIFIER_L2(NAME, MTTX_VERSION)

/**
 * The mtToolsExt library depends on stdint.h.  If the build tool chain in use
 * does not include stdint.h then define MTTX_STDINT_TYPES_ALREADY_DEFINED
 * and define the following types:
 * <ul>
 *   <li>uint8_t
 *   <li>int8_t
 *   <li>uint16_t
 *   <li>int16_t
 *   <li>uint32_t
 *   <li>int32_t
 *   <li>uint64_t
 *   <li>int64_t
 *   <li>uintptr_t
 *   <li>intptr_t
 * </ul>
 * #define MTTX_STDINT_TYPES_ALREADY_DEFINED if you are using your own header file.
 */
#ifndef MTTX_STDINT_TYPES_ALREADY_DEFINED
#include <stdint.h>
#endif

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

/**
* Result Codes
*/

#define MTTX_SUCCESS 0
#define MTTX_FAIL 1
#define MTTX_ERR_INIT_LOAD_PROPERTY 2
#define MTTX_ERR_INIT_ACCESS_LIBRARY 3
#define MTTX_ERR_INIT_LOAD_LIBRARY 4
#define MTTX_ERR_INIT_MISSING_LIBRARY_ENTRY_POINT 5
#define MTTX_ERR_INIT_FAILED_LIBRARY_ENTRY_POINT 6
#define MTTX_ERR_NO_INJECTION_LIBRARY_AVAILABLE 7

/**
 * Size of the mttxEventAttributes_t structure.
 */
#define MTTX_EVENT_ATTRIB_STRUCT_SIZE ( (uint16_t)( sizeof(mttxEventAttributes_t) ) )

#define MTTX_NO_PUSH_POP_TRACKING ((int)-2)

typedef uint64_t mttxRangeId_t;

/* Forward declaration of opaque domain registration structure */
struct mttxDomainRegistration_st;
typedef struct mttxDomainRegistration_st mttxDomainRegistration;

/* \brief Domain Handle Structure.
* \anchor DOMAIN_HANDLE_STRUCTURE
*
* This structure is opaque to the user and is used as a handle to reference
* a domain.  This type is returned from tools when using the MTTX API to
* create a domain.
*
*/
typedef mttxDomainRegistration* mttxDomainHandle_t;

/* Forward declaration of opaque string registration structure */
struct mttxStringRegistration_st;
typedef struct mttxStringRegistration_st mttxStringRegistration;

/* \brief Registered String Handle Structure.
* \anchor REGISTERED_STRING_HANDLE_STRUCTURE
*
* This structure is opaque to the user and is used as a handle to reference
* a registered string.  This type is returned from tools when using the MTTX
* API to create a registered string.
*
*/
typedef mttxStringRegistration* mttxStringHandle_t;

/* ========================================================================= */
/** \defgroup GENERAL General
 * @{
 */

/** ---------------------------------------------------------------------------
 * Color Types
 * ------------------------------------------------------------------------- */
typedef enum mttxColorType_t
{
    MTTX_COLOR_UNKNOWN  = 0,                 /**< Color attribute is unused. */
    MTTX_COLOR_ARGB     = 1                  /**< An ARGB color is provided. */
} mttxColorType_t;

/** ---------------------------------------------------------------------------
 * Message Types
 * ------------------------------------------------------------------------- */
typedef enum mttxMessageType_t
{
    MTTX_MESSAGE_UNKNOWN          = 0,    /**< Message attribute is unused. */
    MTTX_MESSAGE_TYPE_ASCII       = 1,    /**< A character sequence is used as payload. */
    MTTX_MESSAGE_TYPE_UNICODE     = 2,     /**< A wide character sequence is used as payload. */
    /* MTTX_VERSION_2 */
    MTTX_MESSAGE_TYPE_REGISTERED  = 3,    /**< A unique string handle that was registered
                                                with \ref mttxDomainRegisterStringA() or
                                                \ref mttxDomainRegisterStringW(). */
} mttxMessageType_t;

typedef union mttxMessageValue_t
{
    const char* ascii;
    const wchar_t* unicode;
    /* MTTX_VERSION_2 */
    mttxStringHandle_t registered;
} mttxMessageValue_t;


/** @} */ /*END defgroup*/
/* ------------------------------------------------------------------------- */
/** \brief Force initialization (optional)
*
* Force MTTX library to initialize.  The first call to any MTTX API function
* will automatically initialize the entire API.  This can make the first call
* much slower than subsequent calls.  In applications where the first call to
* MTTX may be in a performance-critical section, calling mttxInitialize before
* any performance-critical sections will ensure MTTX initialization occurs at
* an acceptable time.  Since mttxInitialize takes no parameters and has no
* expected behavior besides initialization, it is convenient to add a call to
* mttxInitialize in MTTX-instrumented applications that need to force earlier
* initialization without changing any other code.  For example, if an app's
* first MTTX call is mttxDomainCreate, and it is difficult to move that call
* earlier because the domain handle must be stored in an object only created
* at that point, adding a call to mttxInitialize at the top of main() will
* ensure the later call to mttxDomainCreate is as fast as possible.
*
* \version \MTTX_VERSION_3
*
* \param reserved - must be zero or NULL.
*
* @{ */
MTTX_DECLSPEC void MTTX_API mttxInitialize(const void* reserved);
/** @} */


/** @} */ /*END defgroup*/

/* ========================================================================= */
/** \defgroup EVENT_ATTRIBUTES Event Attributes
* @{
*/

/** ---------------------------------------------------------------------------
* Payload Types
* ------------------------------------------------------------------------- */
typedef enum mttxPayloadType_t
{
    MTTX_PAYLOAD_UNKNOWN = 0,   /**< Payload attribute is unused. */
    MTTX_PAYLOAD_TYPE_UNSIGNED_INT64 = 1,   /**< A 64 bit unsigned integer value is used as payload. */
    MTTX_PAYLOAD_TYPE_INT64 = 2,   /**< A 64 bit signed integer value is used as payload. */
    MTTX_PAYLOAD_TYPE_DOUBLE = 3,   /**< A 64 bit floating point value is used as payload. */
    /* MTTX_VERSION_2 */
    MTTX_PAYLOAD_TYPE_UNSIGNED_INT32 = 4,   /**< A 32 bit floating point value is used as payload. */
    MTTX_PAYLOAD_TYPE_INT32 = 5,   /**< A 32 bit floating point value is used as payload. */
    MTTX_PAYLOAD_TYPE_FLOAT = 6    /**< A 32 bit floating point value is used as payload. */
} mttxPayloadType_t;

/** \brief Event Attribute Structure.
 * \anchor EVENT_ATTRIBUTE_STRUCTURE
 *
 * This structure is used to describe the attributes of an event. The layout of
 * the structure is defined by a specific version of the tools extension
 * library and can change between different versions of the Tools Extension
 * library.
 *
 * \par Initializing the Attributes
 *
 * The caller should always perform the following three tasks when using
 * attributes:
 * <ul>
 *    <li>Zero the structure
 *    <li>Set the version field
 *    <li>Set the size field
 * </ul>
 *
 * Zeroing the structure sets all the event attributes types and values
 * to the default value.
 *
 * The version and size field are used by the Tools Extension
 * implementation to handle multiple versions of the attributes structure.
 *
 * It is recommended that the caller use one of the following to methods
 * to initialize the event attributes structure:
 *
 * \par Method 1: Initializing mttxEventAttributes for future compatibility
 * \code
 * mttxEventAttributes_t eventAttrib = {0};
 * eventAttrib.version = MTTX_VERSION;
 * eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
 * \endcode
 *
 * \par Method 2: Initializing mttxEventAttributes for a specific version
 * \code
 * mttxEventAttributes_t eventAttrib = {0};
 * eventAttrib.version = 1;
 * eventAttrib.size = (uint16_t)(sizeof(mttxEventAttributes_v1));
 * \endcode
 *
 * If the caller uses Method 1 it is critical that the entire binary
 * layout of the structure be configured to 0 so that all fields
 * are initialized to the default value.
 *
 * The caller should either use both MTTX_VERSION and
 * MTTX_EVENT_ATTRIB_STRUCT_SIZE (Method 1) or use explicit values
 * and a versioned type (Method 2).  Using a mix of the two methods
 * will likely cause either source level incompatibility or binary
 * incompatibility in the future.
 *
 * \par Settings Attribute Types and Values
 *
 *
 * \par Example:
 * \code
 * // Initialize
 * mttxEventAttributes_t eventAttrib = {0};
 * eventAttrib.version = MTTX_VERSION;
 * eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
 *
 * // Configure the Attributes
 * eventAttrib.colorType = MTTX_COLOR_ARGB;
 * eventAttrib.color = 0xFF880000;
 * eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
 * eventAttrib.message.ascii = "Example";
 * \endcode
 *
 * In the example the caller does not have to set the value of
 * \ref ::mttxEventAttributes_v2::category or
 * \ref ::mttxEventAttributes_v2::payload as these fields were set to
 * the default value by {0}.
 * \sa
 * ::mttxDomainMarkEx
 * ::mttxDomainRangeStartEx
 * ::mttxDomainRangePushEx
 */
typedef struct mttxEventAttributes_v2
{
    /**
    * \brief Version flag of the structure.
    *
    * Needs to be set to MTTX_VERSION to indicate the version of MTTX APIs
    * supported in this header file. This can optionally be overridden to
    * another version of the tools extension library.
    */
    uint16_t version;

    /**
    * \brief Size of the structure.
    *
    * Needs to be set to the size in bytes of the event attribute
    * structure used to specify the event.
    */
    uint16_t size;

    /**
     * \brief ID of the category the event is assigned to.
     *
     * A category is a user-controlled ID that can be used to group
     * events.  The tool may use category IDs to improve filtering or
     * enable grouping of events in the same category. The functions
     * \ref ::mttxNameCategoryA or \ref ::mttxNameCategoryW can be used
     * to name a category.
     *
     * Default Value is 0
     */
    uint32_t category;

    /** \brief Color type specified in this attribute structure.
     *
     * Defines the color format of the attribute structure's \ref COLOR_FIELD
     * "color" field.
     *
     * Default Value is MTTX_COLOR_UNKNOWN
     */
    int32_t colorType;              /* mttxColorType_t */

    /** \brief Color assigned to this event. \anchor COLOR_FIELD
     *
     * The color that the tool should use to visualize the event.
     */
    uint32_t color;

    /**
     * \brief Payload type specified in this attribute structure.
     *
     * Defines the payload format of the attribute structure's \ref PAYLOAD_FIELD
     * "payload" field.
     *
     * Default Value is MTTX_PAYLOAD_UNKNOWN
     */
    int32_t payloadType;            /* mttxPayloadType_t */

    int32_t reserved0;

    /**
     * \brief Payload assigned to this event. \anchor PAYLOAD_FIELD
     *
     * A numerical value that can be used to annotate an event. The tool could
     * use the payload data to reconstruct graphs and diagrams.
     */
    union payload_t
    {
        uint64_t ullValue;
        int64_t llValue;
        double dValue;
        /* MTTX_VERSION_2 */
        uint32_t uiValue;
        int32_t iValue;
        float fValue;
    } payload;

    /** \brief Message type specified in this attribute structure.
     *
     * Defines the message format of the attribute structure's \ref MESSAGE_FIELD
     * "message" field.
     *
     * Default Value is MTTX_MESSAGE_UNKNOWN
     */
    int32_t messageType;            /* mttxMessageType_t */

    /** \brief Message assigned to this attribute structure. \anchor MESSAGE_FIELD
     *
     * The text message that is attached to an event.
     */
    mttxMessageValue_t message;

} mttxEventAttributes_v2;

typedef struct mttxEventAttributes_v2 mttxEventAttributes_t;

/** @} */ /*END defgroup*/
/* ========================================================================= */
/** \defgroup MARKERS_AND_RANGES Markers and Ranges
 *
 * See \ref MARKERS_AND_RANGES for more details
 *
 * @{
 */

/** \name Marker */

/* ------------------------------------------------------------------------- */
/** \brief Marks an instantaneous event in the application.
*
* A marker can contain a text message or specify additional information
* using the event attributes structure.  These attributes include a text
* message, color, category, and a payload. Each of the attributes is optional
* and can only be sent out using the \ref mttxDomainMarkEx function.
*
* mttxDomainMarkEx(NULL, event) is equivalent to calling
* mttxMarkEx(event).
*
* \param domain    - The domain of scoping the category.
* \param eventAttrib - The event attribute structure defining the marker's
* attribute types and attribute values.
*
* \sa
* ::mttxMarkEx
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC void MTTX_API mttxDomainMarkEx(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Marks an instantaneous event in the application.
 *
 * A marker can contain a text message or specify additional information
 * using the event attributes structure.  These attributes include a text
 * message, color, category, and a payload. Each of the attributes is optional
 * and can only be sent out using the \ref mttxMarkEx function.
 * If \ref mttxMarkA or \ref mttxMarkW are used to specify the marker
 * or if an attribute is unspecified then a default value will be used.
 *
 * \param eventAttrib - The event attribute structure defining the marker's
 * attribute types and attribute values.
 *
 * \par Example:
 * \code
 * // zero the structure
 * mttxEventAttributes_t eventAttrib = {0};
 * // set the version and the size information
 * eventAttrib.version = MTTX_VERSION;
 * eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
 * // configure the attributes.  0 is the default for all attributes.
 * eventAttrib.colorType = MTTX_COLOR_ARGB;
 * eventAttrib.color = 0xFF880000;
 * eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
 * eventAttrib.message.ascii = "Example mttxMarkEx";
 * mttxMarkEx(&eventAttrib);
 * \endcode
 *
 * \sa
 * ::mttxDomainMarkEx
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxMarkEx(const mttxEventAttributes_t* eventAttrib);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Marks an instantaneous event in the application.
 *
 * A marker created using \ref mttxMarkA or \ref mttxMarkW contains only a
 * text message.
 *
 * \param message     - The message associated to this marker event.
 *
 * \par Example:
 * \code
 * mttxMarkA("Example mttxMarkA");
 * mttxMarkW(L"Example mttxMarkW");
 * \endcode
 *
 * \sa
 * ::mttxDomainMarkEx
 * ::mttxMarkEx
 *
 * \version \MTTX_VERSION_0
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxMarkA(const char* message);
MTTX_DECLSPEC void MTTX_API mttxMarkW(const wchar_t* message);
/** @} */


/** \name Process Ranges */

/* ------------------------------------------------------------------------- */
/** \brief Starts a process range in a domain.
*
* \param domain    - The domain of scoping the category.
* \param eventAttrib - The event attribute structure defining the range's
* attribute types and attribute values.
*
* \return The unique ID used to correlate a pair of Start and End events.
*
* \remarks Ranges defined by Start/End can overlap.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("my domain");
* mttxEventAttributes_t eventAttrib = {0};
* eventAttrib.version = MTTX_VERSION;
* eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
* eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
* eventAttrib.message.ascii = "my range";
* mttxRangeId_t rangeId = mttxDomainRangeStartEx(&eventAttrib);
* // ...
* mttxDomainRangeEnd(rangeId);
* \endcode
*
* \sa
* ::mttxDomainRangeEnd
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxDomainRangeStartEx(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Starts a process range.
 *
 * \param eventAttrib - The event attribute structure defining the range's
 * attribute types and attribute values.
 *
 * \return The unique ID used to correlate a pair of Start and End events.
 *
 * \remarks Ranges defined by Start/End can overlap.
 *
 * \par Example:
 * \code
 * mttxEventAttributes_t eventAttrib = {0};
 * eventAttrib.version = MTTX_VERSION;
 * eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
 * eventAttrib.category = 3;
 * eventAttrib.colorType = MTTX_COLOR_ARGB;
 * eventAttrib.color = 0xFF0088FF;
 * eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
 * eventAttrib.message.ascii = "Example Range";
 * mttxRangeId_t rangeId = mttxRangeStartEx(&eventAttrib);
 * // ...
 * mttxRangeEnd(rangeId);
 * \endcode
 *
 * \sa
 * ::mttxRangeEnd
 * ::mttxDomainRangeStartEx
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxRangeStartEx(const mttxEventAttributes_t* eventAttrib);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Starts a process range.
 *
 * \param message     - The event message associated to this range event.
 *
 * \return The unique ID used to correlate a pair of Start and End events.
 *
 * \remarks Ranges defined by Start/End can overlap.
 *
 * \par Example:
 * \code
 * mttxRangeId_t r1 = mttxRangeStartA("Range 1");
 * mttxRangeId_t r2 = mttxRangeStartW(L"Range 2");
 * mttxRangeEnd(r1);
 * mttxRangeEnd(r2);
 * \endcode
 *
 * \sa
 * ::mttxRangeEnd
 * ::mttxRangeStartEx
 * ::mttxDomainRangeStartEx
 *
 * \version \MTTX_VERSION_0
 * @{ */
MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxRangeStartA(const char* message);
MTTX_DECLSPEC mttxRangeId_t MTTX_API mttxRangeStartW(const wchar_t* message);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Ends a process range.
*
* \param domain - The domain
* \param id - The correlation ID returned from a mttxRangeStart call.
*
* \remarks This function is offered completeness but is an alias for ::mttxRangeEnd.
* It does not need a domain param since that is associated iwth the range ID at ::mttxDomainRangeStartEx
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("my domain");
* mttxEventAttributes_t eventAttrib = {0};
* eventAttrib.version = MTTX_VERSION;
* eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
* eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
* eventAttrib.message.ascii = "my range";
* mttxRangeId_t rangeId = mttxDomainRangeStartEx(&eventAttrib);
* // ...
* mttxDomainRangeEnd(rangeId);
* \endcode
*
* \sa
* ::mttxDomainRangeStartEx
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC void MTTX_API mttxDomainRangeEnd(mttxDomainHandle_t domain, mttxRangeId_t id);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Ends a process range.
 *
 * \param id - The correlation ID returned from an mttxRangeStart call.
 *
 * \sa
 * ::mttxDomainRangeStartEx
 * ::mttxRangeStartEx
 * ::mttxRangeStartA
 * ::mttxRangeStartW
 *
 * \version \MTTX_VERSION_0
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxRangeEnd(mttxRangeId_t id);
/** @} */

/** \name Thread Ranges */

/* ------------------------------------------------------------------------- */
/** \brief Starts a nested thread range.
*
* \param domain    - The domain of scoping.
* \param eventAttrib - The event attribute structure defining the range's
* attribute types and attribute values.
*
* \return The 0 based level of range being started. This value is scoped to the domain.
* If an error occurs, a negative value is returned.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("example domain");
* mttxEventAttributes_t eventAttrib = {0};
* eventAttrib.version = MTTX_VERSION;
* eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
* eventAttrib.colorType = MTTX_COLOR_ARGB;
* eventAttrib.color = 0xFFFF0000;
* eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
* eventAttrib.message.ascii = "Level 0";
* mttxDomainRangePushEx(domain, &eventAttrib);
*
* // Re-use eventAttrib
* eventAttrib.messageType = MTTX_MESSAGE_TYPE_UNICODE;
* eventAttrib.message.unicode = L"Level 1";
* mttxDomainRangePushEx(domain, &eventAttrib);
*
* mttxDomainRangePop(domain); //level 1
* mttxDomainRangePop(domain); //level 0
* \endcode
*
* \sa
* ::mttxDomainRangePop
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC int MTTX_API mttxDomainRangePushEx(mttxDomainHandle_t domain, const mttxEventAttributes_t* eventAttrib);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Starts a nested thread range.
 *
 * \param eventAttrib - The event attribute structure defining the range's
 * attribute types and attribute values.
 *
 * \return The 0 based level of range being started. This level is per domain.
 * If an error occurs a negative value is returned.
 *
 * \par Example:
 * \code
 * mttxEventAttributes_t eventAttrib = {0};
 * eventAttrib.version = MTTX_VERSION;
 * eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
 * eventAttrib.colorType = MTTX_COLOR_ARGB;
 * eventAttrib.color = 0xFFFF0000;
 * eventAttrib.messageType = MTTX_MESSAGE_TYPE_ASCII;
 * eventAttrib.message.ascii = "Level 0";
 * mttxRangePushEx(&eventAttrib);
 *
 * // Re-use eventAttrib
 * eventAttrib.messageType = MTTX_MESSAGE_TYPE_UNICODE;
 * eventAttrib.message.unicode = L"Level 1";
 * mttxRangePushEx(&eventAttrib);
 *
 * mttxRangePop();
 * mttxRangePop();
 * \endcode
 *
 * \sa
 * ::mttxDomainRangePushEx
 * ::mttxRangePop
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC int MTTX_API mttxRangePushEx(const mttxEventAttributes_t* eventAttrib);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Starts a nested thread range.
 *
 * \param message     - The event message associated to this range event.
 *
 * \return The 0 based level of range being started.  If an error occurs a
 * negative value is returned.
 *
 * \par Example:
 * \code
 * mttxRangePushA("Level 0");
 * mttxRangePushW(L"Level 1");
 * mttxRangePop();
 * mttxRangePop();
 * \endcode
 *
 * \sa
 * ::mttxDomainRangePushEx
 * ::mttxRangePop
 *
 * \version \MTTX_VERSION_0
 * @{ */
MTTX_DECLSPEC int MTTX_API mttxRangePushA(const char* message);
MTTX_DECLSPEC int MTTX_API mttxRangePushW(const wchar_t* message);
/** @} */


/* ------------------------------------------------------------------------- */
/** \brief Ends a nested thread range.
*
* \return The level of the range being ended. If an error occurs a negative
* value is returned on the current thread.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreate("example library");
* mttxDomainRangePushA(domain, "Level 0");
* mttxDomainRangePushW(domain, L"Level 1");
* mttxDomainRangePop(domain);
* mttxDomainRangePop(domain);
* \endcode
*
* \sa
* ::mttxRangePushEx
* ::mttxRangePushA
* ::mttxRangePushW
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC int MTTX_API mttxDomainRangePop(mttxDomainHandle_t domain);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Ends a nested thread range.
 *
 * \return The level of the range being ended. If an error occurs a negative
 * value is returned on the current thread.
 *
 * \par Example:
 * \code
 * mttxRangePushA("Level 0");
 * mttxRangePushW(L"Level 1");
 * mttxRangePop();
 * mttxRangePop();
 * \endcode
 *
 * \sa
 * ::mttxRangePushEx
 * ::mttxRangePushA
 * ::mttxRangePushW
 *
 * \version \MTTX_VERSION_0
 * @{ */
MTTX_DECLSPEC int MTTX_API mttxRangePop(void);
/** @} */


/** @} */ /*END defgroup*/
/* ========================================================================= */
/** \defgroup RESOURCE_NAMING Resource Naming
 *
 * See \ref RESOURCE_NAMING for more details
 *
 * @{
 */


/*  ------------------------------------------------------------------------- */
/** \name Functions for Generic Resource Naming*/
/*  ------------------------------------------------------------------------- */

/*  ------------------------------------------------------------------------- */
/** \cond SHOW_HIDDEN
* \brief Resource typing helpers.
*
* Classes are used to make it easy to create a series of resource types
* per API without collisions
*/
#define MTTX_RESOURCE_MAKE_TYPE(CLASS, INDEX) ((((uint32_t)(MTTX_RESOURCE_CLASS_ ## CLASS))<<16)|((uint32_t)(INDEX)))
#define MTTX_RESOURCE_CLASS_GENERIC 1
/** \endcond */

/* ------------------------------------------------------------------------- */
/** \brief Generic resource type for when a resource class is not available.
*
* \sa
* ::mttxDomainResourceCreate
*
* \version \MTTX_VERSION_2
*/
typedef enum mttxResourceGenericType_t
{
    MTTX_RESOURCE_TYPE_UNKNOWN = 0,
    MTTX_RESOURCE_TYPE_GENERIC_POINTER = MTTX_RESOURCE_MAKE_TYPE(GENERIC, 1), /**< Generic pointer assumed to have no collisions with other pointers. */
    MTTX_RESOURCE_TYPE_GENERIC_HANDLE = MTTX_RESOURCE_MAKE_TYPE(GENERIC, 2), /**< Generic handle assumed to have no collisions with other handles. */
    MTTX_RESOURCE_TYPE_GENERIC_THREAD_NATIVE = MTTX_RESOURCE_MAKE_TYPE(GENERIC, 3), /**< OS native thread identifier. */
    MTTX_RESOURCE_TYPE_GENERIC_THREAD_POSIX = MTTX_RESOURCE_MAKE_TYPE(GENERIC, 4) /**< POSIX pthread identifier. */
} mttxResourceGenericType_t;



/** \brief Resource Attribute Structure.
* \anchor RESOURCE_ATTRIBUTE_STRUCTURE
*
* This structure is used to describe the attributes of a resource. The layout of
* the structure is defined by a specific version of the tools extension
* library and can change between different versions of the Tools Extension
* library.
*
* \par Initializing the Attributes
*
* The caller should always perform the following three tasks when using
* attributes:
* <ul>
*    <li>Zero the structure
*    <li>Set the version field
*    <li>Set the size field
* </ul>
*
* Zeroing the structure sets all the resource attributes types and values
* to the default value.
*
* The version and size field are used by the Tools Extension
* implementation to handle multiple versions of the attributes structure.
*
* It is recommended that the caller use one of the following to methods
* to initialize the event attributes structure:
*
* \par Method 1: Initializing mttxEventAttributes for future compatibility
* \code
* mttxResourceAttributes_t attribs = {0};
* attribs.version = MTTX_VERSION;
* attribs.size = MTTX_RESOURCE_ATTRIB_STRUCT_SIZE;
* \endcode
*
* \par Method 2: Initializing mttxEventAttributes for a specific version
* \code
* mttxResourceAttributes_v0 attribs = {0};
* attribs.version = 2;
* attribs.size = (uint16_t)(sizeof(mttxResourceAttributes_v0));
* \endcode
*
* If the caller uses Method 1 it is critical that the entire binary
* layout of the structure be configured to 0 so that all fields
* are initialized to the default value.
*
* The caller should either use both MTTX_VERSION and
* MTTX_RESOURCE_ATTRIB_STRUCT_SIZE (Method 1) or use explicit values
* and a versioned type (Method 2).  Using a mix of the two methods
* will likely cause either source level incompatibility or binary
* incompatibility in the future.
*
* \par Settings Attribute Types and Values
*
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("example domain");
*
* // Initialize
* mttxResourceAttributes_t attribs = {0};
* attribs.version = MTTX_VERSION;
* attribs.size = MTTX_RESOURCE_ATTRIB_STRUCT_SIZE;
*
* // Configure the Attributes
* attribs.identifierType = MTTX_RESOURCE_TYPE_GENERIC_POINTER;
* attribs.identifier.pValue = (const void*)pMutex;
* attribs.messageType = MTTX_MESSAGE_TYPE_ASCII;
* attribs.message.ascii = "Single thread access to database.";
*
* mttxResourceHandle_t handle = mttxDomainResourceCreate(domain, attribs);
* \endcode
*
* \sa
* ::mttxDomainResourceCreate
*/
typedef struct mttxResourceAttributes_v0
{
    /**
    * \brief Version flag of the structure.
    *
    * Needs to be set to MTTX_VERSION to indicate the version of MTTX APIs
    * supported in this header file. This can optionally be overridden to
    * another version of the tools extension library.
    */
    uint16_t version;

    /**
    * \brief Size of the structure.
    *
    * Needs to be set to the size in bytes of this attribute
    * structure.
    */
    uint16_t size;

    /**
    * \brief Identifier type specifies how to interpret the identifier field
    *
    * Defines the identifier format of the attribute structure's \ref RESOURCE_IDENTIFIER_FIELD
    * "identifier" field.
    *
    * Default Value is MTTX_RESOURCE_TYPE_UNKNOWN
    */
    int32_t identifierType;            /* values from enums following the pattern mttxResource[name]Type_t */

    /**
    * \brief Identifier for the resource.
    * \anchor RESOURCE_IDENTIFIER_FIELD
    *
    * An identifier may be a pointer or a handle to an OS or middleware API object.
    * The resource type will assist in avoiding collisions where handles values may collide.
    */
    union identifier_t
    {
        const void* pValue;
        uint64_t ullValue;
    } identifier;

    /** \brief Message type specified in this attribute structure.
    *
    * Defines the message format of the attribute structure's \ref RESOURCE_MESSAGE_FIELD
    * "message" field.
    *
    * Default Value is MTTX_MESSAGE_UNKNOWN
    */
    int32_t messageType;            /* mttxMessageType_t */

    /** \brief Message assigned to this attribute structure. \anchor RESOURCE_MESSAGE_FIELD
    *
    * The text message that is attached to a resource.
    */
    mttxMessageValue_t message;

} mttxResourceAttributes_v0;

typedef struct mttxResourceAttributes_v0 mttxResourceAttributes_t;

/* \cond SHOW_HIDDEN
* \version \MTTX_VERSION_2
*/
#define MTTX_RESOURCE_ATTRIB_STRUCT_SIZE ( (uint16_t)( sizeof(mttxResourceAttributes_v0) ) )
typedef struct mttxResourceHandle* mttxResourceHandle_t;
/** \endcond */



/* ------------------------------------------------------------------------- */
/** \brief Create a resource object to track and associate data with OS and middleware objects
*
* Allows users to associate an API handle or pointer with a user-provided name.
*
*
* \param domain - Domain to own the resource object
* \param attribs - Attributes to be associated with the resource
*
* \return A handle that represents the newly created resource object.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("example domain");
* mttxResourceAttributes_t attribs = {0};
* attribs.version = MTTX_VERSION;
* attribs.size = MTTX_RESOURCE_ATTRIB_STRUCT_SIZE;
* attribs.identifierType = MTTX_RESOURCE_TYPE_GENERIC_POINTER;
* attribs.identifier.pValue = (const void*)pMutex;
* attribs.messageType = MTTX_MESSAGE_TYPE_ASCII;
* attribs.message.ascii = "Single thread access to database.";
* mttxResourceHandle_t handle = mttxDomainResourceCreate(domain, attribs);
* \endcode
*
* \sa
* ::mttxResourceAttributes_t
* ::mttxDomainResourceDestroy
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC mttxResourceHandle_t MTTX_API mttxDomainResourceCreate(mttxDomainHandle_t domain, mttxResourceAttributes_t* attribs);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Destroy a resource object to track and associate data with OS and middleware objects
*
* Allows users to associate an API handle or pointer with a user-provided name.
*
* \param resource - Handle to the resource in which to operate.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("example domain");
* mttxResourceAttributes_t attribs = {0};
* attribs.version = MTTX_VERSION;
* attribs.size = MTTX_RESOURCE_ATTRIB_STRUCT_SIZE;
* attribs.identifierType = MTTX_RESOURCE_TYPE_GENERIC_POINTER;
* attribs.identifier.pValue = (const void*)pMutex;
* attribs.messageType = MTTX_MESSAGE_TYPE_ASCII;
* attribs.message.ascii = "Single thread access to database.";
* mttxResourceHandle_t handle = mttxDomainResourceCreate(domain, attribs);
* mttxDomainResourceDestroy(handle);
* \endcode
*
* \sa
* ::mttxDomainResourceCreate
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC void MTTX_API mttxDomainResourceDestroy(mttxResourceHandle_t resource);
/** @} */


/** \name Functions for MTTX Category Naming*/

/* ------------------------------------------------------------------------- */
/**
* \brief Annotate an MTTX category used within a domain.
*
* Categories are used to group sets of events. Each category is identified
* through a unique ID and that ID is passed into any of the marker/range
* events to assign that event to a specific category. The mttxDomainNameCategory
* function calls allow the user to assign a name to a category ID that is
* specific to the domain.
*
* mttxDomainNameCategory(NULL, category, name) is equivalent to calling
* mttxNameCategory(category, name).
*
* \param domain    - The domain of scoping the category.
* \param category  - The category ID to name.
* \param name      - The name of the category.
*
* \remarks The category names are tracked per domain.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("example");
* mttxDomainNameCategoryA(domain, 1, "Memory Allocation");
* mttxDomainNameCategoryW(domain, 2, L"Memory Transfer");
* \endcode
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC void MTTX_API mttxDomainNameCategoryA(mttxDomainHandle_t domain, uint32_t category, const char* name);
MTTX_DECLSPEC void MTTX_API mttxDomainNameCategoryW(mttxDomainHandle_t domain, uint32_t category, const wchar_t* name);
/** @} */

/** \brief Annotate an MTTX category.
 *
 * Categories are used to group sets of events. Each category is identified
 * through a unique ID and that ID is passed into any of the marker/range
 * events to assign that event to a specific category. The mttxNameCategory
 * function calls allow the user to assign a name to a category ID.
 *
 * \param category - The category ID to name.
 * \param name     - The name of the category.
 *
 * \remarks The category names are tracked per process.
 *
 * \par Example:
 * \code
 * mttxNameCategory(1, "Memory Allocation");
 * mttxNameCategory(2, "Memory Transfer");
 * mttxNameCategory(3, "Memory Object Lifetime");
 * \endcode
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameCategoryA(uint32_t category, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameCategoryW(uint32_t category, const wchar_t* name);
/** @} */

/** \name Functions for OS Threads Naming*/

/* ------------------------------------------------------------------------- */
/** \brief Annotate an OS thread.
 *
 * Allows the user to name an active thread of the current process. If an
 * invalid thread ID is provided or a thread ID from a different process is
 * used the behavior of the tool is implementation dependent.
 *
 * Tools expect thread ID to be a number that uniquely identifies the thread
 * at the time of the call. Note that a thread's ID can be reused after
 * it is destroyed. Tools may choose how to handle aliasing of thread IDs.
 *
 * POSIX pthread_t type returned by pthread_self() may not comply with these
 * expectations. Please use OS-specific thread ID instead of pthread_t.
 *
 * The thread name is associated to the default domain.  To support domains
 * use resource objects via ::mttxDomainResourceCreate.
 *
 * \param threadId - The ID of the thread to name.
 * \param name     - The name of the thread.
 *
 * \par Examples:
 * MS Windows:
 * \code
 * #include <windows.h>
 * mttxNameOsThread(GetCurrentThreadId(), "Current thread");
 * mttxNameOsThread(GetThreadId(SomeThreadHandle), "Other thread");
 * \endcode
 *
 * Android:
 * \code
 * #include <unistd.h>
 * mttxNameOsThreadA(gettid(), "Current thread");
 * mttxNameOsThreadA(getpid(), "Main thread");
 * \endcode
 *
 * Linux:
 * \code
 * #include <sys/syscall.h>
 * mttxNameOsThreadA(syscall(SYS_gettid), "Current thread");
 * \endcode
 * \code
 * #include <unistd.h>
 * mttxNameOsThreadA(getpid(), "Main thread");
 * \endcode
 *
 * OS X:
 * \code
 * #include <sys/syscall.h>
 * mttxNameOsThreadA(syscall(SYS_thread_selfid), "Current thread");
 * \endcode
 * \code
 * #include <pthread.h>
 * __uint64_t id;
 * pthread_threadid_np(pthread_self(), &id);
 * mttxNameOsThreadA(id, "Current thread");
 * pthread_threadid_np(somePThreadId, &id);
 * mttxNameOsThreadA(id, "Other thread");
 * \endcode
 *
 * \version \MTTX_VERSION_1
 * @{ */
MTTX_DECLSPEC void MTTX_API mttxNameOsThreadA(uint32_t threadId, const char* name);
MTTX_DECLSPEC void MTTX_API mttxNameOsThreadW(uint32_t threadId, const wchar_t* name);
/** @} */


/** @} */ /*END defgroup*/
/* ========================================================================= */
/** \defgroup STRING_REGISTRATION String Registration
*
* Registered strings are intended to increase performance by lowering instrumentation
* overhead.  String may be registered once and the handle may be passed in place of
* a string where an the APIs may allow.
*
* See \ref STRING_REGISTRATION for more details
*
* @{
*/

/* ------------------------------------------------------------------------- */
/** \brief Register a string.

* Registers an immutable string with MTTX. Once registered the pointer used
* to register the domain name can be used in mttxEventAttributes_t
* \ref MESSAGE_FIELD. This allows MTTX implementation to skip copying the
* contents of the message on each event invocation.
*
* String registration is an optimization. It is recommended to use string
* registration if the string will be passed to an event many times.
*
* String are not unregistered, except that by unregistering the entire domain
*
* \param domain  - Domain handle. If NULL then the global domain is used.
* \param string    - A unique pointer to a sequence of characters.
*
* \return A handle representing the registered string.
*
* \par Example:
* \code
* mttxDomainCreateA("com.moorethreads.mttx.example");
* mttxStringHandle_t message = mttxDomainRegisterStringA(domain, "registered string");
* mttxEventAttributes_t eventAttrib = {0};
* eventAttrib.version = MTTX_VERSION;
* eventAttrib.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
* eventAttrib.messageType = MTTX_MESSAGE_TYPE_REGISTERED;
* eventAttrib.message.registered = message;
* \endcode
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC mttxStringHandle_t MTTX_API mttxDomainRegisterStringA(mttxDomainHandle_t domain, const char* string);
MTTX_DECLSPEC mttxStringHandle_t MTTX_API mttxDomainRegisterStringW(mttxDomainHandle_t domain, const wchar_t* string);
/** @} */

/** @} */ /*END defgroup*/
/* ========================================================================= */
/** \defgroup DOMAINS Domains
*
* Domains are used to group events to a developer defined scope. Middleware
* vendors may also scope their own events to avoid collisions with the
* the application developer's events, so that the application developer may
* inspect both parts and easily differentiate or filter them.  By default
* all events are scoped to a global domain where NULL is provided or when
* using APIs provided b versions of MTTX below v2
*
* Domains are intended to be typically long lived objects with the intention
* of logically separating events of large modules from each other such as
* middleware libraries from each other and the main application.
*
* See \ref DOMAINS for more details
*
* @{
*/

/* ------------------------------------------------------------------------- */
/** \brief Register a MTTX domain.
*
* Domains are used to scope annotations. All MTTX_VERSION_0 and MTTX_VERSION_1
* annotations are scoped to the global domain. The function mttxDomainCreate
* creates a new named domain.
*
* Each domain maintains its own mttxRangePush and mttxRangePop stack.
*
* \param name - A unique string representing the domain.
*
* \return A handle representing the domain.
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("com.moorethreads.mttx.example");
*
* mttxMarkA("mttxMarkA to global domain");
*
* mttxEventAttributes_t eventAttrib1 = {0};
* eventAttrib1.version = MTTX_VERSION;
* eventAttrib1.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
* eventAttrib1.message.ascii = "mttxDomainMarkEx to global domain";
* mttxDomainMarkEx(NULL, &eventAttrib1);
*
* mttxEventAttributes_t eventAttrib2 = {0};
* eventAttrib2.version = MTTX_VERSION;
* eventAttrib2.size = MTTX_EVENT_ATTRIB_STRUCT_SIZE;
* eventAttrib2.message.ascii = "mttxDomainMarkEx to com.moorethreads.mttx.example";
* mttxDomainMarkEx(domain, &eventAttrib2);
* mttxDomainDestroy(domain);
* \endcode
*
* \sa
* ::mttxDomainDestroy
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC mttxDomainHandle_t MTTX_API mttxDomainCreateA(const char* name);
MTTX_DECLSPEC mttxDomainHandle_t MTTX_API mttxDomainCreateW(const wchar_t* name);
/** @} */

/* ------------------------------------------------------------------------- */
/** \brief Unregister a MTTX domain.
*
* Unregisters the domain handle and frees all domain specific resources.
*
* \param domain    - the domain handle
*
* \par Example:
* \code
* mttxDomainHandle_t domain = mttxDomainCreateA("com.moorethreads.mttx.example");
* mttxDomainDestroy(domain);
* \endcode
*
* \sa
* ::mttxDomainCreateA
* ::mttxDomainCreateW
*
* \version \MTTX_VERSION_2
* @{ */
MTTX_DECLSPEC void MTTX_API mttxDomainDestroy(mttxDomainHandle_t domain);
/** @} */


/** @} */ /*END defgroup*/
/* ========================================================================= */
/** \cond SHOW_HIDDEN */

#ifdef UNICODE
    #define mttxMark            mttxMarkW
    #define mttxRangeStart      mttxRangeStartW
    #define mttxRangePush       mttxRangePushW
    #define mttxNameCategory    mttxNameCategoryW
    #define mttxNameOsThread    mttxNameOsThreadW
    /* MTTX_VERSION_2 */
    #define mttxDomainCreate         mttxDomainCreateW
    #define mttxDomainRegisterString mttxDomainRegisterStringW
    #define mttxDomainNameCategory   mttxDomainNameCategoryW
#else
    #define mttxMark            mttxMarkA
    #define mttxRangeStart      mttxRangeStartA
    #define mttxRangePush       mttxRangePushA
    #define mttxNameCategory    mttxNameCategoryA
    #define mttxNameOsThread    mttxNameOsThreadA
    /* MTTX_VERSION_2 */
    #define mttxDomainCreate         mttxDomainCreateA
    #define mttxDomainRegisterString mttxDomainRegisterStringA
    #define mttxDomainNameCategory   mttxDomainNameCategoryA
#endif

/** \endcond */

#ifdef __cplusplus
} /* extern "C" */
#endif /* __cplusplus */

#define MTTX_IMPL_GUARD /* Ensure other headers cannot be included directly */

#include "mttxDetail/mttxTypes.h"

#ifndef MTTX_NO_IMPL
#include "mttxDetail/mttxImpl.h"
#endif /*MTTX_NO_IMPL*/

#undef MTTX_IMPL_GUARD

#endif /* !defined(MTTX_VERSION) */
