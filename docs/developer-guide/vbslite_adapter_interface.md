# VBSLite适配层接口（MVBS Adapter）

## 文档说明

本文档用于开源场景下帮助开发者快速完成 VBSLite（MVBS）在目标平台上的快速移植与适配实现。

* **参考实现**：可参考 `mvbs/src/adapter/posix/`（Linux/Windows）与 `mvbs/src/adapter/auto/`（J6M）下的适配实现。

## 1. 详细设计

### 1.1. mvbs_adapter.h
文件概览：适配层总入口头文件。用于聚合各功能适配接口，为业务提供统一 #include 点。移植时一般只需要包含该文件，base/net 必选，其余按需裁剪。
```C
#ifndef MVBS_ADAPTER_H
#define MVBS_ADAPTER_H

#include "mvbs_adapter_base.h"

#include "mvbs_adapter_task.h"

#include "mvbs_adapter_net.h"
#include "mvbs_adapter_ipc.h"

#include "mvbs_adapter_storage.h"

#include "mvbs_adapter_security.h"

#include "mvbs_adapter_test.h"

#include "mvbs_adapter_atomic.h"

#include "mvbs_adapter_spi.h"

#endif /* !MVBS_ADAPTER_H */
```

### 1.2. mvbs_adapter_base.h
文件概览：适配层基础能力抽象：标准基础类型、堆/内存区域信息、日志输出、CPU 核心号、UTC/单调时间与转换、CET 时间、系统启动实例 ID 等。该头文件应仅依赖标准 C 头文件，避免引入 OS/SDK 头以保证 MVBS 可独立构建。
```C
#ifndef MVBS_ADAPTER_BASE_H
#define MVBS_ADAPTER_BASE_H

/* The following header is used to provide the definition of the following, and
 * should keep compatible with supported system.
 *
 * unsigned type        | signed type
 * ---------------------|------------
 * uint8_t              | int8_t
 * uint16_t             | int16_t
 * uint32_t             | int32_t
 * uint64_t             | int64_t
 *
 * NULL
 *
 * bool:  true: 1;        false: 0
 */
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

/* provide heap info to mvbs stack */
struct mem_region {
        uint8_t         *mr_start;
        uint32_t        mr_size;
};

/*
 * mvbs_get_heap_info provides a struct mem_region list, ends with empty
 * mem_region:
 * struct mem_region {.mr_start = NULL; .mr_size  = 0;};
 */
static inline struct mem_region * mvbs_get_heap_info(void)
{
        return NULL;
}

/* provide log to mvbs stack */
typedef enum {
        MVBS_LOG_LEVEL_DISABLE = 0,
        MVBS_LOG_LEVEL_FATAL   = 1,
        MVBS_LOG_LEVEL_ERROR   = 2,
        MVBS_LOG_LEVEL_WARN    = 3,
        MVBS_LOG_LEVEL_INFO    = 4,
        MVBS_LOG_LEVEL_DEBUG   = 5,
        MVBS_LOG_LEVEL_VERBOSE = 6
} mvbs_log_t;

#define MVBS_LOG_LEVEL_SHIFT               0
#define MVBS_LOG_LEVEL_MASK                0xFF

#define MVBS_LOG_OPT_SHIFT                 8
#define MVBS_LOG_OPT_MASK                  0xFFFFFF00

#define MVBS_LOG_LEVEL(x)                 ((x)&MVBS_LOG_LEVEL_MASK)

#define MVBS_LOG_OPT_CRITICAL             ((1<<0)<<MVBS_LOG_OPT_SHIFT)

#define MVBS_LOG_HAS_CRITICAL(x)          (!!((x) & MVBS_LOG_OPT_CRITICAL))

/*
 * log_opt: log option: bits[7:0] indicates log level.
 *                      bits[31:8] indicates log extra option.
 * MVBS_LOG_OPT_CRITICAL: Indicates this log line is a critical log, should
 *                        make sure it shouldn't be missed. For example, this
 *                        log line could be dumped with ZCAN pipe.
 */
void mvbs_log_print(uint32_t log_opt, const char *buffer);

/* Define the max core numbers mvbs should support */
#define MVBS_MAX_CORES                        4

/* Get the current CPU core ID current task running on. */
uint8_t mvbs_get_core_id(void);

/*
 * mvbs_get_current_time will fill the parameter struct mvbs_timestamp *time
 * with current time info, and return true.
 * if time == NULL, return false.
 */
bool mvbs_get_current_time(uint32_t *ts_sec, uint32_t *ts_nsec);

/*
 * mvbs_monotonic_time retrieves a monotonically increasing CPU-local time.
 * The return value represents the local time in nanoseconds.
 */
uint64_t mvbs_monotonic_time(void);

/*
 * mvbs_mono_time_to_utc: converts a monotonic time to UTC.
 * mvbs_utc_time_to_mono: converts UTC to a monotonic time.
 */
uint64_t mvbs_convert_mono_to_utc(uint64_t mono_ns);
uint64_t mvbs_convert_utc_to_mono(uint64_t utc);

/*
 * mvbs_get_current_cet: used to get current task CET time.
 */
uint64_t mvbs_get_current_cet(void);

/*
 * mvbs_get_session_id provides system running instance id to mvbs stack.
 * This interface should provide a different value with the one of last system
 * booting.
 */
uint64_t mvbs_get_session_id(void);

#endif /* !MVBS_ADAPTER_BASE_H */
```

要点整理：

仅引入标准 C 头：<stdio.h> <stdint.h> <stdbool.h>，避免 OS/SDK 头导致 MVBS 不能独立编译为 .a。
mvbs_get_heap_info() 返回内存区域列表（以 {NULL,0} 结尾），建议使用静态常驻数组；如平台不提供可返回 NULL。
时间接口需统一单位（ns）与语义（UTC vs monotonic）。
mvbs_get_session_id() 必须保证跨重启不同。


### 1.3. mvbs_adapter_task.h
文件概览：MVBS 核心任务调度与并发抽象。提供事件机制（初始化/反初始化/发送/获取/等待）、中断临界区保护、负载查询及（可选）SMP 内存屏障。
```C
#ifndef MVBS_ADAPTER_TASK_H
#define MVBS_ADAPTER_TASK_H

#include "mvbs_adapter_base.h"

/* mvbs_core_task scheduled by two methods: */

/* Method 1:
 * Call mvbs_core_task in a periodic task, and the period should be
 * defined in the macro: MVBS_SCHED_PERIOD_MS
 */

/* Define a period for MVBS */
#define MVBS_SCHED_PERIOD_MS                        5


/* Method 2:
 * Call mvbs_core_task in a normal task. PLEASE NOTE: mvbs_core_task will be
 * blocked by event waiting, and it will be working by mvbs event triggered.
 * - MVBS_EV_TIMER: A timer event, and its period defined by
 *                  MVBS_SCHED_PERIOD_MS.
 * - MVBS_EV_RECV;  When an mvbs packet is received in interrupt, it could send
 *                  this event to notify mvbs core task.
 * - MVBS_EV_SEND;  Not used now.
 */
#define        MVBS_EV_TIMER               (1<<0)
#define        MVBS_EV_RECV                (1<<1)
#define        MVBS_EV_SEND                (1<<2)

bool mvbs_event_init(void);
void mvbs_event_deinit(void);

bool mvbs_event_send(uint32_t ev);
uint32_t mvbs_event_get(void);        /* This is a non-blocking interface. */
uint32_t mvbs_event_wait(void);       /* This is a blocking interface. */

/* In order to ensure safe access to shared resources, a mutual exclusion
 * mechanism is required between the mvbs packet receive interrupt function and
 * mvbs_core_task.
 */
void mvbs_irq_disable(void);  // Try to prevent the Ethernet interrupt
void mvbs_irq_enable(void);   // Try to enable the Ethernet interrupt

/* Get current task load, the range of return value in [0,  10000]
 * It means that: 0% ~ 100.00%
 */
uint16_t mvbs_get_task_load(void);

/* Optional: This interface is required when mvbs application and mvbs_core_task
 * are running on different cores, and the no-lock queue is applied.
 */
static inline void mvbs_smp_mb(void) {}

/* Get the cpu load of mvbs running on. */
uint32_t mvbs_get_cpu_load(void);

#endif /* !MVBS_ADAPTER_TASK_H */
```

### 1.4. mvbs_adapter_atomic.h
文件概览：原子操作抽象层。提供 int32 与指针宽度原子类型及其 load/store/add/sub/CAS 等接口，屏蔽不同编译器/架构差异；可用 C11 <stdatomic.h> 或平台原子原语实现。
```C
#ifndef MVBS_ADAPTER_ATOMIC_H
#define MVBS_ADAPTER_ATOMIC_H

#include "mvbs_adapter_base.h"

/* For C11 support:
 * #include <stdatomic.h>
 * typedef atomic_int                                 mvbs_atomic_int32_t;
 * typedef atomic_uintptr_t                           mvbs_atomic_uintptr_t;
 * _Static_assert(sizeof(mvbs_atomic_long) == sizeof(void *),
 *                "mvbs_atomic_long should be same size with 'void *'.");
 */

/* Note: sizeof(mvbs_atomic_long) == sizeof(void *) */
typedef int32_t                                  mvbs_atomic_int32_t;
typedef uintptr_t                                mvbs_atomic_uintptr_t;

/* Old Atomic Interface Start */
int32_t mvbs_atomic_read(mvbs_atomic_int32_t *var);

int32_t mvbs_atomic_add(mvbs_atomic_int32_t *var, int32_t i);
int32_t mvbs_atomic_sub(mvbs_atomic_int32_t *var, int32_t i);

void mvbs_atomic_set(mvbs_atomic_int32_t *var, int32_t val);
bool mvbs_atomic_cmp_and_set(mvbs_atomic_int32_t *var, int32_t old_value, int32_t new_value);
// bool mvbs_atomic_ptr_cmp_and_set(mvbs_atomic_uintptr_t *var, void* old_value, void* new_value);
/* Old Atomic Interface End */

/* New Atomic Interface Start */
/* atomic load and store operations */
int32_t mvbs_atomic_int32_load(mvbs_atomic_int32_t *var);
void mvbs_atomic_int32_store(mvbs_atomic_int32_t *var, int32_t val);

void *mvbs_atomic_uintptr_load(mvbs_atomic_uintptr_t *var);
void mvbs_atomic_uintptr_store(mvbs_atomic_uintptr_t *var, void *ptr);

/* atomic add and sub operations */
int32_t mvbs_atomic_int32_add(mvbs_atomic_int32_t *var, int32_t i);
int32_t mvbs_atomic_int32_sub(mvbs_atomic_int32_t *var, int32_t i);

/* atomic CAS operations */
int32_t mvbs_atomic_int32_cmp_and_set(mvbs_atomic_int32_t *var, int32_t old_value, int32_t new_value);

void *mvbs_atomic_ptr_cmp_and_set(mvbs_atomic_uintptr_t *var, void* old_value, void* new_value);
/* New Atomic Interface End */

#endif /* !MVBS_ADAPTER_ATOMIC_H */
```

### 1.5. mvbs_adapter_net.h
文件概览：网络适配抽象层。定义 socket 句柄与错误码、网络就绪判断与状态监听、RX 指示与 socket 事件回调，以及 UDP/TCP 的创建/绑定/收发/连接/监听等接口，用于对接平台 TCP/IP 栈（lwIP、BSD socket 封装、厂商协议栈等）。

注意：报文大小不再由适配层宏配置。从最新版本开始，MVBS 的最大发送报文长度由 XML 配置项 max_tx_msg_size 决定。
max_tx_msg_size 表示 MVBS 单个业务消息的最大负载大小（payload），最终在链路上会叠加 MVBS/传输层/网络层等头部。
平台移植者必须确保：

max_tx_msg_size <= (底层 MTU - 头部开销)
其中“头部开销”至少包含：链路层/网络层/传输层头部，以及 MVBS 协议自身头部（如有）。
若底层是以太网 IPv4/UDP，常见头部开销参考值（不含 VLAN）：

Ethernet(14) + IPv4(20) + UDP(8) = 42 bytes
若存在 VLAN（4 bytes）或 IPv4 options / IPv6 等情况，应按实际栈开销计算。
适配层发送接口（如 mvbs_udp_send）必须支持发送长度 len 最大可达到 XML 中配置的 max_tx_msg_size（加上协议栈/驱动所需的封装开销由平台侧处理）。
```C
#ifndef MVBS_ADAPTER_NET_H
#define MVBS_ADAPTER_NET_H

#include "mvbs_adapter_base.h"

/* Define the socket handle type: socket id which is defined by tcp/ip stack
 * implementation.
 */
typedef uint16_t                                mvbs_socket_id_t;

/* Define the error code: these error code returned by following interfaces will
 * indicate the exception handling of mvbs stack.
 * FIXME: current error code should be improved.
 */
typedef enum mvbs_net_err {
        MVBS_NET_E_OK,
        MVBS_NET_ERR_INVPARAM,
        MVBS_NET_ERR_CONN,
        MVBS_NET_ERR_MEM,
        MVBS_NET_ERR_ARPQUERY,
        MVBS_NET_ERR_OVERLEN,
        MVBS_NET_ERR_BUFREQ,
        MVBS_NET_ERR_COPYTXDATA,
        MVBS_NET_ERR_TRANSDATA,
        MVBS_NET_ERR_SNDBUF,
        MVBS_NET_ERR_SNDQUEUE,
        MVBS_NET_ERR_ARPFULL,
        MVBS_NET_ERR_GATWAT,
        MVBS_NET_ERR_OFFLINE,
} mvbs_net_err_t;

/* This interface is used to indicate that if tcp/ip stack is ready.
 *
 * @addr: Indicate a net interface by an IPv4 address.
 *        0         -> Not sure.
 *        Unicast   -> True is ready. False is not ready.
 *                     False is returned when Address is invalid.
 *        Multicast -> Not sure.
 *
 * RETURN: True means the net interface indicated by addr parameter is ready.
 */
bool mvbs_net_is_ready(uint32_t addr);

/* This interface is used to register a callback for listening the status of
 * Ethernet.
 * NOTE: If the network status is already ready when registering the listener,
 * this interface should proactively call the listener callback.
 *
 * @fn: Indicate a callback, and it will be called when network interface status
 *      has been changed.
 *
 * @arg: Indicate a parameter for the callback fn. When network interface status
 *       changed, fn(arg, status) will be called. The status has two kinds of
 *       value:
 *       MVBS_NET_INTF_DOWN:  network interface change into invalid.
 *       MVBS_NET_INTF_UP:    network interface change into available.
 *
 * RETURN: True means that this registration is successful.
 */
#define MVBS_NET_INTF_DOWN                      0
#define MVBS_NET_INTF_UP                        1

typedef void (*mvbs_net_on_change_t)(void *arg, uint32_t status);

bool mvbs_net_status_listener_register(mvbs_net_on_change_t fn, void *arg);

/*
 * mvbs_net_rx_indication is a routine name of callback. When tcp/ip received a
 * package from the socket_id, and this interface will be called to notify the
 * new package arrived.
 *
 * RECOMMEND: BSW layer implement a weak routine named with mvbs_rx_indication,
 * and the real mvbs_rx_indication implementation will be implemented in mvbs core
 * stack.
 *
 * @ipv4_addr: 172.31.10.34  -> 0x220A1FAC
 *
 * RETURN: True means that this package has been received by mvbs core stack,
 *         MVBS_EV_RECV should be sent in this case when mvbs event has been
 *         enabled.
 *         False means that this package is invalid, and should be dropped.
 *         MVBS_EV_RECV shouldn't be sent in this case when mvbs event has been
 *         enabled.
 */
bool mvbs_net_rx_indication(mvbs_socket_id_t socket_id, uint8_t *buff,
                            uint16_t len, uint32_t ipv4_addr, uint16_t port);

/*
 * mvbs_net_event_handler is a routine name of callback. When tcp/ip get some
 * exception event or state changed event with the socket_id, and this
 * interface will be called to notify this event happened.
 *
 * RECOMMEND: BSW layer implement a weak routine named with
 * mvbs_net_event_handler, and the real mvbs_net_event_handler implementation
 * will be implemented in mvbs core stack.
 *
 * - MVBS_NET_EV_SOCK_CLOSED
 * - MVBS_NET_EV_TCP_FIN_RECEIVED
 * - MVBS_NET_EV_TCP_RESET
 * - MVBS_NET_EV_UDP_CLOSED
 */

typedef enum mvbs_net_event {
        MVBS_NET_EV_TCP_RESET = 0x01u,
        MVBS_NET_EV_SOCK_CLOSED,
        MVBS_NET_EV_TCP_FIN_RECEIVED,
        MVBS_NET_EV_UDP_CLOSED,
} mvbs_net_event_t;

void mvbs_net_event_handler(mvbs_socket_id_t socket_id, mvbs_net_event_t event);

/*
 * mvbs_tx_confirmation is a callback routine that notifies when
 * the TCP/IP stack completes packet processing. It handles two scenarios:
 *
 * 1. Successful transmission of packets sent via mvbs_udp_send() or
 *    mvbs_tcp_send()
 * 2. Transmission errors encountered during delivery of packets sent through
 *    mvbs_udp_send() or mvbs_tcp_send()
 */
void mvbs_tx_confirmation(mvbs_socket_id_t socket_id, uint16_t len);

#define MVBS_NET_UDP_ENABLED

#ifdef MVBS_NET_UDP_ENABLED

/*
 * NOTE (since latest version):
 * MVBS UDP max payload size is configured by XML field: max_tx_msg_size,
 * not by MVBS_UDP_TXBUFSIZE/MVBS_UDP_RXBUFSIZE here.
 *
 * Constraint:
 *   max_tx_msg_size <= (MTU - headers_overhead)
 * where headers_overhead includes L2/L3/L4 headers and MVBS protocol headers.
 *
 * Platform must ensure mvbs_udp_send() can handle len up to max_tx_msg_size.
 */

#define MVBS_UDP_TXBUFSIZE                        1472
#define MVBS_UDP_RXBUFSIZE                        1472

mvbs_net_err_t mvbs_udp_socket_create(mvbs_socket_id_t *socket_id);

/*
 * @ipv4_addr: such as 127.0.0.1, and ipv4_addr should be 0x0100007F.
 */
mvbs_net_err_t mvbs_udp_send(mvbs_socket_id_t socket_id, void *buff,
                             uint16_t len, uint32_t ipv4_addr, uint16_t port);

/*
 * @maint_type: Types of Information Required for Maintenance and Testing
 */
mvbs_net_err_t mvbs_udp_send_maint(mvbs_socket_id_t socket_id, void *buff,
                                  uint16_t len, uint32_t ipv4_addr,
                                  uint16_t port, uint8_t maint_type);

/*
 * @ipv4_addr: such as 127.0.0.1, and ipv4_addr should be 0x0100007F.
 */
mvbs_net_err_t mvbs_udp_bind(mvbs_socket_id_t socket_id, uint32_t ipv4_addr,
                             uint16_t port);

mvbs_net_err_t mvbs_udp_bind_multicast(mvbs_socket_id_t socket_id,
                                       uint32_t multicast_addr,
                                       uint32_t ipv4_addr,
                                       uint16_t port);
#endif

#define MVBS_NET_TCP_ENABLED

#ifdef MVBS_NET_TCP_ENABLED

/* Define the MTU Size of TCP */
#define MVBS_TCP_TXBUFSIZE                        1460
#define MVBS_TCP_RXBUFSIZE                        1460

mvbs_net_err_t mvbs_tcp_socket_create(mvbs_socket_id_t *socket_id);

mvbs_net_err_t mvbs_tcp_send(mvbs_socket_id_t socket_id, void *buff,
                             uint16_t len);

mvbs_net_err_t mvbs_tcp_received(mvbs_socket_id_t socket_id, uint16_t len);

/* For TCP Server */

/*
 * @ipv4_addr: such as 127.0.0.1, and ipv4_addr should be 0x0100007F.
 */
mvbs_net_err_t mvbs_tcp_bind(mvbs_socket_id_t socket_id, uint32_t ipv4_addr,
                             uint16_t port);

mvbs_net_err_t mvbs_tcp_listen(mvbs_socket_id_t socket_id, uint16_t max_chans);

/*
 * mvbs_tcp_accepted is a routine name of callback. When a new connection has been
 * accepted after mvbs_tcp_accept called, this routine will be called by tcp/ip
 * stack to notify the new accepted connection handle is socket_id_connected, and
 * the address and port of client accepted.
 *
 * @ipv4_addr: such as 127.0.0.1, and ipv4_addr should be 0x0100007F.
 *
 * RECOMMEND: BSW layer implement a weak routine named with mvbs_tcp_accepted,
 * and the real mvbs_tcp_accepted implementation will be implemented in mvbs core
 * stack.
 *
 * RETURN: uint8_t is TBD
 */
uint8_t mvbs_tcp_accepted(mvbs_socket_id_t socket_id,
                          mvbs_socket_id_t socket_id_connected,
                          uint32_t ipv4_addr, uint16_t port);

/* For TCP Client */

/* @ipv4_addr: such as 127.0.0.1, and ipv4_addr should be 0x0100007F. */
mvbs_net_err_t mvbs_tcp_connect(mvbs_socket_id_t socket_id, uint32_t ipv4_addr,
                                uint16_t port);

/*
 * mvbs_tcp_connected is a routine name of callback. When the socket_id has
 * been connected successfully after mvbs_tcp_connect called, this routine will
 * be called by tcp/ip stack to notify it connected successfully.
 *
 * RECOMMEND: BSW layer implement a weak routine named with mvbs_tcp_connected,
 * and the real mvbs_tcp_connected implementation will be implemented in mvbs core
 * stack.
 *
 * RETURN: None
 */
void mvbs_tcp_connected(mvbs_socket_id_t socket_id);
#endif

void mvbs_socket_close(mvbs_socket_id_t socket_id);

void  mvbs_socket_set_private(mvbs_socket_id_t socket_id, void *priv_data);
void* mvbs_socket_get_private(mvbs_socket_id_t socket_id);

#endif /* !MVBS_ADAPTER_NET_H */
```

### 1.6. mvbs_adapter_ipc.h
文件概览：跨域/跨核 IPC 适配接口（以 J6M IPC 为例）。提供 IPC RX 指示回调与发送接口。未启用时提供 stub 以便裁剪，但推荐返回“不支持”的错误码避免 silent failure。
```C
#ifndef MVBS_ADAPTER_IPC_H
#define MVBS_ADAPTER_IPC_H

#include "mvbs_adapter_base.h"

// #define MVBS_IPC_J6M_ENABLED

#ifdef MVBS_IPC_J6M_ENABLED

#define MVBS_IPC_J6M_TXBUFSIZE                        4090
#define MVBS_IPC_J6M_RXBUFSIZE                        4090

/*
 * mvbs_ipc_j6m_rx_indication is a routine name of callback. When J6M IPC
 * received a package, and this interface will be called to notify the
 * new package arrived.
 *
 * RECOMMEND: BSW layer implement a weak routine named with
 * mvbs_ipc_j6m_rx_indication, and the real mvbs_ipc_j6m_rx_indication
 * implementation will be implemented in mvbs core stack.
 *
 * RETURN: True means that this package has been received by mvbs core stack,
 *         MVBS_EV_RECV should be sent in this case when mvbs event has been
 *         enabled.
 *         False means that this package is invalid, and should be dropped.
 *         MVBS_EV_RECV shouldn't be sent in this case when mvbs event has been
 *         enabled.
 */
bool mvbs_ipc_j6m_rx_indication(const uint8_t *buff, uint16_t len);

int32_t mvbs_ipc_j6m_send(void *buff, uint16_t size);
#else
static inline int32_t mvbs_ipc_j6m_send(void *buff, uint16_t size)
{
        (void)buff;
        (void)size;

        return 0;
}
#endif

#endif /* !MVBS_ADAPTER_IPC_H */
```

### 1.7. mvbs_adapter_security.h
文件概览：安全能力抽象。提供 HMAC-SHA256 的生成与异步结果查询回调，用于对接硬件安全模块或软件密码库实现。
```C
#ifndef MVBS_ADAPTER_SECURITY_H
#define MVBS_ADAPTER_SECURITY_H

#include "mvbs_adapter_base.h"

#define MVBS_SECURITY_NO_KEY            0
#define MVBS_SECURITY_DEFAULT_KEY       1
#define MVBS_SECURITY_RELEASE_KEY       2

/* security hmac callback function */
typedef void (*mvbs_security_hmac_sha256_done_t)(uint8_t ret,
                                                 uint8_t *mac, size_t mac_size,
                                                 void *arg);

/* security hmac call function */
uint8_t mvbs_security_hmac_sha256_generate(int8_t key_id,
                                           uint8_t *data, size_t data_length,
                                           void *arg);

uint8_t mvbs_security_hmac_sha256_query(mvbs_security_hmac_sha256_done_t cb);

#endif /* !MVBS_ADAPTER_SECURITY_H */
```

### 1.8. mvbs_adapter_storage.h
文件概览：存储/配置数据获取接口。提供 MVBS 持久化存储加载后的 RAM 映射信息查询，以及日志配置使用的易失内存区域获取，用于对接 NVM/分区/文件等平台存储能力。
```C
#ifndef MVBS_ADAPTER_STORAGE_H
#define MVBS_ADAPTER_STORAGE_H

#include "mvbs_adapter_base.h"

/**
 * @brief Retrieve the base address and size of loaded persistent storage data
 *
 * This function provides access to the memory-mapped content of MVBS persistent
 * storage that has been loaded into RAM. The returned pointer gives read-only
 * access to the entire storage block.
 *
 * @param[out] capacity  Optional output parameter to receive the total size (in
 *                       bytes) of the loaded storage data.
 *                       Pass NULL if not required.
 *
 * @return void*
 *   - On success: Base address of the loaded persistent storage data in RAM.
 *   - On failure: NULL (indicates storage not initialized or load error)
 */
void *mvbs_storage_get_info(uint32_t *capacity);

/**
 * @brief Retrieve the base address for log configuration storage
 *
 * This function returns a pointer to a RAM region reserved for storing
 * log-related configuration data. The memory is volatile and will not
 * be persisted; contents are lost on power-off or system reset.
 *
 * @param[out] capacity  Optional output parameter to receive the total size
 *                       (in bytes) of the log configuration storage region.
 *                       Pass NULL if not required.
 *
 * @return void*
 *   - On success: Base address of the log configuration storage region in RAM
 *                 (read/write access allowed).
 *   - On failure: NULL (indicates memory not initialized or unavailable)
 *
 * @note
 *   - This memory region exists only at runtime; data will be lost on reset
 *     or power cycle.
 *   - Intended for temporary log-related configuration data that does not
 *     require persistence.
 */
void *mvbs_log_get_cfg_mem(uint32_t *capacity);

#endif /* !MVBS_ADAPTER_STORAGE_H */
```

### 1.9. mvbs_adapter_test.h
文件概览：测试与可观测性接口。提供系统复位、tick/freq、耗时计算与同步后 trace 打点。为避免通用头文件依赖具体 OS 符号，建议 mvbs_get_system_tick()/mvbs_get_system_freq() 由平台实现（不要在头文件里硬编码外部 OS API）。
```C
#ifndef MVBS_ADAPTER_TEST_H
#define MVBS_ADAPTER_TEST_H

#include "mvbs_adapter_base.h"

#define MVBS_TEST_INTF_ENABLE

#define MVBS_TRACE_TS_1ST_ETH_LINKUP                0
#define MVBS_TRACE_TS_1ST_PTCP_FOUND                1
#define MVBS_TRACE_TS_1ST_EP_MATCH                  2
#define MVBS_TRACE_TS_1ST_PTCP_COMPLETE             3

#ifdef MVBS_TEST_INTF_ENABLE

/* Restart the current mvbs instance. */
void mvbs_system_reset(void);

static inline uint32_t mvbs_get_system_tick(void)
{
        extern unsigned long long Os_SysTimestamp(void);

        return (uint32_t)Os_SysTimestamp();
}

uint32_t mvbs_get_system_freq(void);

static inline uint32_t mvbs_get_tick_diff_us(const uint32_t start, const uint32_t end)
{
        return (uint32_t)(((uint64_t)end - (uint64_t)start) * 1000000 /
                          (uint64_t)mvbs_get_system_freq());
}

/*
 * This interface is used to mark the time of an expected point. The
 * implementation should provide a method to show the time of these points
 * after time synchronization.
 */
void mvbs_trace_sync_time(uint32_t tp_tag, void *p);

#else
static inline void mvbs_system_reset(void) { }

static inline uint32_t mvbs_get_system_tick(void) { return 0; }

static inline uint32_t mvbs_get_system_freq(void) { return (uint32_t)(-1); }

static inline uint32_t mvbs_get_tick_diff_us(uint32_t start, uint32_t end)
{
        (void)start;
        (void)end;

        return 0;
}

#endif

#endif /* !MVBS_ADAPTER_TEST_H */
```

### 1.10. mvbs_adapter_spi.h
文件概览：SPI 通道抽象（带 domain 概念）。提供通道 ID 分配、owner 绑定查询、SPI 发送接口以及 RX 回调类型定义，用于在非以太网链路或跨域通信场景中传输 MVBS 数据。
```C
#ifndef MVBS_ADAPTER_SPI_H
#define MVBS_ADAPTER_SPI_H

#include "mvbs_adapter_base.h"

/** @brief SPI transmit buffer size (bytes). */
#define MVBS_SPI_TXBUFSIZE 2024
/** @brief SPI receive buffer size (bytes). */
#define MVBS_SPI_RXBUFSIZE 2024

/**
 * @brief Domain ID enumeration
 */
typedef enum {
        MVBS_DOMAIN_XVM = 0,  /* XVM domain */
        MVBS_DOMAIN_AVM = 1,  /* AVM domain */
        MVBS_DOMAIN_MAX
} mvbs_domain_id_t;

typedef int (*spi_rx_indication_t)(int16_t spi_id, const uint8_t* data, uint16_t len);

/**
 * @brief Allocate a unique SPI channel ID.
 * Creates and returns a unique SPI ID instance that can be used for sending, receiving,
 * and callback registration.
 *
 * @param domain_id Domain ID (MVBS_DOMAIN_XVM or MVBS_DOMAIN_AVM).
 * @param owner Pointer to the owner object (usually an upper-layer module instance).
 * @param ipc_rece_func Pointer to the IPC receive callback function (McuSocIPC signature).
 *                      This allows users to provide their own custom handler function.
 * @return sint16
 *    - On success: Returns a unique SPI channel ID (>= 0).
 *    - On failure: Returns a negative value.
 */
int16_t mvbs_spi_alloc_id(mvbs_domain_id_t domain_id, void *owner, spi_rx_indication_t ipc_rece_func);

/**
 * @brief Get the owner object associated with a given SPI channel.
 *
 * @param spi_id SPI channel ID previously allocated.
 * @return void* Pointer to the owner object, or NULL if not found
 */
void *mvbs_spi_get_owner(int16_t spi_id);

/**
 * @brief Send data via SPI.
 *
 * Transmits the specified buffer contents through the given SPI channel
 *
 * @param remote_spi_id SPI channel ID (allocated by mvbs_spi_alloc_id).
 * @param buff Pointer to the data buffer to send.
 * @param size Number of bytes to send.
 * @param dest_id Destination device ID (used to differentiate targets)
 * @return int32_t
 *    - On success: Number of bytes successfully sent.
 *    - On failure: Negative error code.
 */
int32_t mvbs_spi_send(int16_t remote_spi_id, void *buff, uint16_t size);

#endif /* !MVBS_ADAPTER_SPI_H */
```
