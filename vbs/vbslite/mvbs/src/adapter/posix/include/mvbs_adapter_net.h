/*
 * Copyright (c) 2025 Li Auto Inc. and its affiliates
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MVBS_ADAPTER_NET_H
#define MVBS_ADAPTER_NET_H

#include "mvbs_adapter_base.h"

/* Define the socket handle type: socket id which is defined by tcp/ip stack
 * implementation.
 */
typedef uint16_t				mvbs_socket_id_t;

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
 * @addr: Indicate a net interface by a ipv4 address.
 *        0         -> Not Sure.
 *        Unicast   -> True is ready. False is not ready.
 *                     False is returned when Address is invalid.
 *        Multicase -> Not Sure.
 *
 * RETURN: True means the net interface indicated by addr paramter is ready.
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
 * @arg: Indicate a paramter for the callback fn. When network interface status
 *       changed, fn(arg, status) will be called. The status has two kinds of
 *       value:
 *       MVBS_NET_INTF_DOWN:  network interface change into invalid.
 *       MVBS_NET_INTF_UP:    network interface change into available.
 *
 * RETURN: True means that this registration is successful.
 */
#define	MVBS_NET_INTF_DOWN			0
#define	MVBS_NET_INTF_UP			1

typedef void (*mvbs_net_on_change_t)(void *arg, uint32_t status);

bool mvbs_net_status_listener_register(mvbs_net_on_change_t fn, void *arg);

/*
 * mvbs_net_rx_indication is a routine name of callback. When tcp/ip received a
 * package from the socket_id, and this interface will be called to notify the
 * new package arrived.
 *
 * RECOMMEND: BSW layer implement a weak routine named with mvbs_rx_indication,
 * and the real mvbs_rx_indication implementation will implementd in mvbs core
 * stack.
 *
 * @ipv4_addr: 172.31.10.34  -> 0x220A1FAC
 *
 * RETURN: True means that this package has been received by mvbs core stack,
 *         MVBS_EV_RECV should be sent in this case when mvbs event has been
 *         enabled.
 *         False means that this package is invalid, and should be injected.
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
 * will implementd in mvbs core stack.
 *
 * - MVBS_NET_EV_SOCK_CLOSED
 * - MVBS_NET_EV_TCP_FIN_RECEIVED
 * - MVBS_NET_EV_TCP_RESET
 * - MVBS_NET_EV_UDP_CLOSED
 */

typedef enum mvbs_net_event {
	MVBS_NET_EV_TCP_RESET,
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

/* Define the MTU Size of UDP */
#define MVBS_UDP_TXBUFSIZE			1472
#define MVBS_UDP_RXBUFSIZE			1472

mvbs_net_err_t mvbs_udp_socket_create(mvbs_socket_id_t *socket_id);

/*
 * @ipv4_addr: such as 127.0.0.1, and ipv4_addr should be 0x0100007F.
 */
mvbs_net_err_t mvbs_udp_send(mvbs_socket_id_t socket_id, void *buff,
			     uint16_t len, uint32_t ipv4_addr, uint16_t port);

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
#define MVBS_TCP_TXBUFSIZE			1522
#define MVBS_TCP_RXBUFSIZE			1522

mvbs_net_err_t mvbs_tcp_socket_create(mvbs_socket_id_t *socket_id);

mvbs_net_err_t mvbs_tcp_send(mvbs_socket_id_t socket_id, void *buff, uint16_t len);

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
 * and the real mvbs_tcp_accepted implementation will implementd in mvbs core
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
 * and the real mvbs_tcp_connected implementation will implementd in mvbs core
 * stack.
 *
 * RETURN: None
 */

void mvbs_tcp_connected(mvbs_socket_id_t socket_id);
#endif

void mvbs_socket_close(mvbs_socket_id_t socket_id);

void  mvbs_socket_set_private(mvbs_socket_id_t socket_id, void *priv_data);
void *mvbs_socket_get_private(mvbs_socket_id_t socket_id);

#endif /* !MVBS_ADAPTER_NET_H */
