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

#include <mvbs/sections/start_sec_code.h>
#include <mvbs/sections/start_sec_bss.h>
#include <mvbs/sections/start_sec_const.h>
#include <mvbs/sections/start_sec_data.h>

#include <mvbs_adapter.h>

#define MVBS_SOCKET_ID_INVALID		(mvbs_socket_id_t)(-1)

struct adapter_socket {
	mvbs_socket_id_t	socket;
	void			*priv_data;
};

#define	ADAPTER_SOCKET_MAX_CNT		(1<<4)
static struct adapter_socket adapter_sockets[ADAPTER_SOCKET_MAX_CNT];
static uint16_t adapter_sockets_cur_idx;

void  mvbs_socket_set_private(mvbs_socket_id_t socket_id, void *priv_data)
{
	for (uint16_t i = 0; i < adapter_sockets_cur_idx; i++) {
		if (adapter_sockets[i].socket != socket_id) {
			continue;
		}

		adapter_sockets[i].priv_data = priv_data;
	}
}

void *mvbs_socket_get_private(mvbs_socket_id_t socket_id)
{
	for (uint16_t i = 0; i < adapter_sockets_cur_idx; i++) {
		if (adapter_sockets[i].socket != socket_id) {
			continue;
		}

		return adapter_sockets[i].priv_data;
	}

	return NULL;
}

void adapter_sockets_append_socket(mvbs_socket_id_t socket_id)
{
	uint16_t index;

	index = adapter_sockets_cur_idx;

	if (index >= ADAPTER_SOCKET_MAX_CNT) {
		return;
	}

	adapter_sockets_cur_idx++;

	adapter_sockets[index].socket		= socket_id;
	adapter_sockets[index].priv_data	= NULL;

	return;
}

bool mvbs_net_is_ready(uint32_t addr)
{
	uint8_t master_mc_addr_id;

	(void)addr;

	master_mc_addr_id = autosar_get_multi_addr_id();

	if (mvbs_TcpIp_GetAssignmentStateOfLocalAddr(master_mc_addr_id)
					!= TCPIP_IPADDR_STATE_ASSIGNED) {
		return false;
	}

	return true;
}

void mvbs_socket_close(mvbs_socket_id_t socket_id)
{
	uint8_t ret_val = E_NOT_OK;

	ret_val = TcpIp_Close(socket_id, 0);
	if (ret_val != E_OK) {
		return;
	}
}

/* NOTE: these functions are called in interrupt */
int32_t mvbs_RxIndication(mvbs_socket_id_t SocketId,
			  DDS_TcpIp_SockAddrType *RemoteAddrPtr,
			  uint8_t *BufPtr, uint16_t BufLength)
{
	uint16_t port				= 0;
	uint32_t ipv4_addr			= 0;
	DDS_TcpIp_SockAddrInetType *inetAddrPtr = NULL;

	inetAddrPtr	= (DDS_TcpIp_SockAddrInetType *)RemoteAddrPtr;
	port		= inetAddrPtr->port;
	ipv4_addr	= inetAddrPtr->addr[0];

	mvbs_net_rx_indication(SocketId, BufPtr, BufLength, ipv4_addr, port);

	return 0;
}

bool mvbs_net_status_listener_register(mvbs_net_on_change_t fn, void *arg)
{
	if (fn == NULL) {
		return false;
	}

	while (true) {
		if (mvbs_net_is_ready(0) == true) {
			break;
		}
	}

	fn(arg, MVBS_NET_INTF_UP);

	return true;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
