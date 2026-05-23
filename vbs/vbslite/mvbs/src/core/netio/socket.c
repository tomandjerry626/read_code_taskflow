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

#define MVBSLOG_MODULE MVBSLOG_MODULE_NETIO

#include <mvbs/utils/rx_buffer.h>
#include <mvbs/utils/string.h>
#include <mvbs/utils/log.h>
#include <mvbs/rtps/locator.h>
#include <mvbs/core/netio/socket.h>
#include <mvbs/core/netio/utils.h>
#include <mvbs/adapter/adapter.h>

#if 0
#define SOCKET_MAX			(10u)

static mvbs_socket_t m_socks[MVBS_MAX_CORES][SOCKET_MAX] = {
#if MVBS_MAX_CORES >= 1
	{
		[0] = {
			.id = SOCKET_FD_INVALID,
		},
		[1] = {
			.id = SOCKET_FD_INVALID,
		},
		[2] = {
			.id = SOCKET_FD_INVALID,
		},
		[3] = {
			.id = SOCKET_FD_INVALID,
		},
		[4] = {
			.id = SOCKET_FD_INVALID,
		},
		[5] = {
			.id = SOCKET_FD_INVALID,
		},
		[6] = {
			.id = SOCKET_FD_INVALID,
		},
		[7] = {
			.id = SOCKET_FD_INVALID,
		},
		[8] = {
			.id = SOCKET_FD_INVALID,
		},
		[9] = {
			.id = SOCKET_FD_INVALID,
		},
	},
#endif
#if MVBS_MAX_CORES >= 2
	{
		[0] = {
			.id = SOCKET_FD_INVALID,
		},
		[1] = {
			.id = SOCKET_FD_INVALID,
		},
		[2] = {
			.id = SOCKET_FD_INVALID,
		},
		[3] = {
			.id = SOCKET_FD_INVALID,
		},
		[4] = {
			.id = SOCKET_FD_INVALID,
		},
		[5] = {
			.id = SOCKET_FD_INVALID,
		},
		[6] = {
			.id = SOCKET_FD_INVALID,
		},
		[7] = {
			.id = SOCKET_FD_INVALID,
		},
		[8] = {
			.id = SOCKET_FD_INVALID,
		},
		[9] = {
			.id = SOCKET_FD_INVALID,
		},
	},
#endif
#if MVBS_MAX_CORES >= 3
	{
		[0] = {
			.id = SOCKET_FD_INVALID,
		},
		[1] = {
			.id = SOCKET_FD_INVALID,
		},
		[2] = {
			.id = SOCKET_FD_INVALID,
		},
		[3] = {
			.id = SOCKET_FD_INVALID,
		},
		[4] = {
			.id = SOCKET_FD_INVALID,
		},
		[5] = {
			.id = SOCKET_FD_INVALID,
		},
		[6] = {
			.id = SOCKET_FD_INVALID,
		},
		[7] = {
			.id = SOCKET_FD_INVALID,
		},
		[8] = {
			.id = SOCKET_FD_INVALID,
		},
		[9] = {
			.id = SOCKET_FD_INVALID,
		},
	},
#endif
#if MVBS_MAX_CORES >= 4
	{
		[0] = {
			.id = SOCKET_FD_INVALID,
		},
		[1] = {
			.id = SOCKET_FD_INVALID,
		},
		[2] = {
			.id = SOCKET_FD_INVALID,
		},
		[3] = {
			.id = SOCKET_FD_INVALID,
		},
		[4] = {
			.id = SOCKET_FD_INVALID,
		},
		[5] = {
			.id = SOCKET_FD_INVALID,
		},
		[6] = {
			.id = SOCKET_FD_INVALID,
		},
		[7] = {
			.id = SOCKET_FD_INVALID,
		},
		[8] = {
			.id = SOCKET_FD_INVALID,
		},
		[9] = {
			.id = SOCKET_FD_INVALID,
		},
	},
#endif
};

static mvbs_socket_t *mvbs_get_core_socket(uint8_t index)
{
	uint8_t core_id;

	core_id = mvbs_get_core_id();

	if (core_id >= MVBS_MAX_CORES) {
		return NULL;
	}

	return &m_socks[core_id][index];
}

mvbs_socket_t *mvbs_socket_get(mvbs_socket_id_t socket_id)
{
	uint8_t i		= 0;
	uint8_t index		= 0;
	mvbs_socket_t *sock	= NULL;

	if (socket_id != SOCKET_FD_INVALID)
		index = socket_id % SOCKET_MAX;

	i = index;
	do {
		/* Take the current value of i for indexing */
		sock = mvbs_get_core_socket(i);
		i++;             /* Increment i for future use */
		if (sock->id == socket_id) {
			return sock;
		}
	} while (i < SOCKET_MAX);

	i = 0;
	do {
		/* Take the current value of i for indexing */
		sock = mvbs_get_core_socket(i);
		i++;             /* Increment i for future use */
		if (sock->id == socket_id) {
			return sock;
		}
	} while (i < index);

	pr_debug("sock find fail: %d", socket_id);

	return NULL;
}

mvbs_socket_t *mvbs_socket_alloc(mvbs_socket_id_t socket_id)
{
	mvbs_socket_t *sock = NULL;

	sock = mvbs_socket_get(SOCKET_FD_INVALID);
	if (sock == NULL) {
		pr_warn("sock alloc fail");
		return NULL;
	}

	sock->id	= socket_id;
	sock->ops	= NULL;

	mvbs_memzero(&sock->rx_buffer, sizeof(sock->rx_buffer));

	return sock;
}

void mvbs_socket_free(mvbs_socket_id_t socket_id)
{
	mvbs_socket_t *sock = NULL;

	sock = mvbs_socket_get(socket_id);
	if (sock == NULL) {
		return;
	}

	sock->id	= SOCKET_FD_INVALID;
	sock->ops	= NULL;

	mvbs_memzero(&sock->rx_buffer, sizeof(sock->rx_buffer));
}

int32_t mvbs_socket_setup_ops(int32_t sockfd, const struct mvbs_socket_ops *ops,
			      void *priv)
{
	mvbs_socket_id_t socket_id	= (mvbs_socket_id_t)sockfd;
	mvbs_socket_t *sock		= NULL;

	if (ops == NULL) {
		return -ERR_INVALID;
	}

	sock = mvbs_socket_get(socket_id);
	/*in case the child socket is not allocated*/
	if (sock == NULL) {
		sock = mvbs_socket_alloc(socket_id);
	}

	if (sock == NULL) {
		pr_warn("socket setcallbks fail");
		return -ERR_INVALID;
	}

	sock->id	= socket_id;
	sock->ops	= ops;
	sock->priv	= priv;

	return 0;
}

int32_t mvbs_socket_setup_rx_buffer(int32_t sockfd, void *buffer, uint32_t length)
{
	int32_t ret			= 0;
	mvbs_socket_id_t socket_id	= (mvbs_socket_id_t)sockfd;
	mvbs_socket_t *sock		= NULL;

	sock = mvbs_socket_get(socket_id);
	if (sock == NULL) {
		pr_warn("invalid param: sockfd=%u", socket_id);
		return -ERR_INVALID;
	}

	ret = tcpip_rx_buffer_init(&sock->rx_buffer, (uint8_t *)buffer, (size_t)length);
	if (ret != 0) {
		pr_debug("socket(%u) set private buffer fail.\n", socket_id);
		return ret;
	}

	pr_debug("socket(%u) set private buffer success.\n", socket_id);

	return 0;
}
#else
mvbs_socket_t *mvbs_socket_get(mvbs_socket_id_t socket_id)
{
	(void)socket_id;

	return NULL;
}

mvbs_socket_t *mvbs_socket_alloc(mvbs_socket_id_t socket_id)
{
	(void)socket_id;

	return NULL;
}

void mvbs_socket_free(mvbs_socket_id_t socket_id)
{
	(void)socket_id;
}

int32_t mvbs_socket_setup_rx_buffer(int32_t sockfd, void *buffer, uint32_t length)
{
	(void)sockfd;
	(void)buffer;
	(void)length;

	return 0;
}

int32_t mvbs_socket_setup_ops(int32_t sockfd, const struct mvbs_socket_ops *ops,
			      void *priv)
{
	(void)sockfd;
	(void)ops;
	(void)priv;

	return 0;
}

#endif

bool mvbs_net_rx_indication(mvbs_socket_id_t socket_id, uint8_t *buff,
			    uint16_t len, uint32_t ipv4_addr, uint16_t port)
{
	struct mvbs_socket *sock_priv;

	sock_priv = mvbs_socket_get_private(socket_id);

	if (sock_priv == NULL) {
		return false;
	}

	static uint32_t rx_incoming_counter;

	rx_incoming_counter++;

	pr_debug("rx_incoming_counter=%d", rx_incoming_counter);

	if (sock_priv->rx_indication == NULL) {
		return false;
	}

	sock_priv->rx_indication(sock_priv, socket_id, buff, len, ipv4_addr,
				 port);

	return true;
}

void mvbs_net_event_handler(mvbs_socket_id_t socket_id, mvbs_net_event_t event)
{
	struct mvbs_socket *sock_priv;

	pr_info("SocketId=%d, Event=%d", socket_id, event);

	sock_priv = mvbs_socket_get_private(socket_id);

	if (sock_priv == NULL) {
		return;
	}

	if (sock_priv->event == NULL) {
		return;
	}

	sock_priv->event(sock_priv, socket_id, event);
}

int32_t mvbs_netio_init(void)
{
	if (mvbs_net_is_ready(0) == false) {
		return -ERR_FAULT;
	}

	return 0;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
