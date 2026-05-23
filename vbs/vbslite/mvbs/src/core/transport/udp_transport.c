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

#define MVBSLOG_MODULE MVBSLOG_MODULE_TRANSPORT

#include <core/core.h>
#include <mvbs/errno.h>
#include <mvbs/base_type.h>
#include <mvbs/utils/string.h>
#include <mvbs/utils/log.h>
#include <mvbs/rtps/locator.h>
#include <mvbs/rtps/message.h>
#include <mvbs/core/netio/socket.h>
#include <mvbs/core/transport/udp_transport.h>

/* 239.255.0.1 --> 0xEF, 0xFF, 0x00, 0x01 */
static const uint8_t	mulicast_ip[4] = {239, 255, 0, 1};
static const uint32_t	mulicast_ip_uint32_le = 0x0100FFEF;

static inline int32_t udp_trans_get_meta_mc_loc(struct udp_transport *trans,
						locator_t *loc)
{
	mvbs_memcpy(loc->ipv4_addr, mulicast_ip, 4);

	loc->port = rtps_get_meta_multicast_port(trans->domain_id);
	loc->kind = LOCATOR_KIND_UDPv4;

	return 0;
}

static inline uint32_t udp_trans_test_link_ready(struct udp_transport *trans,
						 uint32_t link_mask)
{
	uint32_t status;

	status = (uint32_t)trans->udp_link_status;

	return status & link_mask;
}

static inline bool udp_trans_udp_link_is_ready(struct udp_transport *trans,
						uint16_t link_idx)
{
	return !!udp_trans_test_link_ready(trans, 1U<<link_idx);
}

static inline void udp_trans_udp_link_set_ready(struct udp_transport *trans,
						uint16_t link_idx)
{
	trans->udp_link_status = trans->udp_link_status | (1U<<link_idx);
}

static inline void udp_trans_udp_link_set_unready(struct udp_transport *trans,
						uint16_t link_idx)
{
	trans->udp_link_status = trans->udp_link_status & (~(1U<<link_idx));
}

static inline int32_t udp_trans_get_meta_uc_loc(struct udp_transport *trans,
						locator_t *loc,
						uint16_t link_idx)
{
	const struct udp_info		*info;
	const struct udp_rtps_link	*link;

	if (link_idx >= trans->cfg_udp->info_cnt) {
		return -ERR_NOENT;
	}

	if (!udp_trans_udp_link_is_ready(trans, link_idx)) {
		return -ERR_AGAIN;
	}

	info = trans->cfg_udp->info + link_idx;
	link = trans->links + link_idx;

	mvbs_memcpy(loc->ipv4_addr, info->addr, 4);

	loc->port = rtps_get_meta_unicast_port(trans->domain_id, link->ptcp_id);
	loc->kind = LOCATOR_KIND_UDPv4;

	return 0;
}

static inline int32_t udp_trans_get_user_uc_loc(struct udp_transport *trans,
						locator_t *loc,
						uint16_t link_idx)
{
	const struct udp_info		*info;
	const struct udp_rtps_link	*link;

	if (link_idx >= trans->cfg_udp->info_cnt) {
		return -ERR_NOENT;
	}

	if (!udp_trans_udp_link_is_ready(trans, link_idx)) {
		return -ERR_AGAIN;
	}

	info = trans->cfg_udp->info + link_idx;
	link = trans->links + link_idx;

	mvbs_memcpy(loc->ipv4_addr, info->addr, 4);
	loc->port = rtps_get_user_unicast_port(trans->domain_id, link->ptcp_id);
	loc->kind = LOCATOR_KIND_UDPv4;

	return 0;
}

static inline int32_t udp_trans_get_socket_locator(struct udp_transport *trans,
						int32_t sockfd, locator_t *loc)
{
	const struct udp_rtps_link	*link;
	const struct udp_info		*info;

	for (uint16_t i = 0; i < trans->cfg_udp->info_cnt; i++) {
		link = trans->links + i;
		info = trans->cfg_udp->info + i;

		if (sockfd == link->sock_user_uc) {
			mvbs_memcpy(loc->ipv4_addr, info->addr, 4);
			loc->port      = rtps_get_user_unicast_port(trans->domain_id, link->ptcp_id);
			loc->kind      = LOCATOR_KIND_UDPv4;

			return 0;
		}

		if (sockfd == link->sock_meta_uc) {
			mvbs_memcpy(loc->ipv4_addr, info->addr, 4);
			loc->port      = rtps_get_meta_unicast_port(trans->domain_id, link->ptcp_id);
			loc->kind      = LOCATOR_KIND_UDPv4;

			return 0;
		}

		if (sockfd == link->sock_meta_mc) {
			mvbs_memcpy(loc->ipv4_addr, mulicast_ip, 4);
			loc->port      = rtps_get_meta_multicast_port(trans->domain_id);
			loc->kind      = LOCATOR_KIND_UDPv4;

			return 0;
		}
	}

	return -ERR_NOENT;
}

static inline int32_t udp_trans_get_loc_type(struct udp_transport *trans,
					     mvbs_socket_id_t id)
{
	const struct udp_rtps_link	*link;

	for (uint16_t i = 0; i < trans->cfg_udp->info_cnt; i++) {
		link = trans->links + i;

		if (id == link->sock_user_uc) {
			return LOC_USER_UC;
		}

		if (id == link->sock_meta_uc) {
			return LOC_META_UC;
		}

		if (id == link->sock_meta_mc) {
			return LOC_META_MC;
		}
	}

	return -ERR_NOENT;
}

static void udp_trans_rx_indication(const struct mvbs_socket *socket,
				    mvbs_socket_id_t id, void *buf, size_t len,
				    uint32_t src_addr, uint16_t src_port)
{
	struct udp_transport *udp_trans;
	int32_t loc_type;

	if (socket == NULL) {
		return;
	}

	udp_trans = container_of(socket, struct udp_transport, socket_priv);

	loc_type = udp_trans_get_loc_type(udp_trans, id);

	if (loc_type < 0) {
		pr_err(ERR_INVALID, "udp rx indication get a invalid sock id.");

		return;
	}

	(void)udp_trans->recv_callback(udp_trans->ptcp, (uint8_t *)buf, len,
				       src_addr, src_port, (uint8_t)loc_type);
}

static void udp_trans_event(const struct mvbs_socket *socket,
			    mvbs_socket_id_t id, mvbs_net_event_t event)
{
	if (socket == NULL) {
		return;
	}

	(void)id;
	(void)event;

	/* FIXME */
}

static int32_t udp_trans_init_socket(struct udp_transport *trans,
				     mvbs_socket_id_t *sock_id,
				     uint32_t ipv4_addr, uint16_t port)
{
	int32_t ret;

	ret = mvbs_udp_socket_create(sock_id);
	if (ret != MVBS_NET_E_OK) {
		pr_err(ERR_SOCK, "create udp socket fail, err = %d",
							(int32_t)ret);
		return -ERR_SOCK;
	}

	if (rtps_port_is_meta_multicast(port)) {
		ret = mvbs_udp_bind_multicast(*sock_id, mulicast_ip_uint32_le,
					      ipv4_addr, port);
	} else {
		ret = mvbs_udp_bind(*sock_id, ipv4_addr, port);
	}

	if (ret != MVBS_NET_E_OK) {
		pr_info("socket bind port[%d] no success!", port);

		goto ERROR;
	}

	mvbs_socket_set_private(*sock_id, &trans->socket_priv);

	return 0;

ERROR:
	mvbs_socket_close(*sock_id);

	return ret;
}

static int32_t udp_trans_single_link_create(struct udp_transport *trans,
					    uint8_t domainid, int16_t link_idx)
{
	struct udp_rtps_link	*link;
	int32_t			ret;
	uint32_t		ipv4_addr;
	uint16_t		port;
	uint16_t		i = 0;
	uint8_t			ptcp_id;

	if (udp_trans_udp_link_is_ready(trans, link_idx)) {
		return 0;
	}

	link		= trans->links + link_idx;
	ipv4_addr	= trans->cfg_udp->info[link_idx].addr_uint32_le;
	ptcp_id		= link->ptcp_id;

	/* 1. meta multicast */
	port = rtps_get_meta_multicast_port(domainid);
	ret = udp_trans_init_socket(trans, &link->sock_meta_mc, ipv4_addr, port);
	if (ret != 0) {
		return -ERR_FAULT;	/* FIXME */
	}

	/* 2. user locator */
	while (i < PARTICIPANT_ID_MAX) {
		i++;

		if (ptcp_id == PARTICIPANT_ID_MAX) {
			ptcp_id = 0;
		}

		/* 2.1 meta unicast */
		port = rtps_get_meta_unicast_port(domainid, ptcp_id);
		ret = udp_trans_init_socket(trans, &link->sock_meta_uc,
					    ipv4_addr, port);
		if (ret != 0) {
			ptcp_id++;

			continue;
		}

		/* 2.2 user unicast */
		port = rtps_get_user_unicast_port(domainid, ptcp_id);
		ret = udp_trans_init_socket(trans, &link->sock_user_uc,
					    ipv4_addr, port);
		if (ret != 0) {
			mvbs_socket_close(link->sock_meta_uc);

			ptcp_id++;

			continue;
		}

		udp_trans_udp_link_set_ready(trans, link_idx);
		trans->listener(trans->ptcp, TRANS_EV_LINK_UP);

		pr_info("Create mvbs udp link[%d] success on CPU%d: ptcp_id:%d, meta_mc: %d, meta_uc:%d, user_uc: %d",
					link_idx, mvbs_get_core_id(), ptcp_id,
					trans->links[link_idx].sock_meta_mc,
					trans->links[link_idx].sock_meta_uc,
					trans->links[link_idx].sock_user_uc);

		if (link->ptcp_id != ptcp_id) {
			link->ptcp_id = ptcp_id;

			return 1;
		} else {
			return 0;
		}
	}

	pr_err(ERR_BIND, "No available ports!");

	mvbs_socket_close(link->sock_meta_mc);

	return -ERR_FAULT;	/* FIXME */
}

static void udp_trans_single_link_destroy(struct udp_transport *trans,
						uint16_t link_idx)
{
	struct udp_rtps_link	*link;

	if (!udp_trans_udp_link_is_ready(trans, link_idx)) {
		return;
	}

	link	  = trans->links + link_idx;

	mvbs_socket_close(link->sock_meta_mc);
	mvbs_socket_close(link->sock_meta_uc);
	mvbs_socket_close(link->sock_user_uc);

	udp_trans_udp_link_set_unready(trans, link_idx);
	trans->listener(trans->ptcp, TRANS_EV_LINK_DOWN);

	return;
}

static int32_t udp_trans_link_update(struct udp_transport *trans)
{
	uint32_t	ipv4_addr;
	int32_t		ret;
	uint16_t	idx;
	uint8_t		domainid = trans->domain_id;
	bool		loc_has_change = false;

	trans->socket_priv.rx_indication = udp_trans_rx_indication;
	trans->socket_priv.event	 = udp_trans_event;


	for (idx=0; idx < trans->cfg_udp->info_cnt; idx++) {
		ipv4_addr = trans->cfg_udp->info[idx].addr_uint32_le;

		if (!mvbs_net_is_ready(ipv4_addr)) {
			udp_trans_single_link_destroy(trans, idx);

			break;
		}

		if (mvbs_net_is_ready(ipv4_addr)) {
			ret = udp_trans_single_link_create(trans, domainid, idx);
			if (ret < 0) {
				pr_err(ERR_FAULT, "Failed to create link for 0x%08X",
									ipv4_addr);
			}

			if (ret > 0) {
				loc_has_change = true;
				pr_info("Link[%d] port status changed, count: %d",
									idx, ret);
			}
		}
	}

	if (loc_has_change) {
		trans->listener(trans->ptcp, TRANS_EV_LOC_CHG);
	}

	return 0;
}

static int32_t udp_trans_send_multicast(struct udp_transport *trans,
					uint32_t addr, uint16_t port,
					void *buffer, uint16_t len)
{
	mvbs_net_err_t		ret;
	mvbs_socket_id_t	fd;

	for (uint16_t i = 0; i < trans->cfg_udp->info_cnt; i++) {
		fd = trans->links[i].sock_meta_mc;

		ret = mvbs_udp_send(fd, buffer, len, addr, mvbs_htons(port));
		if (ret != MVBS_NET_E_OK) {
			pr_warn("udp transmit fail: %d, remote address: %08x:%d",
					ret, (uint32_t)addr, mvbs_htons(port));
			return -ERR_SEND;
		}
	}

	return 0;
}

static int32_t udp_trans_send(struct udp_transport *trans, locator_t *loc,
						void *buffer, uint16_t len)
{
	uint32_t		addr;
	uint16_t		port;
	mvbs_socket_id_t	fd;
	mvbs_net_err_t		ret;

	if ((trans == NULL) || (loc == NULL) ||
			    (buffer == NULL) || (len <= 0U)) {
		return -ERR_INVALID;
	}

	addr = locator_get_ipv4_addr(loc);
	port = loc->port;

	if (rtps_port_is_meta_multicast(port)) {
		return udp_trans_send_multicast(trans, addr, port, buffer, len);
	}

	fd = trans->links[0].sock_user_uc; /* FIXME */
	ret = mvbs_udp_send(fd, buffer, len, addr, mvbs_htons(port));

	if (ret != MVBS_NET_E_OK) {
		pr_warn("udp transmit fail: %d, remote address: %08x:%d", ret,
					(uint32_t)addr, mvbs_htons(port));

		return -ERR_SEND;
	}

	return 0;
}

static int32_t udp_trans_sendto(struct transport *this, locator_t *dst,
				const void *buf, size_t length)
{
	struct udp_transport *udp_trans;

	if (this == NULL) {
		return -ERR_INVALID;
	}

	udp_trans = container_of(this, struct udp_transport, ops);

	/* UDP link */
	if (dst->kind == LOCATOR_KIND_UDPv4) {
		/* FIXME:
		 * The following testing is not available for multiple-linking.
		 */
		if (udp_trans_test_link_ready(udp_trans, (uint32_t)(-1)) == 0) {
			return ERR_NOTREADY;
		}

		return udp_trans_send(udp_trans, dst, (void *)buf, (uint16_t)length);
	}

	return ERR_LOCATOR;
}

static int32_t udp_trans_get_locator(struct transport *this, locator_t *loc,
					    uint16_t loc_type, uint16_t idx)
{
	struct udp_transport *trans;

	if ((this == NULL) || (loc == NULL)) {
		return -ERR_INVALID;
	}

	trans = container_of(this, struct udp_transport, ops);

	switch (loc_type) {
		case LOC_META_UC:
			return udp_trans_get_meta_uc_loc(trans, loc, idx);

		case LOC_META_MC:
			if (idx > 0) {
				return -ERR_NOENT;
			}

			return udp_trans_get_meta_mc_loc(trans, loc);

		case LOC_USER_UC:
			return udp_trans_get_user_uc_loc(trans, loc, idx);

		case LOC_USER_MC:
			return -ERR_NOENT;
	}

	return -ERR_INVALID;
}

static uint32_t udp_trans_is_ready(struct transport *this, uint32_t link_mask)
{
	struct udp_transport *udp_trans;

	if (this == NULL) {
		return false;
	}

	udp_trans = container_of(this, struct udp_transport, ops);

	return udp_trans_test_link_ready(udp_trans, link_mask);
}

static bool udp_trans_detect_master_link(struct transport *this,
					     locator_t *loc)
{
	struct udp_transport *udp_trans;
	uint32_t ip;
	uint32_t subnet;

	if (this == NULL) {
		return false;
	}

	if (loc == NULL) {
		return false;
	}

	udp_trans = container_of(this, struct udp_transport, ops);

	if (loc->kind != LOCATOR_KIND_UDPv4) {
		return false;
	}

	const struct udp_info *info = udp_trans->cfg_udp->info;

	ip     = locator_get_ipv4_addr(loc);
	subnet = info[0].addr_uint32_le & info[0].mask_uint32_le;

	return (ip & info[0].mask_uint32_le) == subnet;
}

static int32_t udp_trans_detect_reachable(struct transport *this,
					      locator_t *loc)
{
	struct udp_transport	*udp_trans;
	const struct udp_info	*info;

	uint32_t ip;
	uint32_t subnet;

	if (this == NULL) {
		return -ERR_INVALID;
	}

	if (loc == NULL) {
		return -ERR_INVALID;
	}

	udp_trans = container_of(this, struct udp_transport, ops);

	if (loc->kind != LOCATOR_KIND_UDPv4) {
		return -ERR_NOENT;
	}

	ip = locator_get_ipv4_addr(loc);

	if (ip == mulicast_ip_uint32_le) {
		return 0;
	}

	for (uint16_t i = 0; i < udp_trans->cfg_udp->info_cnt; i++) {
		info = &udp_trans->cfg_udp->info[i];

		subnet = info->addr_uint32_le & info->mask_uint32_le;

		if ((ip & info->mask_uint32_le) == subnet) {
			return i+1;
		}
	}

	return -ERR_NOENT;
}

static void udp_trans_deinit(struct udp_transport *trans)
{
	struct udp_rtps_link	*link;
	uint16_t		i;

	if (trans == NULL) {
		return;
	}

	for (i = 0; i < trans->cfg_udp->info_cnt; i++) {
		if (!udp_trans_udp_link_is_ready(trans, i)) {
			continue;
		}

		link	  = trans->links + i;

		mvbs_socket_close(link->sock_meta_mc);
		mvbs_socket_close(link->sock_meta_uc);
		mvbs_socket_close(link->sock_user_uc);

		udp_trans_udp_link_set_unready(trans, i);
	}

	trans->udp_link_status	= 0;
}

static void udp_trans_destroy(struct transport *this)
{
	struct udp_transport *udp_trans;

	if (this == NULL) {
		return;
	}

	udp_trans = container_of(this, struct udp_transport, ops);

	udp_trans_deinit(udp_trans);
}

static void udp_trans_setup_ops(struct udp_transport *udp_trans,
				transport_listener_cb listener,
				udp_rx_indication rx_indication,
				struct participant *ptcp)
{
	udp_trans->ops.sendto		  = udp_trans_sendto;
	udp_trans->ops.get_locator	  = udp_trans_get_locator;
	udp_trans->ops.is_ready		  = udp_trans_is_ready;
	udp_trans->ops.detect_master_link = udp_trans_detect_master_link;
	udp_trans->ops.detect_reachable   = udp_trans_detect_reachable;
	udp_trans->ops.destroy		  = udp_trans_destroy;

	udp_trans->listener		  = listener;
	udp_trans->recv_callback	  = rx_indication;
	udp_trans->ptcp			  = ptcp;
}

#pragma weak udp_trans_setup_cfg
void udp_trans_setup_cfg(struct udp_transport *trans,
				const struct transport_info *trans_info)
{
	const struct transport_info_udp	*udp_info;

	udp_info	 = trans_info->udp;

	trans->cfg_udp	 = udp_info;
	trans->cfg_local = trans_info->local_comm;
}

static void udp_trans_net_on_change(void *args, uint32_t status)
{
	struct udp_transport *trans = (struct udp_transport *)args;
	int32_t	count;

	(void)status;

	if (trans == NULL) {
		return;
	}

	(void)mvbs_atomic_add(&trans->net_st_cb_cnt, 1);

	count = mvbs_atomic_add(&trans->listener_cb_counter, 1);

	if (count != 0) {
		return;
	}

	do {
		udp_trans_link_update(trans);

		count = mvbs_atomic_sub(&trans->listener_cb_counter, 1);

	} while (count > 1);

	return;
}

static int32_t udp_trans_init(struct udp_transport *trans,
			      const struct transport_info *trans_info,
			      struct participant *ptcp,
			      udp_rx_indication rx_indication,
			      transport_listener_cb listener)
{
	bool		ret;

	mvbs_memzero(trans, sizeof(*trans));

	mvbs_atomic_set(&trans->listener_cb_counter, 0);
	mvbs_atomic_set(&trans->net_st_cb_cnt, 0);

	trans->udp_link_status	= 0;
	trans->domain_id	= ptcp->attr->domain_id;

	udp_trans_setup_cfg(trans, trans_info);

	udp_trans_setup_ops(trans, listener, rx_indication, ptcp);

	/* First try to setup network */
	udp_trans_link_update(trans);

	ret = mvbs_net_status_listener_register(udp_trans_net_on_change, trans);
	if (!ret) {
		udp_trans_link_update(trans);

		if (udp_trans_test_link_ready(trans, (uint32_t)(-1)) == 0) {
			pr_err(ERR_FAULT, "Failed to create UDP Transport and register net status listener cb.");
			return -ERR_FAULT;
		}
	}

	return 0;
}

struct transport *transport_udp_create(struct participant *ptcp,
				       const struct transport_info *trans_info,
				       udp_rx_indication rx_indication,
				       transport_listener_cb listener)
{
	struct udp_transport	*trans = NULL;

	if (trans_info->udp == NULL) {
		pr_err(ERR_INVALID, "Invalid locator setting...");
		return NULL;
	}

	trans = (struct udp_transport *)ptcp->ptransport;

	(void)udp_trans_init(trans, trans_info, ptcp, rx_indication, listener);

	return &trans->ops;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
