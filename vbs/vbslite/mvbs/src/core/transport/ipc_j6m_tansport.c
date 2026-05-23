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
#include <mvbs/utils/string.h>
#include <mvbs/utils/log.h>
#include <mvbs/adapter/adapter.h>

#ifndef MVBS_IPC_TXBUFSIZE
#define MVBS_IPC_TXBUFSIZE 4090
#endif

#ifndef MVBS_IPC_RXBUFSIZE
#define MVBS_IPC_RXBUFSIZE 4090
#endif

static struct ipc_j6m_transport *ipc_j6m_trans;

static void ipc_j6m_trans_setup(struct ipc_j6m_transport *trans)
{
	ipc_j6m_trans = trans;
}

static int32_t ipc_j6m_trans_sendto(struct transport *this, locator_t *dst,
						const void *buf, size_t size)
{
	(void) this;
	(void) dst;

	void *data = (void *)buf;

	int32_t ret	= 0;

	ret = mvbs_ipc_j6m_send(data, (uint16_t)size);

	return ret;
}

static int32_t ipc_j6m_trans_get_locator(struct transport *this, locator_t *loc,
						uint16_t loc_type, uint16_t idx)
{
	struct ipc_j6m_transport *trans;

	if ((this == NULL) || (loc == NULL)) {
		return -ERR_INVALID;
	}

	if (idx > 0) {
		return -ERR_NOENT;
	}

	trans = container_of(this, struct ipc_j6m_transport, ops);

	switch (loc_type) {
		case LOC_META_UC:
		case LOC_META_MC:
		case LOC_USER_UC:
		case LOC_USER_MC:
			*loc = trans->locator;
			return 0;
	}

	return -ERR_INVALID;
}

static uint32_t ipc_j6m_trans_is_ready(struct transport *this,
					uint32_t link_mask)
{
	if (this == NULL) {
		return 0;
	}

	return 0x01 & link_mask;
}

static bool ipc_j6m_trans_detect_master_link(struct transport *this,
					     locator_t *loc)
{
	if (this == NULL) {
		return false;
	}

	if (loc == NULL) {
		return false;
	}

	if (loc->kind != LOCATOR_KIND_IPC) {
		return false;
	}

	return true;
}

static int32_t ipc_j6m_trans_detect_reachable(struct transport *this,
					      locator_t *loc)
{
	if (this == NULL) {
		return -ERR_INVALID;
	}

	if (loc == NULL) {
		return -ERR_INVALID;
	}

	if (loc->kind != LOCATOR_KIND_IPC) {
		return -ERR_FAULT;
	}

	return 0;
}

static void ipc_j6m_trans_destroy(struct transport *this)
{
	if (this == NULL) {
		pr_err(ERR_INVALID, "The param transport is null!\n");
		return;
	}

	ipc_j6m_trans_setup(NULL);
}

static void ipc_j6m_trans_init(ipc_j6m_transport_t *trans,
			       transport_listener_cb listener,
			       ipc_j6m_rx_indication rx_indication,
			       struct participant *ptcp)
{
	mvbs_memzero(trans, sizeof(*trans));

	trans->ops.sendto	      = ipc_j6m_trans_sendto;
	trans->ops.get_locator	      = ipc_j6m_trans_get_locator;
	trans->ops.is_ready	      = ipc_j6m_trans_is_ready;
	trans->ops.detect_master_link = ipc_j6m_trans_detect_master_link;
	trans->ops.detect_reachable   = ipc_j6m_trans_detect_reachable;
	trans->ops.destroy	      = ipc_j6m_trans_destroy;

	trans->listener		      = listener;
	trans->recv_callback	      = rx_indication;
	trans->ptcp		      = ptcp;
}

bool mvbs_ipc_j6m_rx_indication(const uint8_t *buff, uint16_t len)
{
	struct ipc_j6m_transport *trans = NULL;
	int32_t ret = 0;

	trans = ipc_j6m_trans;

	if (trans == NULL) {
		return -ERR_NOENT;
	}

	ret = trans->recv_callback(trans->ptcp, (uint8_t *)buff, (size_t)len);

	return (ret > 0) ? true : false;
}

/* old callback, just for compatible */
int32_t j6_ipc_mvbs_rx_indication(const uint8_t *data, uint16_t len)
{
	mvbs_ipc_j6m_rx_indication(data, len);

	return 0;
}

struct transport *transport_ipc_j6m_create(struct participant *ptcp,
				const struct transport_info *trans_info,
				ipc_j6m_rx_indication rx_indication,
				transport_listener_cb listener)
{
	struct ipc_j6m_transport	*trans = NULL;
	const struct transport_info_ipc_j6m *cfg;

	if ((ptcp == NULL) || (trans_info == NULL) || (rx_indication == NULL)) {
		return NULL;
	}

	cfg = trans_info->ipc_j6m;
	if (cfg == NULL) {
		return NULL;
	}

	trans = (struct ipc_j6m_transport *)ptcp->ptransport;

	ipc_j6m_trans_init(trans, listener, rx_indication, ptcp);

	trans->locator.kind = LOCATOR_KIND_IPC;

	trans->cfg = trans_info->ipc_j6m;

	ipc_j6m_trans_setup(trans);

	return &trans->ops;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
