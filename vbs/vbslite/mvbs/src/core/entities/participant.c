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

#define MVBSLOG_MODULE MVBSLOG_MODULE_PARTICIPANT

#include <core/core.h>
#include <mvbs/mvbs.h>
#include <mvbs/errno.h>
#include <mvbs/utils/timer.h>
#include <mvbs/utils/log.h>
#include <mvbs/utils/time.h>
#include <mvbs/rtps/locator.h>
#include <mvbs/adapter/adapter.h>
#include <mvbs/core/netio/socket.h>
#include <discovery/dpse.h>
#include <discovery/sedp_agent.h>
#include <messages/message_receiver.h>
#include <security/security.h>

#if PARTICIPANT_VERBOSE && RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

mvbs_reader_t *ptcp_get_reader_with_eid(participant_t *ptcp,
					rtps_entity_id_t reader_eid)
{
	uint32_t key;
	mvbs_reader_t *r;

	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "ptcp is NULL.");
		return NULL;
	}

	if (reader_eid.entity_kind != USER_DEFINED_READER_WITHOUT_KEY) {
		return NULL;
	}

	key = rtps_entity_id_get_key(reader_eid);

	r = ptcp_get_reader_by_index(ptcp, key - 1);

	return r;
}

mvbs_reader_t *ptcp_get_reader_with_wproxy(participant_t *ptcp,
				const struct participant_proxy *ptcp_proxy,
				struct rtps_entity_id writer_eid)
{
	mvbs_reader_t		*r = NULL;
	struct writer_proxy	*proxy = NULL;

	if ((ptcp == NULL) || (ptcp_proxy == NULL)) {
		pr_err(ERR_INVALID, "ptcp or ptcp_proxy is NULL.");
		return NULL;
	}

	ptcp_foreach_reader(ptcp, r) {
		reader_foreach_proxy(r, proxy) {
			if (proxy->ptcp_proxy != ptcp_proxy) {
				continue;
			}

			if (rtps_entity_id_equal(&proxy->eid, &writer_eid)) {
				return r;
			}
		}
	}

	return NULL;
}

mvbs_reader_t *ptcp_get_reader_with_topic(const participant_t *ptcp,
					  const char *topicname)
{
	mvbs_reader_t *r = NULL;

	/* topicname[0] == '\0' is better then strlen(topicname) == 0 */
	if ((ptcp == NULL) || (topicname == NULL) || (topicname[0] == '\0')) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	ptcp_foreach_reader(ptcp, r) {
		if (reader_topicname_equal(r, topicname)) {
			return r;
		}
	}

	return NULL;
}

mvbs_reader_t *ptcp_get_reader_with_type(struct participant *ptcp,
					   const char *type_name)
{
	mvbs_reader_t *r = NULL;

	/* type_name[0] == '\0' is better then strlen(type_name) == 0 */
	if ((ptcp == NULL) || (type_name == NULL) || (type_name[0] == '\0')) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	ptcp_foreach_reader(ptcp, r) {
		if (reader_typename_equal(r, type_name)) {
			return r;
		}
	}

	return NULL;
}

mvbs_reader_t *ptcp_get_reader_with_key(struct participant *ptcp,
					const char *key)
{
	mvbs_reader_t *r = NULL;

	/* key[0] == '\0' is better then strlen(key) == 0 */
	if ((ptcp == NULL) || (key == NULL) || (key[0] == '\0')) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	ptcp_foreach_reader(ptcp, r) {
		/* Filter out the builtin endpoint and readers without key */
		if (reader_key_equal(r, key)) {
			return r;
		}
	}

	return NULL;
}

mvbs_writer_t *ptcp_get_writer_with_eid(struct participant *ptcp,
					struct rtps_entity_id writer_eid)
{
	uint32_t key;
	mvbs_writer_t *w;

	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "ptcp is NULL.");
		return NULL;
	}

	if (writer_eid.entity_kind != USER_DEFINED_WRITER_WITHOUT_KEY) {
		return NULL;
	}

	key = rtps_entity_id_get_key(writer_eid);

	w = ptcp_get_writer_by_index(ptcp, key - 1);

	return w;
}

mvbs_writer_t *ptcp_get_writer_with_rproxy(struct participant *ptcp,
				const struct participant_proxy *ptcp_proxy,
				struct rtps_entity_id writer_eid)
{
	mvbs_writer_t		*w = NULL;
	struct reader_proxy	*rproxy = NULL;

	if ((ptcp == NULL) || (ptcp_proxy == NULL)) {
		pr_err(ERR_INVALID, "ptcp or ptcp_proxy is NULL.");
		return NULL;
	}

	ptcp_foreach_writer(ptcp, w) {
		writer_foreach_proxy(w, rproxy) {
			if (rproxy->ptcp_proxy != ptcp_proxy) {
				continue;
			}

			if (rtps_entity_id_equal(&rproxy->eid, &writer_eid)) {
				return w;
			}
		}
	}

	return NULL;
}

mvbs_writer_t *ptcp_get_writer_with_topic(const struct participant *ptcp,
					  const char *topicname)
{
	mvbs_writer_t *w = NULL;

	/* topicname[0] == '\0' is better then strlen(topicname) == 0 */
	if ((ptcp == NULL) || (topicname == NULL) || (topicname[0] == '\0')) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	ptcp_foreach_writer(ptcp, w) {
		if (writer_topicname_equal(w, topicname)) {
			return w;
		}
	}

	return NULL;
}

mvbs_writer_t *ptcp_get_writer_with_type(struct participant *ptcp,
					 const char *type_name)
{
	mvbs_writer_t *w = NULL;

	/* topicname[0] == '\0' is better then strlen(topicname) == 0 */
	if ((ptcp == NULL) || (type_name == NULL) || (type_name[0] == '\0')) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	ptcp_foreach_writer(ptcp, w) {
		if (writer_typename_equal(w, type_name)) {
			return w;
		}
	}

	return NULL;
}

mvbs_writer_t *ptcp_get_writer_with_key(struct participant *ptcp,
					const char *key)
{
	mvbs_writer_t *w = NULL;

	/* key[0] == '\0' is better then strlen(key) == 0 */
	if ((ptcp == NULL) || (key == NULL) || (key[0] == '\0')) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	ptcp_foreach_writer(ptcp, w) {
		/* Filter out the builtin endpoint and writers without key */
		if (writer_key_equal(w, key)) {
			return w;
		}
	}

	return NULL;
}

mvbs_reader_t *ptcp_get_matching_reader(participant_t *ptcp,
					const endpoint_info_t *info)
{
	mvbs_reader_t *r;

	if ((ptcp == NULL) || (info == NULL)) {
		pr_err(ERR_INVALID, "ptcp or info is NULL.");
		return NULL;
	}

	ptcp_foreach_reader(ptcp, r) {
		if (reader_match_ep_info(r, info)) {
			return r;
		}
	}

	return NULL;
}

mvbs_writer_t *ptcp_get_matching_writer(participant_t *ptcp,
					const endpoint_info_t *info)
{
	mvbs_writer_t *w;

	if ((ptcp == NULL) || (info == NULL)) {
		return NULL;
	}

	ptcp_foreach_writer(ptcp, w) {
		if (writer_match_ep_info(w, info)) {
			return w;
		}
	}

	return NULL;
}

const locator_t *ptcp_get_builtin_multicast(participant_t *ptcp)
{
	/* FIXME: This locator info should be provided by transport */
	static locator_t loc = {
		.kind = LOCATOR_KIND_INVALID,
	};

	if (loc.kind != LOCATOR_KIND_INVALID) {
		return &loc;
	}

	locator_init_meta_multicast(&loc, ptcp->attr->domain_id);
	if (ptcp->attr->trans_info.ipc_j6m != NULL) {
		loc.kind = LOCATOR_KIND_IPC;
	}

	return &loc;
}

const endpoint_info_t *ptcp_find_static_remote_reader(participant_t *ptcp,
						     int16_t user_id)
{
	const endpoint_info_t *info;

	if (ptcp == NULL) {
		return NULL;
	}

	for (uint8_t i = 0; i < ptcp->attr->static_reader_num; i++) {
		info = &ptcp->attr->static_reader_attrs[i];

		if (user_id == info->user_defined_id) {
			return info;
		}
	}

	return NULL;
}

const endpoint_info_t *ptcp_find_static_remote_writer(participant_t *ptcp,
						     int16_t user_id)
{
	const endpoint_info_t *info;

	if (ptcp == NULL) {
		return NULL;
	}

	for (uint8_t i = 0; i < ptcp->attr->static_writer_num; i++) {
		info = &ptcp->attr->static_writer_attrs[i];

		if (user_id == info->user_defined_id) {
			return info;
		}
	}

	return NULL;
}

uint8_t ptcp_get_max_user_readers(const struct participant *ptcp)
{
	return ptcp->attr->reader_num;
}

uint8_t ptcp_get_max_user_writers(const struct participant *ptcp)
{
	return ptcp->attr->writer_num;
}

participant_proxy_t *ptcp_get_proxy_with_name(participant_t *ptcp,
						  char *ptcp_name)
{
	struct participant_proxy *ptcp_proxy = NULL;

	if ((ptcp == NULL) || (ptcp_name == NULL)) {
		return NULL;
	}

	ptcp_foreach_proxy(ptcp, ptcp_proxy) {
		if (mvbs_strcmp(ptcp_proxy->ptcp_name, ptcp_name) == 0) {
			return ptcp_proxy;
		}
	}

	return NULL;
}

participant_proxy_t *ptcp_get_proxy_with_guid_prefix(participant_t *ptcp,
					struct rtps_guid_prefix *prefix)
{
	struct participant_proxy *ptcp_proxy = NULL;

	if ((ptcp == NULL) || (prefix == NULL)) {
		return NULL;
	}

	ptcp_foreach_proxy(ptcp, ptcp_proxy) {
		if (rtps_guid_prefix_equal(&ptcp_proxy->guid.prefix, prefix)) {
			return ptcp_proxy;
		}
	}

	return NULL;
}

static void ptcp_dump_ptcp_inital_info(participant_t *ptcp)
{
	struct udp_transport *udp_trans;

	pr_info("ptcp: %s on CPU%d; Session ID: 0x%08X 0x%08X; GUID: "
			GUID_PREFIX_FMT " %d w, %d r, version: "
			MVBS_VERSION_STRING,
			ptcp_get_name(ptcp),
			mvbs_get_core_id(),
			ptcp_get_session_id_hi(ptcp),
			ptcp_get_session_id_lo(ptcp),
			GUID_PREFIX_PARTS(ptcp->guid_prefix.id),
			ptcp_get_max_user_writers(ptcp),
			ptcp_get_max_user_readers(ptcp));

	if (ptcp->attr->trans_info.udp->info_cnt == 0U) {
		return;
	}

	udp_trans = container_of(ptcp->ptransport, struct udp_transport, ops);

	pr_info("ptcp [%s] udp info: meta mc:%d, meta uc:%d, user uc:%d, net stat cb:%d",
			ptcp_get_name(ptcp),
			udp_trans->links[0].sock_meta_mc,
			udp_trans->links[0].sock_meta_uc,
			udp_trans->links[0].sock_user_uc,
			mvbs_atomic_read(&udp_trans->net_st_cb_cnt));

	return;
}

static void ptcp_dump_ptcp_discovery_info(participant_t *ptcp)
{
	pr_info("ptcp:%s, %u.%09us, %u.%09us, %u.%09us, %u.%09us",
			ptcp_get_name(ptcp),
			(uint32_t)ptcp->eth_linkup_t.seconds,
			ptcp->eth_linkup_t.nanosec,
			(uint32_t)ptcp->first_ptcp_match_t.seconds,
			ptcp->first_ptcp_match_t.nanosec,
			(uint32_t)ptcp->first_topic_match_t.seconds,
			ptcp->first_topic_match_t.nanosec,
			(uint32_t)ptcp->first_vbslite_match_done_t.seconds,
			ptcp->first_vbslite_match_done_t.nanosec);

	return;
}

static void ptcp_dump_ptcp_deserver_count_info(participant_t *ptcp)
{
	pr_info("deserver packet: ptcp:%s, pdp:%d, dp:%d, ack:%d, heartbeat:%d, gap:%d",
			ptcp_get_name(ptcp),
			ptcp->deserver_pdp_count,
			ptcp->deserver_edp_count,
			ptcp->deserver_ack_count,
			ptcp->deserver_heartbeat_count,
			ptcp->deserver_gap_count);

	return;
}

static void ptcp_dump_ptcp_task_load(participant_t *ptcp)
{
	pr_info("%s: task load %d, discovery: %d,%d,%d,%d,%d|%d,%d,%d,%d,%d, user: %d,%d,%d,%d|%d,%d,%d,%d, diag: %d,%d",
			ptcp_get_name(ptcp), mvbs_get_task_load(),
			ptcp->recv_pdp_cnt, ptcp->recv_edp_cnt,
			ptcp->recv_bi_ack_cnt, ptcp->recv_bi_hb_cnt,
			ptcp->recv_bi_gap_cnt,
			ptcp->send_pdp_cnt, ptcp->send_edp_cnt,
			ptcp->send_bi_ack_cnt, ptcp->send_bi_hb_cnt,
			ptcp->send_bi_gap_cnt,
			ptcp->recv_user_data_cnt, ptcp->recv_user_ack_cnt,
			ptcp->recv_user_hb_cnt, ptcp->recv_user_gap_cnt,
			ptcp->send_user_data_cnt, ptcp->send_user_ack_cnt,
			ptcp->send_user_hb_cnt, ptcp->send_user_gap_cnt,
			ptcp->send_diag_cnt, ptcp->send_record_cnt);

	ptcp->total_pdp_send_cnt += ptcp->send_pdp_cnt;
	ptcp->total_pdp_recv_cnt += ptcp->recv_pdp_cnt;

	ptcp->recv_pdp_cnt = 0;
	ptcp->recv_edp_cnt = 0;
	ptcp->recv_bi_ack_cnt = 0;
	ptcp->recv_bi_hb_cnt = 0;
	ptcp->recv_bi_gap_cnt = 0;

	ptcp->send_pdp_cnt = 0;
	ptcp->send_edp_cnt = 0;
	ptcp->send_bi_ack_cnt = 0;
	ptcp->send_bi_hb_cnt = 0;
	ptcp->send_bi_gap_cnt = 0;

	ptcp->recv_user_data_cnt = 0;
	ptcp->recv_user_ack_cnt = 0;
	ptcp->recv_user_hb_cnt = 0;
	ptcp->recv_user_gap_cnt = 0;

	ptcp->send_user_data_cnt = 0;
	ptcp->send_user_ack_cnt = 0;
	ptcp->send_user_hb_cnt = 0;
	ptcp->send_user_gap_cnt = 0;

	ptcp->send_diag_cnt = 0;
	ptcp->send_record_cnt = 0;

	return;
}

void ptcp_dump_ptcp_info(participant_t *ptcp)
{
	if (ptcp == NULL) {
		return;
	}

	if (ptcp->attr->ptcp_dump_period == 0) {
		return;
	}

	ptcp->period_dump_ptcp--;
	if (ptcp->period_dump_ptcp != 0) {
		return;
	}

	/* ptcp->attr->ptcp_dump_period * ptcp->attr->sched_period_ms */
	/* default 3 min*/
	ptcp->period_dump_ptcp = ptcp->attr->ptcp_dump_period;

	if (ptcp->dump_ptcp_info_cnt < 10) {
		ptcp_dump_ptcp_inital_info(ptcp);

		ptcp->dump_ptcp_info_cnt++;
	}

	ptcp_dump_ptcp_discovery_info(ptcp);

	ptcp_dump_ptcp_task_load(ptcp);

	return;
}

void ptcp_dump_proxy_info(participant_t *ptcp)
{
	participant_proxy_t	*proxy;
	uint32_t		active_cnt;

	if (ptcp == NULL) {
		return;
	}

	if (ptcp->attr->proxy_dump_period == 0) {
		return;
	}

	ptcp->period_dump_proxy--;
	if (ptcp->period_dump_proxy != 0) {
		return;
	}

	/* ptcp->attr->proxy_dump_period * ptcp->attr->sched_period_ms */
	/* default 2 min*/
	ptcp->period_dump_proxy = ptcp->attr->proxy_dump_period;

	ptcp_dump_ptcp_deserver_count_info(ptcp);

	pr_info("%s: pkg recv/lost: %d/%d, UDP sent/fail/omit: %d/%d/%d, LOC sent/fail: %d/%d, pdp send/recv %d/%d, record fail: %d",
				ptcp_get_name(ptcp),
				ptcp->udp_recv_cnt, ptcp->udp_lost_cnt,
				ptcp->udp_sent_cnt, ptcp->udp_sent_fail,
				ptcp->udp_omit_cnt,
				ptcp->loc_sent_cnt, ptcp->loc_sent_fail,
				ptcp->total_pdp_send_cnt,
				ptcp->total_pdp_recv_cnt,
				ptcp->recorder_send_fail_cnt);

	active_cnt = ptcp_get_proxy_active_cnt(ptcp);

	ptcp_foreach_proxy(ptcp, proxy) {
		pr_info("[%d/%d] = " GUID_PREFIX_FMT ": %s(%d), rw[%d,%d,%d], rr[%d,%d,%d], sw[%d,%d,%d], sr[%d,%d,%d]",
				ptcp_proxy_get_index(proxy), active_cnt,
				GUID_PREFIX_PARTS(proxy->guid.prefix.id),
				ptcp_proxy_get_name(proxy),
				ptcp_proxy_get_type(proxy),
				/* recv writer edp */
				proxy->pub_reader_edp_completed,
				(uint32_t)proxy->sddp_proxies.pub_reader.start_sn - 1,
				proxy->sddp_proxies.pub_reader.heartbeat_count,
				/* recv reader edp */
				proxy->sub_reader_edp_completed,
				(uint32_t)proxy->sddp_proxies.sub_reader.start_sn - 1,
				proxy->sddp_proxies.sub_reader.heartbeat_count,
				/* send writer edp */
				proxy->pub_writer_edp_completed,
				(uint32_t)proxy->sddp_proxies.pub_writer.start_sn - 1,
				proxy->sddp_proxies.pub_writer.acknack_count,
				/* send reader edp */
				proxy->sub_writer_edp_completed,
				(uint32_t)proxy->sddp_proxies.sub_writer.start_sn - 1,
				proxy->sddp_proxies.sub_writer.acknack_count);
	}
}

void ptcp_dump_reader_match_info(participant_t *ptcp)
{
	mvbs_reader_t *r;

	if ((ptcp == NULL) || (ptcp->attr->reader_num == 0)) {
		return;
	}

	if (ptcp->attr->reader_dump_period == 0) {
		return;
	}

	ptcp->period_dump_reader--;
	if (ptcp->period_dump_reader != 0) {
		return;
	}

	/* ptcp->attr->reader_dump_period * ptcp->attr->sched_period_ms */
	ptcp->period_dump_reader = ptcp->attr->reader_dump_period;

	r = ptcp_get_reader_by_index(ptcp, ptcp->dump_reader_idx);
	if (r == NULL) {
		ptcp->dump_reader_idx = 0;

		r = ptcp_get_reader_by_index(ptcp, ptcp->dump_reader_idx);
	}

	ptcp->dump_reader_idx++;

	pr_info("[%s] reader [%s] (%d) -> match:%d/%08X, lost:%d, recv:%d, commit:%d, live_to:%d, dl_miss:%d, rec_cfg: %d",
			ptcp_get_name(ptcp), reader_get_topicname(r),
			reader_deserialize_mode_is_plain(r),
			reader_get_online_proxy_count(r),
			reader_get_remote_ptcp_map(r),
			reader_get_lost_sample(r),
			reader_get_received_sample(r),
			reader_get_committed_sample(r),
			reader_get_liveliness_timeout_count(r),
			reader_get_deadline_missed_count(r),
			reader_get_configure(r));
}

void ptcp_dump_writer_match_info(participant_t *ptcp)
{
	mvbs_writer_t *w;

	if ((ptcp == NULL) || (ptcp->attr->writer_num == 0)) {
		return;
	}

	if (ptcp->attr->writer_dump_period == 0) {
		return;
	}

	ptcp->period_dump_writer--;
	if (ptcp->period_dump_writer != 0) {
		return;
	}

	/* ptcp->attr->writer_dump_period * ptcp->attr->sched_period_ms */
	ptcp->period_dump_writer = ptcp->attr->writer_dump_period;

	w = ptcp_get_writer_by_index(ptcp, ptcp->dump_writer_idx);
	if (w == NULL) {
		ptcp->dump_writer_idx = 0;

		w = ptcp_get_writer_by_index(ptcp, ptcp->dump_writer_idx);
	}

	ptcp->dump_writer_idx++;

	pr_info("[%s] writer [%s] (%d) -> match:%d/%08X, commit:%d, resend:%d, send: %d/%d, rec_cfg: %d",
			ptcp_get_name(ptcp), writer_get_topicname(w),
			writer_serialize_mode_is_plain(w),
			writer_get_online_proxy_count(w),
			writer_get_remote_ptcp_map(w),
			writer_get_committed_sample(w),
			writer_get_resend_samples(w),
			writer_get_udp_sent_cnt(w),
			writer_get_udp_sent_fail(w),
			writer_get_configure(w));
}

bool ptcp_detect_preferred_proxy(participant_t *ptcp,
				 participant_proxy_t *proxy)
{
	const char *preferred_item;
	size_t i = 0;

	for (i = 0; i < ptcp->attr->preferred_list_num; i++) {
		preferred_item = ptcp->attr->preferred_list[i];
		if (mvbs_strcmp(proxy->ptcp_name, preferred_item) == 0) {
			return true;
		}
	}

	return false;
}

static bool ptcp_proxy_deactivate(participant_t *ptcp,
				  participant_proxy_t *ptcp_proxy,
				  bool force)
{
	mvbs_reader_t *r;
	mvbs_writer_t *w;

	pr_debug("ptcp proxy name: %s, has_endpoints: %d",
			ptcp_proxy->ptcp_name, ptcp_proxy->has_endpoints);

	/* Cancel this comments when buildin ep removed from pool */
	if (ptcp_proxy->has_endpoints != 0) {
		if (!force) {
			return false;
		}
	}

	pr_debug("Remove all reader proxy from ptcp_proxy [%s]",
					ptcp_proxy->ptcp_name);
	ptcp_foreach_writer(ptcp, w) {
		pr_debug("Scan reader proxy of writer [%s]",
					writer_get_topicname(w));
		writer_remove_proxies_with_ptcp(w, ptcp_proxy);
	}

	pr_debug("Remove all writer proxy from ptcp_proxy [%s]",
					ptcp_proxy->ptcp_name);
	ptcp_foreach_reader(ptcp, r) {
		pr_debug("Scan writer proxy of reader [%s]",
					reader_get_topicname(r));
		reader_remove_proxies_with_ptcp(r, ptcp_proxy);
	}

	ptcp_proxy->has_endpoints = 0;

	if (ptcp_proxy->liveliness_td != TIMER_DESC_INVALID) {
		mvbs_timer_delete(ptcp, ptcp_proxy->liveliness_td);
	}

	return true;
}

static participant_proxy_t *ptcp_proxy_alloc(participant_t *ptcp)
{
	void *proxy;

	proxy = mem_pool_alloc(&ptcp->proxies);

	return (participant_proxy_t *)proxy;
}

participant_proxy_t *ptcp_proxy_create(participant_t *ptcp, bool force)
{
	participant_proxy_t *proxy;

	proxy = ptcp_proxy_alloc(ptcp);
	if (proxy != NULL) {
		return proxy;
	}

	if (!force) {
		return NULL;
	}

	ptcp_foreach_proxy(ptcp, proxy) {
		if (proxy->preferred != 0U) {
			continue;
		}

		if (ptcp_proxy_deactivate(ptcp, proxy, false)) {
			return proxy;
		}
	}

	ptcp_foreach_proxy(ptcp, proxy) {
		if (proxy->preferred != 0U) {
			continue;
		}

		if (ptcp_proxy_deactivate(ptcp, proxy, true)) {
			return proxy;
		}
	}

	return NULL;
}

void ptcp_proxy_destroy(participant_proxy_t *proxy)
{
	participant_t *ptcp;

	if (proxy == NULL) {
		return;
	}

	ptcp = ptcp_proxy_get_ptcp(proxy);

	if (ptcp_proxy_deactivate(ptcp, proxy, true)) {
		pr_info("ptcp proxy destroy: %s", proxy->ptcp_name);

		ptcp_proxy_free(proxy);
	}

	ptcp_proxy_on_change(proxy, false);
}

static void ptcp_proxy_liveliness_lost(void *arg)
{
	participant_proxy_t *proxy = (participant_proxy_t *)arg;

	pr_info("ptcp proxy lost liveliness: %s", proxy->ptcp_name);

	ptcp_proxy_destroy(proxy);
}

bool ptcp_proxy_liveliness_enable(participant_proxy_t *proxy)
{
	struct participant *ptcp;
	int32_t ret = 0;

	if (proxy == NULL) {
		return false;
	}

	/* overflow */
	if (mvbs_duration_is_infinite(&proxy->lease_duration)) {
		proxy->liveliness_td = TIMER_DESC_INVALID;

		pr_debug("ptcp proxy liveliness disabled: %s",
						proxy->ptcp_name);

		return true;
	}

	ptcp = ptcp_proxy_get_ptcp(proxy);

	proxy->liveliness_td = mvbs_timer_create(ptcp,
						ptcp_proxy_liveliness_lost,
						proxy, 0);
	if (proxy->liveliness_td == TIMER_DESC_INVALID) {
		pr_err(ERR_NOMEM, "Fail to create timer for ptcp liveliness: %s",
						proxy->ptcp_name);

		return false;
	}

	ret = mvbs_timer_start(ptcp, proxy->liveliness_td, MVBS_TIMER_RELTIME,
			     proxy->lease_duration.seconds,
			     proxy->lease_duration.nanosec);
	if (ret < 0) {
		pr_err(ret, "Fail to start timer for ptcp [%s] liveliness.",
						proxy->ptcp_name);

		mvbs_timer_delete(ptcp, proxy->liveliness_td);

		return false;
	}

	pr_debug("ptcp proxy liveliness started: %s", proxy->ptcp_name);

	return true;
}

void ptcp_proxy_liveliness_reset(participant_proxy_t *proxy)
{
	struct participant *ptcp;
	int32_t ret;

	if (proxy == NULL) {
		return;
	}

	if (proxy->liveliness_td == TIMER_DESC_INVALID) {
		pr_debug("ptcp liveliness disabled:%s", proxy->ptcp_name);
		return;
	}

	ptcp = ptcp_proxy_get_ptcp(proxy);

	ret = mvbs_timer_update_timeout(ptcp, proxy->liveliness_td,
				      MVBS_TIMER_RELTIME,
				      proxy->lease_duration.seconds,
				      proxy->lease_duration.nanosec);
	if (ret == 0) {
		return;
	}

	pr_err(ret, "Fail to restart ptcp liveliness timer: %s",
						proxy->ptcp_name);
}

static bool ptcp_delete_reader(struct participant *ptcp, mvbs_reader_t *r)
{
	bool ret = true;

	if ((ptcp == NULL) || (r == NULL)) {
		return false;
	}

	if (ptcp->attr->discovery.edp_type == DYNAMIC_EDP) {
		ret = sedp_delete_reader(ptcp, r);
	} else {
		static_delete_reader(ptcp, r);
	}

	return ret;
}

bool ptcp_remove_reader(struct participant *ptcp, mvbs_reader_t *r)
{
	if ((ptcp == NULL) || (r == NULL)) {
		return false;
	}

	if (!ptcp_delete_reader(ptcp, r)) {
		return false;
	}

	reader_deinit(r);

	return true;
}

static void ptcp_destroy_all_readers(participant_t *ptcp)
{
	mvbs_reader_t *r;

	/* remove all readers */
	ptcp_foreach_reader(ptcp, r) {
		ptcp_remove_reader(ptcp, r);
	}
}

static bool ptcp_delete_writer(participant_t *ptcp, mvbs_writer_t *w)
{
	bool ret = true;

	if ((ptcp == NULL) || (w == NULL)) {
		return false;
	}

	if (ptcp->attr->discovery.edp_type == DYNAMIC_EDP) {
		ret = sedp_delete_writer(ptcp, w);
	} else {
		static_delete_writer(ptcp, w);
	}

	return ret;
}

bool ptcp_remove_writer(struct participant *ptcp, mvbs_writer_t *w)
{
	if ((ptcp == NULL) || (w == NULL)) {
		return false;
	}

	if (!ptcp_delete_writer(ptcp, w)) {
		return false;
	}

	writer_deinit(w);

	return true;
}

static void ptcp_destroy_all_writers(participant_t *ptcp)
{
	mvbs_writer_t *w;

	/* remove all writers */
	ptcp_foreach_writer(ptcp, w) {
		ptcp_remove_writer(ptcp, w);
	}
}

static participant_proxy_t *ptcp_proxy_create_local_proxy(participant_t *ptcp)
{
	participant_proxy_t	*ptcp_proxy;
	locator_t		*meta_uc_loc;
	locator_t		*user_uc_loc;

	if (ptcp == NULL) {
		return NULL;
	}

	ptcp_proxy = ptcp_proxy_create(ptcp, true);
	if (ptcp_proxy == NULL) {
		pr_err(ERR_NOMEM, "Failed to add new participant as resource limit");
		return NULL;
	}

	meta_uc_loc = ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	user_uc_loc = ptcp_proxy_get_user_uc_loc(ptcp_proxy);

	/* FIXME:
	 * meta_uc_loc and dfl_uc_loc maybe doesn't make sense for local
	 * entity.
	 */
	ptcp_proxy->dfl_mc_loc.kind     = LOCATOR_KIND_LOCAL;
	ptcp_proxy->meta_mc_loc.kind    = LOCATOR_KIND_LOCAL;
	meta_uc_loc->kind		= LOCATOR_KIND_LOCAL;
	user_uc_loc->kind		= LOCATOR_KIND_LOCAL;

	ptcp_proxy->dfl_uc_selector	= 0;

	ptcp_proxy->guid.prefix		= ptcp->guid_prefix;

	ptcp_proxy->lease_duration	= (struct mvbs_time)RTPS_TIME_INFINITE;

	ptcp_proxy->liveliness_td	= TIMER_DESC_INVALID;

	ptcp_proxy->ptcp		= ptcp;

	ptcp_proxy->session_id		= ptcp->session_id;

#if 1
	ptcp_proxy->avail_builtin_eps   = 0;
#else
	ptcp_proxy->avail_builtin_eps   = DISC_BIE_PARTICIPANT_ANNOUNCER
					| DISC_BIE_PARTICIPANT_DETECTOR
					| DISC_BIE_PUBLICATION_ANNOUNCER
					| DISC_BIE_PUBLICATION_DETECTOR
					| DISC_BIE_SUBSCRIPTION_ANNOUNCER
					| DISC_BIE_SUBSCRIPTION_DETECTOR
					| BIE_PARTICIPANT_MESSAGE_DATA_READER
					| BIE_PARTICIPANT_MESSAGE_DATA_WRITER;
#endif

	ptcp_proxy->is_local		= 1;

	(void)mvbs_strcpy(ptcp_proxy->ptcp_name, "MVBS::LOCAL");

	return ptcp_proxy;
}

static mvbs_reader_t *ptcp_get_local_matching_reader(participant_t *ptcp,
							mvbs_writer_t *w)
{
	mvbs_reader_t *r;

	if ((ptcp == NULL) || (w == NULL)) {
		return NULL;
	}

	ptcp_foreach_reader(ptcp, r) {
		if (writer_match_reader(w, r)) {
			return r;
		}
	}

	return NULL;
}

static void ptcp_match_local_endpoint(participant_t *ptcp,
				      participant_proxy_t *ptcp_proxy)
{
	mvbs_reader_t *r;
	mvbs_writer_t *w;

	if (ptcp->attr->discovery.edp_type == DYNAMIC_EDP) {
		ptcp_foreach_writer(ptcp, w)
		{
			r = ptcp_get_local_matching_reader(ptcp, w);
			if (r != NULL) {
				sedp_do_local_match(ptcp_proxy, w, r);
			}
		}

		return;
	}

	if (ptcp->attr->discovery.edp_type == STATIC_EDP) {
		ptcp_dpse_local_ep_match(ptcp, ptcp_proxy);

		return;
	}
}

void ptcp_local_comm_enable(struct participant *ptcp)
{
	participant_proxy_t *ptcp_proxy = NULL;
	bool ret;

	if (!ptcp_local_transport_enabled(ptcp)) {
		pr_info("Participant [%s] hasn't local communication.",
							ptcp->attr->name);
		return;
	}

	ptcp_proxy = ptcp_proxy_create_local_proxy(ptcp);
	if (ptcp_proxy == NULL) {
		pr_info("Fail to create local ptcp proxy for Participant [%s] .",
							ptcp->attr->name);
		return;
	}

	ret = ptcp_proxy_liveliness_enable(ptcp_proxy);
	if (!ret) {
		pr_info("Fail to enable local ptcp proxy [%s] liveliness.",
							ptcp_proxy->ptcp_name);
		ptcp_proxy_free(ptcp_proxy);

		return;
	}

	ptcp_match_local_endpoint(ptcp, ptcp_proxy);

	pr_info("Participant [%s] local communication has been enabled.",
							ptcp_proxy->ptcp_name);

	return;
}

bool ptcp_recorder_enable(struct participant *ptcp, bool is_recorder)
{
	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "Participant info null.");
		return false;
	}

	ptcp->is_recorder = is_recorder;

	return true;
}

int32_t ptcp_enable(struct participant *ptcp)
{
	int32_t ret;

	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "Participant info null.");
		return -ERR_INVALID;
	}

	ptcp_local_comm_enable(ptcp);

	mvbs_get_time(&ptcp->start_time.seconds, &ptcp->start_time.nanosec);

	ret = ptcp_discovery_start(ptcp);
	if (ret < 0) {
		pr_err(ret, "Fail to start discovery.");
		return ret;
	}

	ptcp->started = true;

	return ret;
}

struct mvbs_cdr *ptcp_get_tx_buffer(participant_t *ptcp)
{
#if 0
	if (ptcp->ptransport == NULL) {
		return NULL;
	}

	if (ptcp->ptransport->get_tx_buffer == NULL) {
		return NULL;
	}
#endif
	if (ptcp == NULL) {
		return NULL;
	}

	return &ptcp->tx_cdr;
}

static inline void ptcp_pkg_sent_stats(participant_t *ptcp, locator_t *loc,
								int32_t ret)
{
	switch (loc->kind) {
		case LOCATOR_KIND_LOCAL:
			if (ret == 0) {
				ptcp->loc_sent_cnt++;
			} else {
				ptcp->loc_sent_fail++;
			}

			break;

		case LOCATOR_KIND_UDPv4:
			switch (ret) {
				case 0:
					ptcp->udp_sent_cnt++;
					break;

				case ERR_NOTREADY:
					ptcp->udp_omit_cnt++;
					break;

				default:
					ptcp->udp_sent_fail++;
			}

			break;

		case LOCATOR_KIND_IPC:
			break;

		default:
			pr_err(ERR_LOCATOR,
				"Invalid location to send " LOCATOR_FMT,
					       LOCATOR_MEMBERS(loc));
			break ;
	}
}

int32_t ptcp_send_buffer_to(participant_t *ptcp,
			    const void *buf, size_t length,
			    locator_t *loc, bool link_bakup)
{
	int32_t ret = 0;

	if ((ptcp == NULL) || (buf == NULL) || (length <= (size_t)0) ||
	    (loc == NULL)) {
		return -ERR_INVALID;
	}

	if (loc->kind == LOCATOR_KIND_LOCAL) {
		ret = rx_buffer_put_pkg(&ptcp->local_rx_buf, 1, buf, length);
		if (ret != 0) {
			pr_err(ret, "Local: rx_buffer_put_pkg returns: %d, length = %d",
			       ret, length);
		}

		return ret;
	}

	if (!link_bakup) {
		locator_dump(loc);

		ret = ptcp->ptransport->sendto(ptcp->ptransport, loc, buf, length);

		ptcp_pkg_sent_stats((participant_t *)ptcp, loc, ret);

		return ret;
	}

	for (uint8_t idx = 0; idx < ptcp_get_locator_count(ptcp); idx++) {
		if (loc->kind == LOCATOR_KIND_INVALID) {
			break;
		}

		locator_dump(loc);

		ret = ptcp->ptransport->sendto(ptcp->ptransport, loc,
							buf, length);

		ptcp_pkg_sent_stats((participant_t *)ptcp, loc, ret);

		loc = ptcp_proxy_get_next_uc_loc(loc);
	}

	return ret;
}

static void ptcp_process_new_message(participant_t *ptcp,
				     const uint8_t *pdata, uint16_t size)
{
	(void)msg_recv_process(ptcp, pdata, size, true);
}

static void ptcp_process_loacl_new_message(participant_t *ptcp,
					   const uint8_t *pdata, uint16_t size)
{
	(void)msg_recv_process(ptcp, pdata, size, false);
}

static void ptcp_transport_listener_cb(struct participant *ptcp, uint32_t event)
{
	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "ptcp is NULL.");
		return;
	}

	switch (event) {
		case TRANS_EV_LOC_CHG:
			pr_info("[%s] Increase pdp sn: %d for locator change.",
					ptcp_get_name(ptcp), ptcp->pdp_sn);
			ptcp->pdp_sn++;

			break;

		case TRANS_EV_LINK_UP:
			mvbs_get_time(&ptcp->eth_linkup_t.seconds,
				      &ptcp->eth_linkup_t.nanosec);

			pr_info("ptcp:%s Eth linkup time: %u.%09us",
					ptcp_get_name(ptcp),
					(uint32_t)ptcp->eth_linkup_t.seconds,
						ptcp->eth_linkup_t.nanosec);

#if 0
	/*
	 * FIXME: This modification should be improved.
	 * 1. This callback was called in the interrupt, so it maybe crash the
	 *    message packing of Local communication.
	 * 2. If the Ethernet has been ready before ptcp_guid_prefix_update, it
	 *    will send a pdp message with invalid guid.
	 */

			extern void ptcp_spdp_writer_send_pdp(struct participant *ptcp,
				struct participant_proxy *ptcp_proxy,
				mvbs_writer_t *delw, mvbs_reader_t *delr);

			/* Send PDP message immediately after link up */
			ptcp_spdp_writer_send_pdp(ptcp, NULL, NULL, NULL);
#endif

			break;

		case TRANS_EV_LINK_DOWN:
			pr_info("ptcp:%s Eth linkdown", ptcp_get_name(ptcp));
			break;
	}
}

static bool ptcp_rx_indication_need_drop(char *buf, size_t len)
{
	/* The length should great then message header + submessage header */
	if (len < rtps_msg_hdr_size() + rtps_submsg_header_size()) {
		return true;
	}

	if (mvbs_strncmp(buf, "RTPS", 4) != 0) {
		return true;
	}

	/* FIXME: the following implementation should be improved */
#if 0
	/* Filter out these rtps message with VBSpro or VBSlite Vender ID */
	if ((uint8_t)buf[6] != 0x0F) {
		return true;
	}

	if (((uint8_t)buf[7] != 0x01) && ((uint8_t)buf[7] != 0x02)) {
		return true;
	}
#endif
	return false;
}

static bool ptcp_rx_indication_immediate(struct participant *ptcp,
					 const uint8_t *data, uint16_t size)
{
	struct message_header		*rtpsmsg_hdr;
	struct submessage_header	*submsg_hdr;
	struct submessage_data		*submsg_data;
	mvbs_reader_t			*r;

	rtpsmsg_hdr = (struct message_header *)data;
	submsg_hdr  = (struct submessage_header *)(rtpsmsg_hdr + 1);

	while (submsg_hdr->id != RTPS_DATA) {
		submsg_hdr = msg_get_next_submsg(submsg_hdr);

		if ((uint8_t *)submsg_hdr >= (uint8_t *)rtpsmsg_hdr + size)
			return false;
	}

	submsg_data = (struct submessage_data *)submsg_hdr;

	r = ptcp_get_reader_with_eid(ptcp, submsg_data->reader_id);
	if (r == NULL) {
		return false;
	}

	if (!reader_has_rx_indication(r)) {
		return false;
	}

	reader_besteffort_rx_indication(r, rtpsmsg_hdr, submsg_data);

	return true;
}

static int32_t ptcp_udp_rx_indication(struct participant *ptcp, uint8_t *buf,
				      size_t len, uint32_t src_addr,
				      uint16_t src_port, uint8_t loc_type)
{
	(void)src_addr;
	(void)src_port;
	(void)loc_type;

	int32_t ret = 0;

	if (ptcp_rx_indication_need_drop((char *)buf, len)) {
		return -ERR_INVALID;
	}

	ptcp->udp_recv_cnt++;

	if (ptcp_rx_indication_immediate(ptcp, buf, (uint16_t)len)) {
		return 0;
	}

	ret = rx_buffer_put_pkg(&ptcp->udp_rx_buf, loc_type, buf, len);
	if (ret != 0) {
		ptcp->udp_lost_cnt++;

		if (ptcp->udp_lost_cnt % 100 == 0) {
			pr_err(ret, "[%s] udp_rx_buffer_put_pkg returns: %d, recv: %d lost: %d",
				ptcp_get_name(ptcp), ret, ptcp->udp_recv_cnt,
							  ptcp->udp_lost_cnt);
		}
	}

	pr_verb("UDP RX ringbuffer: pkg: %d, recv: %d, buffer: %d",
			ptcp->udp_rx_buf.pkg_cnt, ptcp->udp_rx_buf.recv_cnt,
			rx_buffer_len(&ptcp->udp_rx_buf));

	return ret;
}

static int32_t ptcp_ipc_j6m_rx_indication(struct participant *ptcp,
					  uint8_t *buf, size_t len)
{
	int32_t ret = 0;

	if (ptcp_rx_indication_need_drop((char *)buf, len)) {
		return -ERR_INVALID;
	}

	/* Copy data from Buf to Ringbuffer */
	ret = rx_buffer_put_pkg(&ptcp->ipc_j6m_rx_buf, 1u, buf, len);
	if (ret != 0) {
		pr_err(ret, "[%s] Fail to put pkg into IPC J6M ringbuffer",
							ptcp_get_name(ptcp));
	}

	return ret;
}

static int32_t ptcp_transport_local_init(struct participant *ptcp)
{
	const struct participant_attr	*attr		= ptcp->attr;
	const struct transport_info	*trans_info	= &attr->trans_info;

	const struct trans_buf_info *buf_info;

	int32_t ret;

	if (trans_info->local_comm == NULL) {
		mvbs_memzero(&ptcp->local_rx_buf, sizeof(ptcp->local_rx_buf));

		return -ERR_NOENT;
	}

	buf_info = &trans_info->local_comm->buf_info;

	ret = rx_buffer_init(&ptcp->local_rx_buf, buf_info->buffer,
						  buf_info->buffer_size);
	if (ret != 0) {
		pr_err(ERR_INVALID, "Fail to init local_comm RingBuffer");

		return -ERR_INVALID;
	}

	return 0;
}

static int32_t ptcp_transport_ipc_j6m_init(struct participant *ptcp)
{
	const struct participant_attr	*attr		= ptcp->attr;
	const struct transport_info	*trans_info	= &attr->trans_info;

	const struct trans_buf_info *buf_info;

	int32_t ret;

	if (trans_info->ipc_j6m == NULL) {
		mvbs_memzero(&ptcp->ipc_j6m_rx_buf, sizeof(ptcp->ipc_j6m_rx_buf));

		return -ERR_NOENT;
	}

	buf_info = &trans_info->ipc_j6m->buf_info;

	ret = rx_buffer_init(&ptcp->ipc_j6m_rx_buf, buf_info->buffer,
						    buf_info->buffer_size);
	if (ret != 0) {
		pr_err(ERR_INVALID, "Fail to init IPC J6M RingBuffer");

		return -ERR_INVALID;
	}

	buf_info = &trans_info->ipc_j6m->tx_buf;

	mcdr_init_buffer(&ptcp->tx_cdr, buf_info->buffer, buf_info->buffer_size);

	ptcp->ptransport = transport_ipc_j6m_create(ptcp, trans_info,
						    ptcp_ipc_j6m_rx_indication,
						    ptcp_transport_listener_cb);
	if (ptcp->ptransport == NULL) {
		pr_err(ERR_NOMEM, "Fail to init UDP transport");

		return -ERR_INVALID;
	}

	return 0;
}

static int32_t ptcp_transport_udp_init(struct participant *ptcp)
{
	const struct participant_attr	*attr		= ptcp->attr;
	const struct transport_info	*trans_info	= &attr->trans_info;
	const struct trans_buf_info	*buf_info;

	int32_t ret;

	if (trans_info->udp == NULL) {
		mvbs_memzero(&ptcp->udp_rx_buf, sizeof(ptcp->udp_rx_buf));

		return -ERR_NOENT;
	}

	buf_info = &trans_info->udp->buf_info;

	ret = rx_buffer_init(&ptcp->udp_rx_buf, buf_info->buffer,
						buf_info->buffer_size);
	if (ret != 0) {
		pr_err(ERR_INVALID, "Fail to init UDP RingBuffer");

		return -ERR_INVALID;
	}

	buf_info = &trans_info->udp->tx_buf;

	mcdr_init_buffer(&ptcp->tx_cdr, buf_info->buffer, buf_info->buffer_size);

	ptcp->ptransport = transport_udp_create(ptcp, trans_info,
						ptcp_udp_rx_indication,
						ptcp_transport_listener_cb);
	if (ptcp->ptransport == NULL) {
		pr_err(ERR_NOMEM, "Fail to init UDP transport");

		return -ERR_INVALID;
	}

	return 0;
}

static int32_t ptcp_transport_init(struct participant *ptcp)
{
	int32_t ret;

	ptcp_transport_local_init(ptcp);

	ret = ptcp_transport_udp_init(ptcp);
	if (ret == 0) {
		pr_info("Create UDP transport successfully.");
		return 0;
	}

	ret = ptcp_transport_ipc_j6m_init(ptcp);
	if (ret == 0) {
		pr_info("Create IPC J6M transport successfully.");
		return 0;
	}

	return -ERR_INVALID;
}

static void ptcp_transport_deinit(struct participant *ptcp)
{
	if (ptcp->ptransport != NULL) {
		ptcp->ptransport->destroy(ptcp->ptransport);
	}
}

static inline int32_t ptcp_handle_a_pkg_from_local(struct participant *ptcp)
{
	uint8_t *buf;
	size_t	buf_size;
	int32_t ret = 0;

	/* FIXME */
	buf	 = ptcp->attr->trans_info.udp->rx_buf.buffer;
	buf_size = ptcp->attr->trans_info.udp->rx_buf.buffer_size;

	ret = rx_buffer_get_pkg(&ptcp->local_rx_buf, NULL, buf, buf_size);
	if (ret > 0) {
		ptcp->loc_recv_cnt++;

		ptcp_process_loacl_new_message(ptcp, buf, (uint16_t)ret);
	}

	return ret;
}

static inline int32_t ptcp_handle_a_pkg_from_udp(struct participant *ptcp)
{
	uint8_t *buf;
	size_t	buf_size;
	int32_t ret = 0;

	buf	 = ptcp->attr->trans_info.udp->rx_buf.buffer;
	buf_size = ptcp->attr->trans_info.udp->rx_buf.buffer_size;

	ret = rx_buffer_get_pkg(&ptcp->udp_rx_buf, NULL, buf, buf_size);
	if (ret > 0) {
		ptcp_process_new_message(ptcp, buf, (uint16_t)ret);
	}

	return ret;
}

static inline int32_t ptcp_handle_a_pkg_from_ipc_j6m(struct participant *ptcp)
{
	uint8_t *buf;
	size_t	buf_size;
	int32_t ret = 0;

	buf	 = ptcp->attr->trans_info.ipc_j6m->rx_buf.buffer;
	buf_size = ptcp->attr->trans_info.ipc_j6m->rx_buf.buffer_size;

	ret = rx_buffer_get_pkg(&ptcp->ipc_j6m_rx_buf, NULL, buf, buf_size);
	if (ret > 0) {
		ptcp_process_new_message(ptcp, buf, (uint16_t)ret);
	}

	return ret;
}

static int32_t ptcp_trans_local_comm_rx_handler(struct participant *ptcp,
						uint32_t max_handle_pkgs)
{
	int32_t ret;

	if (max_handle_pkgs == 0) {
		do {
			ret = ptcp_handle_a_pkg_from_local(ptcp);
		} while (ret > 0);

		return rx_buffer_get_pkg_count(&ptcp->local_rx_buf);
	}

	for (uint32_t i = 0; i < max_handle_pkgs; i++) {
		ret = ptcp_handle_a_pkg_from_local(ptcp);
		if (ret < 0) {
			break;
		}
	}

	return rx_buffer_get_pkg_count(&ptcp->local_rx_buf);
}

static int32_t ptcp_trans_udp_rx_handler(struct participant *ptcp,
					 uint32_t max_handle_pkgs)
{
	int32_t ret;

	if (max_handle_pkgs == 0) {
		do {
			ret = ptcp_handle_a_pkg_from_udp(ptcp);
		} while (ret > 0);

		return rx_buffer_get_pkg_count(&ptcp->udp_rx_buf);
	}

	for (uint32_t i = 0; i < max_handle_pkgs; i++) {
		ret = ptcp_handle_a_pkg_from_udp(ptcp);
		if (ret < 0) {
			break;
		}
	}

	return rx_buffer_get_pkg_count(&ptcp->udp_rx_buf);
}

static int32_t ptcp_trans_ipc_j6m_rx_handler(struct participant *ptcp,
					     uint32_t max_handle_pkgs)
{
	int32_t ret;

	if (max_handle_pkgs == 0) {
		do {
			ret = ptcp_handle_a_pkg_from_ipc_j6m(ptcp);
		} while (ret > 0);

		return rx_buffer_get_pkg_count(&ptcp->ipc_j6m_rx_buf);
	}

	for (uint32_t i = 0; i < max_handle_pkgs; i++) {
		ret = ptcp_handle_a_pkg_from_ipc_j6m(ptcp);
		if (ret < 0) {
			break;
		}
	}

	return rx_buffer_get_pkg_count(&ptcp->ipc_j6m_rx_buf);
}

int32_t ptcp_local_recv_handler(struct participant *ptcp, uint32_t recv_max_pkg)
{
	return ptcp_trans_local_comm_rx_handler(ptcp, recv_max_pkg);
}

int32_t ptcp_recv_handler(struct participant *ptcp, uint32_t recv_max_pkg)
{
	/* Step1: pick up all packages in local buffer */
	ptcp_trans_local_comm_rx_handler(ptcp, 0);

	/* Step2: pick up some packages with specified number in udp buffer */
	if (ptcp->attr->trans_info.udp != NULL) {
		return ptcp_trans_udp_rx_handler(ptcp, recv_max_pkg);
	}

	/* Step3: pick up some packages with specified number in IPC buffer */
	if (ptcp->attr->trans_info.ipc_j6m != NULL) {
		return ptcp_trans_ipc_j6m_rx_handler(ptcp, recv_max_pkg);
	}

	return 0;
}

static inline void ptcp_local_rx_buf_max_usage_update(struct participant *ptcp)
{
	int32_t rate;

	rate = ptcp_local_rx_buf_cur_usage(ptcp);

	if (ptcp->local_buf_max_usage < rate) {
		ptcp->local_buf_max_usage = rate;
	}
}

static inline void ptcp_udp_rx_buf_max_usage_update(struct participant *ptcp)
{
	int32_t rate = ptcp_udp_rx_buf_cur_usage(ptcp);

	if (ptcp->udp_buf_max_usage < rate) {
		ptcp->udp_buf_max_usage = rate;
	}
}

int32_t ptcp_timer_handler(struct participant *ptcp)
{
	struct mvbs_time cur;

	ptcp_udp_rx_buf_max_usage_update(ptcp);
	ptcp_local_rx_buf_max_usage_update(ptcp);

	/*
	 * To ensure liveliness messages are sent as promptly as possible,
	 * the pdp announce timer has been replaced by the following real-time
	 * time comparison.
	 */
	extern void ptcp_dpde_announce_hr_timer(struct participant *ptcp,
						struct mvbs_time cur);

	mvbs_get_time(&cur.seconds, &cur.nanosec);

	ptcp_dpde_announce_hr_timer(ptcp, cur);

	mvbs_timer_tick(ptcp);

	return 0;
}

static void ptcp_guid_prefix_update(participant_t *ptcp)
{
	struct rtps_guid_prefix		prefix;
	uint32_t			app_id;
	uint32_t			inst_id;

	ptcp->session_id = ptcp->session_id ^ mvbs_get_session_id();

	app_id	= (uint32_t)(ptcp->session_id);
	inst_id	= (uint32_t)(ptcp->id);

	prefix.id[0] = VENDOR_ID.id[0];
	prefix.id[1] = VENDOR_ID.id[1];

	if (ptcp->attr->trans_info.udp->info_cnt != 0) {
		prefix.id[2] = ptcp->attr->trans_info.udp->info[0].addr[2];
		prefix.id[3] = ptcp->attr->trans_info.udp->info[0].addr[3];
	}

	mvbs_memcpy((void *)&prefix.id[APP_ID_OFF], (void *)&app_id, 4U);

	mvbs_memcpy((void *)&prefix.id[INSTANCE_ID_OFF], (void *)&inst_id, 4U);

	pr_info("ptcp: %s; Session ID: 0x%08x 0x%08x; guid: "
			GUID_PREFIX_FMT, ptcp_get_name(ptcp),
			ptcp_get_session_id_hi(ptcp),
			ptcp_get_session_id_lo(ptcp),
			GUID_PREFIX_PARTS(prefix.id));

	ptcp->guid_prefix = prefix;
}

static int32_t ptcp_readers_init(participant_t *ptcp)
{
	const participant_attr_t *attr;
	mvbs_reader_t	*r;
	uint32_t	i;
	int32_t		ret = 0;

	attr = ptcp->attr;

	for (i = 0U; i < attr->reader_num; i++) {
		r = &attr->readers[i];

		ret = reader_init(r);
		if (ret != 0) {
			pr_err(ret, "Fail to init reader: %s",
						reader_get_topicname(r));

			return ret;
		}
	}

	return 0;
}

static int32_t ptcp_writers_init(participant_t *ptcp)
{
	const participant_attr_t *attr;
	mvbs_writer_t	*w;
	uint32_t	i;
	int32_t		ret = 0;

	attr = ptcp->attr;

	for (i = 0U; i < attr->writer_num; i++) {
		w = &attr->writers[i];

		ret = writer_init(w);
		if (ret != 0) {
			pr_err(ret, "Fail to int writer: %s",
						writer_get_topicname(w));

			return ret;
		}
	}

	return 0;
}

int32_t ptcp_init(participant_t *ptcp, const participant_attr_t *attr)
{
	int32_t	ret;
	uint8_t sched_period;

	ptcp->pdp_announce_td		= TIMER_DESC_INVALID;
	ptcp->attr			= attr;
	ptcp->dpde_inited		= false;
	ptcp->dpse_inited		= false;
	ptcp->dpde_started		= false;
	ptcp->dpse_started		= false;

	ptcp->send_pdp_cnt		= 0;
	ptcp->recv_pdp_cnt		= 0;

	ptcp->send_edp_cnt		= 0;
	ptcp->recv_edp_cnt		= 0;

	ptcp->recv_bi_ack_cnt		= 0;
	ptcp->recv_bi_hb_cnt		= 0;
	ptcp->recv_bi_gap_cnt		= 0;

	ptcp->recv_user_ack_cnt		= 0;
	ptcp->recv_user_hb_cnt		= 0;
	ptcp->recv_user_gap_cnt		= 0;
	ptcp->recv_user_data_cnt	= 0;

	ptcp->send_bi_ack_cnt		= 0;
	ptcp->send_bi_hb_cnt		= 0;
	ptcp->send_bi_gap_cnt		= 0;

	ptcp->send_user_ack_cnt		= 0;
	ptcp->send_user_hb_cnt		= 0;
	ptcp->send_user_gap_cnt		= 0;
	ptcp->send_user_data_cnt	= 0;

	ptcp->send_record_cnt		= 0;
	ptcp->send_diag_cnt		= 0;

	ptcp->total_pdp_send_cnt	= 0;
	ptcp->total_pdp_recv_cnt	= 0;

	ptcp->udp_recv_cnt		= 0;
	ptcp->udp_lost_cnt		= 0;

	ptcp->udp_sent_cnt		= 0;
	ptcp->udp_sent_fail		= 0;
	ptcp->loc_sent_cnt		= 0;
	ptcp->loc_sent_fail		= 0;

	mvbs_memzero(&ptcp->eth_linkup_t, sizeof(mvbs_time_t));
	mvbs_memzero(&ptcp->first_ptcp_match_t, sizeof(mvbs_time_t));
	mvbs_memzero(&ptcp->first_topic_match_t, sizeof(mvbs_time_t));
	mvbs_memzero(&ptcp->first_vbslite_match_done_t, sizeof(mvbs_time_t));

	ptcp->first_ptcp_match	= false;
	ptcp->first_topic_match	= false;
	ptcp->first_proxy_match_done = false;

	ptcp->announce_count	= 0;
	ptcp->boost		= true;

	ptcp->dump_reader_idx	= 0;
	ptcp->dump_writer_idx	= 0;
	ptcp->pdp_sn		= 0;

	sched_period		= attr->sched_period_ms;

	ptcp->period_dump_ptcp	 = 1000 / sched_period;		/* 1s */
	ptcp->period_dump_proxy	 = 5000 / sched_period;		/* 5s */
	ptcp->period_dump_reader = 11000 / sched_period;	/* 11s */
	ptcp->period_dump_writer = 12000 / sched_period;	/* 12s */

	ret = mvbs_timer_init(ptcp, sched_period * TIME_USEC_PER_MSEC);
	if (ret != 0) {
		return -ERR_INVALID;
	}

	uint32_t capacity;

	ptcp->configure = mvbs_storage_get_info(&capacity);
	if (ptcp->configure != NULL) {
		/* Check the capacity of storage */
		if (!ptcp_check_config(ptcp, capacity)) {
			ptcp->configure = NULL;

			pr_err(ERR_NOMEM, "Storage capacity isn't avail: %s",
							ptcp_get_name(ptcp));
		} else {
			pr_verb("Load storage info successfully: %s",
							ptcp_get_name(ptcp));
		}
	} else {
		/*
		* FIXME: Change the pr_info into pr_err when the
		* storage interface is enable in BSW.
		*/
		pr_warn("Fail to get storage info: %s", ptcp_get_name(ptcp));
	}

	ret = mem_pool_reset(&ptcp->proxies);
	if (ret != 0) {
		pr_err(ret, "Fail to init memory pool of remote ptcp.");

		goto ERROR_INIT_TIMER;
	}

	ptcp->id	 = 0;

	ret = ptcp_transport_init(ptcp);
	if (ret < 0) {
		pr_err(ERR_NOMEM, "Fail to initialized transport");

		ret = -ERR_NOMEM;

		goto ERROR_TRANSPORT;
	}

	ptcp_guid_prefix_update(ptcp);

	ret = ptcp_security_init(ptcp);
	if (ret < 0) {
		pr_err(ret, "Fail to init security module.");
		goto ERROR_SECURITY;
	}

	ret = ptcp_discovery_init(ptcp);
	if (ret < 0) {
		pr_err(ret, "Fail to init simple dynamic protocol.");
		goto ERROR_DISCOVERY;
	}

	ret = ptcp_readers_init(ptcp);
	if (ret < 0) {
		goto ERROR_DISCOVERY;
	}

	ret = ptcp_writers_init(ptcp);
	if (ret < 0) {
		goto ERROR_DISCOVERY;
	}

	ptcp->inited = true;

	return 0;

ERROR_DISCOVERY:
	ptcp_transport_deinit(ptcp);
ERROR_SECURITY:
ERROR_TRANSPORT:
ERROR_INIT_TIMER:
	mvbs_timer_deinit(ptcp);

	return ret;
}

void ptcp_deinit(participant_t *ptcp)
{
	struct participant_proxy *ptcp_proxy;

	if (ptcp == NULL) {
		return;
	}

	ptcp_discovery_stop(ptcp);

	ptcp_destroy_all_writers(ptcp);
	ptcp_destroy_all_readers(ptcp);

	ptcp_foreach_proxy(ptcp, ptcp_proxy) {
		ptcp_proxy_destroy(ptcp_proxy);
	}

	ptcp_transport_deinit(ptcp);

	mvbs_timer_deinit(ptcp);
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
