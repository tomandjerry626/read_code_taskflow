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

#define MVBSLOG_MODULE MVBSLOG_MODULE_WRITER

#include <core/core.h>
#include <diag/recorder.h>
#include <mvbs/mvbs.h>
#include <mvbs/utils/time.h>
#include <mvbs/utils/timer.h>
#include <mvbs/utils/string.h>
#include <mvbs/utils/log.h>
#include <messages/message_factory.h>
#include <qos/e2e.h>

#if WRITER_VERBOSE || RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

void writer_set_private(mvbs_writer_t *w, void *priv_data)
{
	if (w == NULL) {
		return;
	}

	writer_get_rt_data(w)->priv_data = priv_data;
}

void *writer_get_private(mvbs_writer_t *w)
{
	if (w == NULL) {
		return NULL;
	}

	return writer_get_rt_data(w)->priv_data;
}

const char *writer_get_topicname(mvbs_writer_t *w)
{
	if (w == NULL) {
		return NULL;
	}

	return w->topic_name;
}

const char *writer_get_typename(mvbs_writer_t *w)
{
	if (w == NULL) {
		return NULL;
	}

	return w->type->name;
}

static inline uint16_t writer_get_payload_size(mvbs_writer_t *w)
{
	struct mem_pool *cc_pool = writer_get_cc_pool(w);

	if (cc_pool == NULL) {
		return 0;
	}

	if (cc_pool->blk_size <= sizeof(struct writer_cache_change)) {
		pr_debug("The writer '%s' payload size invalid.",
						writer_get_topicname(w));
		return 0;
	}

	return cc_pool->blk_size - (uint16_t)sizeof(struct writer_cache_change);
}

int32_t writer_get_status(mvbs_writer_t *w, struct mvbs_endpoint_stat *stats)
{
	if ((w == NULL) || (stats == NULL)) {
		return -ERR_INVALID;
	}

	stats->remotes_online		= writer_get_matched_count(w);
	stats->total_remotes_online	= writer_get_total_matched_count(w);
	stats->total_remotes_offline	= (stats->total_remotes_online - stats->remotes_online);

	stats->deadline_timeout		= writer_get_deadline_missed_count(w);

	stats->instances		= 0;

	stats->sample_committed		= writer_get_committed_sample(w);
	stats->sample_lost		= 0;
	stats->sample_rejected		= 0;

	return 0;
}

size_t writer_get_onlinepeers(mvbs_writer_t *w,
			      struct mvbs_entity_info *peer, size_t n)
{
	participant_proxy_t	*ptcp_proxy;
	struct reader_proxy	*rproxy;
	size_t ret = 0;

	if (w == NULL) {
		return 0;
	}

	if ((peer == NULL) || (n == (size_t)0)) {
		return (size_t)(writer_get_online_proxy_count(w));
	}

	writer_foreach_proxy(w, rproxy) {
		if (ret >= n) {
			break;
		}

		reader_proxy_get_guid(rproxy, &peer[ret].guid);

		ptcp_proxy = rproxy->ptcp_proxy;
		if (ptcp_proxy != NULL) {
			peer[ret].remote_name = ptcp_proxy->ptcp_name;
		} else {
			peer[ret].remote_name = NULL;
		}

		ret++;
	}

	return ret;
}

static void writer_deadline_expired(void *arg)
{
	mvbs_writer_t *w = (mvbs_writer_t *)arg;
	struct writer_deadline_missed_status deadline_missed_status;

	if (w == NULL) {
		return;
	}

	pr_warn("Writer :%s deadline missed!", writer_get_topicname(w));

	writer_deadline_missed_count_increase(w);

	deadline_missed_status.total_count = writer_get_deadline_missed_count(w);

	writer_on_offered_deadline_missed(w, &deadline_missed_status);
}

static int32_t writer_deadline_init(mvbs_writer_t *w)
{
	struct participant *ptcp;

	if (writer_deadline_duration_is_infinite(w)) {
		return 0;
	}

	ptcp = writer_get_ptcp(w);

	writer_get_rt_data(w)->deadline_td = mvbs_timer_create(ptcp,
						writer_deadline_expired,
						(void *)w, (uint8_t) false);
	if (writer_get_rt_data(w)->deadline_td == TIMER_DESC_INVALID) {
		pr_err(ERR_NOMEM, "Fail to init deadline_timer of writer [%s]",
						writer_get_topicname(w));
		return -ERR_NOMEM;
	}

	return 0;
}

static void writer_deadline_restart(mvbs_writer_t *w)
{
	/* deadline qos policy */
	struct participant *ptcp;

	if (writer_get_rt_data(w)->deadline_td == TIMER_DESC_INVALID) {
		return;
	}

	ptcp = writer_get_ptcp(w);

	/* Topic no key, just restart the deadline timer */
	(void)mvbs_timer_update_timeout(ptcp,
				writer_get_rt_data(w)->deadline_td,
				MVBS_TIMER_RELTIME,
				w->qos.deadline.duration.seconds,
				w->qos.deadline.duration.nanosec);
}

static void writer_lifespan_expired(void *arg)
{
	mvbs_writer_t			*w = (mvbs_writer_t *)arg;
	struct writer_cache_change	*wcc = NULL;
	struct participant		*ptcp = NULL;
	const mvbs_duration_t		*lifespan = NULL;
	struct mvbs_time		now = { 0 };
	mvbs_duration_t 		diff = { 0 };
	mvbs_duration_t			to_remain = { 0 };

	if (w == NULL) {
		pr_err(ERR_INVALID, "The parameter writer is invalid.");
		return;
	}

	ptcp = writer_get_ptcp(w);

	lifespan = writer_get_lifespan_duration(w);

	wcc = writer_cache_get_oldest_cc(w);

	mvbs_get_time(&now.seconds, &now.nanosec);

	while (wcc != NULL) {
		diff = mvbs_time_sub(now, wcc->cc.ts);

		if (mvbs_duration_compare(&diff, lifespan) < 0) {
			/* Time out remain: time to next time lifespan timer timeout */

			to_remain = mvbs_time_sub(*lifespan, diff);

			(void)mvbs_timer_update_timeout(ptcp,
					writer_get_rt_data(w)->lifespan_td,
					MVBS_TIMER_RELTIME,
					to_remain.seconds,
					to_remain.nanosec);

			pr_debug("sample sn{%d:%u} to_remain: %d.%u",
				 wcc->cc.sn.high, wcc->cc.sn.low,
				 to_remain.seconds, to_remain.nanosec);

			return;
		}

		pr_debug("delte sample sn{%d.%u} ts:%d.%u now: %d.%u total: %d, used: %d",
			wcc->cc.sn.high, wcc->cc.sn.low, wcc->cc.ts.seconds,
			wcc->cc.ts.nanosec, now.seconds, now.nanosec,
			mem_pool_total_blk_cnt(writer_get_cc_pool(w)),
			mem_pool_avail_blk_cnt(writer_get_cc_pool(w)));

		/* the earliest change has expired */
		writer_cache_del_oldest_cc(w);

		wcc = writer_cache_get_oldest_cc(w);
	}

	(void)mvbs_timer_update_timeout(ptcp,
					writer_get_rt_data(w)->lifespan_td,
					MVBS_TIMER_RELTIME,
					lifespan->seconds, lifespan->nanosec);
}

static int32_t writer_lifespan_init(mvbs_writer_t *w)
{
	struct participant	*ptcp;

	if (writer_lifespan_duration_is_infinite(w)) {
		return 0;
	}

	ptcp = writer_get_ptcp(w);

	writer_get_rt_data(w)->lifespan_td = mvbs_timer_create(ptcp,
						writer_lifespan_expired,
						(void *)w, (uint8_t) true);
	if (writer_get_rt_data(w)->lifespan_td == TIMER_DESC_INVALID) {
		pr_err(ERR_NOMEM, "Fail to init lifespan_timer of writer [%s]!",
						writer_get_topicname(w));
		return -ERR_NOMEM;
	}

	return mvbs_timer_start(ptcp, writer_get_rt_data(w)->lifespan_td,
				MVBS_TIMER_RELTIME,
				w->qos.lifespan.duration.seconds,
				w->qos.lifespan.duration.nanosec);
}

static struct writer_cache_change *writer_add_cache(mvbs_writer_t *w,
						    instance_id id,
						    const uint8_t *data,
						    uint16_t size)
{
	struct writer_cache_change	*wcc = NULL;
	struct serialized_payload	ser_payload = {0U, 0U, NULL};
	bool				ret = false;
	int32_t				deletion_policy = -1;

	(void)id;
	(void)size;

	deletion_policy = writer_select_deletion_policy(w);
	switch (deletion_policy) {
		case MVBS_WRITER_DELETE_NONE_WCC:
			break;
		case MVBS_WRITER_DELETE_OLDEST_WCC:
			writer_cache_del_oldest_cc(w);
			break;
		case MVBS_WRITER_DELETE_ALL_ACKED_WCC:
			writer_cache_clean_all_acked(w);
			break;
		case MVBS_WRITER_DELETE_ONE_OR_NONE_ACKED_WCC:
			writer_cache_clean_one_or_none_acked(w);
			break;
		default:
			return NULL;
	}

	wcc = writer_cache_alloc_cc(w);
	if (wcc == NULL) {
		if (writer_get_history_kind(w) == KEEP_ALL) {
			/* FIXME: it's okay for KEEP_ALL.
			 * Maybe it should send a heartbeat at this case? And
			 * checking if there is any reader proxy?
			 */
			pr_verb("writer %s (KEEP_ALL) has no available cache.",
							writer_get_topicname(w));
		} else {
			pr_err(ERR_NOMEM,
				"Fail to allocate cache change for writer %s.",
							writer_get_topicname(w));
		}

		return NULL;
	}

	ser_payload.data	= writer_cache_get_cc_payload(wcc);
	ser_payload.length	= writer_get_payload_size(w);

	ret = writer_data_serialize(w, (void *)data, &ser_payload);
	if (!ret) {
		writer_cache_free_cc(wcc);

		pr_err(ERR_MCDR, "Failed to serialize writer [%s] data",
						writer_get_typename(w));
		return NULL;
	}

	wcc->real_size		= (uint16_t)ser_payload.recv_size;
	wcc->ack_status		= 0U;

	(void)cache_change_update_trans_status(wcc, (uint16_t)TRANS_CODE_INVALID);

	writer_cache_add_cc(w, wcc);

	/* deadline qos policy */
	writer_deadline_restart(w);

	writer_committed_sample_increase(w);

	wlp_writer_assert_liveliness(w, false);

	return wcc;
}

static locator_t *writer_get_dest_info(mvbs_writer_t *w,
				       struct reader_proxy *rproxy,
				       struct rtps_entity_id *eid)
{
	if ((w == NULL) || (rproxy == NULL)) {
		return NULL;
	}

	if (w->enforce_unicast) {
		if (eid != NULL) {
			*eid = rproxy->eid;
		}

		return ptcp_proxy_get_user_uc_loc(rproxy->ptcp_proxy);
	}

	if ((rproxy->flags.use_multicast != 0U) ||
	    (rproxy->flags.suppress_unicast == (uint8_t) false)) {
		if (eid != NULL) {
			if ((rproxy->flags.use_multicast != (uint8_t)0) &&
				(rproxy->flags.suppress_unicast != (uint8_t)0)) {
				*eid = ENTITYID_UNKNOWN;
			} else {
				*eid = rproxy->eid;
			}
		}

		/* Decide whether multicast or not */
		if (rproxy->flags.use_multicast != (uint8_t)0) {
			return ptcp_proxy_get_user_mc_loc(rproxy->ptcp_proxy);
		} else {
			return ptcp_proxy_get_user_uc_loc(rproxy->ptcp_proxy);
		}
	}

	return NULL;
}

static bool cdr_serialize_data_submessage(struct mvbs_cdr *cdr,
					  mvbs_writer_t *w,
					  const struct rtps_entity_id *reader_id,
					  struct writer_cache_change *wcc)
{
	bool				ret = true;
	struct rtps_entity_id		writer_id;
	struct serialized_payload	ser_payload = {0U, 0U, NULL};

	writer_id = writer_get_eid(w);

	/* INFO_TS submessage */
	ret = rtps_msg_add_submsg_timestamp(cdr, &wcc->cc.ts);
	if (!ret) {
		return ret;
	}

	/* INFO_E2E submessage */
	if (writer_e2e_has_enabled(w)) {
		ser_payload.data	= writer_cache_get_cc_payload(wcc);
		ser_payload.recv_size	= wcc->real_size;

		/* FIXME:
		 * e2e_count is equal to the value of last_used_sn minus 1.
		 * Ensure that when taking the last_used_sn value,
		 * the value needs to be greater than 0.
		 */

		ret = rtps_msg_add_submsg_e2e(cdr, &ser_payload, reader_id,
						    &writer_id, &wcc->cc.sn);
		if (!ret) {
			return ret;
		}
	}

	/* DATA submessage */
	ret = rtps_msg_add_submsg_data(cdr, wcc, false, &writer_id, reader_id);
	if (!ret) {
		return ret;
	}

	return ret;
}

static int32_t writer_append_cc_to_cdr(mvbs_writer_t *w,
				       const struct rtps_entity_id *reader_eid,
				       struct writer_cache_change *wcc,
				       struct mvbs_cdr *cdr)
{
	size_t buf_size_need = 0;
	bool ret = true;

	if (mcdr_buffer_has_error(cdr)) {
		pr_err(ERR_NOMEM, "Buffer in transport has error.");

		return -ERR_NOMEM;
	}

	/* INFO_TS + DATA header + DATA payload */
	uint16_t header_size = rtps_submsg_info_time_size() +
			       rtps_submsg_data_hdr_size();

	buf_size_need += (size_t)header_size;
	buf_size_need += (size_t)wcc->real_size;

	if (writer_e2e_has_enabled(w)) {
		buf_size_need += (size_t)24;
	}

	if (mcdr_buffer_remaining(cdr) < buf_size_need) {
		return -ERR_NOMEM;
	}

	/* Append  INFO_TS , DATA header , DATA payload */
	ret = cdr_serialize_data_submessage(cdr, w, reader_eid, wcc);
	if (!ret) {
		return -ERR_NOMEM;
	}

	return 0;
}

void writer_send_history(mvbs_writer_t *w, struct reader_proxy *rproxy)
{
	struct participant		*ptcp;
	struct mvbs_cdr			*cdr;
	struct writer_cache_change	*wcc;
	struct rtps_sn			sn_to_send;
	struct rtps_entity_id		reader_eid;

	locator_t			*loc;
	int32_t				ret;
	int32_t				ret_send;

	/* Get the oldest sample */
	sn_to_send = writer_cache_get_min_sn(w);

	/* Exit if there is no sample in this history */
	if (rtps_sn_equal(&sn_to_send, &RTPS_SN_UNKNOWN)) {
		return;
	}

	reader_proxy_update_lowmark(rproxy, &sn_to_send);

	loc = writer_get_dest_info(w, rproxy, &reader_eid);
	if (loc == NULL) {
		pr_err(ERR_FAULT, "Fail to get dest locator info.");
		return;
	}

	ptcp = writer_get_ptcp(w);

	cdr = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	/* INFO_AUTHTOKEN submessage */
	rtps_msg_add_info_authtoken(cdr, ptcp, rproxy->ptcp_proxy);

	while (!rtps_sn_equal(&sn_to_send, &RTPS_SN_UNKNOWN)) {
		wcc = writer_cache_get_cc(w, sn_to_send);

		(void)writer_cache_mark_unacked(wcc, rproxy);

		ret = writer_append_cc_to_cdr(w, &reader_eid, wcc, cdr);

		if (ret != 0) {
			ret_send = ptcp_send_buffer_to(ptcp,
					mcdr_get_buffer(cdr),
					mcdr_buffer_length(cdr), loc,
					w->backup_enabled);

			ptcp->send_user_data_cnt++;

			writer_sample_sent_stats(w, loc, ret_send);

			writer_resend_samples_increase(w);

			mcdr_reset_buffer(cdr);

			(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

			/* INFO_AUTHTOKEN submessage */
			rtps_msg_add_info_authtoken(cdr, ptcp,
						    rproxy->ptcp_proxy);

			(void)writer_append_cc_to_cdr(w, &reader_eid, wcc, cdr);
		}

		sn_to_send = writer_cache_get_next_sn(w, sn_to_send);
	}

	if (mcdr_buffer_length(cdr) > rtps_msg_hdr_size()) {
		ret_send = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
					       mcdr_buffer_length(cdr), loc,
					       w->backup_enabled);

		ptcp->send_user_data_cnt++;

		writer_sample_sent_stats(w, loc, ret_send);
	}
}

static void writer_record_hook(mvbs_writer_t *w, struct reader_proxy *proxy,
			struct mvbs_cdr *cdr, struct writer_cache_change *wcc,
			locator_t *loc, uint32_t submessage_header_offset)
{
	struct participant	*ptcp;
	int32_t			ret;

	ptcp = writer_get_ptcp(w);

	ret = recorder_writer_soalog_send_data(ptcp, cdr, wcc, loc, w, proxy,
					  submessage_header_offset);
	if (ret != 0) {
		ptcp_recorder_send_fail_increase(ptcp);
		pr_debug("Fail to send writer[%s] soalog to recorder.",
						writer_get_topicname(w));
	}

	return;
}

static bool writer_send_rtps_data(mvbs_writer_t *w, locator_t *dst_loc,
				  struct reader_proxy *rproxy,
				  const struct rtps_entity_id *reader_eid,
				  struct writer_cache_change *wcc,
				  bool mcast_loc)
{
	struct participant	*ptcp;
	struct mvbs_cdr		*cdr;
	bool			result;
	int32_t			ret;

	ptcp = writer_get_ptcp(w);

	cdr = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	result = rtps_msg_add_header(cdr, &ptcp->guid_prefix);
	if (result == false) {
		return false;
	}

	/* INFO_AUTHTOKEN submessage */
	result = rtps_msg_add_info_authtoken(cdr, ptcp, rproxy->ptcp_proxy);
	if (result == false) {
		return false;
	}

	ret = writer_append_cc_to_cdr(w, reader_eid, wcc, cdr);
	if (ret != 0) {
		return false;
	}

	if (mcast_loc) {
		ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
					  mcdr_buffer_length(cdr), dst_loc,
					  false);

		ptcp->send_user_data_cnt++;
	} else {
		ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
					  mcdr_buffer_length(cdr), dst_loc,
					  w->backup_enabled);

		ptcp->send_user_data_cnt++;
	}

	pr_debug("Writer [%s] SN:%d:%u TS:%d-%u -> " LOCATOR_FMT,
				writer_get_topicname(w),
				wcc->cc.sn.high, wcc->cc.sn.low,
				wcc->cc.ts.seconds, wcc->cc.ts.nanosec,
				LOCATOR_MEMBERS(dst_loc));

	if (ret < 0) {
		pr_err(ret, "Fail to transport send for writer [%s]",
				string_or_null(writer_get_topicname(w)));
	}

	writer_sample_sent_stats(w, dst_loc, ret);

	return ret == 0;
}

static bool writer_send_ucast_data(mvbs_writer_t *w,
				   struct reader_proxy *rproxy,
				   struct writer_cache_change *wcc)
{
	struct  locator *loc;

	if (((w == NULL) || (rproxy == NULL)) || (wcc == NULL)) {
		return false;
	}

	loc = ptcp_proxy_get_user_uc_loc(rproxy->ptcp_proxy);

	return writer_send_rtps_data(w, loc, rproxy, &rproxy->eid, wcc, false);
}

static bool writer_send_mcast_data(mvbs_writer_t *w,
				   struct reader_proxy *rproxy,
				   struct writer_cache_change *wcc)
{
	struct rtps_entity_id	eid;
	locator_t		*loc;

	if ((w == NULL) || (rproxy == NULL) || (wcc == NULL)) {
		return false;
	}

	if ((rproxy->flags.use_multicast != 0U) ||
		(rproxy->flags.suppress_unicast == (uint8_t)false)) {
		/* Deceide whether multicast or not */
		if (rproxy->flags.use_multicast != (uint8_t)0) {
			loc = ptcp_proxy_get_user_mc_loc(rproxy->ptcp_proxy);

			if (rproxy->flags.suppress_unicast != (uint8_t)0) {
				eid = ENTITYID_UNKNOWN;
			} else {
				eid = rproxy->eid;
			}

			/* FIXME: Doesn't support link backup on multicast for
			 * user data sending.
			 */

			return writer_send_rtps_data(w, loc, rproxy, &eid, wcc, true);
		} else {
			loc = ptcp_proxy_get_user_uc_loc(rproxy->ptcp_proxy);
			eid = rproxy->eid;

			return writer_send_rtps_data(w, loc, rproxy, &eid, wcc, false);
		}
	}

	return true;
}

bool writer_send_data_to(mvbs_writer_t *w, struct writer_cache_change *send,
			 struct reader_proxy *rproxy)
{
	if ((w == NULL) || (rproxy == NULL) || (send == NULL)) {
		return false;
	}

	if (writer_enforce_unicast(w)) {
		return writer_send_ucast_data(w, rproxy, send);
	} else {
		return writer_send_mcast_data(w, rproxy, send);
	}
}

static int32_t writer_set_wcc_statues(struct writer_cache_change *wcc,
				      int32_t proxies_cnt,
				      int32_t proxies_send_failed_cnt)
{
	int16_t	send_status = TRANS_CODE_ALL_SUCCESS_ALL_OUT;

	if (proxies_cnt == 0U) {
		send_status = TRANS_CODE_ALL_FAIL_PROXY_INVALID;
	} else {
		if (proxies_send_failed_cnt == 0U) {
			send_status = TRANS_CODE_ALL_SUCCESS_ALL_OUT;
		} else {
			if (proxies_cnt == proxies_send_failed_cnt) {
				send_status = TRANS_CODE_ALL_FAIL_OTHERS;
			} else {
				send_status = TRANS_CODE_PART_FAIL_PART_OUT;
			}
		}
	}

	(void)cache_change_update_trans_status(wcc, send_status);

	return (int32_t)send_status;
}

static bool writer_check_cdr_capacity_for_wcc(mvbs_writer_t *w,
					      uint32_t cdr_remaining_size,
					      uint32_t wcc_real_size)
{
	uint16_t		header_size = 0U;
	size_t			buf_size_need = 0;

	header_size = rtps_msg_hdr_size() +
		      rtps_submsg_info_time_size() +
		      rtps_submsg_data_hdr_size();

	buf_size_need += (size_t)header_size;
	buf_size_need += (size_t)wcc_real_size;

	if (writer_e2e_has_enabled(w)) {
		buf_size_need += (size_t)24;
	}

	if (cdr_remaining_size < buf_size_need) {
		pr_err(ERR_NOMEM, "%s Message payload too long",writer_get_topicname(w));
		return false;
	}

	return true;
}

static bool writer_init_user_data_submsg(struct mvbs_cdr *cdr,
					 mvbs_writer_t *w,
					 struct writer_cache_change *wcc,
					 uint32_t *data_start_pos,
					 uint32_t *token_start_pos,
					 uint32_t *e2e_start_pos)
{
	bool				cdr_ret = false;
	struct participant		*ptcp = writer_get_ptcp(w);
	struct rtps_entity_id		reader_id = { { 0 }, 0 };
	struct rtps_entity_id		writer_id = writer_get_eid(w);

	/* check length: RTPS Header + INFO_TS + DATA header + DATA payload */
	cdr_ret = writer_check_cdr_capacity_for_wcc(w,
				mcdr_buffer_remaining(cdr), wcc->real_size);
	if (!cdr_ret) {
		pr_err(ERR_NOMEM, "%s Message payload too long",
						writer_get_topicname(w));
		return cdr_ret;
	}

	/* RTPS Header */
	cdr_ret = rtps_msg_add_header(cdr, &ptcp->guid_prefix);
	if (!cdr_ret) {
		return cdr_ret;
	}

	/* INFO_AUTHTOKEN submessage */
	cdr_ret = rtps_msg_init_info_authtoken(cdr, token_start_pos, ptcp);
	if (!cdr_ret) {
		return cdr_ret;
	}

	/* INFO_TS submessage */
	cdr_ret = rtps_msg_add_submsg_timestamp(cdr, &wcc->cc.ts);
	if (!cdr_ret) {
		return cdr_ret;
	}

	/* INFO_E2E submessage */
	if (writer_e2e_has_enabled(w)) {
		/* FIXME:
		 * e2e_count is equal to the value of last_used_sn minus 1.
		 * Ensure that when taking the last_used_sn value,
		 * the value needs to be greater than 0.
		 */
		*e2e_start_pos = mcdr_buffer_length(cdr);

		cdr_ret = rtps_msg_init_submsg_e2e(cdr, wcc);
		if (!cdr_ret) {
			return cdr_ret;
		}
	}

	/* DATA submessage */
	*data_start_pos = mcdr_buffer_length(cdr);

	cdr_ret = rtps_msg_add_submsg_data(cdr, wcc, false, &writer_id,
					   &reader_id);
	if (!cdr_ret) {
		return cdr_ret;
	}

	return true;
}

static int32_t writer_send_wcc(mvbs_writer_t *w, struct writer_cache_change *wcc)
{
	bool				cdr_ret = false;
	int32_t				send_status = (int32_t)TRANS_CODE_ALL_FAIL;
	int32_t				ret_send = 0;
	uint32_t			proxies_cnt = 0;
	uint32_t			proxies_send_failed_cnt = 0;
	uint32_t			data_start_pos = 0;
	uint32_t			token_start_pos = 0;
	uint32_t			e2e_start_pos = 0;
	uint32_t			buffer_length = 0;
	struct mvbs_cdr			cdr_tmp;
	struct mvbs_cdr			cdr_self;
	struct mvbs_cdr			*cdr = NULL;
	struct participant		*ptcp = NULL;
	struct reader_proxy		*proxy = NULL;
	locator_t			*loc = NULL;

	ptcp = writer_get_ptcp(w);

	if (w->extra_buf != NULL) {
		mcdr_init_buffer(&cdr_self, w->extra_buf,
				 w->extra_buf_len);

		cdr = &cdr_self;
	} else {
		cdr = ptcp_get_tx_buffer(ptcp);

		mcdr_reset_buffer(cdr);
	}

	/* init RTPS Header, TS, AUTHTOKEN, E2E, DATA submsg */
	cdr_ret = writer_init_user_data_submsg(cdr, w, wcc, &data_start_pos,
							    &token_start_pos,
							    &e2e_start_pos);
	if (!cdr_ret) {
		pr_err(ERR_NOMEM, "Buffer in transport has error.");
		return TRANS_CODE_ALL_FAIL;
	}

	buffer_length = mcdr_buffer_length(cdr);

	mcdr_copy_buffer(&cdr_tmp, cdr);

	writer_foreach_proxy(w, proxy) {
		loc = ptcp_proxy_get_user_uc_loc(proxy->ptcp_proxy);

		/* Modify authtoken */
		rtps_msg_update_info_authtoken(&cdr_tmp, token_start_pos, ptcp, proxy->ptcp_proxy);

		/* Modify E2E reader_eid */
		if (writer_e2e_has_enabled(w)) {
			mcdr_reset_buffer_offset(&cdr_tmp, e2e_start_pos + 8);
			rtps_msg_update_submsg_e2e(&cdr_tmp, w, &proxy->eid, wcc); }

		/* Modify DATA reader_eid */
		mcdr_fill_buffer_with_offset(cdr, data_start_pos + 8,
					     &proxy->eid, sizeof(proxy->eid));

		ret_send = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						buffer_length, loc,
						w->backup_enabled);

		ptcp->send_user_data_cnt++;

		proxies_cnt++;

		if (writer_record_is_export(w)) {
			writer_record_hook(w, proxy, cdr, wcc, loc, data_start_pos);
		}

		if (ret_send < 0) {
			proxies_send_failed_cnt++;
			pr_err(ret_send, "Fail to transport send for writer [%s]",
						       writer_get_topicname(w));
		}

		writer_sample_sent_stats(w, loc, ret_send);

		pr_debug("Writer [%s] SN:%d-%u TS:%d-%u -> " LOCATOR_FMT,
					 writer_get_topicname(w),
					 wcc->cc.sn.high, wcc->cc.sn.low,
					 wcc->cc.ts.seconds, wcc->cc.ts.nanosec,
					 LOCATOR_MEMBERS(loc));
	}

	if (writer_record_is_entrance(w)) {
		writer_record_hook(w, proxy, cdr, wcc, loc, data_start_pos);
	}

	if (writer_is_stateful(w)) {
		send_status = writer_set_wcc_statues(wcc, proxies_cnt,
						     proxies_send_failed_cnt);
	}

	return send_status;
}

int32_t writer_send_data(mvbs_writer_t *w, struct writer_cache_change *wcc_send)
{
	int16_t	stat = TRANS_CODE_ALL_SUCCESS_ALL_OUT;
	int32_t ret;

	if ((w == NULL) || (wcc_send == NULL)) {
		return -ERR_INVALID;
	}

	if (writer_has_no_online_proxy(w)) {
		pr_verb("Skipping progress. No proxies.\n");

		if (writer_get_matched_count(w) != 0U) {
			stat = TRANS_CODE_ALL_FAIL_NO_PROXY_HAS_MATCHED;
		} else {
			stat = TRANS_CODE_ALL_FAIL_NO_PROXY_NO_MATCHED;
		}

		(void)cache_change_update_trans_status(wcc_send, stat);

		return stat;
	}

	/* Send cachechange to every reader proxy */
	ret = writer_send_wcc(w, wcc_send);

	/* Qos process */
	if (writer_is_stateful(w)) {
		/* If it is RELIABLE QoS, send a heartbeat message to request an
		 * ACK message.
		 */
		writer_send_samples_increase(w);

		if (writer_get_hb_max_samples(w) != 0 &&
		    writer_send_samples(w) >= writer_get_hb_max_samples(w)) {
			sfwriter_send_heartbeat(w, false);

			/*
			 * FIXME: clean the writer_status.samples only when send
			 * heartbeat successfully.
			 */
			writer_send_samples_reset(w);
		}
	}

	/*
	 * Best-effort/Reliable writer
	 */
	if (writer_get_durability_kind(w) == (uint16_t)VOLATILE) {
		/*
		 * remove all-acked change, all-acked change is on
		 * VOLATILE mode
		 */
		writer_cache_clean_all_acked(w);
	}

	return ret;
}

struct writer_cache_change *writer_submit_change(mvbs_writer_t *w,
						 instance_id id,
						 const uint8_t *change,
						 uint16_t size)
{
	struct writer_cache_change	*wcc		= NULL;
	struct reader_proxy		*proxy		= NULL;

	if ((w == NULL) || (change == NULL)) {
		pr_err(ERR_INVALID, "Invalid parameters.");
		return NULL;
	}

	wcc = writer_add_cache(w, id, change, size);
	if (wcc == NULL) {
		pr_verb("Fail to add cache into writer [%s]",
						writer_get_topicname(w));
		return NULL;
	}

	if (writer_is_stateful(w)) {
		/*
		 * The cache will be marked unacked for these remote readers,
		 * when the cache has been added in.
		 */
		writer_foreach_proxy(w, proxy) {
			/* mark sending to reliable reader */
			(void)writer_cache_mark_unacked(wcc, proxy);
		}
	}

	return wcc;
}

const struct writer_cache_change *writer_new_change(mvbs_writer_t *w,
						    instance_id id,
						    const uint8_t *change,
						    uint16_t size)
{
	struct writer_cache_change *wcc;

	if ((w == NULL) || (change == NULL)) {
		pr_err(ERR_INVALID, "Invalid parameters.");
		return NULL;
	}

	wcc = writer_submit_change(w, id, change, size);
	if (wcc == NULL) {
		pr_verb("Fail to submit cache into writer [%s]",
						writer_get_topicname(w));
		return NULL;
	}

	pr_verb("Adding new data.\n");

	(void)writer_send_data(w, wcc);

	return wcc;
}

struct rtps_sn writer_submit_instance_sample(mvbs_writer_t *w, instance_id id,
					     const uint8_t *pdata,
					     uint16_t size)
{
	const struct writer_cache_change *wcc;

	wcc = writer_new_change(w, id, pdata, size);

	return (wcc == NULL) ? RTPS_SN_UNKNOWN : wcc->cc.sn;
}

struct rtps_sn writer_submit_sample(mvbs_writer_t *w,
				    const uint8_t *pdata, uint16_t size)
{
	return writer_submit_instance_sample(w, INSTANCE_INVALID, pdata, size);
}

void writer_on_new_acknack(mvbs_writer_t *w,
			   const struct submessage_acknack *msg,
			   const struct participant_proxy  *ptcp_proxy)
{
	if (w == NULL) {
		return;
	}

	if (writer_is_stateful(w)) {
		sfwriter_on_new_acknack(w, msg, ptcp_proxy);
	}
}

void writer_assert_liveliness(mvbs_writer_t *w)
{
	if (w == NULL) {
		return;
	}

	wlp_writer_assert_liveliness(w, true);
}

int32_t writer_get_sample_status(mvbs_writer_t *w, struct rtps_sn writersn,
				 TransferStatus *stats)
{
	/* find the min seq all acked by all readers */
	struct reader_proxy		*rproxy = NULL;
	struct writer_cache_change	*wcc = NULL;
	uint32_t			reliable_reader_cnt = 0;
	uint32_t			besteffort_reader_cnt = 0;
	uint32_t			numbits = 0U;

	if ((w == NULL) || (stats == NULL)) {
		return -ERR_INVALID;
	}

	/* only process on RELIABLE mode */
	if (!writer_is_stateful(w)) {
		return -ERR_INVALID;
	}

	/* case1: cachechange has been deleted */
	wcc = writer_cache_get_cc(w, writersn);
	if (wcc == NULL) {
		*stats = (TransferStatus)TRANS_CODE_NO_STATUS_CC_DELETED;
		return 0;
	}

	writer_foreach_proxy(w, rproxy) {
		if (!reader_proxy_is_reliable(rproxy)) {
			besteffort_reader_cnt++;
			continue;
		}

		reliable_reader_cnt++;
	}

	if (reliable_reader_cnt == 0U && besteffort_reader_cnt == 0U) {
		(void)cache_change_update_trans_status(
			wcc, (uint16_t)TRANS_CODE_ALL_FAIL_NO_PROXY_NO_MATCHED);
		*stats = (uint16_t)TRANS_CODE_ALL_FAIL_NO_PROXY_NO_MATCHED;
		return 0;
	}

	if (reliable_reader_cnt != 0) {
		if (wcc->ack_status == 0U) {
			*stats = (TransferStatus)TRANS_CODE_ALL_SUCCESS;
			return 0;
		}

		numbits = mvbs_count_high_bits_32(wcc->ack_status);

		if (numbits == reliable_reader_cnt) {
			(void)cache_change_update_trans_status(
				wcc, (uint16_t)TRANS_CODE_ALL_FAIL_NONE_ACK);
			*stats = (uint16_t)TRANS_CODE_ALL_FAIL_NONE_ACK;
		} else if (numbits < reliable_reader_cnt) {
			(void)cache_change_update_trans_status(
				wcc, (uint16_t)TRANS_CODE_PART_FAIL_PART_ACK);
			*stats = (uint16_t)TRANS_CODE_PART_FAIL_PART_ACK;
		}
	}

	return 0;
}

bool writer_mark_proxy_onmatch(mvbs_writer_t *w, struct reader_proxy *rproxy, bool match)
{
	uint16_t idx;

	if ((w == NULL) || (rproxy == NULL)) {
		return false;
	}

	if (rproxy->ptcp_proxy == NULL) {
		return false;
	}

	idx = ptcp_proxy_get_index(rproxy->ptcp_proxy);

	writer_update_remote_ptcp_map(w, idx, match);

	return true;
}

static void writer_add_new_match_reader(mvbs_writer_t *w,
					struct reader_proxy *rproxy)
{
	/*
	 * for reliable: send history or gap
	 * for besteffort: do not send
	 */
	if (!reader_proxy_is_reliable(rproxy)) {
		return;
	}

	/* FIXME: For local communication: skip send history and gap info
	 * Actually, the rproxy for local communication has been added in during
	 * ptcp_enable, there is no data in the writer history cache. The
	 * following testing will shorten the path.
	 */
	if (ptcp_proxy_is_local(rproxy->ptcp_proxy)) {
		return;
	}

	if (rproxy->durability_kind == (uint8_t)TRANSIENT_LOCAL) {
		pr_verb("Late Joiner! TRANSIENT_LOCAL pairs. Send all old samples.");
		/*
		 * send heartbeat to request an ACK message.
		 */
		sfwriter_send_heartbeat(w, false);
	} else {
		/*
		 * send pre heartbeat to request an ACK message.
		 * firstSN - 1 = lastSN
		 * firstSN = maxSN
		 */
		sfwriter_send_pree_heartbeat(w, rproxy);
	}
}

bool writer_add_proxy(mvbs_writer_t *w, struct reader_proxy *rproxy)
{
	if ((w == NULL) || (rproxy == NULL)) {
		return false;
	}

	if (rproxy->ptcp_proxy == NULL) {
		pr_verb("Skip the reader proxy [%02x %02x %02x: %02x].",
						rproxy->eid.entity_key[0],
						rproxy->eid.entity_key[1],
						rproxy->eid.entity_key[2],
						rproxy->eid.entity_kind);
		return false;
	}

	pr_verb("New reader %s added with id:\n", writer_get_topicname(w));

	/* FIXME:
	 * When multiple readers are subscribed to this writer, using multicast
	 * for data transmission may improve efficiency. However, the
	 * unicast/multicast policy must be dynamically adjusted when remote
	 * proxies join or leave the network.
	 *
	 * The 'w->attr->enforce_unicast' flag is intended to force the writer
	 * to use unicast even if multicast is available, ensuring policy
	 * consistency when reader proxy changed.
	 */

	writer_add_new_match_reader(w, rproxy);

	rproxy->ptcp_proxy->has_endpoints = 1;

	return true;
}

struct reader_proxy *writer_get_proxy(mvbs_writer_t *w,
				 const struct participant_proxy *ptcp_proxy,
				 struct rtps_entity_id reader_eid)
{
	struct reader_proxy *proxy = NULL;

	if ((w == NULL) || (ptcp_proxy == NULL)) {
		return NULL;
	}

	writer_foreach_proxy(w, proxy) {
		if (proxy->ptcp_proxy != ptcp_proxy) {
			continue;
		}

		if (rtps_entity_id_equal(&proxy->eid, &reader_eid)) {
			return proxy;
		}
	}

	return NULL;
}

bool writer_remove_proxy(mvbs_writer_t *w,
			 const struct participant_proxy *ptcp_proxy,
			 struct rtps_entity_id id)
{
	struct reader_proxy *proxy = NULL;

	if ((w == NULL) || (ptcp_proxy == NULL)) {
		return false;
	}

	proxy = writer_get_proxy(w, ptcp_proxy, id);
	if (proxy == NULL) {
		return false;
	}

	reader_proxy_destroy(proxy);

	return true;
}

void writer_purge_proxy(mvbs_writer_t *w, struct reader_proxy *rproxy)
{
	if (w == NULL || rproxy == NULL) {
		return;
	}

	if (writer_is_stateful(w)) {
		/*
		 * if the reader_proxy goes offline, it is considered that all
		 * caches sent to that reader_proxy have been acknowledged.
		 */
		reader_proxy_mark_all_cc_acked(rproxy);
	}

	/*
	 * For the writer, if it is VOLATILE, all cache_changes acknowledged
	 * by all readers should be deleted.
	 *
	 * If it is TRANSIENT_LOCAL, cache_changes acknowledged by all current
	 * readers must be retained and made available for delivery to future
	 * matching readers.
	 */
	if (writer_get_durability_kind(w) == (uint16_t)VOLATILE) {
		writer_cache_clean_all_acked(w);
	}
}

static uint32_t writer_full_history_deletion_policy(mvbs_writer_t *w)
{
	/*
	 * Only consider the deletion policy when the history is full.
	 *
	 * The full-history deletion policy is related to the following
	 * QoS policies:
	 *  - Reliability
	 *  - History
	 */

	if (writer_is_stateful(w)) {	/* reliable writer */
		if (w->qos.history_kind == KEEP_ALL) {
			/* keep all */
			return MVBS_WRITER_DELETE_ONE_OR_NONE_ACKED_WCC;
		} else {
			/* keep last */
			return MVBS_WRITER_DELETE_OLDEST_WCC;
		}
	} else {
		/*
		 * best-effort writer
		 *
		 * according to DDS v1.4 - section 2.2.3.18
		 * regardless of the history QoS settings, if the reliability
		 * is set to best_effort, the behavior will be downgraded to
		 * keep_last.
		 */
		return MVBS_WRITER_DELETE_OLDEST_WCC;
	}
}

static uint32_t writer_nonfull_history_deletion_policy(mvbs_writer_t *w)
{
	/*
	 * Only consider the deletion policy when the history is not full.
	 *
	 * The full-history deletion policy is related to the following
	 * QoS policies:
	 *  - Durability
	 */
	if (writer_get_durability_kind(w) == VOLATILE) {
		/*
		 * volatile
		 *
		 * In volatile, writer only needs to send data to the
		 * "currently-matched" readers.
		 */
		return MVBS_WRITER_DELETE_ALL_ACKED_WCC;
	} else {
		/*
		 * trans_local and other
		 * In trans_local, even if the data has been acked,
		 * consideration must still be given to future-matched
		 * readers.
		 */
		return MVBS_WRITER_DELETE_NONE_WCC;
	}
}

uint32_t writer_select_deletion_policy(mvbs_writer_t *w)
{
	if (writer_cache_is_full(w)) {
		return writer_full_history_deletion_policy(w);
	}

	return writer_nonfull_history_deletion_policy(w);
}

void writer_remove_proxies_with_ptcp(mvbs_writer_t *w,
				     struct participant_proxy *ptcp_proxy)
{
	struct reader_proxy *proxy;

	if ((w == NULL) || (ptcp_proxy == NULL) ||
					(writer_has_no_online_proxy(w))) {
		return;
	}

	writer_foreach_proxy(w, proxy) {
		if (proxy->ptcp_proxy != ptcp_proxy) {
			continue;
		}

		reader_proxy_destroy(proxy);
	}
}

static inline int32_t writer_proxy_pool_init(mvbs_writer_t *w)
{
	struct reader_proxy	*proxy;

	uint16_t max_readers;
	uint16_t i;

	max_readers = w->max_matched_readers;
	if (max_readers <= 0U || w->proxy_pool == NULL) {
		return -ERR_INVALID;
	}

	w->data->proxy_free_list = w->proxy_pool;

	for (i = 0; i < max_readers - 1; i++) {
		proxy		= &w->proxy_pool[i];
		proxy->meta	= &w->proxy_pool[i+1];
	}

	proxy			= &w->proxy_pool[i];
	proxy->meta		= NULL;

	w->data->proxy_active_cnt = 0;

	return 0;
}

static inline void writer_proxy_pool_deinit(mvbs_writer_t *w)
{
	/* FIXME
	 * Some memory leak checking could be introduced in.
	 */
	(void)(w);

	return;
}

int32_t writer_init(mvbs_writer_t *w)
{
	struct participant *ptcp;
	uint8_t  cfg;

	int32_t ret = -ERR_NOMEM;

	if (w == NULL) {
		return -ERR_INVALID;
	}

	ptcp = writer_get_ptcp(w);

	/* init reader proxy mempool */
	ret = writer_proxy_pool_init(w);
	if (ret != 0) {
		pr_err(ret, "[%s] has no reader proxy pool.",
						writer_get_topicname(w));
		goto reader_proxy_failed;
	}

	/* init history cache and instance cache for app writer */
	ret = writer_cache_init(w);
	if (ret < 0) {
		pr_err(ret, "Writer history init failed(%d)\n", ret);
		goto history_failed;
	}

	/* deadline qos policy */
	ret = writer_deadline_init(w);
	if (ret < 0) {
		pr_err(ret, "Writer deadline init failed(%d)\n", ret);
		goto deadline_failed;
	}

	/* lifespan qos policy */
	ret = writer_lifespan_init(w);
	if (ret < 0) {
		pr_err(ret, "Writer lifespan init failed!(%d)\n", ret);
		goto lifespan_failed;
	}

	/* liveliness qos policy */
	ret = wlp_add_local_writer(w);
	if ((ret < 0) && (ret != -ERR_OVERFLOW)) {
		pr_err(ret, "wlp add local writer failed(%d)\n", ret);
		goto wlp_failed;
	}

	ret = sfwriter_init(w);
	if (ret < 0) {
		pr_err(ret, "sfwriter init failed\n");
		goto wlp_failed;
	}

	writer_record_disable(w);

	writer_get_rt_data(w)->last_used_sn	= RTPS_SEQUENCE_NUMBER(0);

	writer_serialize_mode_reset(w);

	cfg = writer_get_configure(w);
	writer_record_set(w, cfg);

	return 0;

wlp_failed:
	mvbs_timer_delete(ptcp, writer_get_rt_data(w)->lifespan_td);

lifespan_failed:
	mvbs_timer_delete(ptcp, writer_get_rt_data(w)->deadline_td);

deadline_failed:
	(void)writer_cache_deinit(w);

history_failed:
	writer_proxy_pool_deinit(w);

reader_proxy_failed:
	return ret;
}

void writer_deinit(mvbs_writer_t *w)
{
	struct reader_proxy *rproxy;
	struct participant *ptcp;

	if (w == NULL) {
		return;
	}

	wlp_delete_local_writer(w);

	ptcp = writer_get_ptcp(w);

	mvbs_timer_delete(ptcp, writer_get_rt_data(w)->deadline_td);
	mvbs_timer_delete(ptcp, writer_get_rt_data(w)->lifespan_td);

	if (writer_is_stateful(w)) {
		sfwriter_deinit(w);
	}

	(void)writer_cache_deinit(w);

	writer_foreach_proxy(w, rproxy) {
		writer_mark_proxy_onmatch(w, rproxy, false);

		writer_on_publication_matched(w, false);
	}

	/* FIXME */
	writer_proxy_pool_deinit(w);
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
