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

#define MVBSLOG_MODULE MVBSLOG_MODULE_READER

#include <core/core.h>
#include <mvbs/mvbs.h>
#include <mvbs/errno.h>
#include <mvbs/utils/time.h>
#include <mvbs/utils/timer.h>
#include <mvbs/utils/string.h>
#include <mvbs/utils/mem_pool.h>
#include <mvbs/utils/log.h>
#include <mvbs/rtps/guid.h>
#include <messages/message_receiver.h>
#include <messages/message_factory.h>
#include <diag/recorder.h>
#include <qos/e2e.h>

#if READER_VERBOSE || RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

#define MAX_DELAYED_TIME 5

static bool reader_is_stateful(mvbs_reader_t *r)
{
	return (r->qos.reliability_kind == (uint16_t)RELIABLE);
}

static bool reader_cache_is_delayed(struct reader_cache_change *rcc)
{
	if (rcc->ts_sent.seconds + MAX_DELAYED_TIME > rcc->cc.ts.seconds) {
		return false;
	} else {
		return true;
	}
}

void reader_set_private(mvbs_reader_t *r, void *priv_data)
{
	if (r == NULL) {
		pr_err(ERR_INVALID, "reader is NULL.");
		return;
	}

	r->data->priv_data = priv_data;
}

void *reader_get_private(mvbs_reader_t *r)
{
	if (r == NULL) {
		return NULL;
	}

	return r->data->priv_data;
}

uint8_t reader_get_configure(mvbs_reader_t *r)
{
	struct participant *ptcp;

	ptcp = reader_get_ptcp(r);

	return ptcp_get_config(ptcp, r->entity_id - 1);
}

void reader_set_configure(mvbs_reader_t *r, uint8_t cfg)
{
	struct participant *ptcp;

	ptcp = reader_get_ptcp(r);

	ptcp_set_config(ptcp, r->entity_id - 1, cfg);
}

/*
 * reader_get_topicname is a public interface, "static inline" isn't good to
 * hide the member of reader.
 */
const char *reader_get_topicname(mvbs_reader_t *r)
{
	if (r == NULL) {
		pr_err(ERR_INVALID, "Reader or reader_attr is NULL.");
		return NULL;
	}

	return r->topic_name;
}

/*
 * reader_get_typename is a public interface, "static inline" isn't good to
 * hide the member of reader.
 */
const char *reader_get_typename(mvbs_reader_t *r)
{
	if (r == NULL) {
		pr_err(ERR_INVALID, "Invaild parameter.");
		return NULL;
	}

	return r->type->name;
}

static uint16_t reader_get_payload_size(mvbs_reader_t *r)
{
	return r->cc_payload_size;
}

int32_t reader_get_status(mvbs_reader_t *r, struct mvbs_endpoint_stat *stats)
{
	if ((r == NULL) || (stats == NULL)) {
		return -ERR_INVALID;
	}

	stats->remotes_online		= reader_get_matched_count(r);
	stats->total_remotes_online	= reader_get_total_matched_count(r);
	stats->total_remotes_offline	= stats->total_remotes_online
					- stats->remotes_online;

	stats->deadline_timeout		= reader_get_deadline_missed_count(r);

	stats->instances		= 0;

	stats->sample_committed		= reader_get_committed_sample(r);
	stats->sample_lost		= reader_get_lost_sample(r);
	stats->sample_rejected		= reader_get_rejected_sample(r);

	return 0;
}

size_t reader_get_onlinepeers(mvbs_reader_t *r,
			      struct mvbs_entity_info *peer, size_t n)
{
	struct writer_proxy	*wproxy;
	size_t ret = 0;

	if (r == NULL) {
		return 0;
	}

	if ((peer == NULL) || (n == (size_t)0)) {
		return (size_t)(reader_get_online_proxy_count(r));
	}

	reader_foreach_proxy(r, wproxy) {
		if (ret >= n) {
			break;
		}

		writer_proxy_get_guid(wproxy, &peer[ret].guid);

		peer[ret].remote_name = wproxy->ptcp_proxy->ptcp_name;

		ret++;
	}

	return ret;
}

static void reader_deadline_expired(void *arg)
{
	mvbs_reader_t *r = (mvbs_reader_t *)arg;

	if (r == NULL) {
		return;
	}

	reader_on_requested_deadline_missed(r);

	/* FIXME:
	 * Update the ownership information when deadline missed.
	 */
	reader_ownership_update(r, NULL, false);

	if ((reader_e2e_enabled(r)) && (reader_is_periodic(r))) {
		reader_on_e2e_exception(r, -1, E2E_P04STATUS_NONEWDATA);
	}
}

static int32_t reader_deadline_init(mvbs_reader_t *r)
{
	struct participant *ptcp;

	if (mvbs_duration_is_infinite(&r->qos.deadline.duration)) {
		pr_debug("Reader disable deadline timer: %s",
						reader_get_topicname(r));
		return 0;
	}

	ptcp = reader_get_ptcp(r);

	r->data->deadline_td = mvbs_timer_create(ptcp, reader_deadline_expired,
								(void *)r, 0U);
	if (r->data->deadline_td == TIMER_DESC_INVALID) {
		pr_err(ERR_NOMEM, "Fail to init deadline timer: %s",
						reader_get_topicname(r));
		return -ERR_NOMEM;
	}

	return 0;
}

static void reader_deadline_restart(mvbs_reader_t *r)
{
	const mvbs_duration_t *deadline;
	struct participant *ptcp;

	if (r->data->deadline_td == TIMER_DESC_INVALID) {
		pr_debug("Reader hasn't deadline timer: %s",
						reader_get_topicname(r));
		return;
	}

	deadline = reader_get_deadline_duration(r);

	ptcp = reader_get_ptcp(r);

	/* Topic no key, just restart the deadline timer */
	(void)mvbs_timer_update_timeout(ptcp, r->data->deadline_td,
					MVBS_TIMER_RELTIME,
					deadline->seconds, deadline->nanosec);
}

static void reader_lifespan_expired(void *arg)
{
	mvbs_reader_t 			*r = (mvbs_reader_t *)arg;
	struct reader_cache_change 	*rcc = NULL;
	struct participant 		*ptcp = NULL;
	const mvbs_duration_t 		*lifespan;
	struct mvbs_time		now = { 0 };
	mvbs_duration_t			diff = { 0 };
	mvbs_duration_t			to_remain = { 0 };

	ptcp = reader_get_ptcp(r);

	lifespan = reader_get_lifespan_duration(r);

	rcc = reader_cache_get_oldest_cc(r);

	mvbs_get_time(&now.seconds, &now.nanosec);

	while (rcc != NULL) {
		diff = mvbs_time_sub(now, rcc->ts_sent);

		if (mvbs_duration_compare(&diff, lifespan) < 0) {
			to_remain = mvbs_time_sub(*lifespan, diff);

			(void)mvbs_timer_update_timeout(ptcp,
							r->data->lifespan_td,
							MVBS_TIMER_RELTIME,
							to_remain.seconds,
							to_remain.nanosec);

			pr_debug("sample sn{%d:%u} to_remain: %d.%u",
				 rcc->cc.sn.high, rcc->cc.sn.low,
				 to_remain.seconds, to_remain.nanosec);

			return;
		}

		pr_debug("delte sample sn{%d.%u} ts:%d.%u now: %d.%u total: %d, used: %d",
			rcc->cc.sn.high, rcc->cc.sn.low, rcc->ts_sent.seconds,
			rcc->ts_sent.nanosec, now.seconds, now.nanosec,
			mem_pool_total_blk_cnt(reader_get_cc_pool(r)),
			mem_pool_avail_blk_cnt(reader_get_cc_pool(r)));

		/* the earliest change has expired */
		(void)reader_cache_del_oldest_cc(r);

		rcc = reader_cache_get_oldest_cc(r);
	}

	(void)mvbs_timer_update_timeout(ptcp,
			reader_get_rt_data(r)->lifespan_td, MVBS_TIMER_RELTIME,
			lifespan->seconds, lifespan->nanosec);
}

static int32_t reader_lifespan_init(mvbs_reader_t *r)
{
	const mvbs_duration_t	*lifespan;
	struct participant	*ptcp;

	lifespan = reader_get_lifespan_duration(r);

	if (mvbs_duration_is_infinite(lifespan)) {
		pr_debug("Reader disable lifespan timer: %s",
						reader_get_topicname(r));
		return 0;
	}

	ptcp = reader_get_ptcp(r);

	r->data->lifespan_td = mvbs_timer_create(ptcp, reader_lifespan_expired,
								(void *)r, 1U);
	if (r->data->lifespan_td == TIMER_DESC_INVALID) {
		pr_err(ERR_NOMEM, "Fail to init lifespan timer: %s",
						reader_get_topicname(r));
		return -ERR_NOMEM;
	}

	return mvbs_timer_start(ptcp, r->data->lifespan_td, MVBS_TIMER_RELTIME,
				lifespan->seconds, lifespan->nanosec);
}

static bool reader_ownership_reject(mvbs_reader_t *r,
				    const struct writer_proxy *wproxy)
{
	if (r == NULL) {
		pr_err(ERR_INVALID, "Parameter error, invalid reader.");
		return true;
	}

	if (wproxy == NULL) {
		pr_verb("No writer proxy, only suited for spdpReader for now.");
		return false;
	}

	if (r->qos.ownership_kind == (uint16_t)SHARED) {
		return false;
	}

	if (reader_get_owner_proxy(r) == NULL) {
		reader_ownership_update(r, NULL, false);
	}

	if (reader_get_owner_proxy(r) != wproxy) {
		pr_verb("Reader [%s] Sample rejected by ownership policy: current [%u] > received [%u]",
			reader_get_typename(r),
			writer_proxy_get_strength(reader_get_owner_proxy(r)),
			writer_proxy_get_strength(wproxy));

		return true;
	}

	return false;
}

static void reader_ownership_exclusive_proxy_online(mvbs_reader_t *r,
                                                    struct writer_proxy *wproxy)
{
	struct writer_proxy *cur_proxy	= NULL;
	uint16_t cur_strength		= 0U;
	uint16_t new_strength		= 0U;

        /*
         * New matched remote writer online, update ownership information
         * when it's the first writer or it's strength is larger than current
         * owner, update the current owner proxy.
         */
        cur_proxy = reader_get_owner_proxy(r);
	if (cur_proxy == NULL) {
		reader_set_owner_proxy(r, wproxy);
	} else {
		cur_strength = writer_proxy_get_strength(cur_proxy);
		new_strength = writer_proxy_get_strength(wproxy);

		if (new_strength > cur_strength) {
			reader_set_owner_proxy(r, wproxy);
		}
	}

	return;
}

static void reader_ownership_exclusive_proxy_offline(mvbs_reader_t *r,
                                                    struct writer_proxy *wproxy)
{
	struct writer_proxy *proxy	= NULL;
	struct writer_proxy *old_owner	= NULL;

	uint16_t max_strength = 0U;
	uint16_t new_strength = 0U;

	(void)wproxy;

        /*
         * Remote writer offline, select a new owner based on the strength value
         * Find the proxy with the highest strength except old_owner.
         */

        old_owner = reader_get_owner_proxy(r);
        reader_set_owner_proxy(r, NULL);

	reader_foreach_proxy(r, proxy) {
		new_strength = writer_proxy_get_strength(proxy);

		pr_debug("Reader '%s' -> cur strength: %u, new strength: %u",
			reader_get_topicname(r), max_strength, new_strength);

		if ((new_strength > max_strength) &&
					(proxy != old_owner)) {
			reader_set_owner_proxy(r, proxy);
			max_strength    = new_strength;
		}
	}

	return;
}

void reader_ownership_update(mvbs_reader_t *r, struct writer_proxy *wproxy,
								bool on_line)
{
	if (r == NULL) {
		return;
	}

	if (r->qos.ownership_kind == (uint16_t)SHARED) {
		return;
	}

	if (on_line) {
		reader_ownership_exclusive_proxy_online(r, wproxy);
	} else {
		reader_ownership_exclusive_proxy_offline(r, wproxy);
	}
}

static void reader_send_ack(mvbs_reader_t *r, struct writer_proxy *wproxy,
							bool preemptive)
{
	struct rtps_sn_set	set;
	struct mvbs_cdr		*cdr  = NULL;
	struct participant	*ptcp = NULL;
	struct rtps_entity_id	eid;
	int32_t ret;
	locator_t *loc = NULL;

#if 0	/* FIXME: TBD */
	if (wproxy->ptcp_proxy == NULL) {
		return;
	}
#endif

	/* FIXME: Maybe multicast location could be introduced in. */
	loc  = ptcp_proxy_get_user_uc_loc(wproxy->ptcp_proxy);
	ptcp = reader_get_ptcp(r);
	cdr  = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, wproxy->ptcp_proxy)) {
		return;
	}

	if (preemptive) {
		rtps_sn_set_value(&set.base, 0);

		set.num_bits = 0;
	} else {
		set = writer_proxy_get_missing(wproxy);
	}

	eid = reader_get_eid(r);

	(void)rtps_msg_add_submsg_acknack(cdr, &(wproxy->eid), &eid, &set,
		       writer_proxy_get_acknack_count(wproxy), false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr), loc,
				  r->backup_enabled);

	ptcp->send_user_ack_cnt++;

	if (ret < 0) {
		pr_err(ret, "transport send acknack failed(%d)", ret);
	}
}

/*
 * For reliable:
 *	Only reject when history cache is full.
 *	The repeated sn will be rejected when setting received change bitmap.
 *
 * For besteffort:
 *	reject the sn that < the max_sn received from the same writer.
 */
static bool reader_sn_reject(mvbs_reader_t *r, struct writer_proxy *wproxy,
			     const struct reader_data *pdata)
{
	struct rtps_sn max_sn;
	struct rtps_sn sub_sn;

	/* Reliable */
	if (reader_is_stateful(r)) {
		if (writer_proxy_is_sn_received(wproxy, &pdata->sn)) {
			return true;
		}

		return false;
	}

	/* Besteffort */
	max_sn = reader_cache_get_max_sn_with_wproxy(r, pdata->wproxy);
	if (rtps_sn_equal(&max_sn, &RTPS_SN_UNKNOWN)) {
		return false;
	}

	if (rtps_sn_lessequal(&pdata->sn, &max_sn)) {
		return true;
	}

	/* The following is for besteffort loss package statistic */
	sub_sn = rtps_sn_sub(&pdata->sn, &max_sn);

	if (!((sub_sn.high == 0) && (sub_sn.low == 1))) {
		reader_lost_sample_add_value(r, (uint8_t)sub_sn.low - 1);

		pr_debug("reader: %s loses packet SN=[%d-%u, %d-%u) from wproxy: %s",
			reader_get_topicname(r), max_sn.high, max_sn.low,
			pdata->sn.high, pdata->sn.low,
			ptcp_proxy_get_name(pdata->ptcp_proxy));
	}

	return false;
}

bool reader_on_new_heartbeat(mvbs_reader_t *r,
			     struct submessage_heartbeat *msg,
			     const struct participant_proxy *ptcp_proxy)
{
	struct writer_proxy	*wproxy = NULL;
	struct rtps_entity_id	writer_eid;
	uint16_t lost_count;

	if (r == NULL) {
		return false;
	}

	if (!reader_is_stateful(r)) {
		return true;
	}

	if ((msg == NULL) || (ptcp_proxy == NULL)) {
		return false;
	}

	writer_eid = msg->writer_id;

	wproxy = reader_get_proxy(r, ptcp_proxy, writer_eid);
	if (wproxy == NULL) {
		pr_verb("Reader [%s] hasn't proxy: [" ENTITY_ID_FMT "] of [%s]",
			reader_get_topicname(r),
			ENTITY_ID_PARTS(msg->writer_id),
			ptcp_proxy_get_name(ptcp_proxy));

		return false;
	}

	pr_verb("[" ENTITY_ID_FMT "] of %s -> [%s]: hb liveliness flag = 1",
		ENTITY_ID_PARTS(msg->writer_id),
		ptcp_proxy_get_name(ptcp_proxy),
		reader_get_topicname(r));

	wlp_reader_assert_liveliness(r, wproxy);

	if ((msg->header.flags & (uint8_t)FLAG_HB_LIVELINESS) != 0U) {
		return true;
	}

	if (msg_submsg_heartbeat_is_invalid(msg)) {
		pr_err(ERR_INVALID, "heartbeat is invalid");
		return false;
	}

	/* Check the heartbeat count */
	if (msg->count <= wproxy->hb_count) {
		pr_debug("reader: %s:%s Ignore heartbeat. Count too low.",
					ptcp_proxy_get_name(ptcp_proxy),
					reader_get_topicname(r));
		return false;
	}
	/*
	 * Update the missing_lowmark and max_sn value according to first_sn
	 * and last_sn information.
	 */
	lost_count = writer_proxy_lost_changes_update(wproxy, &msg->first_sn,
							      &msg->last_sn);

	if ((lost_count != 0) && (wproxy->hb_count != 0) &&
			      (!reader_should_skip_proxy(r, wproxy))) {
		reader_lost_sample_add_value(r, (uint8_t)lost_count);

		pr_debug("reader: %s loses packet from wproxy: %s",
					       reader_get_topicname(r),
					       ptcp_proxy_get_name(ptcp_proxy));
	}

	wproxy->hb_count = msg->count;

	reader_send_ack(r, wproxy, false);

	return true;
}

bool reader_on_new_gap(mvbs_reader_t *r, struct submessage_gap *msg,
				const struct participant_proxy *ptcp_proxy)
{
	struct rtps_sn		start_sn = {0};
	struct rtps_sn		base_sn = {0};
	struct writer_proxy	*wproxy = NULL;
	struct rtps_entity_id	writer_eid;

	if (r == NULL) {
		return false;
	}

	if (!reader_is_stateful(r)) {
		return true;
	}

	if ((msg == NULL) || (ptcp_proxy == NULL)) {
		return false;
	}

	writer_eid  = msg->writer_id;

	wproxy = reader_get_proxy(r, ptcp_proxy, writer_eid);
	if (wproxy == NULL) {
		pr_debug("Couldn't find a matching writer with id: "
			ENTITY_ID_FMT,ENTITY_ID_PARTS(msg->writer_id));
		return false;
	}

	start_sn = msg->gap_start;
	base_sn  = msg->gap_list.base;

	while (rtps_sn_less(&start_sn, &base_sn)) {
		if (writer_proxy_is_sn_received(wproxy, &start_sn)) {
			rtps_sn_increase(&start_sn);
			continue;
		}

		if (!reader_should_skip_proxy(r, wproxy) &&
				!writer_proxy_received_the_first(wproxy)) {
			reader_lost_sample_increase(r); /* for reliable */

			pr_debug("reader: %s loses packet SN=%d-%u from wproxy: %s",
				reader_get_topicname(r),
				start_sn.high, start_sn.low,
				ptcp_proxy_get_name(ptcp_proxy));
		}

		writer_proxy_set_sn_received(wproxy, &start_sn);

		rtps_sn_increase(&start_sn);
	}

	for (uint32_t i = 0; i < msg->gap_list.num_bits; i++) {
		if (!rtps_sn_set_is_valid(&msg->gap_list, i)) {
			rtps_sn_increase(&base_sn);
			continue;
		}

		if (writer_proxy_is_sn_received(wproxy, &base_sn)) {
			rtps_sn_increase(&base_sn);
			continue;
		}

		if (!reader_should_skip_proxy(r, wproxy) &&
				!writer_proxy_received_the_first(wproxy)) {
			reader_lost_sample_increase(r); /* for reliable */

			pr_debug("reader: %s loses packet SN=%d-%u from wproxy: %s",
				reader_get_topicname(r), base_sn.high, base_sn.low,
				ptcp_proxy_get_name(ptcp_proxy));
		}

		writer_proxy_set_sn_received(wproxy, &base_sn);

		rtps_sn_increase(&base_sn);
	}

	return true;
}

bool reader_on_new_e2e(const struct submessage_e2e sub_msg,
		       struct e2e_header *header_src)
{
	header_src->crc		= sub_msg.crc;
	header_src->length	= sub_msg.length;

	return true;
}

/* now just process offline(shall has statu_info and pid), evbs will send
 * offline info in inlineqos
 */
static int32_t reader_process_inlineqos(mvbs_reader_t *r, const uint8_t *data,
							  uint32_t len)
{
	struct mvbs_cdr cdr = {0};
	uint16_t pid = 0;
	uint16_t length = 0;
	struct rtps_guid guid;
	uint8_t status_info = 0;
	bool end_process = false;

	(void)r;

	mvbs_memzero(&guid, sizeof(struct rtps_guid));
	mcdr_init_buffer(&cdr, data, len);

	while (mcdr_buffer_remaining(&cdr) >= 4U) {
		(void)mcdr_deserialize_uint16_t(&cdr, &pid);
		(void)mcdr_deserialize_uint16_t(&cdr, &length);

		if (mcdr_buffer_remaining(&cdr) < length) {
			return -1;
		}

		switch (pid) {
			case PID_KEY_HASH:
				if (length != 16U) {
					/* Ignore value */
					(void)mcdr_deserialize_array_uint8_t(&cdr, NULL, length);
					break;
				}

				(void)cdr_deserialize_guid(&cdr, &guid);
				break;

			case PID_STATUS_INFO:
				if (length != 4U) {
					/* Ignore Status Info */
					(void)mcdr_deserialize_array_uint8_t(&cdr, NULL, length);
					break;
				}

				/*
				* skip first 3 bytes of status info as they are
				* reserved parameters
				*/
				(void)mcdr_deserialize_array_uint8_t(&cdr, NULL, 3U);
				(void)mcdr_deserialize_uint8_t(&cdr, &status_info);
				break;

			case PID_SENTINEL:
				/* Only pdp_reader, pub_reader and sub_reader is
				 * available here.
				 *
				 * reader_process_offline(r, &guid, status_info);
				 */
				end_process = true;
				break;

			default:
				(void)mcdr_deserialize_array_uint8_t(&cdr, NULL, length);
				break;
		}

		if (end_process) {
			return (int32_t)mcdr_buffer_length(&cdr);
		}
	}

	return -1;
}

/* just check appid and crc */
static uint32_t reader_e2e_check(mvbs_reader_t *r,
				 struct e2e_header *e2e_new,
				 struct rtps_entity_id *rid,
				 struct rtps_entity_id *wid, struct rtps_sn *sn,
				 const uint8_t *pdata, uint16_t data_size)
{
	struct e2e_p04_cfg cfg;

	if ((r == NULL) || !reader_e2e_enabled(r)) {
		return (uint32_t)E2E_P04STATUS_OK;
	}

	if (!e2e_new->enable) {
		return (uint32_t)E2E_P04STATTUS_NODATAAVAILABLE;
	}

	// cfg.data_id		= r->attr->ep_attr.e2e.e2e_p04_data_id;
	cfg.min_data_length	= r->qos.e2e.e2e_p04_min_data_length;
	cfg.max_data_length	= r->qos.e2e.e2e_p04_max_data_length;
	cfg.max_delta_counter	= r->qos.e2e.e2e_p04_max_delta_counter;

	return e2e_do_checkP04(e2e_new, pdata, rid, wid, sn, cfg, data_size);
}

static inline struct reader_cache_change *reader_alloc_cache(mvbs_reader_t *r)
{
	struct reader_cache_change *rcc;

	if (reader_cache_is_full(r)) {
		/* KEEP_ALL policy, return NULL */
		if (reader_get_history_kind(r) == (uint16_t)KEEP_ALL) {
			return NULL;
		}

		/* KEEP_LAST policy, pop the oldest cache */
		rcc = reader_cache_pop_oldest_cc(r);
		if (rcc == NULL) {
			return NULL;
		}

		reader_lost_sample_increase(r);

		pr_debug("reader: %s delete packet SN=%d-%u due to no cache",
			 reader_get_topicname(r), rcc->cc.sn.high,
			 rcc->cc.sn.low);

		return rcc;
	}

	return reader_cache_change_alloc(r);
}

static struct reader_cache_change *reader_add_cache(mvbs_reader_t *r,
					     struct reader_data *rdata)
{
	struct reader_cache_change *rcc;

	uint16_t payload_size;
	uint16_t length;

	if ((r == NULL) || (rdata == NULL)) {
		return NULL;
	}

	rcc = reader_alloc_cache(r);
	if (rcc == NULL) {
		reader_lost_sample_increase(r);

		pr_debug("reader: %s loses packet SN=%d-%u from wproxy: %s",
			reader_get_topicname(r), rdata->sn.high, rdata->sn.low,
			ptcp_proxy_get_name(rdata->ptcp_proxy));

		return NULL;
	}

	length		= rdata->size;
	payload_size	= reader_get_payload_size(r);

	if (length > payload_size) {
		pr_warn("Reader '%s' recv data size %d > payload size %d",
				reader_get_topicname(r), length, payload_size);

		length = payload_size;
	}

	/* FIXME:
	 * Update it with reader_cache_change_copy ??
	 */
	mvbs_memcpy(reader_cache_change_payload(rcc), rdata->data, length);

	rcc->recv_size	= rdata->size;
	rcc->ts_sent	= rdata->src_time;
	rcc->e2e_status	= (uint16_t)rdata->e2e_status;
	rcc->counter	= rdata->e2e_counter;
	rcc->source	= rdata->wproxy;

	rcc->cc.sn	= rdata->sn;

	reader_cache_add_cc(r, rcc);

	if (reader_cache_is_delayed(rcc)) {
		pr_debug("reader: %s gets delayed packet SN=%d-%u from wproxy: %s",
				       reader_get_topicname(r),
				       rdata->sn.high, rdata->sn.low,
				       ptcp_proxy_get_name(rdata->ptcp_proxy));
	}

	/* deadline qos policy */
	reader_deadline_restart(r);

	reader_committed_sample_increase(r);

	return rcc;
}

static bool reader_new_data_valid(mvbs_reader_t *r, struct reader_data *data,
						    struct writer_proxy *wproxy)
{
	if (reader_ownership_reject(r, wproxy)) {
		reader_rejected_sample_increase(r);
		return false;
	}

	if (reader_sn_reject(r, wproxy, data)) {
		reader_rejected_sample_increase(r);
		return false;
	}

	if ((data->data_flags & (uint8_t)FLAG_INLINE_QOS) != 0U) {
		int32_t inline_qos_size = 0;
		const uint8_t *pdata = data->data;

		inline_qos_size = reader_process_inlineqos(r, pdata, data->size);
		if (inline_qos_size < 0) {
			pr_err(ERR_FAULT, "inline qos process error");
			return false;
		}

		pdata	   += inline_qos_size;
		data->data  = pdata;
		data->size -= (uint16_t)inline_qos_size;
	}

	if (data->size == 0U) {
		return false;
	}

	data->e2e_status = reader_e2e_check(r, data->e2e_new, &data->reader_id,
					    &data->writer_id, &data->sn,
					    data->data, data->size);

	return true;
}

struct reader_cache_change *reader_append_new_change(mvbs_reader_t *r,
				struct reader_data *data, instance_id *inst_id)
{
	struct reader_cache_change	*rcc;
	instance_id			id	= INSTANCE_INVALID;
	struct writer_proxy		*wproxy = NULL;

	if ((r == NULL) || (data == NULL)) {
		return NULL;
	}

	wproxy = reader_get_proxy(r, data->ptcp_proxy, data->writer_id);
	if (wproxy == NULL) {
		pr_debug("No writer proxy for reader eid, change dropped."
				ENTITY_ID_FMT,
				ENTITY_ID_PARTS(reader_get_eid(r)));
		/* FIXME:
		 * Remove current print for fixed "data->ptcp_proxy == NULL"
		 * rtps_guid_prefix_print(data->ptcp_proxy->guid.prefix);
		 */

		return NULL;
	}

	data->wproxy = wproxy;

	/* FIXME: reader_new_data_valid */
	if (!reader_new_data_valid(r, data, wproxy)) {
		pr_debug("This sample isn't valid for this reader.");
		return NULL;
	}

	rcc = reader_add_cache(r, data);
	if (rcc == NULL) {
		pr_debug("reader: %s loses packet SN=%d-%u from wproxy: %s",
			reader_get_topicname(r), data->sn.high, data->sn.low,
			ptcp_proxy_get_name(data->ptcp_proxy));

		reader_lost_sample_increase(r);

		return NULL;
	}

	if (reader_is_stateful(r)) {
		writer_proxy_set_sn_received(wproxy, &data->sn);

		/* FIXME:
		 * lost too much or the lost sn is too small, send ack
		 */
		if (writer_proxy_need_send_ack(wproxy)) {
			reader_send_ack(r, wproxy, false);
		}
	}

	wlp_reader_assert_liveliness(r, wproxy);

	if (inst_id != NULL) {
		*inst_id = id;
	}

	return rcc;
}

void reader_on_new_data(mvbs_reader_t *r, struct reader_data *data)
{
	instance_id	id = INSTANCE_INVALID;
	struct reader_cache_change *rcc;

	if ((r == NULL) || (data == NULL)) {
		return;
	}

	rcc = reader_append_new_change(r, data, &id);
	if (rcc == NULL) {
		pr_debug("Fail to append data in to [%s] cache.",
					reader_get_topicname(r));
		return;
	}

	pr_debug("Success append data in to [%s] cache.",
					reader_get_topicname(r));

	reader_on_data_available(r, id);
}

int32_t reader_besteffort_rx_indication(mvbs_reader_t *r,
					struct message_header *msg_hdr,
					struct submessage_data *data_hdr)
{
	struct rtps_sn			max_sn;
	struct participant		*ptcp;
	struct participant_proxy	*ptcp_proxy;
	struct writer_proxy		*wproxy;
	uint8_t				*data;
	uint16_t			size;

	ptcp = reader_get_ptcp(r);

	ptcp_proxy = ptcp_get_proxy_with_guid_prefix(ptcp,
						&msg_hdr->ptcp_guid_prefix);

	wproxy = reader_get_proxy(r, ptcp_proxy, data_hdr->writer_id);

	/* FIXME: The performance is not very good! */
	max_sn = reader_cache_get_max_sn_with_wproxy(r, wproxy);
	if (rtps_sn_lessequal(&data_hdr->writer_sn, &max_sn)) {
		reader_rejected_sample_increase(r);
		return 0;
	}

#if 0
	if ((data_hdr->extra_flags & FLAG_ENDIANESS) == FLAG_BIG_ENDIAN) {
		pr_err(ERR_FAULT, "Reader %s get big endian data.",
						reader_get_topicname(r));
		return 0;
	}
#endif

	if  ((data_hdr->extra_flags & FLAG_INLINE_QOS) != 0) {
		pr_err(ERR_FAULT, "Reader %s shouldn't take inline QoS.",
						reader_get_topicname(r));
		return 0;
	}

	data = (uint8_t *)(data_hdr+1);
	size = data_hdr->header.length + 4 - sizeof(*data_hdr);

	if (size - 4 != ALIGN_UP_4(r->type->raw_size)) {
		pr_err(ERR_FAULT, "Reader %s get invalid length data.",
						reader_get_topicname(r));
		return 0;
	}

	reader_on_rx_indication(r, data+4);

	return 0;
}

void reader_record_hook(mvbs_reader_t *r,
			struct participant_proxy *ptcp_proxy,
			struct message_processing_info *pmsg_info,
			uint8_t *data_addr,
			uint16_t data_size)
{
	struct participant		*ptcp;
	int32_t ret = 0;

	if (!reader_record_has_enabled(r)) {
		return;
	}

	ptcp = reader_get_ptcp(r);

	ret = recorder_reader_soalog_send_data(ptcp, ptcp_proxy,
					pmsg_info, data_addr,
					data_size, r);
	if (ret != 0) {
		ptcp_recorder_send_fail_increase(ptcp);
		pr_debug("Fail to send reader[%s] soalog to recorder.",
			reader_get_topicname(r));
	}

	return;
}

int32_t reader_get_instance_sample(mvbs_reader_t *r, instance_id id,
				uint8_t *buffer, uint16_t dest_size,
				struct sample_info *info, bool take)
{
	struct reader_cache_change	*rcc;
	struct serialized_payload	ser_payload;
	int64_t sn;

	(void)id;

	if ((r == NULL) || (buffer == NULL)) {
		return -ERR_INVALID;
	}

	rcc = reader_cache_get_oldest_cc(r);
	if (rcc == NULL) {
		return -ERR_NODATA;
	}

	if ((reader_e2e_enabled(r)) && (rcc->source)) {
		if (take) {
			e2e_check_counter(r, rcc, rcc->source);

			if (info != NULL) {
				info->info_e2e.counter = rcc->counter;
				info->info_e2e.e2e_status = rcc->e2e_status;
			}

			sn = rtps_sn_to_int64(&rcc->cc.sn);

			if (!e2e_status_is_ok(rcc->e2e_status)) {
				reader_on_e2e_exception(r, sn, rcc->e2e_status);
				rcc->source->last_e2e_err_flag = true;

				reader_cache_change_destroy(rcc);
				reader_rejected_sample_increase(r);

				return -ERR_E2E;
			}

			/*the first valid sample need to reset the flag and notify BSW */
			if (rcc->source->last_e2e_err_flag == true) {
				reader_on_e2e_exception(r, sn, 0);
				rcc->source->last_e2e_err_flag = false;
			}
		} else {
			/* fixme, if read, we do not support get e2e info */
		}
	}

	ser_payload.data = reader_cache_change_payload(rcc);
	ser_payload.recv_size = (dest_size == 0)?rcc->recv_size:dest_size;

	if (!reader_data_deserialize(r, buffer, &ser_payload)) {
		reader_cache_change_destroy(rcc);
		reader_rejected_sample_increase(r);

		pr_err(ERR_MCDR, "%s deserialize data failed", reader_get_typename(r));
		return -ERR_MCDR;
	}

	if (info != NULL) {
		reader_cachachange_get_info(rcc, info);
	}

	if (take) {
		reader_cache_change_destroy(rcc);
	}

	return 0;
}

int32_t reader_get_sample(mvbs_reader_t *r, uint8_t *buffer, uint16_t dest_size,
					struct sample_info *info, bool take)
{
	return reader_get_instance_sample(r, INSTANCE_INVALID, buffer,
							dest_size, info, take);
}

bool reader_add_proxy(mvbs_reader_t *r, struct writer_proxy *wproxy)
{
	int32_t ret;

	if ((r == NULL) || (wproxy == NULL) || (wproxy->ptcp_proxy == NULL)) {
		return false;
	}

	pr_verb("reader '%s' add a writer proxy %s:" ENTITY_ID_FMT,
				reader_get_topicname(r),
				ptcp_proxy_get_name(wproxy->ptcp_proxy),
				ENTITY_ID_PARTS(wproxy->eid));

	ret = wlp_add_local_reader(r, wproxy);
	if ((ret < 0) && (ret != -ERR_OVERFLOW)) {
		pr_err(ret, "Add wlp local reader failed");
		return false;
	}

	wproxy->ptcp_proxy->has_endpoints = 1;

	/* FIXME: For local communication: skip preemitve ack */
	if (ptcp_proxy_is_local(wproxy->ptcp_proxy)) {
		return true;
	}

	/*
	 * Note: The primitive ACK is used to inform the peer that MVBS has rebooted.
	 *
	 * If reliable & translocal, send preemtive ack, writer will send history.
	 * for reliable & volatile, writer shall not send data in history
	 * for besteffort, do not need send preemtive ack
	 */

	if (reader_is_stateful(r)) {
		reader_send_ack(r, wproxy, true);
	}

	return true;
}

struct writer_proxy *reader_get_proxy(mvbs_reader_t *r,
			      const struct participant_proxy *ptcp_proxy,
			      struct rtps_entity_id writer_eid)
{
	struct writer_proxy *proxy;

	if ((r == NULL) || (ptcp_proxy == NULL)) {
		return NULL;
	}

	reader_foreach_proxy(r, proxy) {
		if (proxy->ptcp_proxy != ptcp_proxy) {
			continue;
		}

		if (rtps_entity_id_equal(&proxy->eid, &writer_eid)) {
			return proxy;
		}
	}

	return NULL;
}

bool reader_remove_proxy(mvbs_reader_t *r,
			 const struct participant_proxy *ptcp_proxy,
			 struct rtps_entity_id id)
{
	struct writer_proxy *proxy = NULL;

	if ((r == NULL) || (ptcp_proxy == NULL)) {
		return false;
	}

	proxy = reader_get_proxy(r, ptcp_proxy, id);
	if (proxy == NULL) {
		return false;
	}

	writer_proxy_destroy(proxy);

	return true;
}

bool reader_mark_proxy_onmatch(mvbs_reader_t *r, struct writer_proxy *wproxy, bool match)
{
	uint16_t idx;

	if ((r == NULL) || (wproxy == NULL)) {
		return false;
	}

	if(wproxy->ptcp_proxy == NULL) {
		return false;
	}

	idx = ptcp_proxy_get_index(wproxy->ptcp_proxy);

	reader_update_remote_ptcp_map(r, idx, match);

	return true;
}

void reader_remove_proxies_with_ptcp(mvbs_reader_t *r,
			     struct participant_proxy *ptcp_proxy)
{
	struct writer_proxy *proxy = NULL;

	if ((r == NULL) || (ptcp_proxy == NULL) ||
			(r->proxy_pool == NULL)) {
		return;
	}

	reader_foreach_proxy(r, proxy) {
		if (proxy->ptcp_proxy != ptcp_proxy) {
			continue;
		}

		writer_proxy_destroy(proxy);
	}
}

#define reader_get_proxy_by_idx_unsafe(r, i)				\
	(struct writer_proxy *)(r->proxy_pool + (i)*r->proxy_blk_size)

static inline int32_t reader_proxy_pool_init(mvbs_reader_t *r)
{
	struct writer_proxy	*proxy;

	uint16_t max_writers;
	uint16_t i;

	max_writers = r->max_matched_writers;
	if (max_writers <= 0U || r->proxy_pool == NULL) {
		return -1;
	}

	r->data->proxy_free_list = (struct writer_proxy *)(r->proxy_pool);

	for (i = 0; i < max_writers - 1; i++) {
		proxy		= reader_get_proxy_by_idx_unsafe(r, i);
		proxy->meta	= reader_get_proxy_by_idx_unsafe(r, i+1);
	}

	proxy			= reader_get_proxy_by_idx_unsafe(r, i);
	proxy->meta		= NULL;

	r->data->proxy_active_cnt = 0;

	return 0;
}

static inline void reader_proxy_pool_deinit(mvbs_reader_t *r)
{
	/* FIXME
	 * Some memory leak checking could be introduced in.
	 */
	(void)(r);

	return;
}

int32_t reader_init(mvbs_reader_t *r)
{
	struct participant *ptcp;
	uint8_t  cfg;

	int32_t ret = -ERR_NOMEM;

	if (r == NULL) {
		return -ERR_INVALID;
	}

	ptcp = reader_get_ptcp(r);

	/* for pdp reader, the max_matched_writers is 0. */
	ret = reader_proxy_pool_init(r);
	if (ret != 0) {
		pr_err(ret, "[%s] has no writer proxy pool.",
						reader_get_topicname(r));
		goto writer_proxy_failed;
	}

	ret = reader_cache_init(r);
	if (ret < 0) {
		pr_err(ret, "Reader history init failed(ret)", ret);
		goto history_failed;
	}

	/* deadline qos policy */
	ret = reader_deadline_init(r);
	if (ret < 0) {
		pr_err(ret, "Reader deadline init failed(ret %d)", ret);
		goto deadline_failed;
	}

	/* lifespan qos policy */
	ret = reader_lifespan_init(r);
	if (ret < 0) {
		pr_err(ret, "Reader lifespan init failed(ret)", ret);
		goto lifespan_failed;
	}

	/* ownership qos policy */
	reader_set_owner_proxy(r, NULL);

	reader_deserialize_mode_reset(r);

	reader_record_disable(r);

	cfg = reader_get_configure(r);
	reader_record_set(r, cfg);

	return 0;

lifespan_failed:
	mvbs_timer_delete(ptcp, r->data->deadline_td);

deadline_failed:
	(void)reader_cache_deinit(r);

history_failed:
	reader_proxy_pool_deinit(r);

writer_proxy_failed:
	return ret;
}

void reader_deinit(mvbs_reader_t *r)
{
	struct writer_proxy *wproxy;
	struct participant *ptcp;

	if (r == NULL) {
		return;
	}

	ptcp = reader_get_ptcp(r);

	mvbs_timer_delete(ptcp, r->data->deadline_td);
	mvbs_timer_delete(ptcp, r->data->lifespan_td);

	reader_cache_deinit(r);

	reader_foreach_proxy(r, wproxy) {
		writer_proxy_del_all_change(r, wproxy);

		reader_mark_proxy_onmatch(r, wproxy, false);

		reader_on_subscription_matched(r, false);

		writer_proxy_free(wproxy);
	}

	wlp_reader_detach_writer(r);

	/* FIXME */
	reader_proxy_pool_deinit(r);
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
