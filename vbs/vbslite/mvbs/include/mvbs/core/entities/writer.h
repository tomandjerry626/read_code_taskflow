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

#ifndef MVBS_CORE_ENTITIES_WRITER_H
#define MVBS_CORE_ENTITIES_WRITER_H

#include <mvbs/base_type.h>
#include <mvbs/core/entities/ep_attr.h>

struct writer;

typedef const struct writer		mvbs_writer_t;

struct writer_matched_status {
	/* The num of current remote matched writers. */
	uint16_t current_count;

	/* The change of current_count since last listener is called. */
	int16_t current_count_change;
};

struct writer_deadline_missed_status {
	/*
	 * Missed deadlines accumulate, that is, each deadline period the
	 * total_count will be incremented by 1
	 */
	uint16_t total_count;
};

const char *writer_get_topicname(mvbs_writer_t *w);
const char *writer_get_typename(mvbs_writer_t *w);

struct writer_listener {
	/*
	 * This method is called when the DataWriter is matched (or unmatched)
	 * against an endpoint.
	 */
	void (*on_matched)(mvbs_writer_t *writer,
			   const struct writer_matched_status *status);

	/*
	 * method called when a deadline is missed
	 */
	void (*on_deadline_missed)(mvbs_writer_t *writer,
				   struct writer_deadline_missed_status *status);
#if 0
	/*
	 * This method is called when a new Reader is discovered, with a Topic
	 * that matches that of a local writer, but with a requested QoS that
	 * is incompatible with the one offered by the local mvbs_writer_t
	 */
	void (*on_offered_incompatible_qos)(mvbs_writer_t *writer, void *TBD);

	/*
	 * Method called when a sample has been removed unacknowledged
	 */
	void (*on_unacknowledged_sample_removed)(mvbs_writer_t *writer, void *TBD);

	/*
	 * Method called when the liveliness of a writer is lost
	 */
	void (*on_liveliness_lost)(mvbs_writer_t *writer, void *TBD);
#endif
};

/*
 * This structure is indicate the creation of mvbs_writer_t and resource binded
 * with the writer.
 */
struct writer_attr {
	const char			*key;
	const struct type_plugin	*type;
	struct participant		*ptcp;

	struct endpoint_attr		ep_attr;

	struct writer_listener		listener;

	struct heartbeat_policy 	hb_policy;

	uint8_t				*extra_buf;
	uint16_t			extra_buf_len;

	uint16_t			max_matched_readers;
	bool				enforce_unicast;
};

struct rtps_sn writer_submit_instance_sample(mvbs_writer_t *w,
					  instance_id id, const uint8_t *pdata,
					  uint16_t size);

struct rtps_sn writer_submit_sample(mvbs_writer_t *w,
					    const uint8_t *pdata, uint16_t size);

int32_t writer_get_status(mvbs_writer_t *w, struct mvbs_endpoint_stat *stats);

typedef uint16_t			TransferStatus;

enum {
	TRANS_CODE_INVALID,				/* invalid = 0 */

	TRANS_CODE_ALL_SUCCESS = 1,			/* transfer cachechange to all receivers success and get acks. */
	TRANS_CODE_ALL_SUCCESS_ALL_OUT,			/* cachechanges were sent out successfully, but the ack has not been received yet. */

	TRANS_CODE_PART_FAIL = 100,			/* not used. */
	TRANS_CODE_PART_FAIL_PART_OUT,			/* some cachechanges were not sent out. */
	TRANS_CODE_PART_FAIL_HAS_BEEN_RESENT,		/* some cachechanges send out fail, resend these cachechanges. */
	TRANS_CODE_PART_FAIL_PART_ACK,			/* some but not all cachechanges receive ack, maybe you need to wait for ack. */

	TRANS_CODE_ALL_FAIL = 200,			/* not used. */
	TRANS_CODE_ALL_FAIL_NO_PROXY_HAS_MATCHED,	/* reason1, all failed to send out: the topic is matched, but no proxies. */
	TRANS_CODE_ALL_FAIL_NO_PROXY_NO_MATCHED,	/* reason2, all failed to send out: the topic is not matched and no proxies. */
	TRANS_CODE_ALL_FAIL_PROXY_INVALID,		/* reason3, all failed to send out: proxies exist, but invalid. */
	TRANS_CODE_ALL_FAIL_OTHERS,			/* other reasons, failed to send all cachechange out. */
	TRANS_CODE_ALL_FAIL_NONE_ACK,			/* no ack has been received, maybe you need to wait for ack. */

	TRANS_CODE_NO_STATUS_CC_DELETED = 300,		/* cachechange has been deleted. */
	TRANS_CODE_UPPER_LIMIT				/* this value is placed at the end for valid value checking. */

	/* TODO:
	 * wait for underlying support to get the reason for sending out failure.
	 */
};

static inline bool transferstatus_is_valid(TransferStatus transfer_status)
{
	if (transfer_status >= (TransferStatus)TRANS_CODE_UPPER_LIMIT) {
		return false;
	} else {
		return true;
	}
}

int32_t writer_get_sample_status(mvbs_writer_t *w,
			     struct rtps_sn writersn,
			     TransferStatus *stats);

size_t writer_get_onlinepeers(mvbs_writer_t *w,
			      struct mvbs_entity_info *peer, size_t n);

void writer_set_private(mvbs_writer_t *w, void *priv_data);
void *writer_get_private(mvbs_writer_t *w);

#ifdef __MVBS_CORE_SOURCE__
#include <mvbs/utils/mem_pool.h>
#include <mvbs/core/history/history_cache.h>
#include <mvbs/core/entities/participant.h>
#include <mvbs/core/entities/stateful_writer.h>

#define MVBS_WRITER_STATE_RECORD

struct reader_proxy;
struct writer_cache_change;

struct writer_sample_status {
	uint16_t committed_sample;
};

struct writer_rt_data {
	void				*priv_data;

	struct history_cache		history;

	struct rtps_sn			last_used_sn;

	timer_desc_t			lifespan_td;
	timer_desc_t			deadline_td;
	timer_desc_t			liveliness_td;
	timer_desc_t			heartbeat_td;

	uint32_t			hb_count;
	uint16_t			samples;

	uint16_t			proxy_active_cnt;
	struct reader_proxy		*proxy_free_list;

	uint8_t				plain_type : 1;
	uint8_t				running : 1;
	uint8_t				record_mode : 2;
	uint8_t				lstatus : 2;

#if defined(MVBS_WRITER_STATE_RECORD)
	uint32_t			remote_ptcp_map;
	uint8_t				deadline_missed_count;

	uint8_t				total_matched_count;
	uint8_t				matched_count;
	int8_t				matched_count_change;

	uint16_t			resend_samples;
	uint16_t			committed_sample;
	uint16_t			udp_sent_cnt;
	uint16_t			udp_sent_fail;
#endif
};

struct writer {
	const char			*key;
	const char			*topic_name;

	const struct type_plugin	*type;

	struct participant		*ptcp;

	struct writer_listener		listener;

	struct mvbs_qos_cfg		qos;

	/* For endpoint dynamic discovery */
	uint16_t			entity_id;

	/* For endpoint static discovery */
	int16_t				user_defined_id;

	uint16_t			period_ms;

	uint16_t			cc_payload_size;

	struct reader_proxy		*proxy_pool;
	uint8_t				max_matched_readers;	// size for proxy pool

	uint16_t			locator_selector:2;
	uint16_t			backup_enabled:1;
	uint16_t			crc16_enabled:1;
	uint16_t			recorder_cfg:2;
	uint16_t			agent_flag:1;
	uint16_t			enforce_unicast:1;

	struct heartbeat_policy 	hb_policy;

	uint8_t				*extra_buf;
	uint16_t			extra_buf_len;

	struct writer_rt_data		*data;
};

static inline struct writer_rt_data *writer_get_rt_data(mvbs_writer_t *w)
{
	return w->data;
}

static inline mvbs_writer_t *ptcp_get_writer_by_index(const struct participant *ptcp,
						      uint16_t index)
{
	if (ptcp == NULL) {
		return NULL;
	}

	if (index >= ptcp->attr->writer_num) {
		return NULL;
	}

	return ptcp->attr->writers + index;
}

#define ptcp_foreach_writer(ptcp, w)				\
	for (uint16_t wi_ = 0;					\
	    (w = ptcp_get_writer_by_index(ptcp, wi_));		\
	    wi_++)

static inline participant_t *writer_get_ptcp(mvbs_writer_t *w)
{
	return w->ptcp;
}

static inline struct history_cache *writer_get_history_cache(mvbs_writer_t *w)
{
	return &writer_get_rt_data(w)->history;
}

static inline struct mem_pool *writer_get_cc_pool(mvbs_writer_t *w)
{
	if (w == NULL) {
		return NULL;
	}

	return &writer_get_rt_data(w)->history.cache_change;
}

static inline void writer_send_samples_increase(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->samples++;
}

static inline void writer_send_samples_reset(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->samples = 0;
}

static inline uint32_t writer_send_samples(mvbs_writer_t *w)
{
	return writer_get_rt_data(w)->samples;
}

static inline void writer_hb_count_increase(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->hb_count++;
}

static inline void writer_hb_count_reset(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->hb_count = 1;
}

static inline uint32_t writer_hb_count(mvbs_writer_t *w)
{
	return writer_get_rt_data(w)->hb_count;
}

static inline bool writer_topicname_equal(mvbs_writer_t *w,
					  const char *topicname)
{
	return mvbs_strcmp(w->topic_name, topicname) == 0;
}

static inline bool writer_typename_equal(mvbs_writer_t *w,
					 const char *type_name)
{
	return mvbs_strcmp(w->type->name, type_name) == 0;
}

static inline bool writer_key_equal(mvbs_writer_t *w, const char *key)
{
	return mvbs_strcmp(w->key, key) == 0;
}

static inline bool writer_has_key(mvbs_writer_t *w)
{
	(void)w;

	return false;
}

static inline uint8_t writer_get_entity_kind(mvbs_writer_t *w)
{
	(void)w;

	return USER_DEFINED_WRITER_WITHOUT_KEY;
}

static inline struct rtps_entity_id writer_get_eid(mvbs_writer_t *w)
{
	struct rtps_entity_id eid;

	eid.entity_kind   = writer_get_entity_kind(w);

	rtps_entity_id_set_key(&eid, w->entity_id);

	return eid;
}

static inline bool writer_eid_equal(mvbs_writer_t *w,
				    const struct rtps_entity_id *id)
{
	struct rtps_entity_id eid;

	eid = writer_get_eid(w);

	return rtps_entity_id_equal(&eid, id);
}

static inline bool writer_e2e_has_enabled(mvbs_writer_t *w)
{
	return w->qos.e2e.e2e_protection;
}

static inline bool writer_is_periodic(mvbs_writer_t *w)
{
	return w->period_ms != 0;
}

static inline bool writer_enforce_unicast(mvbs_writer_t *w)
{
	return w->enforce_unicast;
}

static inline bool writer_has_no_online_proxy(mvbs_writer_t *w)
{
	return writer_get_rt_data(w)->proxy_active_cnt == 0;
}

static inline uint16_t writer_get_online_proxy_count(mvbs_writer_t *w)
{
	return writer_get_rt_data(w)->proxy_active_cnt;
}

static inline bool writer_is_enable_multilocators(mvbs_writer_t *w)
{
	return w->backup_enabled;
}

static inline uint16_t writer_get_index(mvbs_writer_t *w)
{
	return mp_get_blk_data_idx((void *)w);
}

static inline const mvbs_duration_t *writer_get_deadline_duration(mvbs_writer_t *w)
{
	return &(w->qos.deadline.duration);
}

static inline bool writer_deadline_duration_is_infinite(mvbs_writer_t *w)
{
	return mvbs_duration_is_infinite(writer_get_deadline_duration(w));
}

static inline const mvbs_duration_t *writer_get_lifespan_duration(mvbs_writer_t *w)
{
	return &(w->qos.lifespan.duration);
}

static inline bool writer_lifespan_duration_is_infinite(mvbs_writer_t *w)
{
	return mvbs_duration_is_infinite(writer_get_lifespan_duration(w));
}

static inline const mvbs_duration_t *writer_get_liveliness_duration(mvbs_writer_t *w)
{
	return &(w->qos.liveliness.lease_duration);
}

static inline bool writer_liveliness_duration_is_infinite(mvbs_writer_t *w)
{
	return mvbs_duration_is_infinite(writer_get_liveliness_duration(w));
}

static inline const mvbs_duration_t *writer_liveliness_announce_period(mvbs_writer_t *w)
{
	return &w->qos.liveliness.announcement_period;
}

static inline uint16_t writer_get_reliability_kind(mvbs_writer_t *w)
{
	return w->qos.reliability_kind;
}

static inline uint16_t writer_get_history_kind(mvbs_writer_t *w)
{
	return w->qos.history_kind;
}

static inline uint16_t writer_get_ownership_kind(mvbs_writer_t *w)
{
	return w->qos.ownership_kind;
}

static inline uint16_t writer_get_ownership_strength(mvbs_writer_t *w)
{
	return w->qos.ownership_strength.value;
}

static inline uint8_t writer_get_hb_max_samples(mvbs_writer_t *w)
{
	if (w == NULL) {
		return 0;
	}

	return w->hb_policy.heartbeats_per_max_samples;
}

static inline const struct heartbeat_policy *writer_get_hb_policy(mvbs_writer_t *w)
{
	if (w == NULL) {
		return NULL;
	}

	return &w->hb_policy;
}

static inline uint16_t writer_get_liveliness_kind(mvbs_writer_t *w)
{
	return w->qos.liveliness_kind;
}

static inline uint16_t writer_get_durability_kind(mvbs_writer_t *w)
{
	return w->qos.durability_kind;
}

static inline const char *writer_get_crc16(mvbs_writer_t *w)
{
	if (!w->crc16_enabled)
		return "";

	return w->type->crc16;
}

static inline bool writer_is_stateful(mvbs_writer_t *w)
{
	return writer_get_reliability_kind(w) == (uint16_t)RELIABLE;
}

static inline void writer_serialize_mode_disable_plain(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->plain_type = false;
}

static inline void writer_serialize_mode_reset(mvbs_writer_t *w)
{
	/* FIXME: Set the initial plain_type from the type_plugin */
	writer_get_rt_data(w)->plain_type = !!w->type->layout_consistent();
}

static inline bool writer_serialize_mode_is_plain(mvbs_writer_t *w)
{
	return writer_get_rt_data(w)->plain_type;
}

static inline bool writer_data_serialize(mvbs_writer_t *w, void *data,
					 struct serialized_payload *payload)
{
	if (writer_serialize_mode_is_plain(w)) {
		uint16_t data_size = w->type->raw_size;
		uint8_t	 zero_options[2];

		/*
		 * For this case that memory layout is same with OMG definition,
		 * plain mode flag isn't necessary.
		 */
		zero_options[0] = 0;	/* plain mode flag */
		zero_options[1] = ALIGN_UP_4(data_size) - data_size;

		mvbs_memcpy((uint8_t *)payload->data, SCHEME_CDR_LE,
			    sizeof(SCHEME_CDR_LE));

		mvbs_memcpy((uint8_t *)payload->data + 2, zero_options, 2);

		mvbs_memcpy((uint8_t *)payload->data + 4, data, data_size);

		payload->recv_size = ALIGN_UP_4(data_size) + 4;

		return true;
	} else {
		return w->type->serialize(data, payload);
	}
}

static inline uint8_t writer_get_configure(mvbs_writer_t *w)
{
	struct participant *ptcp;

	ptcp = writer_get_ptcp(w);

	return ptcp_get_config(ptcp, ptcp->attr->reader_num + w->entity_id - 1);
}

static inline void writer_set_configure(mvbs_writer_t *w, uint8_t cfg)
{
	struct participant *ptcp;

	ptcp = writer_get_ptcp(w);

	ptcp_set_config(ptcp, ptcp->attr->reader_num + w->entity_id - 1, cfg);
}

static inline struct rtps_sn writer_get_next_send_sn(mvbs_writer_t *w)
{
	int64_t value = 0;

	if (w == NULL) {
		return RTPS_SN_UNKNOWN;
	}

	value = rtps_sn_to_int64(&writer_get_rt_data(w)->last_used_sn);
	value++;

	return RTPS_SEQUENCE_NUMBER(value);
}


bool writer_match_ep_info(mvbs_writer_t *w, const endpoint_info_t *info);

bool writer_del_cache(mvbs_writer_t *w, struct rtps_sn seq_num);

bool writer_send_data_to(mvbs_writer_t *w, struct writer_cache_change *send,
			 struct reader_proxy *proxy);

void writer_send_history(mvbs_writer_t *w, struct reader_proxy *rproxy);

int32_t writer_send_data(mvbs_writer_t *w, struct writer_cache_change *wcc_send);

struct writer_cache_change *writer_submit_change(mvbs_writer_t *w,
						 instance_id id,
						 const uint8_t *change,
						 uint16_t size);

const struct writer_cache_change *writer_new_change(mvbs_writer_t *w,
						    instance_id id,
						    const uint8_t *change,
						    uint16_t size);

struct reader_proxy *writer_get_proxy(mvbs_writer_t *w,
				 const struct participant_proxy *ptcp_proxy,
				 struct rtps_entity_id reader_eid);

bool writer_add_proxy(mvbs_writer_t *w, struct reader_proxy *proxy);
bool writer_remove_proxy(mvbs_writer_t *w,
			 const struct participant_proxy *ptcp_proxy,
			 struct rtps_entity_id id);

void writer_purge_proxy(mvbs_writer_t *w, struct reader_proxy *proxy);

void writer_remove_proxies_with_ptcp(mvbs_writer_t *w,
				    struct participant_proxy *ptcp_proxy);

void writer_on_new_acknack(mvbs_writer_t *w,
			   const struct submessage_acknack *msg,
			   const struct participant_proxy  *ptcp_proxy);

void writer_assert_liveliness(mvbs_writer_t *w);

bool writer_mark_proxy_onmatch(mvbs_writer_t *r, struct reader_proxy *wproxy, bool match);

int32_t writer_init(mvbs_writer_t *w);
void writer_deinit(mvbs_writer_t *w);

#if defined(MVBS_WRITER_STATE_RECORD)
static inline struct writer_rt_data *writer_get_statistics(mvbs_writer_t *w)
{
	return writer_get_rt_data(w);
}

static inline uint32_t writer_get_remote_ptcp_map(mvbs_writer_t *w)
{
	if (w == NULL) {
		return 0U;
	}

	return writer_get_statistics(w)->remote_ptcp_map;
}

static inline void writer_update_remote_ptcp_map(mvbs_writer_t *w, uint16_t idx,
						 uint8_t match)
{
	if (w == NULL) {
		return;
	}

	if (idx >= sizeof(writer_get_statistics(w)->remote_ptcp_map) * 8) {
		return;
	}

	if (match) {
		writer_get_statistics(w)->remote_ptcp_map |=  (1U << idx);
	} else {
		writer_get_statistics(w)->remote_ptcp_map &= ~(1U << idx);
	}
}

static inline void writer_matched_increase(mvbs_writer_t *w)
{
	writer_get_statistics(w)->total_matched_count++;

	writer_get_statistics(w)->matched_count++;

	writer_get_statistics(w)->matched_count_change++;
}

static inline void writer_matched_decrease(mvbs_writer_t *w)
{
	writer_get_statistics(w)->matched_count--;

	writer_get_statistics(w)->matched_count_change--;
}

static inline uint8_t writer_get_total_matched_count(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->total_matched_count;
}

static inline uint8_t writer_get_matched_count(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->matched_count;
}

static inline int8_t writer_get_matched_count_change(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->matched_count_change;
}

static inline uint16_t writer_get_resend_samples(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->resend_samples;
}

static inline uint16_t writer_resend_samples_increase(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->resend_samples++;
}

static inline void writer_reset_matched_change_count(mvbs_writer_t *w)
{
	writer_get_statistics(w)->matched_count_change = 0;
}

static inline uint8_t writer_get_deadline_missed_count(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->deadline_missed_count;
}

static inline void writer_deadline_missed_count_increase(mvbs_writer_t *w)
{
	writer_get_statistics(w)->deadline_missed_count++;
}

static inline uint16_t writer_get_committed_sample(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->committed_sample;
}

static inline void writer_committed_sample_increase(mvbs_writer_t *w)
{
	writer_get_statistics(w)->committed_sample++;
}

static inline void writer_sample_sent_stats(mvbs_writer_t *w, locator_t *loc,
								int32_t ret)
{
	switch (loc->kind) {
		case LOCATOR_KIND_UDPv4:
			if (ret == 0) {
				writer_get_statistics(w)->udp_sent_cnt++;
			} else {
				writer_get_statistics(w)->udp_sent_fail++;
			}

			break;
	}
}

static inline uint16_t writer_get_udp_sent_cnt(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->udp_sent_cnt;
}

static inline uint16_t writer_get_udp_sent_fail(mvbs_writer_t *w)
{
	return writer_get_statistics(w)->udp_sent_fail;
}

#else

static inline uint32_t writer_get_remote_ptcp_map(mvbs_writer_t *w)
{
	(void)w;

	return 0U;
}

static inline void writer_update_remote_ptcp_map(mvbs_writer_t *w, uint16_t idx,
						 uint8_t match)
{
	(void)w;
	(void)idx;
	(void)match;
}

static inline void writer_matched_increase(mvbs_writer_t *w)
{
	(void)w;
}

static inline void writer_matched_decrease(mvbs_writer_t *w)
{
	(void)w;
}

static inline uint16_t writer_get_total_matched_count(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline uint16_t writer_get_matched_count(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline int16_t writer_get_matched_count_change(mvbs_writer_t *w)
{
	(void)w;
	return 0;
}

static inline void writer_reset_matched_change_count(mvbs_writer_t *w)
{
	(void)w;
}

static inline uint8_t writer_get_deadline_missed_count(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline void writer_deadline_missed_count_increase(mvbs_writer_t *w)
{
	(void)w;
}

static inline uint8_t writer_get_committed_sample(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline void writer_committed_sample_increase(mvbs_writer_t *w)
{
	(void)w;
}

static inline uint16_t writer_get_resend_samples(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline uint16_t writer_resend_samples_increase(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline void writer_sample_sent_stats(mvbs_writer_t *w, locator_t *loc,
								int32_t ret)
{
	(void)w;
	(void)loc;
	(void)ret;
}

static inline uint16_t writer_get_udp_sent_cnt(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

static inline uint16_t writer_get_udp_sent_fail(mvbs_writer_t *w)
{
	(void)w;
	return 0U;
}

#endif

static inline void sedp_update_pub_matched_status(mvbs_writer_t *w, bool match)
{
	if (w == NULL) {
		pr_err(ERR_INVALID, "Invaild parameter.\n");
		return;
	}

	if (match) {
		writer_matched_increase(w);
	} else {
		writer_matched_decrease(w);
	}
}

static inline void sedp_reset_pub_matched_status(mvbs_writer_t *w)
{
	if (w == NULL) {
		pr_err(ERR_INVALID, "Invaild parameter.\n");
		return;
	}

	writer_reset_matched_change_count(w);
}

static inline void writer_on_publication_matched(mvbs_writer_t *w, bool match)
{
	struct writer_matched_status status;

	if (w == NULL) {
		return;
	}

	sedp_update_pub_matched_status(w, match);

	if (w->listener.on_matched != NULL) {
		status.current_count	    = writer_get_matched_count(w);
		status.current_count_change = writer_get_matched_count_change(w);

		w->listener.on_matched(w, &status);
	}

	sedp_reset_pub_matched_status(w);
}

static inline void writer_on_offered_deadline_missed(mvbs_writer_t *w,
			struct writer_deadline_missed_status *status)
{
	if (w == NULL) {
		return;
	}

	if (w->listener.on_deadline_missed == NULL) {
		return;
	}

	w->listener.on_deadline_missed(w, status);
}

static inline void writer_record_entrance_enable(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->record_mode = 1;
}

static inline void writer_record_export_enable(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->record_mode = 2;
}

static inline void writer_record_super_disable_enable(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->record_mode = 3;
}

static inline void writer_record_disable(mvbs_writer_t *w)
{
	writer_get_rt_data(w)->record_mode = 0;
}

static inline void writer_record_set(mvbs_writer_t *w, const uint8_t mode)
{
	writer_get_rt_data(w)->record_mode = mode & 0x3;
}

static inline bool writer_record_is_entrance(mvbs_writer_t *w)
{
	if (writer_get_rt_data(w)->record_mode > w->recorder_cfg) {
		return writer_get_rt_data(w)->record_mode == 1;
	} else {
		return w->recorder_cfg == 1;
	}
}

static inline bool writer_record_is_export(mvbs_writer_t *w)
{
	if (writer_get_rt_data(w)->record_mode > w->recorder_cfg) {
		return writer_get_rt_data(w)->record_mode == 2;
	} else {
		return w->recorder_cfg == 2;
	}
}

#endif
#endif
