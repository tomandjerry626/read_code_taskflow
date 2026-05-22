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

#ifndef MVBS_CORE_ENTITIES_READER_H
#define MVBS_CORE_ENTITIES_READER_H

#include <mvbs/base_type.h>
#include <mvbs/core/types.h>
#include <mvbs/rtps/locator.h>
#include <mvbs/rtps/sequence_number.h>

struct participant_proxy;
struct reader;

typedef const struct reader		mvbs_reader_t;

struct reader_matched_status {
	/* The num of current remote matched writers. */
	uint16_t current_count;

	/* The change of current_count since last listener is called. */
	int16_t current_count_change;
};

struct reader_deadline_missed_status {
	/*
	 * Missed deadlines accumulate, that is, each deadline period the
	 * total_count will be incremented by 1
	 */
	uint8_t total_count;
};

const char *reader_get_topicname(mvbs_reader_t *r);
const char *reader_get_typename(mvbs_reader_t *r);

struct sample_info {
	struct mvbs_entity_info		info_src;
	struct mvbs_e2e_info		info_e2e;
	struct rtps_sn			sn_info;
	int32_t				locator_kind;
};

int32_t reader_get_instance_sample(mvbs_reader_t *r, instance_id id,
				uint8_t *buffer, uint16_t dest_size,
				struct sample_info *info, bool take);

int32_t reader_get_sample(mvbs_reader_t *r, uint8_t *buffer, uint16_t dest_size,
					struct sample_info *info, bool take);

int32_t reader_get_status(mvbs_reader_t *r, struct mvbs_endpoint_stat *stats);
size_t reader_get_onlinepeers(mvbs_reader_t *r, struct mvbs_entity_info *peer,
								    size_t n);

void reader_set_private(mvbs_reader_t *r, void *priv_data);
void *reader_get_private(mvbs_reader_t *r);

#ifdef __MVBS_CORE_SOURCE__
#include <mvbs/core/entities/ep_attr.h>
#include <mvbs/core/entities/participant.h>
#include <mvbs/core/history/history_cache.h>
#include <mvbs/core/qos/qos.h>
#include <mvbs/utils/mem_pool.h>

#define MVBS_READER_STATE_RECORD

struct e2e_header;
struct reader_data;
struct writer_proxy;
struct reader_cache_change;

struct reader_listener {
	/*
	 * This method to be called when the subscriber is matched with a new Writer (or unmatched);
	 */
	void (*on_matched)(mvbs_reader_t *r, const struct reader_matched_status *status);

	/*
	 * This method will be implemented by the user containing the actions to be
	 * performed when new Data Messages are received.
	 */
	void (*on_data)(mvbs_reader_t *r, instance_id id);

	/*
	 * This method will be called on when this topic data received in
	 * interrupt.
	 */
	void (*on_irq)(mvbs_reader_t *r, void *data);

	/*
	 * Method called when abnormal information is reproted in e2e.
	 */
	void (*on_e2e_exception)(mvbs_reader_t *r, uint16_t counter, uint32_t e2e_status);

	/*
	 * Method to be called when a topic misses the deadline period
	 */
	void (*on_deadline_missed)(mvbs_reader_t *r,
				   struct reader_deadline_missed_status *status);
#if 0
	/*
	 * Method called an incompatible QoS was requested.
	 */
	void (*on_requested_incompatible_qos)(mvbs_reader_t *r, void *param);

	/*
	 * Method called when a sample was rejected.
	 */
	void (*on_sample_rejected)(mvbs_reader_t *r, void *param);

	/*
	 * Method called when a sample was lost.
	 */
	void (*on_sample_lost)(mvbs_reader_t *r, void *param);

	/*
	 * Method called when the liveliness status associated to a subscriber changes
	 */
	void (*on_liveliness_changed)(mvbs_reader_t *r, void *param);
#endif
};

struct reader_rt_data {
	void					*priv_data;

	struct history_cache			history;

	struct writer_proxy			*owner;

	struct writer_proxy			*proxy_free_list; /* point to free */

	uint16_t				proxy_active_cnt;

	timer_desc_t				lifespan_td;
	timer_desc_t				deadline_td;
	timer_desc_t				liveliness_td;

	uint8_t					liveliness_status:2;
	uint8_t					auto_liveliness_status:2;
	uint8_t					record_mode:2;
	uint8_t					plain_type:1;

#if defined(MVBS_READER_STATE_RECORD)
	uint32_t				remote_ptcp_map;

	uint8_t					total_matched_count;

	uint8_t					matched_count;
	int8_t					matched_count_change;

	uint8_t					deadline_missed_count;

	/* reject number, cache_change arrive (Qos nomatch, deser fail) */
	uint8_t					rejected_sample;
	uint8_t					liveliness_timeout_count;

	uint16_t				committed_sample;
	uint16_t				received_sample;

	/* Undelivered count, cache_change not arrive (Gap, HeartBeat, no mem) */
	uint16_t				lost_sample;
#endif
};

struct reader {
	const char				*key;
	const char				*topic_name;

	const struct type_plugin		*type;

	struct participant			*ptcp;

	struct reader_listener			listener;

	struct mvbs_qos_cfg			qos;

	/* For endpoint dynamic discovery */
	uint16_t				entity_id;

	/* For endpoint static discovery */
	int16_t					user_defined_id;

	uint16_t				period_ms;

	uint16_t				cc_payload_size;

	uint8_t					*proxy_pool;
	uint8_t					max_matched_writers;	// size for proxy pool
	uint8_t					proxy_blk_size;

	uint16_t				locator_selector:2;
	uint16_t				backup_enabled:1;
	uint16_t				crc16_enabled:1;
	uint16_t				recorder_cfg:2;
	uint16_t				agent_flag:1;

	struct reader_rt_data			*data;
};

static inline struct reader_rt_data *reader_get_rt_data(mvbs_reader_t *r)
{
	return r->data;
}

static inline mvbs_reader_t *ptcp_get_reader_by_index(const struct participant *ptcp,
						      uint16_t index)
{
	if (ptcp == NULL) {
		return NULL;
	}

	if (index >= ptcp->attr->reader_num) {
		return NULL;
	}

	return ptcp->attr->readers + index;
}

#define ptcp_foreach_reader(ptcp, r)					\
	for (uint16_t ri_ = 0;						\
	    (r = ptcp_get_reader_by_index(ptcp, ri_));			\
	    ri_++)

static inline struct participant *reader_get_ptcp(mvbs_reader_t *r)
{
	return r->ptcp;
}

static inline struct history_cache *reader_get_history_cache(mvbs_reader_t *r)
{
	return &reader_get_rt_data(r)->history;
}

static inline struct mem_pool *reader_get_cc_pool(mvbs_reader_t *r)
{
	if (r == NULL) {
		return NULL;
	}

	return &reader_get_rt_data(r)->history.cache_change;
}

static inline int32_t reader_topicname_equal(mvbs_reader_t *r,
					     const char *topicname)
{
	return mvbs_strcmp(r->topic_name, topicname) == 0;
}

static inline bool reader_typename_equal(mvbs_reader_t *r,
					 const char *type_name)
{
	return mvbs_strcmp(r->type->name, type_name) == 0;
}

static inline bool reader_key_equal(mvbs_reader_t *r, const char *key)
{
	return mvbs_strcmp(r->key, key) == 0;
}

static inline bool reader_has_key(mvbs_reader_t *r)
{
	(void)r;

	return false;
}

static inline uint8_t reader_get_entity_kind(mvbs_reader_t *r)
{
	(void)r;

	return USER_DEFINED_READER_WITHOUT_KEY;
}

static inline struct rtps_entity_id reader_get_eid(mvbs_reader_t *r)
{
	struct rtps_entity_id eid;

	eid.entity_kind   = reader_get_entity_kind(r);

	rtps_entity_id_set_key(&eid, r->entity_id);

	return eid;
}

static inline bool reader_eid_equal(mvbs_reader_t *r,
				    const struct rtps_entity_id *id)
{
	struct rtps_entity_id eid;

	eid = reader_get_eid(r);

	return rtps_entity_id_equal(&eid, id);
}

static inline bool reader_e2e_enabled(mvbs_reader_t *r)
{
	return !!r->qos.e2e.e2e_protection;
}

static inline uint16_t reader_get_e2e_max_delta_counter(mvbs_reader_t *r)
{
	return r->qos.e2e.e2e_p04_max_delta_counter;
}

static inline bool reader_is_periodic(mvbs_reader_t *r)
{
	return r->period_ms != 0;
}

static inline bool reader_has_no_online_proxies(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->proxy_active_cnt == 0;
}

static inline bool reader_get_online_proxy_count(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->proxy_active_cnt;
}

static inline const mvbs_duration_t *reader_get_deadline_duration(mvbs_reader_t *r)
{
	return &(r->qos.deadline.duration);
}

static inline const mvbs_duration_t *reader_get_lifespan_duration(mvbs_reader_t *r)
{
	return &(r->qos.lifespan.duration);
}

static inline const mvbs_duration_t *reader_get_liveliness_duration(mvbs_reader_t *r)
{
	return &(r->qos.liveliness.lease_duration);
}

static inline bool reader_liveliness_duration_is_infinite(mvbs_reader_t *r)
{
	const mvbs_duration_t *liveliness;

	liveliness = reader_get_liveliness_duration(r);

	return mvbs_duration_is_infinite(liveliness);
}

static inline uint16_t reader_get_reliability_kind(mvbs_reader_t *r)
{
	return r->qos.reliability_kind;
}

static inline uint16_t reader_get_history_kind(mvbs_reader_t *r)
{
	return r->qos.history_kind;
}

static inline uint16_t reader_get_ownership_kind(mvbs_reader_t *r)
{
	return r->qos.ownership_kind;
}

static inline uint16_t reader_get_liveliness_kind(mvbs_reader_t *r)
{
	return r->qos.liveliness_kind;
}

static inline uint16_t reader_get_durability_kind(mvbs_reader_t *r)
{
	return r->qos.durability_kind;
}

static inline bool reader_should_skip_proxy(mvbs_reader_t *r,
					    struct writer_proxy *proxy)
{
	if (reader_get_ownership_kind(r) == SHARED) {
		return false;
	}

	if ((reader_get_ownership_kind(r) == EXCLUSIVE) &&
				(reader_get_rt_data(r)->owner == proxy)) {
		return false;
	}

	return true;
}

static inline const char *reader_get_crc16(mvbs_reader_t *r)
{
	return r->crc16_enabled?r->type->crc16:"";
}

static inline timer_desc_t reader_get_lifespan_td(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->lifespan_td;
}

static inline timer_desc_t reader_get_deadline_td(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->deadline_td;
}

static inline timer_desc_t reader_get_liveliness_td(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->liveliness_td;
}

static inline void reader_set_auto_liveliness_not_alive(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->auto_liveliness_status = (uint8_t)NOT_ALIVE;
}

static inline void reader_set_auto_liveliness_alive(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->auto_liveliness_status = (uint8_t)ALIVING;
}

static inline void reader_set_liveliness_not_alive(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->liveliness_status = (uint8_t)NOT_ALIVE;
}

static inline void reader_set_liveliness_alive(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->liveliness_status = (uint8_t)ALIVING;
}

static inline struct writer_proxy *reader_get_owner_proxy(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->owner;
}

static inline void reader_set_owner_proxy(mvbs_reader_t *r,
					  struct writer_proxy *proxy)
{
	reader_get_rt_data(r)->owner = proxy;
}

static inline void reader_deserialize_mode_disable_plain(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->plain_type = false;
}

static inline void reader_deserialize_mode_reset(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->plain_type = (uint8_t)r->type->layout_consistent();
}

static inline bool reader_deserialize_mode_is_plain(mvbs_reader_t *r)
{
	return reader_get_rt_data(r)->plain_type;
}

static inline bool reader_data_deserialize(mvbs_reader_t *r, void *data,
					   struct serialized_payload *payload)
{
	uint8_t		*enc_kind;
	uint16_t	data_size;

	enc_kind = (uint8_t *)payload->data;

	if (reader_deserialize_mode_is_plain(r) && (enc_kind[1] & 0x1)) {
		data_size = r->type->raw_size;

		mvbs_memcpy((uint8_t *)data, (uint8_t *)payload->data + 4,
								data_size);
		return true;
	} else {
		return r->type->deserialize(data, payload);
	}
}

uint8_t reader_get_configure(mvbs_reader_t *r);
void reader_set_configure(mvbs_reader_t *r, uint8_t cfg);

bool reader_match_ep_info(mvbs_reader_t *r, const endpoint_info_t *info);

int32_t reader_init(mvbs_reader_t *r);
void reader_deinit(mvbs_reader_t *r);

void reader_ownership_update(mvbs_reader_t *r, struct writer_proxy *proxy,
							    bool on_line);

bool reader_add_proxy(mvbs_reader_t *r, struct writer_proxy *new_proxy);
void reader_del_writer(mvbs_reader_t *r, struct rtps_guid *writer_guid);

struct writer_proxy *reader_get_proxy(mvbs_reader_t *r,
				 const struct participant_proxy *ptcp_proxy,
				 struct rtps_entity_id id);

bool reader_remove_proxy(mvbs_reader_t *r,
			 const struct participant_proxy *ptcp_proxy,
			 struct rtps_entity_id id);

void reader_remove_proxies_with_ptcp(mvbs_reader_t *r,
			     struct participant_proxy *ptcp_proxy);

bool reader_on_new_heartbeat(mvbs_reader_t *r,
			     struct submessage_heartbeat *msg,
			     const struct participant_proxy *ptcp_proxy);

bool reader_on_new_gap(mvbs_reader_t *r, struct submessage_gap *msg,
		       const struct participant_proxy *ptcp_proxy);

bool reader_on_new_e2e(const struct submessage_e2e sub_msg,
		       struct e2e_header *header_src);

void reader_on_new_data(mvbs_reader_t *r, struct reader_data *data);

struct reader_cache_change *reader_append_new_change(mvbs_reader_t *r,
				struct reader_data *data, instance_id *inst_id);

int32_t reader_besteffort_rx_indication(mvbs_reader_t *r,
					struct message_header *msg_hdr,
					struct submessage_data *data_hdr);

bool reader_mark_proxy_onmatch(mvbs_reader_t *r, struct writer_proxy *wproxy, bool match);

#if defined(MVBS_READER_STATE_RECORD)
static inline struct reader_rt_data *reader_get_statistics(mvbs_reader_t *r)
{
	return reader_get_rt_data(r);
}

static inline uint32_t reader_get_remote_ptcp_map(mvbs_reader_t *r)
{
	if (r == NULL) {
		return 0U;
	}

	return reader_get_statistics(r)->remote_ptcp_map;
}

static inline void reader_update_remote_ptcp_map(mvbs_reader_t *r, uint16_t idx,
						 uint8_t match)
{
	uint8_t bits;

	if (r == NULL) {
		return;
	}

	bits = (uint8_t)sizeof(reader_get_statistics(r)->remote_ptcp_map) * 8;

	if (idx >= bits) {
		return;
	}

	if (match) {
		reader_get_statistics(r)->remote_ptcp_map |=  (1U << idx);
	} else {
		reader_get_statistics(r)->remote_ptcp_map &= ~(1U << idx);
	}
}

static inline void reader_matched_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->total_matched_count++;

	reader_get_statistics(r)->matched_count++;

	reader_get_statistics(r)->matched_count_change++;
}

static inline void reader_matched_decrease(mvbs_reader_t *r)
{
	reader_get_statistics(r)->matched_count--;

	reader_get_statistics(r)->matched_count_change--;
}

static inline uint8_t reader_get_total_matched_count(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->total_matched_count;
}

static inline uint8_t reader_get_matched_count(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->matched_count;
}

static inline int8_t reader_get_matched_count_change(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->matched_count_change;
}

static inline void reader_reset_matched_change_count(mvbs_reader_t *r)
{
	reader_get_statistics(r)->matched_count_change = 0;
}

static inline uint8_t reader_get_deadline_missed_count(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->deadline_missed_count;
}

static inline void reader_deadline_missed_count_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->deadline_missed_count++;
}

static inline uint16_t reader_get_lost_sample(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->lost_sample;
}

static inline void reader_lost_sample_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->lost_sample++;
}

static inline void reader_liveliness_timeout_count_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->liveliness_timeout_count++;
}

static inline uint8_t reader_get_liveliness_timeout_count(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->liveliness_timeout_count;
}

static inline void reader_lost_sample_add_value(mvbs_reader_t *r, uint8_t value)
{
	reader_get_statistics(r)->lost_sample += value;
}

static inline uint16_t reader_get_committed_sample(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->committed_sample;
}

static inline void reader_committed_sample_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->committed_sample++;
}

static inline uint16_t reader_get_received_sample(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->received_sample;
}

static inline void reader_received_sample_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->received_sample++;
}

static inline uint8_t reader_get_rejected_sample(mvbs_reader_t *r)
{
	return reader_get_statistics(r)->rejected_sample;
}

static inline void reader_rejected_sample_increase(mvbs_reader_t *r)
{
	reader_get_statistics(r)->rejected_sample++;
}

#else
static inline uint32_t reader_get_remote_ptcp_map(const struct reader *r)
{
	(void)r;

	return 0U;
}

static inline void reader_update_remote_ptcp_map(struct reader *r, uint16_t idx,
						 uint8_t match)
{
	(void)r;
	(void)idx;
	(void)match;
}

static inline void reader_matched_increase(mvbs_reader_t *r)
{
	(void)r;
}

static inline void reader_matched_decrease(mvbs_reader_t *r)
{
	(void)r;
}

static inline void reader_liveliness_timeout_count(mvbs_reader_t *r)
{
	(void)r;
}

static inline void reader_liveliness_timeout_count_increase(mvbs_reader_t *r)
{
	(void)r;
}

static inline uint8_t reader_get_total_matched_count(mvbs_reader_t *r)
{
	(void)r;
	return 0U;
}

static inline uint8_t reader_get_matched_count(mvbs_reader_t *r)
{
	(void)r;
	return 0U;
}

static inline int8_t reader_get_matched_count_change(mvbs_reader_t *r)
{
	(void)r;
	return 0;
}

static inline void reader_reset_matched_change_count(mvbs_reader_t *r)
{
	(void)r;
}

static inline uint8_t reader_get_deadline_missed_count(mvbs_reader_t *r)
{
	(void)r;
	return 0U;
}

static inline void reader_deadline_missed_count_increase(mvbs_reader_t *r)
{
	(void)r;
}

static inline uint16_t reader_get_lost_sample(mvbs_reader_t *r)
{
	(void)r;
	return 0U;
}

static inline void reader_lost_sample_increase(mvbs_reader_t *r)
{
	(void)r;
}

static inline void reader_lost_sample_add_value(mvbs_reader_t *r, uint8_t value)
{
	(void)r;
	(void)value;
}

static inline uint16_t reader_get_committed_sample(mvbs_reader_t *r)
{
	(void)r;
	return 0U;
}

static inline void reader_committed_sample_increase(mvbs_reader_t *r)
{
	(void)r;
}

static inline uint8_t reader_get_rejected_sample(mvbs_reader_t *r)
{
	(void)r;
	return 0U;
}

static inline uint16_t reader_get_received_sample(mvbs_reader_t *r)
{
	return r->received_sample;
}

static inline void reader_received_sample_increase(mvbs_reader_t *r)
{
	r->received_sample++;
}

static inline void reader_rejected_sample_increase(mvbs_reader_t *r)
{
	(void)r;
}

#endif

static inline void sedp_update_sub_matched_status(mvbs_reader_t *r, bool match)
{
	if (r == NULL) {
		pr_err(ERR_INVALID, "Invaild parameter.\n");
		return;
	}

	if (match) {
		reader_matched_increase(r);
	} else {
		reader_matched_decrease(r);
	}
}

static inline void sedp_reset_sub_matched_status(mvbs_reader_t *r)
{
	if (r == NULL) {
		pr_err(ERR_INVALID, "Invaild parameter.\n");
		return;
	}

	reader_reset_matched_change_count(r);
}

static inline void reader_on_subscription_matched(mvbs_reader_t *r, bool match)
{
	struct reader_matched_status status;

	if (r == NULL) {
		return;
	}

	sedp_update_sub_matched_status(r, match);

	if (r->listener.on_matched != NULL) {
		status.current_count        = reader_get_matched_count(r);
		status.current_count_change = reader_get_matched_count_change(r);

		r->listener.on_matched(r, &status);
	}

	sedp_reset_sub_matched_status(r);
}

static inline void reader_on_data_available(mvbs_reader_t *r, instance_id id)
{
	if (r == NULL) {
		return;
	}

	if (r->listener.on_data == NULL) {
		return;
	}

	r->listener.on_data(r, id);
}

static inline bool reader_has_rx_indication(mvbs_reader_t *r)
{
	if (r == NULL) {
		return false;
	}

	if (r->listener.on_irq == NULL) {
		return false;
	}

	return true;
}

static inline void reader_on_rx_indication(mvbs_reader_t *r, void *data)
{
	if (r == NULL) {
		return;
	}

	if (r->listener.on_irq == NULL) {
		return;
	}

	r->listener.on_irq(r, data);
}

static inline void reader_on_requested_deadline_missed(mvbs_reader_t *r)
{
	struct reader_deadline_missed_status	deadline_status;

	if (r == NULL) {
		return;
	}

	reader_deadline_missed_count_increase(r);

	if (r->listener.on_deadline_missed == NULL) {
		return;
	}

	deadline_status.total_count = reader_get_deadline_missed_count(r);

	r->listener.on_deadline_missed(r, &deadline_status);
}

static inline void reader_on_e2e_exception(mvbs_reader_t *r,
					int64_t sn, uint32_t e2e_status)
{
	if (r == NULL) {
		return;
	}

	if (r->listener.on_e2e_exception == NULL) {
		return;
	}

	r->listener.on_e2e_exception(r, (uint16_t)sn, e2e_status);
}

static inline void reader_record_entrance_enable(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->record_mode = 1;
}

static inline void reader_record_export_enable(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->record_mode = 2;
}

static inline void reader_record_super_disable_enable(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->record_mode = 3;
}

static inline void reader_record_disable(mvbs_reader_t *r)
{
	reader_get_rt_data(r)->record_mode = 0;
}

static inline void reader_record_set(mvbs_reader_t *r, const uint8_t mode)
{
	reader_get_rt_data(r)->record_mode = mode & 0x3;
}

static inline bool reader_record_has_enabled(mvbs_reader_t *r)
{
	uint8_t max_value;

	if (reader_get_rt_data(r)->record_mode > r->recorder_cfg) {
		max_value = reader_get_rt_data(r)->record_mode;
	} else {
		max_value = r->recorder_cfg;
	}

	return max_value == 1 || max_value == 2;
}

#endif

#endif
