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

#ifndef MVBS_CORE_HISTORY_WRITER_CACHE_H
#define MVBS_CORE_HISTORY_WRITER_CACHE_H

#ifdef __MVBS_CORE_SOURCE__
#include <mvbs/core/entities/writer.h>
#include <mvbs/core/entities/reader_proxy.h>
#include <mvbs/core/history/history_cache.h>

/*
 * writer_cache_change wraps a cache_change and the delivery status that the
 * writer keeps in its history cache.
 *
 * The bit‑set ‘readers’ tracks the state for each remote reader proxy:
 *
 *     bit == 1  the change has been sent to that reader but is still awaiting
 *               an ACK (i.e. it may need to be retransmitted);
 *
 *     bit == 0  the change has already been acknowledged by that reader and
 *               can be considered delivered.
 */
struct writer_cache_change {
	struct cache_change		cc;		/* common part */

	/*
	 * only for reliable writer:
	 * 1: This sample haven't been acked.
	 * 0: This sample have been acked.
	 */
	uint32_t			ack_status;

	TransferStatus			send_status;	/* Tx status */
	uint16_t			real_size;	/* real data length */
};

#define to_writer_cache_change(cache)				\
	container_of(cache, struct writer_cache_change, cc)

#define SINGLE_WRITER_MAX_REMOTE_READERS	32U

static inline bool writer_cache_mark_unacked(struct writer_cache_change *wcc,
					     struct reader_proxy *rproxy)
{
	uint16_t index = 0U;

	if (wcc == NULL || rproxy == NULL) {
		return false;
	}

	if (!reader_proxy_is_reliable(rproxy)) {
		return false;
	}

	index = reader_proxy_get_index(rproxy);

	if (index >= SINGLE_WRITER_MAX_REMOTE_READERS) {
		return false;
	}

	wcc->ack_status |= (1U << index);

	return true;
}

static inline bool writer_cache_mark_acked(struct writer_cache_change *wcc,
					   struct reader_proxy *rproxy)
{
	uint16_t index = 0U;

	if (wcc == NULL || rproxy == NULL) {
		return false;
	}

	index = reader_proxy_get_index(rproxy);

	if (index >= SINGLE_WRITER_MAX_REMOTE_READERS) {
		return false;
	}

	wcc->ack_status &= ~(1U << index);

	return true;
}

static inline void *writer_cache_get_cc_payload(struct writer_cache_change *cc)
{
	return (void *)(cc + 1);
}

static inline int32_t cache_change_update_trans_status(struct writer_cache_change *wcc,
					 uint16_t status)
{
	if (!transferstatus_is_valid(status)) {
		return -ERR_INVALID;
	}

	wcc->send_status = status;

	return 0;
}

static inline bool writer_cache_is_full(mvbs_writer_t *w)
{
	return hc_is_full(writer_get_history_cache(w));
}

static inline struct rtps_sn writer_cache_get_min_sn(mvbs_writer_t *w)
{
	return hc_get_min_seq(writer_get_history_cache(w));
}

static inline struct rtps_sn writer_cache_get_max_sn(mvbs_writer_t *w)
{
	return hc_get_max_seq(writer_get_history_cache(w));
}

static inline struct rtps_sn writer_cache_get_next_sn(mvbs_writer_t *w,
						     struct rtps_sn sn)
{
	return hc_get_next_seq(writer_get_history_cache(w), sn);
}

static inline struct writer_cache_change *writer_cache_alloc_cc(mvbs_writer_t *w)
{
	struct writer_cache_change *wcc = NULL;

	wcc = (struct writer_cache_change *)mem_pool_alloc(writer_get_cc_pool(w));

	return wcc;
}

static inline void writer_cache_free_cc(struct writer_cache_change *wcc)
{
	mem_pool_free((void *)wcc);
}

struct writer_cache_change *writer_cache_get_oldest_cc(mvbs_writer_t *w);

struct writer_cache_change *writer_cache_get_cc(mvbs_writer_t *w,
						struct rtps_sn sn);

void writer_cache_add_cc(mvbs_writer_t *w, struct writer_cache_change *wcc);

void writer_cache_del_oldest_cc(mvbs_writer_t *w);

void writer_cache_clean(mvbs_writer_t *w);

void writer_cache_clean_all_acked(mvbs_writer_t *w);

void writer_cache_clean_one_or_none_acked(mvbs_writer_t *w);

int32_t writer_cache_init(mvbs_writer_t *w);

uint16_t writer_cache_deinit(mvbs_writer_t *w);

/* Not uesd */
void writer_cache_del_cc_upto(mvbs_writer_t *w, struct rtps_sn seq_num);

#endif
#endif /* !MVBS_CORE_WRITER_CACHE_H */
