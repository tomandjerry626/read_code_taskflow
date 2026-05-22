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

#ifndef MVBS_CORE_ENTITIES_READER_PROXY_H
#define MVBS_CORE_ENTITIES_READER_PROXY_H

#ifdef __MVBS_CORE_SOURCE__

#include <mvbs/utils/mem_pool.h>
#include <mvbs/utils/bitmap.h>
#include <mvbs/rtps/guid.h>
#include <mvbs/rtps/sequence_number.h>
#include <mvbs/core/entities/participant_proxy.h>
#include <mvbs/core/entities/writer.h>
#include <mvbs/core/qos/qos.h>

struct reader_proxy {
	/*
	 * meta is very IMPORTANT info for writer_proxy allocation and release.
	 * It could point two kinds of object:
	 * 1) when this writer_proxy is free, meta point next free writer_proxy.
	 * 2) otherwise, meta point the owner reader of writer_proxy.
	 */
	void				*meta;

	struct participant_proxy	*ptcp_proxy;

	struct rtps_entity_id		eid;

	/* min sequence_number of UNACKED changes. */
	struct rtps_sn			changes_lowmark;

	int32_t				acknack_count;

	uint8_t				durability_kind;

	struct {
		uint8_t use_multicast:1;
		uint8_t suppress_unicast:1;
		uint8_t unknown_eid:1;	/* Not used now */
		uint8_t reliable:1;
	} flags;
};

typedef struct reader_proxy		reader_proxy_t;

static inline struct reader_proxy *
writer_get_next_avail_proxy(mvbs_writer_t *w, struct reader_proxy *proxy)
{
	if (proxy != NULL) {
		proxy++;
	} else {
		proxy = w->proxy_pool;
	}

	while (proxy < (w->proxy_pool + w->max_matched_readers)) {
		if (proxy->meta == (void *)w) {
			return proxy;
		}

		proxy++;
	}

	return NULL;
}

#define writer_foreach_proxy(writer, proxy)				\
	for (void *p___ = writer_get_next_avail_proxy(writer, NULL);	\
	    (p___ != NULL) && (proxy = p___);				\
	     p___ = writer_get_next_avail_proxy(writer, proxy))

static inline void reader_proxy_get_guid(struct reader_proxy *rproxy,
					 struct rtps_guid *id)
{
	if (rproxy->ptcp_proxy != NULL) {
		id->prefix	= rproxy->ptcp_proxy->guid.prefix;
		id->eid		= rproxy->eid;
	} else {
		*id		= GUID_UNKNOWN;
	}
}

static inline struct rtps_guid_prefix *reader_proxy_get_prefix(struct reader_proxy *rproxy)
{
	return &rproxy->ptcp_proxy->guid.prefix;
}

static inline struct rtps_entity_id *reader_proxy_get_eid(struct reader_proxy *rproxy)
{
	return &rproxy->eid;
}

static inline bool reader_proxy_is_reliable(struct reader_proxy *rproxy)
{
	return (rproxy->flags.reliable == 1U);
}

struct reader_proxy *reader_proxy_alloc(mvbs_writer_t *w);
void reader_proxy_free(struct reader_proxy *rproxy);

static inline mvbs_writer_t *reader_proxy_get_writer(struct reader_proxy *rproxy)
{
	return (mvbs_writer_t *)rproxy->meta;
}

static inline uint16_t reader_proxy_get_index(struct reader_proxy *rproxy)
{
	return rproxy - reader_proxy_get_writer(rproxy)->proxy_pool;
}

static inline struct participant_proxy *reader_proxy_get_ptcp_proxy(struct reader_proxy *rproxy)
{
	struct participant_proxy	*ptcp_proxy;
	struct participant		*ptcp;
	mvbs_writer_t			*w;
	struct rtps_guid_prefix		*prefix;

	w = reader_proxy_get_writer(rproxy);

	prefix = reader_proxy_get_prefix(rproxy);

	ptcp = writer_get_ptcp(w);

	ptcp_proxy = ptcp_get_proxy_with_guid_prefix(ptcp, prefix);

	return ptcp_proxy;
}

void reader_proxy_init(struct reader_proxy *rproxy,
		       struct participant_proxy *ptcp_proxy,
		       const struct rtps_entity_id eid,
		       bool reliable,
		       uint8_t durability_kind);

void reader_proxy_mark_all_cc_acked(struct reader_proxy *rproxy);

void reader_proxy_acked_changes_set(struct reader_proxy *rproxy,
				    const struct rtps_sn *base);

void reader_proxy_update_lowmark(struct reader_proxy *rproxy,
				   const struct rtps_sn *seq_num);

static inline void reader_proxy_destroy(struct reader_proxy *rproxy)
{
	mvbs_writer_t	*w = NULL;

	if (rproxy == NULL) {
		return;
	}

	w = reader_proxy_get_writer(rproxy);

	/* Call user's listener match callback */
	writer_on_publication_matched(w, false);

	writer_mark_proxy_onmatch(w, rproxy, false);

	/*
	 * after the user's unmatch callback completes, remove cache
	 * change related to reader_proxy from the writer history
	 */
	writer_purge_proxy(w, rproxy);

	/* Release reader_proxy object to the memory pool */
	reader_proxy_free(rproxy);

	pr_verb("Reader proxy offline: %s: " ENTITY_ID_FMT,
				ptcp_proxy_get_name(rproxy->ptcp_proxy),
				ENTITY_ID_PARTS(rproxy->eid));
}

#endif
#endif
