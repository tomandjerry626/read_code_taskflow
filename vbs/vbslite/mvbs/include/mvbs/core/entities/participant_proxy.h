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

#ifndef MVBS_CORE_ENTITIES_PARTICIPANT_PROXY_H
#define MVBS_CORE_ENTITIES_PARTICIPANT_PROXY_H

struct participant_proxy;

const struct rtps_guid *ptcp_proxy_get_guid(const struct participant_proxy *ptcp_proxy);

#ifdef __MVBS_CORE_SOURCE__

#include <mvbs/core/types.h>
#include <mvbs/core/discovery/buildin_proxy.h>
#include <mvbs/core/transport/locator.h>
#include <mvbs/rtps/time.h>
#include <mvbs/rtps/message.h>
#include <mvbs/security/authtoken.h>
#include <mvbs/utils/mem_pool.h>

struct participant;

#define MAX_PCTP_NAME_LEN			64U
#define PTCP_PROXY_INITIAL_SN			1U

struct participant_proxy {
	char ptcp_name[MAX_PCTP_NAME_LEN];	/* participant name */

	struct participant	*ptcp;		/* used for remote participant */

	struct rtps_version	proto_ver;	/* TBD */

	struct rtps_vendor_id	vendor_id;	/* TBD */

	struct rtps_guid	guid;		/* prefix */

	uint32_t		sn;

	uint32_t		vbs_version;

	uint32_t		avail_builtin_eps;

	uint16_t		has_endpoints:1;
	uint16_t		preferred:1;
	uint16_t		expects_inline_qos:1;	/* Not used now */
	uint16_t		is_local:1;		/* 1: It's a local ptcp */

#define PTCP_TYPE_SIMPLE	0U
#define PTCP_TYPE_DSERVER	1U
#define PTCP_TYPE_DCLIENT	2U
	uint16_t		ptcp_proxy_type:2; /* 0: SIMPLE , 1: Dserver, 2: Dclient */

	uint16_t		pub_reader_edp_completed:1; /* PubEdpReader received all edp */
	uint16_t		sub_reader_edp_completed:1; /* SubEdpReader received all edp */
	uint16_t		pub_writer_edp_completed:1; /* PubEdpWriter send all edp */
	uint16_t		sub_writer_edp_completed:1; /* SubEdpWriter send all edp */

	uint8_t			dfl_uc_selector;
	timer_desc_t		liveliness_td;

	mvbs_duration_t		lease_duration;

	uint64_t		session_id;

	struct buildin_proxies	sddp_proxies;

	uint32_t		security_mask;
	uint32_t		security_plugin_mask;

	struct authtoken_info	authtoken;

	/* For redundant links:
	 *     +------ master link ------+
	 * A --+                         +---- B
	 *     +------ bakup  link ------+
	 *
	 * Multiple redundant links have a same multicast locator, and each
	 * link has a individual unicast locator.
	 */
	locator_t		meta_mc_loc;	/* buildin ep multicast */
	locator_t		dfl_mc_loc;	/* user    ep multicast */
};

typedef struct participant_proxy	participant_proxy_t;

/*   +=================+
 *   |                 |
 *   |   participant   |
 *   |                 |
 *   |     proxy       |
 *   |                 |     Redundant links means multiple locators
 *   +-----------------+
 *   | meta_uc_loc[0]  |     <---    ptcp_proxy_get_meta_uc_loc(proxy)
 *   | dfl_uc_loc[0]   |     <---    ptcp_proxy_get_user_uc_loc(proxy)
 *   +-----------------+
 *   | meta_uc_loc[1]  |     --->    buildin ep unicast location bakup 1
 *   | dfl_uc_loc[1]   |     --->    user    ep unicast location bakup 1
 *   +-----------------+
 *   | meta_uc_loc[2]  |     --->    buildin ep unicast location bakup ...
 *   | dfl_uc_loc[2]   |     --->    user    ep unicast location bakup ...
 *   +=================+
 */

static inline locator_t *ptcp_proxy_get_meta_uc_loc(const participant_proxy_t *proxy)
{
	return (locator_t *)(proxy + 1);
}

static inline locator_t *ptcp_proxy_get_user_uc_loc(const participant_proxy_t *proxy)
{
	return (locator_t *)(proxy + 1) + 1;
}

static inline locator_t *ptcp_proxy_get_next_uc_loc(locator_t *loc)
{
	return loc + 2;
}

static inline void ptcp_proxy_set_uc_locs_invalid(participant_proxy_t *proxy,
						  uint8_t max_loc_cnt)
{
	locator_t		*meta_uc_loc;
	locator_t		*user_uc_loc;

	meta_uc_loc = ptcp_proxy_get_meta_uc_loc(proxy);
	user_uc_loc = ptcp_proxy_get_user_uc_loc(proxy);

	for (uint8_t i = 0; i < max_loc_cnt; i++) {
		locator_set_invalid(meta_uc_loc);
		locator_set_invalid(user_uc_loc);

		meta_uc_loc = ptcp_proxy_get_next_uc_loc(meta_uc_loc);
		user_uc_loc = ptcp_proxy_get_next_uc_loc(user_uc_loc);
	}
}

static inline locator_t *ptcp_proxy_get_meta_mc_loc(participant_proxy_t *proxy)
{
	return &proxy->meta_mc_loc;
}

static inline locator_t *ptcp_proxy_get_user_mc_loc(participant_proxy_t *proxy)
{
	return &proxy->dfl_mc_loc;
}

static inline const char *ptcp_proxy_get_name(const participant_proxy_t *proxy)
{
	return (proxy == NULL)?"NULL":proxy->ptcp_name;
}

static inline uint32_t ptcp_proxy_get_sn(const participant_proxy_t *proxy)
{
	return proxy->sn;
}

static inline void ptcp_proxy_set_sn(participant_proxy_t *proxy, uint32_t sn)
{
	proxy->sn = sn;
}

static inline uint32_t ptcp_proxy_get_session_id_hi(const participant_proxy_t *proxy)
{
	return (proxy->session_id >> 32) & 0xFFFFFFFF;
}

static inline uint32_t ptcp_proxy_get_session_id_lo(const participant_proxy_t *proxy)
{
	return (proxy->session_id) & 0xFFFFFFFF;
}

static inline uint16_t ptcp_proxy_get_index(const participant_proxy_t *proxy)
{
	return mp_get_blk_data_idx((void *)proxy);
}

static inline bool ptcp_proxy_has_pub_writer(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_PUBLICATION_ANNOUNCER);
}

static inline bool ptcp_proxy_has_pdp_reader(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_PARTICIPANT_DETECTOR);
}

static inline bool ptcp_proxy_has_pdp_writer(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_PARTICIPANT_ANNOUNCER);
}

static inline bool ptcp_proxy_has_pub_reader(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_PUBLICATION_DETECTOR);
}

static inline bool ptcp_proxy_has_sub_writer(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_SUBSCRIPTION_ANNOUNCER);
}

static inline bool ptcp_proxy_has_sub_reader(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_SUBSCRIPTION_DETECTOR);
}

static inline bool ptcp_proxy_has_wlp_reader(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & BIE_PARTICIPANT_MESSAGE_DATA_READER);
}

static inline bool ptcp_proxy_has_wlp_writer(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & BIE_PARTICIPANT_MESSAGE_DATA_WRITER);
}

static inline bool ptcp_proxy_has_diag_request_reader(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_DIAG_REQUEST_READER);
}

static inline bool ptcp_proxy_has_diag_request_writer(const participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_DIAG_REQUEST_WRITER);
}

static inline bool ptcp_proxy_has_diag_reply_reader(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_DIAG_REPLY_READER);
}

static inline bool ptcp_proxy_has_diag_reply_writer(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return !!(proxy->avail_builtin_eps & DISC_BIE_DIAG_REPLY_WRITER);
}

static inline uint16_t ptcp_proxy_get_type(const struct participant_proxy *ptcp_proxy)
{
	return (uint16_t)ptcp_proxy->ptcp_proxy_type;
}

static inline void ptcp_proxy_type_set_dserver(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return;
	}

	proxy->ptcp_proxy_type = PTCP_TYPE_DSERVER; /* Dserver */
}

static inline bool ptcp_proxy_is_dserver(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return (proxy->ptcp_proxy_type == PTCP_TYPE_DSERVER);
}

static inline void ptcp_proxy_type_set_dclient(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return;
	}

	proxy->ptcp_proxy_type = PTCP_TYPE_DCLIENT; /* Dclient */
}

static inline bool ptcp_proxy_is_dclient(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return (proxy->ptcp_proxy_type == PTCP_TYPE_DCLIENT);
}

static inline bool ptcp_proxy_is_simple(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	return (proxy->ptcp_proxy_type == PTCP_TYPE_SIMPLE);
}

static inline bool ptcp_proxy_is_vbslite(participant_proxy_t *proxy)
{
	if (proxy == NULL) {
		return false;
	}

	if (proxy->vendor_id.id[0] == 0x0F && proxy->vendor_id.id[1] == 0x02) {
		return true;
	} else {
		return false;
	}
}

static inline bool ptcp_proxy_is_local(const participant_proxy_t *proxy)
{
	return (proxy->is_local == 1U);
}

static inline bool ptcp_proxy_is_remote(participant_proxy_t *proxy)
{
	return (proxy->is_local == 0U);
}

bool ptcp_proxy_update_default_uc_seclotor(participant_proxy_t *proxy,
					   struct participant *ptcp);

static inline bool ptcp_proxy_dup_locators(participant_proxy_t *src,
					   participant_proxy_t *dst,
					   uint8_t links_cnt)
{
	dst->meta_mc_loc = src->meta_mc_loc;
	dst->dfl_mc_loc	 = src->dfl_mc_loc;

	locator_t	*loc_meta_src;
	locator_t	*loc_user_src;

	locator_t	*loc_meta_dst;
	locator_t	*loc_user_dst;

	loc_meta_dst = ptcp_proxy_get_meta_uc_loc(dst);
	loc_meta_src = ptcp_proxy_get_meta_uc_loc(src);

	loc_user_dst = ptcp_proxy_get_user_uc_loc(dst);
	loc_user_src = ptcp_proxy_get_user_uc_loc(src);

	*loc_meta_dst = *loc_meta_src;
	*loc_user_dst = *loc_user_src;

	for (uint8_t i = 1; i < links_cnt; i++) {
		loc_meta_dst = ptcp_proxy_get_next_uc_loc(loc_meta_dst);
		loc_meta_src = ptcp_proxy_get_next_uc_loc(loc_meta_src);
		loc_user_dst = ptcp_proxy_get_next_uc_loc(loc_user_dst);
		loc_user_src = ptcp_proxy_get_next_uc_loc(loc_user_src);

		*loc_meta_dst = *loc_meta_src;
		*loc_user_dst = *loc_user_src;
	}

	return true;
}

void ptcp_proxy_init(participant_proxy_t *ptcp_proxy);

#endif
#endif
