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

#define MVBSLOG_MODULE MVBSLOG_MODULE_AUTHTOKEN

#include <core/core.h>
#include <mvbs/utils/string.h>
#include <mvbs/utils/time.h>
#include <mvbs/adapter/adapter.h>
#include <mvbs/security/authtoken.h>
#include <security/security.h>

#define SECURITY_AUTHTOKEN_DATA_SIZE		(16 + 16)
#define SECURITY_AUTHTOKEN_SIZE			4

#pragma weak mvbs_security_hmac_sha256_generate
uint8_t mvbs_security_hmac_sha256_generate(int8_t key_id,
					   uint8_t *data, size_t data_length,
					   mvbs_security_hmac_sha256_done_t cb,
					   void *arg)
{
	(void)key_id;
	(void)data;
	(void)data_length;

	uint8_t mac[32] = {0};

	cb(0, mac, 32, arg);

	return 0;
}

static void mvbs_security_hmac_sha256_done(uint8_t ret,
					   uint8_t *mac, size_t mac_size,
					   void *arg)
{
	(void)mac_size;

	uint32_t token_size		= 4;
	struct authtoken_info *info	= (struct authtoken_info *)arg;

	if (ret != 0) {
		return;
	}

	if (info->flag == 0) {
		// we send authtoken 1, expect recv authtoken 2
		mvbs_memcpy(&(info->send_authtoken), mac, token_size);
		mvbs_memcpy(&(info->recv_authtoken), mac + token_size, token_size);
	} else if (info->flag == 1) {
		// we send authtoken 2, expect recv authtoken 1
		mvbs_memcpy(&(info->recv_authtoken), mac, token_size);
		mvbs_memcpy(&(info->send_authtoken), mac + token_size, token_size);
	} else {
		// we send authtoken 1, expect recv authtoken 1
		mvbs_memcpy(&(info->send_authtoken), mac, token_size);
		mvbs_memcpy(&(info->recv_authtoken), mac, token_size);
	}

	info->status = MVBS_AUTHTOKEN_STATUS_DONE;
}

void ptcp_proxy_authtoken_generate(struct participant_proxy *ptcp_proxy,
				  struct participant *ptcp)
{
	int8_t key_id					= MVBS_SECURITY_NO_KEY;
	uint8_t ret					= 0;
	int32_t cmp_ret					= 0;
	uint32_t element_size				= sizeof(struct rtps_guid_prefix);
	uint8_t data[SECURITY_AUTHTOKEN_DATA_SIZE]	= {0};
	struct authtoken_info *info			= NULL;
	struct rtps_guid_prefix *src_guid_prefix	= NULL;
	struct rtps_guid_prefix *dst_guid_prefix	= NULL;

	if (ptcp_proxy->authtoken.status == MVBS_AUTHTOKEN_STATUS_GENERATING) {
		return;
	}

	info		= &(ptcp_proxy->authtoken);
	src_guid_prefix	= &(ptcp->guid_prefix);
	dst_guid_prefix	= &(ptcp_proxy->guid.prefix);

	cmp_ret = mvbs_memcmp(src_guid_prefix->id, dst_guid_prefix->id, element_size);

	/* data: always small guid + large guid */

	if (cmp_ret < 0) {
		// src guid < dst guid, we send authtoken 1, expect recv authtoken 2
		mvbs_memcpy(data,      src_guid_prefix, element_size);
		mvbs_memcpy(data + 16, dst_guid_prefix, element_size);
		info->flag = 0;
	} else if (cmp_ret > 0) {
		// dst guid < src guid, we send authtoken 2, expect recv authtoken 1
		mvbs_memcpy(data,      dst_guid_prefix, element_size);
		mvbs_memcpy(data + 16, src_guid_prefix, element_size);
		info->flag = 1;
	} else {
		// dst guid = src guid, we send authtoken 1, expect recv authtoken 1
		mvbs_memcpy(data,      src_guid_prefix, element_size);
		mvbs_memcpy(data + 16, dst_guid_prefix, element_size);
		info->flag = 2;
	}

	ret = mvbs_security_hmac_sha256_generate(key_id, data, SECURITY_AUTHTOKEN_DATA_SIZE,
					mvbs_security_hmac_sha256_done, info);
	if (ret != 0) {
		info->status = MVBS_AUTHTOKEN_STATUS_DEFAULT;
		pr_warn("security module fail to generate authtoken");
		return;
	}

	if (info->status == MVBS_AUTHTOKEN_STATUS_DEFAULT) {
		info->status = MVBS_AUTHTOKEN_STATUS_GENERATING;
		pr_debug("security module start to generate authtoken");
	}
}

bool ptcp_proxy_authtoken_init(struct participant_proxy *ptcp_proxy, struct participant *ptcp)
{
	int32_t ret		= 0;
	int32_t async_wait_sec	= 0;
	int32_t async_wait_ns	= 1 * TIME_NSEC_PER_MSEC;

	if (!ptcp_security_is_enabled(ptcp)) {
		return true;
	}

	ptcp_proxy_authtoken_generate(ptcp_proxy, ptcp);

	/* Increase the number of ptcp_proxy that need to check its authtoken */
	ptcp->proxy_cnt_on_authtoken_request++;

	pr_verb("ptcp [%s] start computing authtoken for ptcp proxy [%s], cnt is %d",
		ptcp_get_name(ptcp), ptcp_proxy_get_name(ptcp_proxy),
		ptcp->proxy_cnt_on_authtoken_request);

	if (ptcp->proxy_cnt_on_authtoken_request > 1) {
		/* The security timer must be start at this case */
		return true;
	}

	/*
	 * If the cnt is 1, that's to say the ptcp_proxy authtoken checking list
	 * is not empty now, the checking timer should be started now.
	 */
	ret = mvbs_timer_start(ptcp, ptcp->security_td, MVBS_TIMER_RELTIME,
						async_wait_sec, async_wait_ns);
	if (ret < 0) {
		pr_err(ret, "Fail to start timer for ptcp [%s] security.",
							ptcp_get_name(ptcp));
		return false;
	}

	pr_verb("security timer start: [%s].", ptcp_get_name(ptcp));

	return true;
}

uint32_t ptcp_proxy_authtoken_get(const struct participant_proxy *ptcp_proxy)
{
	if (ptcp_proxy == NULL) {
		return 0;
	}

	return ptcp_proxy->authtoken.send_authtoken;
}

static bool ptcp_proxy_authtoken_compare(const struct participant_proxy *ptcp_proxy,
								uint32_t authtoken)
{
	bool ret		= true;
	uint32_t exp_authtoken	= 0;

	exp_authtoken = ptcp_proxy->authtoken.recv_authtoken;

	if (authtoken == exp_authtoken) {
		pr_debug("security module verify [%s] authtoken success: %X",
					ptcp_proxy_get_name(ptcp_proxy), authtoken);

		ret = true;
	} else {
		pr_debug("security module verify [%s] authtoken fail: %X, %X",
					ptcp_proxy_get_name(ptcp_proxy), authtoken, exp_authtoken);

		ret = false;
	}

	return ret;
}

bool ptcp_proxy_authtoken_verify(const struct participant_proxy *ptcp_proxy,
							uint32_t authtoken)
{
	bool ret			= true;
	struct participant *ptcp	= NULL;

	if (ptcp_proxy == NULL) {
		return false;
	}

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);

	if (!ptcp_security_is_enabled(ptcp)) {
		return true;
	}

	if (ptcp_proxy_is_local(ptcp_proxy)) {
		return true; //local transport does not check authtoken
	}

	if (!ptcp_security_is_enforced(ptcp)) {
		if (!ptcp_proxy_security_is_enabled(ptcp_proxy)) {
			pr_debug("ptcp_proxy [%s] does not enable security",
					ptcp_proxy_get_name(ptcp_proxy));
			return true;
		}
		if (!ptcp_proxy_authtoken_is_ready(ptcp_proxy)) {
			pr_debug("security module verify [%s] authtoken fail: token is not ready",
					ptcp_proxy_get_name(ptcp_proxy));
			return true;
		}

		(void)ptcp_proxy_authtoken_compare(ptcp_proxy, authtoken);

		ret = true;
	} else {
		if (!ptcp_proxy_security_is_enabled(ptcp_proxy)) {
			pr_debug("ptcp_proxy [%s] does not enable security",
					ptcp_proxy_get_name(ptcp_proxy));
			return false;
		}
		if (!ptcp_proxy_authtoken_is_ready(ptcp_proxy)) {
			pr_debug("security module verify [%s] authtoken fail: token is not ready",
					ptcp_proxy_get_name(ptcp_proxy));
			return false;
		}

		ret = ptcp_proxy_authtoken_compare(ptcp_proxy, authtoken);
	}

	return ret;
}

bool ptcp_proxy_authtoken_is_ready(const struct participant_proxy *ptcp_proxy)
{
	return ptcp_proxy->authtoken.status == MVBS_AUTHTOKEN_STATUS_DONE;
}

bool ptcp_proxy_authtoken_bypass(const struct rtps_entity_id *writer_id,
				 const struct rtps_entity_id *reader_id)
{
	return rtps_entity_id_equal(writer_id, &ENTITYID_SPDP_BUILTIN_PARTICIPANT_WRITER) &&
	       rtps_entity_id_equal(reader_id, &ENTITYID_SPDP_BUILTIN_PARTICIPANT_READER);
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
