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

#define MVBSLOG_MODULE MVBSLOG_MODULE_E2E

#include <core/core.h>
#include <mvbs/errno.h>
#include <mvbs/utils/mvbs_crc.h>
#include <qos/e2e.h>

#define CRC_32P4_STARTVALUE		0xFFFFFFFFU
#define CRC_32P4_POLYNOMIAL		0xF4ACFB13U
#define CRC_32P4_XOR			0xFFFFFFFFU
#define MAX_P04_COUNTER_MASK		0xFFFFU

uint32_t e2e_calculate_crc32P4(const uint8_t *data, uint32_t data_size,
			       const rtps_entity_id_t *reader_id,
			       const rtps_entity_id_t *writer_id,
			       struct rtps_sn *sn)
{
	uint32_t crc32 = CRC_32P4_STARTVALUE;

	crc32 = mvbs_crc32(data, data_size, crc32);

	crc32 = mvbs_crc32((const uint8_t *)reader_id, sizeof(*reader_id), crc32);

	crc32 = mvbs_crc32((const uint8_t *)writer_id, sizeof(*writer_id), crc32);

	crc32 = mvbs_crc32((const uint8_t *)sn, sizeof(*sn), crc32);

	crc32 = mvbs_crc32((const uint8_t *)&data_size, sizeof(data_size), crc32);

	crc32 = crc32 ^ CRC_32P4_XOR;

	return crc32;
}

void e2e_increment_counter(uint16_t *counter)
{
	*counter = (uint16_t)((*counter + 1u) & MAX_P04_COUNTER_MASK);
}

uint32_t e2e_do_checkP04(const struct e2e_header *header_src,
			 const uint8_t *pdata, rtps_entity_id_t *reader_id,
			 rtps_entity_id_t *writer_id, struct rtps_sn *sn,
			 struct e2e_p04_cfg profile04_cfg, uint16_t data_size)
{
	uint32_t data_crc = 0xFFFFFFFFU;
	enum E2E_P04CheckStatusType e2e_status = E2E_P04STATUS_OK;

	if (!(profile04_cfg.min_data_length <= header_src->length) ||
	    !(profile04_cfg.max_data_length >= header_src->length)) {
		pr_err(ERR_FAULT,
		       "Error status:E2E_P04STATTUS_NODATAAVAILABLE![header_src->length:%u]\n",
		       header_src->length);
		return (uint32_t)E2E_P04STATTUS_NODATAAVAILABLE;
	}

	if (!(data_size == header_src->length)) {
		pr_err(ERR_FAULT,
		       "Error status:E2E_P04STATUS_ERROR! [data_size:%u][header_src->length:%u]\n",
		       data_size, header_src->length);
		return (uint32_t)E2E_P04STATUS_ERROR;
	}

	/* crc verification */
	data_crc = e2e_calculate_crc32P4(pdata, header_src->length, reader_id,
					 writer_id, sn);

	if (header_src->crc != data_crc) {
		e2e_status = E2E_P04STATUS_ERROR;

		pr_err(ERR_FAULT, "Error status:E2E_P04STATUS_ERROR! [header_src->crc:%u] [data_crc:%u]\n",
				  header_src->crc, data_crc);
	} else {
		e2e_status = E2E_P04STATUS_OK;
	}

	return (uint32_t)e2e_status;
}

/* check e2e_count */
void e2e_check_counter(mvbs_reader_t *r, struct reader_cache_change *rcc,
		       struct writer_proxy *wproxy)
{
	if (wproxy == NULL) {
		/* the remote has offline */
		pr_err(ERR_FAULT,
		       "The remote writer has offline, can't get counter and e2e_status from writer");

		return;
	}

	/* reader not enable e2e */
	if (!(reader_e2e_enabled(r))) {
		rcc->e2e_status = (uint32_t)E2E_P04STATUS_OK;
		rcc->counter = 0;
		return;
	}

	/* no need to check deltcount */
	if (wproxy->e2e_first_rcv) {
		wproxy->e2e_first_rcv = false;
		wproxy->last_e2e_count = (int16_t)rtps_sn_to_int64(&rcc->cc.sn);
		return;
	}

	/* e2e check failed of crc or datalength..... */
	if (rcc->e2e_status != (uint32_t)E2E_P04STATUS_OK) {
		wproxy->last_e2e_count = (int16_t)rtps_sn_to_int64(&rcc->cc.sn);
		return;
	}

	/* check delt count of e2e */
	uint16_t counter_delta = (((int16_t)rtps_sn_to_int64(&rcc->cc.sn)) -
				  wproxy->last_e2e_count);

	uint16_t max_delta_counter = reader_get_e2e_max_delta_counter(r);

	if (counter_delta <= (max_delta_counter + 1U)) {
		if (counter_delta > 0U) {
			if (counter_delta == 1U) {
				rcc->e2e_status = (uint32_t)E2E_P04STATUS_OK;
			} else {
				rcc->e2e_status = (uint32_t)E2E_P04STATUS_OKSOMELOST;

				pr_warn("%s:E2E_P04STATUS_OKSOMELOST! [max_delta_counter:%hu] [counter_delta:%hu]\n",
				       reader_get_topicname(r),
				       max_delta_counter,
				       counter_delta);
			}
		} else {
			rcc->e2e_status = (uint32_t)E2E_P04STATUS_REPEATED;

			pr_err(ERR_FAULT,
			       "%s:E2E_P04STATUS_REPEATED! [max_delta_counter:%hu] [counter_delta:%hu]\n",
			       reader_get_topicname(r), max_delta_counter,
			       counter_delta);
		}
	} else {
		rcc->e2e_status = (uint32_t)E2E_P04STATUS_WRONGSEQUENCE;

		pr_err(ERR_FAULT,
		       "%s:E2E_P04STATUS_WRONGSEQUENCE! [max_delta_counter:%hu] [counter_delta:%hu]\n",
		       reader_get_topicname(r), max_delta_counter,
		       counter_delta);
	}

	wproxy->last_e2e_count = (int16_t)rtps_sn_to_int64(&rcc->cc.sn);

	return;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
