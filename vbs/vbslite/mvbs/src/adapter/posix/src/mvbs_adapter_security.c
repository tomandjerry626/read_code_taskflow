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

#include <mvbs_adapter.h>

#define MVBS_HMAC_KEY_SIZE 	16
#define MVBS_HMAC_MAC_SIZE 	32

__attribute__((weak)) uint8_t mvbs_hmac_key[MVBS_HMAC_KEY_SIZE] = {
	0x00, 0x01, 0x02, 0x03,
	0x04, 0x05, 0x06, 0x07,
	0x08, 0x09, 0x0A, 0x0B,
	0x0C, 0x0D, 0x0E, 0x0F,
};

uint8_t mvbs_security_hmac_sha256_generate(int8_t key_id,
					   uint8_t *data, size_t data_length,
					   mvbs_security_hmac_sha256_done_t cb,
					   void *arg)
{
	(void)key_id;
	(void)data;
	(void)data_length;

	uint8_t mac[32] = {0};

	// hmac_sha256 is not implemented in mvbs

	cb(0, mac, MVBS_HMAC_MAC_SIZE, arg);

	return 0;
}
