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

#ifndef MVBS_ADAPTER_SECURITY_H
#define MVBS_ADAPTER_SECURITY_H

#include "mvbs_adapter_base.h"

#define MVBS_SECURITY_NO_KEY		0
#define MVBS_SECURITY_DEFAULT_KEY	1
#define MVBS_SECURITY_RELEASE_KEY	2

/* security hmac callback function */
typedef void (*mvbs_security_hmac_sha256_done_t)(uint8_t ret,
						 uint8_t *mac, size_t mac_size,
						 void *arg);

/* security hmac call function */
uint8_t mvbs_security_hmac_sha256_generate(int8_t key_id,
					   uint8_t *data, size_t data_length,
					   mvbs_security_hmac_sha256_done_t cb,
					   void *arg);

#endif /* !MVBS_ADAPTER_SECURITY_H */
