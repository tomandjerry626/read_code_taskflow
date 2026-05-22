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

#ifndef MVBS_SECURITY_AUTHTOKEN_H
#define MVBS_SECURITY_AUTHTOKEN_H

#include <mvbs/base_type.h>

#define MVBS_AUTHTOKEN_STATUS_DEFAULT		0
#define MVBS_AUTHTOKEN_STATUS_GENERATING	1
#define MVBS_AUTHTOKEN_STATUS_DONE		2

struct authtoken_info {
	uint8_t		status;
	uint8_t		checked;
	uint8_t		flag;
	uint32_t	send_authtoken;
	uint32_t	recv_authtoken;
};

#endif
