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

#ifndef MVBS_ADAPTER_STORAGE_H
#define MVBS_ADAPTER_STORAGE_H

#include "mvbs_adapter_base.h"

/**
 * @brief Retrieve the base address and size of loaded persistent storage data
 *
 * This function provides access to the memory-mapped content of MVBS persistent
 * storage that has been loaded into RAM. The returned pointer gives read-only
 * access to the entire storage block.
 *
 * @param[out] capacity  Optional output parameter to receive the total size (in
 *                       bytes) of the loaded storage data.
 *                       Pass NULL if not required.
 *
 * @return void*
 *   - On success: Base address of the loaded persistent storage data in RAM.
 *   - On failure: NULL (indicates storage not initialized or load error)
 */

void *mvbs_storage_get_info(uint32_t *capacity);

#endif /* !MVBS_ADAPTER_STORAGE_H */
