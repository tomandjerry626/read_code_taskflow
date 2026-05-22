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

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <fcntl.h>

#include <mvbs_adapter.h>
#include <mvbs/errno.h>
#include <mvbs/utils/log.h>

static char *mvbs_storage_get_path(void)
{
	char		*dest_path = NULL;
	const char	*env_path = getenv("MVBS_STORAGE_PATH");

	/* Check if env_path is valid. */
	if (env_path != NULL && env_path[0] != '\0') {
		dest_path = malloc(strlen(env_path) + 1);

		if (dest_path) {
			strcpy(dest_path, env_path);
		}

		return dest_path;
	}

	pid_t pid = getpid();

	dest_path = malloc(256);

	if (dest_path != NULL) {
#ifdef TARGET_PRODUCT_MINGW
		snprintf(dest_path, 256, "/tmp/mvbs_storage_%lld.bin", pid);
#else
		snprintf(dest_path, 256, "/tmp/mvbs_storage_%d.bin", pid);
#endif
	}

	return dest_path;
}

#ifdef TARGET_PRODUCT_MINGW
#include <windows.h>

static void *mvbs_storage_get_mapping(void)
{
	const char *path;
	void *addr = NULL;
	bool exists;
	HANDLE hFile = INVALID_HANDLE_VALUE;
	HANDLE hMapping = NULL;

	/* 0. get file path */
	path = mvbs_storage_get_path();
	if (!path) {
		pr_err(-ERR_NOENT, "Fail to get storage path");
		return NULL;
	}

	/* 1. check if file exists */
	exists = (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES);
	pr_info("mvbs storage '%s' %s\n", path, exists ? "exists" : "does not exist");

	/* 2. open/create file */
	hFile = CreateFileA(path, GENERIC_READ | GENERIC_WRITE,
			    FILE_SHARE_READ | FILE_SHARE_WRITE,
			    NULL,
			    exists ? OPEN_EXISTING : CREATE_NEW,
			    FILE_ATTRIBUTE_NORMAL,
			    NULL);

	free((void *)path);

	if (hFile == INVALID_HANDLE_VALUE) {
		DWORD err = GetLastError();
		char msg[256];

		FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, 0, err, 0, msg, sizeof(msg), NULL);

		pr_err(-ERR_FAULT, "Fail to open storage: %s", msg);

		return NULL;
	}

	/* 3. set file size to 4K */
	LARGE_INTEGER size = { .QuadPart = 4096 };

	if (!SetFilePointerEx(hFile, size, NULL, FILE_BEGIN) || !SetEndOfFile(hFile)) {
		DWORD err = GetLastError();
		char msg[256];

		FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, 0, err, 0, msg, sizeof(msg), NULL);

		pr_err(-ERR_FAULT, "Fail to set file size: %s", msg);

		CloseHandle(hFile);

		return NULL;
	}

	/* 4. create memory mapping */
	hMapping = CreateFileMappingA(hFile, NULL, PAGE_READWRITE,
				      size.HighPart, size.LowPart, NULL);
	if (!hMapping) {
		DWORD err = GetLastError();
		char msg[256];

		FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, 0, err, 0, msg, sizeof(msg), NULL);

		pr_err(-ERR_FAULT, "Fail to create mapping: %s", msg);

		CloseHandle(hFile);

		return NULL;
	}

	/* 5. map view of file */
	addr = MapViewOfFile(hMapping, FILE_MAP_ALL_ACCESS, 0, 0, 4096);

	/* Cleanup handles (can close after mapping) */
	CloseHandle(hMapping);
	CloseHandle(hFile);

	if (!addr) {
		DWORD err = GetLastError();
		char msg[256];

		FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, 0, err, 0, msg, sizeof(msg), NULL);

		pr_err(-ERR_FAULT, "Fail to map view: %s", msg);

		return NULL;
	}

	return addr;
}
#else
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/mman.h>

static void *mvbs_storage_get_mapping(void)
{
	const char	*path;
	void		*addr;
	bool		exists;
	int		flags = 0;
	int		fd = 0;

	/* 0. get file path */
	path = mvbs_storage_get_path();

	if (path == NULL) {
		pr_err(-ERR_NOENT, "Fail to get a storage path.");
		return NULL;
	}

	/* 1. check if file exists */
	if (access(path, F_OK) == 0) {
		exists = true;
	} else {
		exists = false;
	}

	pr_info("mvbs storage '%s' %s\n", path, exists ? "exists" : "does not exist");

	/* 2. open/creat file */
	flags = (exists) ? O_RDWR : O_RDWR|O_CREAT;

	fd = open(path, flags, 0644);
	if (fd == -1) {
		pr_err(-ERR_FAULT, "Fail to open storage: %s", strerror(errno));
		return NULL;
	}

	free((void *)path);

	/* 3. make sure the file size >= 4K */
	if (ftruncate(fd, 4096) == -1) {
		pr_err(-ERR_FAULT, "Fail to ftruncate this file: %s", strerror(errno));
		close(fd);

		return NULL;
	}

	/* 4. map this file */
	addr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);

	close(fd);

	if (addr == MAP_FAILED) {
		pr_err(-ERR_FAULT, "Fail to map this file: %s", strerror(errno));
		return NULL;
	}

	return addr;
}
#endif

void *mvbs_storage_get_info(uint32_t *capacity)
{
	void *storage;

	storage = mvbs_storage_get_mapping();

	if (capacity != NULL) {
		*capacity = (storage == NULL)?0:400;
	}

	return storage;
}
