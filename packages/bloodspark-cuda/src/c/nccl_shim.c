#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    char internal[128];
} bspk_nccl_uid_t;

typedef int (*fn_nccl_get_version_t)(int* version);
typedef int (*fn_nccl_get_unique_id_t)(bspk_nccl_uid_t* uniqueId);
typedef int (*fn_nccl_comm_init_rank_t)(void** comm, int nranks, bspk_nccl_uid_t commId, int rank);
typedef int (*fn_nccl_comm_destroy_t)(void* comm);
typedef int (*fn_nccl_all_reduce_t)(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    int datatype,
    int op,
    void* comm,
    void* stream);
typedef int (*fn_nccl_group_start_t)(void);
typedef int (*fn_nccl_group_end_t)(void);

static void* g_nccl_handle = NULL;
static fn_nccl_get_version_t g_nccl_get_version = NULL;
static fn_nccl_get_unique_id_t g_nccl_get_unique_id = NULL;
static fn_nccl_comm_init_rank_t g_nccl_comm_init_rank = NULL;
static fn_nccl_comm_destroy_t g_nccl_comm_destroy = NULL;
static fn_nccl_all_reduce_t g_nccl_all_reduce = NULL;
static fn_nccl_group_start_t g_nccl_group_start = NULL;
static fn_nccl_group_end_t g_nccl_group_end = NULL;

static int load_symbol(void* handle, const char* name, void* out_fn_ptr, size_t fn_size) {
    void* sym = dlsym(handle, name);
    if (!sym) {
        return -101;
    }
    memcpy(out_fn_ptr, &sym, fn_size);
    return 0;
}

static int ensure_nccl_loaded(void) {
    if (g_nccl_handle != NULL) {
        return 0;
    }
    void* h = dlopen("libnccl.so.2", RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        h = dlopen("/usr/local/lib/python3.10/dist-packages/nvidia/nccl/lib/libnccl.so.2", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!h) {
        h = dlopen("/usr/lib/x86_64-linux-gnu/libnccl.so.2", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!h) {
        h = dlopen("/usr/local/gib/lib64/libnccl.so.2", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!h) {
        return -100;
    }

    int rc = 0;
    if ((rc = load_symbol(h, "ncclGetVersion", &g_nccl_get_version, sizeof(g_nccl_get_version))) != 0) {
        return rc;
    }
    if ((rc = load_symbol(h, "ncclGetUniqueId", &g_nccl_get_unique_id, sizeof(g_nccl_get_unique_id))) != 0) {
        return rc;
    }
    if ((rc = load_symbol(h, "ncclCommInitRank", &g_nccl_comm_init_rank, sizeof(g_nccl_comm_init_rank))) != 0) {
        return rc;
    }
    if ((rc = load_symbol(h, "ncclCommDestroy", &g_nccl_comm_destroy, sizeof(g_nccl_comm_destroy))) != 0) {
        return rc;
    }
    if ((rc = load_symbol(h, "ncclAllReduce", &g_nccl_all_reduce, sizeof(g_nccl_all_reduce))) != 0) {
        return rc;
    }
    if ((rc = load_symbol(h, "ncclGroupStart", &g_nccl_group_start, sizeof(g_nccl_group_start))) != 0) {
        return rc;
    }
    if ((rc = load_symbol(h, "ncclGroupEnd", &g_nccl_group_end, sizeof(g_nccl_group_end))) != 0) {
        return rc;
    }

    g_nccl_handle = h;
    return 0;
}

int bspk_nccl_get_version(int* version) {
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    return g_nccl_get_version(version);
}

int bspk_nccl_get_unique_id(unsigned char* id_128) {
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    bspk_nccl_uid_t uid;
    memset(&uid, 0, sizeof(uid));
    rc = g_nccl_get_unique_id(&uid);
    if (rc != 0) {
        return rc;
    }
    memcpy(id_128, uid.internal, 128);
    return 0;
}

int bspk_nccl_comm_init_rank(unsigned long long* comm_out, int nranks, const unsigned char* id_128, int rank) {
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    bspk_nccl_uid_t uid;
    memcpy(uid.internal, id_128, 128);
    void* comm = NULL;
    rc = g_nccl_comm_init_rank(&comm, nranks, uid, rank);
    if (rc != 0) {
        return rc;
    }
    *comm_out = (unsigned long long)comm;
    return 0;
}

int bspk_nccl_comm_destroy(unsigned long long comm) {
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    return g_nccl_comm_destroy((void*)comm);
}

int bspk_nccl_all_reduce(
    unsigned long long sendbuf,
    unsigned long long recvbuf,
    unsigned long long count,
    int datatype,
    int op,
    unsigned long long comm,
    unsigned long long stream)
{
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    return g_nccl_all_reduce(
        (const void*)sendbuf,
        (void*)recvbuf,
        (size_t)count,
        datatype,
        op,
        (void*)comm,
        (void*)stream);
}

int bspk_nccl_group_start(void) {
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    return g_nccl_group_start();
}

int bspk_nccl_group_end(void) {
    int rc = ensure_nccl_loaded();
    if (rc != 0) {
        return rc;
    }
    return g_nccl_group_end();
}

int bspk_getenv_i32(const unsigned char* name_z, int default_val) {
    const char* val = getenv((const char*)name_z);
    if (!val || val[0] == '\0') {
        return default_val;
    }
    char* endptr = NULL;
    long parsed = strtol(val, &endptr, 10);
    if (endptr == val || *endptr != '\0') {
        return default_val;
    }
    return (int)parsed;
}

int bspk_getenv_str(const unsigned char* name_z, unsigned char* out_buf, int out_cap) {
    if (out_cap <= 0 || !out_buf) {
        return -1;
    }
    const char* val = getenv((const char*)name_z);
    if (!val) {
        return -1;
    }
    size_t len = strlen(val);
    if (len >= (size_t)out_cap) {
        return -1;
    }
    memcpy(out_buf, val, len);
    out_buf[len] = '\0';
    return (int)len;
}

void bspk_sleep_ms(unsigned int ms) {
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000U);
    req.tv_nsec = (long)((ms % 1000U) * 1000000UL);
    nanosleep(&req, NULL);
}

int bspk_rename_file(const unsigned char* old_z, const unsigned char* new_z) {
    return rename((const char*)old_z, (const char*)new_z);
}
