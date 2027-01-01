extern int cuLaunchKernel(
    unsigned long long f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem,
    unsigned long long stream,
    void** kernelParams,
    void** extra);

int bspk_launch_kernel(
    unsigned long long f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem,
    unsigned long long stream,
    const unsigned char* args_buf,
    unsigned long long args_size)
{
    unsigned long long sz = args_size;
    void* extra[5] = { (void*)1, (void*)args_buf, (void*)2, &sz, (void*)0 };
    return cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, stream, (void**)0, extra);
}
