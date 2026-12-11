#include <acl/acl.h>

extern "C" int probe_launch(const char* binary, const char* symbol, uint32_t blocks,
                            aclrtStream stream, uint32_t ub_bytes, void* args, size_t size) {
    aclrtBinHandle handle{};
    aclrtFuncHandle fn{};
    aclError rc = aclrtBinaryLoadFromFile(binary, nullptr, &handle);
    if (rc != ACL_SUCCESS) return rc;
    rc = aclrtBinaryGetFunction(handle, symbol, &fn);
    aclrtLaunchKernelAttr attr{};
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    attr.value.dynUBufSize = ub_bytes;
    aclrtLaunchKernelCfg cfg{&attr, 1};
    if (rc == ACL_SUCCESS)
        rc = aclrtLaunchKernelWithHostArgs(fn, blocks, stream, ub_bytes ? &cfg : nullptr,
                                          args, size, nullptr, 0);
    if (rc == ACL_SUCCESS) rc = aclrtSynchronizeStream(stream);
    const auto unload = aclrtBinaryUnLoad(handle);
    return rc == ACL_SUCCESS ? unload : rc;
}
