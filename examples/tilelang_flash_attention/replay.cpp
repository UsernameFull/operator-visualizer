// Replay the four-pointer ABI of tilelang-sunrise's compiled MHA in CAModel.
#include <acl/acl.h>
#include <array>
#include <cstdio>
#include <cstdlib>

static void check(aclError status, const char* operation) {
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed (%d)\n", operation, static_cast<int>(status));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: replay <4096x128 MHA device ELF>\n");
        return 2;
    }
    check(aclrtSetDevice(0), "set device");
    aclrtStream stream{};
    check(aclrtCreateStream(&stream), "create stream");
    aclrtBinHandle binary{};
    check(aclrtBinaryLoadFromFile(argv[1], nullptr, &binary), "load kernel");
    aclrtFuncHandle function{};
    check(aclrtBinaryGetFunction(binary, "main_kernel", &function), "find main_kernel");
    constexpr size_t elements = 4096 * 128;
    const std::array<size_t, 4> sizes{2 * elements, 4 * elements, 2 * elements, 2 * elements};
    std::array<void*, 4> args{};  // Device signature: K, O, Q, V
    for (size_t i = 0; i < args.size(); ++i) {
        check(aclrtMalloc(&args[i], sizes[i], ACL_MEM_MALLOC_HUGE_FIRST), "allocate tensor");
        check(aclrtMemset(args[i], sizes[i], 0, sizes[i]), "initialize tensor");
    }
    check(aclrtLaunchKernelWithHostArgs(function, 32, stream, nullptr, args.data(),
                                        sizeof(args), nullptr, 0), "launch kernel");
    check(aclrtSynchronizeStream(stream), "synchronize");
    for (auto buffer : args) check(aclrtFree(buffer), "free tensor");
    check(aclrtBinaryUnLoad(binary), "unload kernel");
    check(aclrtDestroyStream(stream), "destroy stream");
    check(aclrtResetDevice(0), "reset device");
}
