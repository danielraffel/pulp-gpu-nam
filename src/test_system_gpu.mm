// Whether this Mac has a GPU, asked of the OS rather than of Pulp's GPU stack,
// so a test can tell "no GPU" from "the GPU stack failed to come up".
#import <Metal/Metal.h>

bool gpu_nam_test_system_has_gpu() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device != nil;
    }
}
