// FP32 DistilBERT rows. Launch exactly 192 threads and one block per index.
// The CPU prepares unique, in-range int64 indices before the first layer.

// V4-a: neighboring lanes read and write neighboring columns on each pass.
extern "C" __global__ void gather_scalar(
    const float* input, const long long* valid_indices, float* compact) {
    const int i = blockIdx.x;
    const long long row = valid_indices[i];
    for (int col = threadIdx.x; col < 768; col += blockDim.x) {
        compact[i * 768 + col] = input[row * 768 + col];
    }
}

extern "C" __global__ void scatter_scalar(
    const float* compact, const long long* valid_indices, float* output) {
    const int i = blockIdx.x;
    const long long row = valid_indices[i];
    for (int col = threadIdx.x; col < 768; col += blockDim.x) {
        output[row * 768 + col] = compact[i * 768 + col];
    }
}

// V4-b: 768 floats = 192 aligned float4 values, one per thread.
extern "C" __global__ void gather_float4(
    const float4* input, const long long* valid_indices, float4* compact) {
    const int i = blockIdx.x;
    const long long row = valid_indices[i];
    compact[i * 192 + threadIdx.x] = input[row * 192 + threadIdx.x];
}

extern "C" __global__ void scatter_float4(
    const float4* compact, const long long* valid_indices, float4* output) {
    const int i = blockIdx.x;
    const long long row = valid_indices[i];
    output[row * 192 + threadIdx.x] = compact[i * 192 + threadIdx.x];
}

// V4-c uses gather_float4 above. Restore writes every dense row exactly once.
extern "C" __global__ void restore_float4(
    const float4* compact, const long long* inverse, float4* output) {
    const int row = blockIdx.x;
    const long long i = inverse[row];
    float4 value = {0.f, 0.f, 0.f, 0.f};
    if (i >= 0) {
        value = compact[i * 192 + threadIdx.x];
    }
    output[row * 192 + threadIdx.x] = value;
}
