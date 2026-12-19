// Build for MaixCAM Pro with:
// zig c++ -target riscv64-linux-musl -mcpu=generic_rv64+m+a+f+d+c -std=c++17
//   -O3 -ffp-contract=fast -shared -fPIC -ffreestanding -fno-stack-protector
//   -fno-exceptions -fno-rtti -nostdlib -s velstand_native.cpp -o libvelstand.so
extern "C" float expm1f(float value) noexcept;

namespace {
template<int Inputs, int Outputs, bool WithElu>
void dense(const float* input, const float* weights, const float* bias, float* output) {
    for (int row = 0; row < Outputs; ++row) {
        const float* weight = weights + row * Inputs;
        float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
        int j = 0;
        for (; j + 3 < Inputs; j += 4) {
            sum0 += weight[j] * input[j];
            sum1 += weight[j + 1] * input[j + 1];
            sum2 += weight[j + 2] * input[j + 2];
            sum3 += weight[j + 3] * input[j + 3];
        }
        float value = (sum0 + sum1) + (sum2 + sum3);
        for (; j < Inputs; ++j) {
            value += weight[j] * input[j];
        }
        value += bias[row];
        if constexpr (WithElu) {
            if (value < 0) {
                value = expm1f(value);
            }
        }
        output[row] = value;
    }
}
}

// The parameter buffer contains mean, divisor, then each weight matrix and bias.
extern "C" void velstand_predict(const float* obs, const float* params, float* output) noexcept {
    constexpr int obs_size = 61, hidden0 = 512, hidden1 = 256, hidden2 = 128, actions = 14;
    const float* const mean = params;
    const float* const divisor = mean + obs_size;
    const float* const w0 = divisor + obs_size;
    const float* const b0 = w0 + obs_size * hidden0;
    const float* const w1 = b0 + hidden0;
    const float* const b1 = w1 + hidden0 * hidden1;
    const float* const w2 = b1 + hidden1;
    const float* const b2 = w2 + hidden1 * hidden2;
    const float* const w3 = b2 + hidden2;
    const float* const b3 = w3 + hidden2 * actions;
    float normalized[obs_size], x0[hidden0], x1[hidden1], x2[hidden2];
    for (int i = 0; i < obs_size; ++i) {
        normalized[i] = (obs[i] - mean[i]) / divisor[i];
    }
    dense<obs_size, hidden0, true>(normalized, w0, b0, x0);
    dense<hidden0, hidden1, true>(x0, w1, b1, x1);
    dense<hidden1, hidden2, true>(x1, w2, b2, x2);
    dense<hidden2, actions, false>(x2, w3, b3, output);
}

// Loopback-only controller. Joint centers and bounds are bench fixtures.
// A caller snapshots the command and passes its age on a monotonic clock.
extern "C" int velstand_loopback_step(
    float* obs, const float* params, float vx, float yaw, long long age_ns,
    float* action, unsigned int* targets) noexcept {
    const bool fresh = age_ns >= 0 && age_ns < 300000000 &&
                       __builtin_isfinite(vx) && __builtin_isfinite(yaw);
    obs[48] = fresh ? (vx < 0 ? 0 : (vx > 0.25f ? 0.25f : vx)) : 0;
    obs[49] = 0;
    obs[50] = fresh ? (yaw < -0.6f ? -0.6f : (yaw > 0.6f ? 0.6f : yaw)) : 0;
    velstand_predict(obs, params, action);
    for (int joint = 0; joint < 14; ++joint) {
        if (!__builtin_isfinite(action[joint])) {
            return -1;
        }
    }
    for (int joint = 0; joint < 14; ++joint) {
        obs[34 + joint] = action[joint];
        const float counts = 2048.0f + (0.9f * 4096.0f / 6.2831853f) * action[joint];
        const float bounded = counts < 1800 ? 1800 : (counts > 2296 ? 2296 : counts);
        targets[joint] = static_cast<unsigned int>(bounded + 0.5f);
    }
    return fresh ? 1 : 0;
}

namespace {
struct CrcTable {
    unsigned short values[256]{};
    constexpr CrcTable() {
        for (unsigned int index = 0; index < 256; ++index) {
            unsigned int value = index << 8;
            for (int bit = 0; bit < 8; ++bit) {
                value = ((value << 1) ^ (value & 0x8000 ? 0x8005 : 0)) & 0xffff;
            }
            values[index] = static_cast<unsigned short>(value);
        }
    }
};
constexpr CrcTable crc_table{};
}

extern "C" unsigned short loopback_crc16(const unsigned char* data, unsigned int size) noexcept {
    unsigned short crc = 0;
    for (unsigned int index = 0; index < size; ++index) {
        crc = static_cast<unsigned short>((crc << 8) ^ crc_table.values[(crc >> 8) ^ data[index]]);
    }
    return crc;
}
