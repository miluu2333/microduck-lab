#include <stddef.h>
#include <stdint.h>

// Red landmark prototype. Positive error means the landmark is to the right.
// Return 1 for a detection, 0 for no reliable target, -1 for invalid input.
extern "C" int microduck_red_center(const uint8_t* rgb, size_t bytes, int width, int height,
                                     size_t stride, float* xy) {
    if (!xy) {
        return -1;
    }
    xy[0] = xy[1] = 0.0f;
    if (!rgb || width < 4 || height < 4 || width > 4096 || height > 4096 ||
        stride < size_t(width) * 3 || stride > bytes / size_t(height)) {
        return -1;
    }

    int count = 0, min_x = width, max_x = 0, min_y = height, max_y = 0;
    int64_t sum_x = 0, sum_y = 0;
    for (int y = 0; y < height; y += 2) {
        const uint8_t* row = rgb + size_t(y) * stride;
        for (int x = 0; x < width; x += 2) {
            const uint8_t* pixel = row + size_t(x) * 3;
            const int red = pixel[0], green = pixel[1], blue = pixel[2];
            if (red < 96 || red - green < 55 || red - blue < 55 || green > 100 || blue > 100) {
                continue;
            }
            ++count;
            sum_x += x;
            sum_y += y;
            min_x = x < min_x ? x : min_x;
            max_x = x > max_x ? x : max_x;
            min_y = y < min_y ? y : min_y;
            max_y = y > max_y ? y : max_y;
        }
    }

    // Require a compact patch rather than isolated pixels or a whole red scene.
    const int sampled_area = ((width + 1) / 2) * ((height + 1) / 2);
    if (count < 8 || count * 1000 < sampled_area || count * 4 > sampled_area) {
        return 0;
    }
    const int box_area = ((max_x - min_x) / 2 + 1) * ((max_y - min_y) / 2 + 1);
    if (count * 3 < box_area) {
        return 0;
    }
    xy[0] = (2.0f * (float(sum_x) / count) / (width - 1)) - 1.0f;
    xy[1] = (2.0f * (float(sum_y) / count) / (height - 1)) - 1.0f;
    return 1;
}

extern "C" int microduck_red_offset(const uint8_t* rgb, size_t bytes, int width, int height,
                                     size_t stride, float* error) {
    if (!error) return -1;
    float xy[2];
    const int status = microduck_red_center(rgb, bytes, width, height, stride, xy);
    *error = xy[0];
    return status;
}
