#include "har.h"

/* 128 times the standard deviation of signed 16-bit samples fits in 22 bits. */
static int32_t floor_sqrt(int64_t value)
{
    int32_t root = 0;
    for (int32_t bit = 1 << 21; bit; bit >>= 1) {
        int32_t candidate = root | bit;
        if ((int64_t)candidate * candidate <= value)
            root = candidate;
    }
    return root;
}

void extract_features(const Window window, int32_t features[FEATURES])
{
    for (int axis = 0; axis < CHANNELS; ++axis) {
        int32_t low = window[0][axis], high = low;
        int32_t sum = 0;
        int64_t squares = 0;
        for (int i = 0; i < SAMPLES; ++i) {
            int32_t x = window[i][axis];
            sum += x;
            squares += (int64_t)x * x;
            if (x < low) low = x;
            if (x > high) high = x;
        }
        /* Keep the mean and standard deviation scaled by 128 to avoid fractions. */
        features[3 * axis] = sum;
        features[3 * axis + 1] = floor_sqrt(SAMPLES * squares - (int64_t)sum * sum);
        features[3 * axis + 2] = high - low;
    }
}
