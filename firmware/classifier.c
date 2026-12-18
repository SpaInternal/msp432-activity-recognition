#include "har.h"
#include "model.h"

int classify(const int32_t features[FEATURES], Score scores[CLASSES])
{
    int16_t x[FEATURES];
    for (int i = 0; i < FEATURES; ++i) {
        int32_t scaled = (features[i] - center[i]) / divisor[i];
        if (scaled > INT16_MAX) scaled = INT16_MAX;
        if (scaled < INT16_MIN) scaled = INT16_MIN;
        x[i] = (int16_t)scaled;
    }

    int best = 0;
    for (int c = 0; c < CLASSES; ++c) {
        Score sum = bias[c];
        for (int i = 0; i < FEATURES; ++i)
            sum += weights[c][i] * x[i];
        scores[c] = sum;
        if (sum > scores[best])
            best = c;
    }
    return best + 1;
}
