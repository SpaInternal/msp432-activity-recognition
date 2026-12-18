#ifndef HAR_H
#define HAR_H

#include <stdint.h>

enum { SAMPLES = 128, CHANNELS = 6, FEATURES = 3 * CHANNELS, CLASSES = 6 };

/* One row per instant: total acceleration XYZ, then angular velocity XYZ. */
typedef int16_t Window[SAMPLES][CHANNELS];

#ifdef HAR_FLOAT
typedef float Score;
#else
typedef int32_t Score;
#endif

void extract_features(const Window window, int32_t features[FEATURES]);
/* Returns the UCI activity ID (1 through 6). */
int classify(const int32_t features[FEATURES], Score scores[CLASSES]);

#endif
