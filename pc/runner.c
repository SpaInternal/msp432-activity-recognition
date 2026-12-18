/* Host only. Stream little-endian windows through the same C used on the board. */
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "har.h"

int main(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    Window window;
    size_t count;
    while ((count = fread(window, 1, sizeof window, stdin)) != 0) {
        if (count != sizeof window)
            return 1;
        int32_t features[FEATURES];
        extract_features(window, features);
#ifdef FEATURES_ONLY
        if (fwrite(features, sizeof *features, FEATURES, stdout) != FEATURES)
            return 1;
#else
        Score scores[CLASSES];
        int32_t label = classify(features, scores);
        if (fwrite(scores, sizeof *scores, CLASSES, stdout) != CLASSES ||
            fwrite(&label, sizeof label, 1, stdout) != 1)
            return 1;
#endif
    }
    return ferror(stdin) || fflush(stdout) != 0;
}
