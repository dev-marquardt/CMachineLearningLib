//
// Created by Ayden Marquardt on 11/24/26.
//

#include "mathFunctions.h"
#include <math.h>

float mean(float *data, int length) {
    float sum = 0.0f;
    float mean = 0.0f;

    for (int i = 0; i < length; i++) {
        sum += data[i];
    }

    mean = (sum / (float)length);

    return mean;
}

float stdev(float *data, float mean, int length) {
    float stdev = 0.0f;

    for (int i = 0; i < length; i++) {
        stdev += (data[i] - mean) * (data[i] - mean);
    }
    stdev = (stdev / (float)length);
    stdev = sqrt(stdev);

    return stdev;
}

float zScore(float x, float mean, float stdev) {
    if (stdev == 0.0f) {
        return 0.0f;
    }

    float z = 0.0f;

    z = (x - mean) / stdev;

    return z;
}

float leakyRELU(float z, float alpha) {
    float output = 0.0f;

    if (z > 0) {
        output = z;
    }
    else if (z <= 0) {
        output = alpha * z;
    }

    return output;
}

float derRELU(float z, float alpha) {
    float output = 0.0f;

    if (z > 0) {
        output = 1;
    }
    else if (z <= 0) {
        output = alpha;
    }

    return output;
}