//
// Created by ayden on 12/19/2026.
//
#include "VisionLayers.h"

#include <stdlib.h>
#include <time.h>
#include <math.h>

// create image convolution layer stuff -> same style as in Model.c
// setting up the create layer function which will be used in the model function
ConvolutionLayer createConvolutionLayer(int imageHeight, int imageWidth, int stride, int filterCount, int kernelSize) {

    // initialize random number generator
    static int isSeeded = 0;
    if (isSeeded == 0) {
        // Seed the random var at begining of function so doesnt get looped over and screwed up
        // possible to loop over it more than once a milisecond to cause the same num
        srand(time(NULL));
        isSeeded = 1;
    }

    // create layer struct
    ConvolutionLayer layer;

    // plug in layer specific setups
    layer.numChannels = 3;

    // plug in user inputs
    layer.imageHeight = imageHeight;
    layer.imageWidth = imageWidth;
    layer.stride = stride;
    layer.kernelSize = kernelSize;
    layer. numFilters = filterCount;

    // other layer variable setup
    // Gives total number of weights kernel size^2 gives the inputs from the moving square
    // numChannels gives the number of inputs from the RGB box (area *3)
    // then multiplu by num filter as there is 8 filters needing that many inputs
    layer.numWeights = layer.numFilters * layer.numChannels * layer.kernelSize * (layer).kernelSize;

    // set up memory used for weights and bias for the convolution layer
    layer.weights = calloc(layer.numWeights, sizeof(float));
    layer.biases = calloc(layer.numFilters, sizeof(float));

    // set up memory used for outputs
    int outputHeightSize = (imageHeight - kernelSize) / stride + 1;
    int outputWidthSize = (imageWidth - kernelSize) / stride + 1;

    layer.outHeight = outputHeightSize;
    layer.outWidth = outputWidthSize;

    int numOutputs = layer.numFilters * outputHeightSize * outputWidthSize;
    layer.output = calloc(numOutputs, sizeof (float));

    // initilize bounds for the weights
    // Creating limits to generate for the weights, [-limit, limit] -> WeightLimit = limit
    int fan_in = layer.numChannels * layer.kernelSize * (layer).kernelSize;
    float const x = (6.0f/(float)(fan_in));
    float const weightLimit = sqrtf(x);

    // generate random weights
    // itterate over every neuron and every weight to give it a base value
    // FIRST STEP OF OPTIMIZATION LATER ON
    // populate weights
    for (int i =0; i < layer.numWeights; i++) {
        // gen random number between [0,1]
        float randomNum = (float) rand() / (float)RAND_MAX;

        // scale to [-limit, limit]
        // numInputs * numNeurons = num total weights = num total rand
        layer.weights[i] = (2.0f * randomNum-1.0f) * weightLimit;
    }

    return layer;
}