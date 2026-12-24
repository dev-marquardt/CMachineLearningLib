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

    // set up the number of layers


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

// Free up the memory tied to the convolutional layer
// In C important because if you dont you may have overflows and crash machine
int freeConvolutionLayer(ConvolutionLayer *convolutionNetwork, int numLayers) {
    // itterator to count and make sure all layers of the network is deleted
    int numDeleteLayers = 0;

    // itterate through the num layes and free them
    for (int i = 0; i < numLayers; i++) {
        free(convolutionNetwork[i].weights);
        free(convolutionNetwork[i].output);
        free(convolutionNetwork[i].biases);

        convolutionNetwork[i].numChannels = 0;
        convolutionNetwork[i].numFilters = 0;
        convolutionNetwork[i].numWeights = 0;
        convolutionNetwork[i].outHeight = 0;
        convolutionNetwork[i].outWidth = 0;
        convolutionNetwork[i].stride = 0;
        convolutionNetwork[i].kernelSize = 0;
        convolutionNetwork[i].numFilters = 0;

        numDeleteLayers++;
    }

    if (numDeleteLayers == numLayers) {
        return 1;
    }
    return 0;
}

float ConvolutionPredict(ConvolutionLayer *convolutionNetwork, int numLayers, const float *rawInputs) {

    // itterate through each layer (need to go layer by layer)
    for (int l = 0; l < numLayers; l++) {
        const float *inputs;

        // Overall setup for the layers, need layer level informataion
        // if its layer 1 inputs are the raw data inputs
        // they are raw data inputs becasue no previous layer
        if (l==0) {
            inputs = rawInputs;
        }
        // if its not the initial layer, inputs are the previous layers outputs
        // and the previous layer gets passed
        else if (l > 0) {
            inputs  = convolutionNetwork[l-1].output;
        }
        // Check if layer is the last layer
        // last layer is the output for the model, so nothing to add
        int isLastLayer = 0;
        if(l == (numLayers-1)) {
            isLastLayer = 1;
        }

        // for each layer need to loop through for each neuron
        // each layer is built by list of neurons that are linear equations
        for (int i = 0; i < convolutionNetwork[l].numFilters; i++) {

        }

    }

    return 0.0;
}