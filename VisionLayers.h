//
// Created by ayden on 12/19/2026.
//

#ifndef CMACHINELEARNINGLIB_VISIONLAYERS_H
#define CMACHINELEARNINGLIB_VISIONLAYERS_H

typedef struct {
    // Number of input channels -> RGB or 3
    int numChannels;

    // num filters or output chambers -> Neurons
    int numFilters;

    // num inputs -> Width * Height * Channels
    int numInputs;

    // num layers -> how many layers build up the image base for the convoplution layer set-up
    int numLayers;

    // Side length of the square -> 3 for 3x3 box
    int kernelSize;

    // num weights = numChannels * KernelSize^2
    // How many color channels make up that square and the area (pixel count)
    // of that square
    int numWeights;

    // Step length of teh convolution
    int stride;

    // Image height
    int imageHeight;

    // Image width
    int imageWidth;

    // Used in model
    float *weights;
    float *biases;

    // used for outputs
    // size: imageHeight - KernelSize + 1
    int outHeight;
    int outWidth;

    // size: numFilters*outHeight*outWidth
    float *output;

    // Training specific usage, holds error blame for each output
    // size: numFilters*outHeight*outWidth
    float *deltas;

}ConvolutionLayer;

// frees the memory from the convolution layer
int freeConvolutionLayer(ConvolutionLayer *convolutionNetwork, int numLayers);

ConvolutionLayer createConvolutionLayer(int imageHeight, int imageWidth, int numChannels, int stride, int filterCount, int kernelSize, int numLayers);

float ConvolutionPredict(ConvolutionLayer *convolutionNetwork, int numLayers, const float *rawInputs);

void ConvolutionTrain(ConvolutionLayer *convolutionNetwork, int numLayers, const float *rawInputs, float target, float learningRate);

#endif //CMACHINELEARNINGLIB_VISIONLAYERS_H