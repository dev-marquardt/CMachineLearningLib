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

}ConvolutionLayer;

// frees the memory from the convolution layer
int freeConvolutionLayer(ConvolutionLayer *convolutionNetwork, int numLayers);

ConvolutionLayer createConvolutionLayer(int imageHeight, int imageWidth, int stride, int filterCount, int kernelSize);

float ConvolutionPredict(ConvolutionLayer *convolutionNetwork, int numLayers, const float *rawInputs);

#endif //CMACHINELEARNINGLIB_VISIONLAYERS_H