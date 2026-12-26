//
// Created by ayden on 12/19/2026.
//
#include "VisionLayers.h"

#include <stdlib.h>
#include <time.h>
#include <math.h>

#include "mathFunctions.h"

// Constant set alpha used in leakyReLU
// slope for negative output in non linear and also used in the derivitive
// important to keep track of so make const -> doesnt change
static const float alpha = 0.0f;

// create image convolution layer stuff -> same style as in Model.c
// setting up the create layer function which will be used in the model function
ConvolutionLayer createConvolutionLayer(int imageHeight, int imageWidth, int numChannels, int stride, int filterCount, int kernelSize, int numLayers) {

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
    // num channels will be 3 for RGB photo (Red, Gree, Blue)
    layer.numChannels = numChannels;

    // set up the number of layers
    layer.numLayers = numLayers;

    // set up num inputs
    layer.numInputs = imageHeight * imageWidth * layer.numChannels;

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
    // Training specific usage -> same size as output so every position holds its error blame
    layer.deltas = calloc(numOutputs, sizeof (float));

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
        free(convolutionNetwork[i].deltas);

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

        // for each layer need to loop through for each filter
        // each filter learns one pattern (ex: an edge or curve) and produces its own 2D output map
        // output map size for one filter = outHeight * outWidth
        for (int i = 0; i < convolutionNetwork[l].numFilters; i++) {

            // pull in the filter's bias as the equation includes only 1 bias per filter
            // same bias is added to every (outY, outX) position that this filter produces
            float layerBias = convolutionNetwork[l].biases[i];

            // slide the filter across the output grid (top-to-bottom, then left-to-right)
            // each (outY, outX) pair is one cell in this filter's 2D output feature map
            for (int outY = 0; outY < convolutionNetwork[l].outHeight; outY++) {
                for (int outX = 0; outX < convolutionNetwork[l].outWidth; outX++) {

                    // accumulate the dot product for one window placement across ALL input channels
                    // ex: for a 3x3 kernel on a 3-channel RGB image, this sums 3 * 3 * 3 = 27 products
                    float dotProduct = 0.0f;

                    // loop over every input channel (ex: R, G, B on layer 0, or prev layer's numFilters on layer 1+)
                    for (int c = 0; c < convolutionNetwork[l].numChannels; c++) {

                        // loop over every row (ky) and column (kx) inside the kernel window
                        // ex: for a 3x3 kernel, ky and kx each run 0, 1, 2
                        for (int ky = 0; ky < convolutionNetwork[l].kernelSize; ky++) {
                            for (int kx = 0; kx < convolutionNetwork[l].kernelSize; kx++) {

                                // map output position + kernel offset back to the pixel coordinate in the input
                                // outY * stride / outX * stride = top-left corner of the window on the input
                                // + ky / + kx = step down/right inside that window
                                // stays in bounds [0, imageHeight - 1] and [0, imageWidth - 1] because
                                // outHeight = (imageHeight - kernelSize) / stride + 1 (same for width)
                                int inY = outY * convolutionNetwork[l].stride + ky;
                                int inX = outX * convolutionNetwork[l].stride + kx;

                                // flatten 3D input coordinate (c, inY, inX) -> 1D array index using CHW (channel-first) layout:
                                // c * (imageHeight * imageWidth) -> jump to the start of channel c's 2D image
                                // inY * imageWidth               -> jump to row inY inside that channel
                                // + inX                          -> move to column inX inside that row
                                int inputIndex = c * (convolutionNetwork[l].imageHeight * convolutionNetwork[l].imageWidth) + inY * convolutionNetwork[l].imageWidth + inX;

                                // flatten 4D weight coordinate (i, c, ky, kx) -> 1D array index matching numWeights allocation:
                                // i * (numChannels * kernelSize * kernelSize) -> jump to filter i's weights
                                // c * (kernelSize * kernelSize)               -> jump to channel c's kernel slice for that filter
                                // ky * kernelSize                             -> jump to row ky inside that kernel
                                // + kx                                        -> move to column kx inside that row
                                int weightIndex = i * (convolutionNetwork[l].numChannels * convolutionNetwork[l].kernelSize * convolutionNetwork[l].kernelSize) + c * (convolutionNetwork[l].kernelSize * convolutionNetwork[l].kernelSize) + ky * convolutionNetwork[l].kernelSize + kx;

                                // same dot product idea as Model.c, just over this local 3D window instead of all inputs
                                dotProduct += inputs[inputIndex] * convolutionNetwork[l].weights[weightIndex];
                            }
                        }
                    }

                    // linear regression output -> follows the linear equation base found in model
                    // sum(weight * input across full window and all channels) + filter bias = Z
                    float z = dotProduct + layerBias;

                    // flatten 3D output coordinate (i, outY, outX) -> 1D array index using CHW layout:
                    // i * (outHeight * outWidth) -> jump to filter i's output feature map
                    // outY * outWidth            -> jump to row outY inside that feature map
                    // + outX                     -> move to column outX inside that row
                    // matches the CHW input layout so layer l+1 can read this directly as its inputs
                    // (as long as layer l+1 uses numChannels = prev.numFilters, imageHeight = prev.outHeight, imageWidth = prev.outWidth)
                    int outputIndex = i * (convolutionNetwork[l].outHeight * convolutionNetwork[l].outWidth) + outY * convolutionNetwork[l].outWidth + outX;

                    // if its last layer set that layers output to the linear regresion
                    if (isLastLayer) {
                        convolutionNetwork[l].output[outputIndex] = z;
                    }

                    // if its any other layer must turn the linear output into a non-linear output
                    // using LeakyReLU() to turn each input into a into a non linear and eaasier to derive output to pass into the next layer
                    // if you pass the linear output into the next layers linear equ it will fall apart
                    else {
                        convolutionNetwork[l].output[outputIndex] = leakyRELU(z, alpha);
                    }
                }
            }
        }
    }

    return convolutionNetwork[numLayers-1].output[0];
}

// Implimentation of the training function
// training function runs a forward pass
// then utilizes backwards propogation to nudge the weights
// until getting loce to the target
void ConvolutionTrain(ConvolutionLayer *convolutionNetwork, int numLayers, const float *rawInputs, float target, float learningRate) {

    // 1) Run a forward pass or "prediction" to populate the inital Layers outputs
    float prediction = ConvolutionPredict(convolutionNetwork, numLayers, rawInputs);

    // 2a) Backpropagation
    // Walk Right-to-Left to calculate the error blame -> deltas
    // Calc all deltas before changing any weights or math breaks down
    // Math breaks down as you cant backtrach error unless deltas were calculated

    // loop backwards through the layers
    for (int l = numLayers - 1; l >= 0; l--) {
        // check if on last later (which is the output layer)
        if (l == numLayers - 1) {
            // for the output layer delata is the raw (output - truth)
            // Positive = high, negative = guess low
            convolutionNetwork[l].deltas[0] = prediction - target;
        }
        else {
            // if not the output layer, take the previous next layers
            // output and bring it back to the previous layer
            // fundimental idea of backprop which is pushing blame up the layers

            // pulls the next layer to use for backprop
            ConvolutionLayer *nextLayer = &convolutionNetwork[l+1];

            // clear this layer's deltas before adding error back into them
            // need to reset to 0 so overlapping windows and old runs do not stack up
            int numOutputs = convolutionNetwork[l].numFilters * convolutionNetwork[l].outHeight * convolutionNetwork[l].outWidth;
            for (int i = 0; i < numOutputs; i++) {
                convolutionNetwork[l].deltas[i] = 0.0f;
            }

            // step through the next layer's filters
            for (int f = 0; f < (*nextLayer).numFilters; f++) {

                // step through every (outY, outX) cell in filter f's 2D output map
                for (int outY = 0; outY < (*nextLayer).outHeight; outY++) {
                    for (int outX = 0; outX < (*nextLayer).outWidth; outX++) {

                        // flatten 3D output coordinate (f, outY, outX) -> 1D array index using CHW layout
                        // matches outputIndex in ConvolutionPredict
                        int nextOutputIndex = f * ((*nextLayer).outHeight * (*nextLayer).outWidth) + outY * (*nextLayer).outWidth + outX;

                        // error blame coming from this position in the next layer
                        float nextDelta = (*nextLayer).deltas[nextOutputIndex];

                        // step through every input channel of the next layer (matches current layer's filters)
                        for (int c = 0; c < (*nextLayer).numChannels; c++) {

                            // step through every row (ky) and column (kx) inside the kernel window
                            for (int ky = 0; ky < (*nextLayer).kernelSize; ky++) {
                                for (int kx = 0; kx < (*nextLayer).kernelSize; kx++) {

                                    // map next layer's output position + kernel offset back to this layer's output position
                                    int inY = outY * (*nextLayer).stride + ky;
                                    int inX = outX * (*nextLayer).stride + kx;

                                    // flatten 3D coordinate (c, inY, inX) -> 1D array index using CHW layout
                                    // matches inputIndex in ConvolutionPredict
                                    int inputIndex = c * ((*nextLayer).imageHeight * (*nextLayer).imageWidth) + inY * (*nextLayer).imageWidth + inX;

                                    // flatten 4D weight coordinate (f, c, ky, kx) -> 1D array index matching numWeights allocation
                                    // matches weightIndex in ConvolutionPredict
                                    int weightIndex = f * ((*nextLayer).numChannels * (*nextLayer).kernelSize * (*nextLayer).kernelSize) + c * ((*nextLayer).kernelSize * (*nextLayer).kernelSize) + ky * (*nextLayer).kernelSize + kx;

                                    // add up how wrong filter f was at (outY, outX)
                                    // Multiply that with how much influence this position had on the next layer
                                    // Think of it like back tracking error
                                    // use += because one position can feed into multiple overlapping kernel windows
                                    convolutionNetwork[l].deltas[inputIndex] += nextDelta * (*nextLayer).weights[weightIndex];

                                } // end kx loop
                            } // end ky loop
                        } // end channel loop
                    } // end outputX
                } // end outputY
            } // end layer

            // multiply each accumulated error by the activation slope after all windows finish adding in
            for (int i = 0; i < numOutputs; i++) {
                // Error for the next layer is influencd by the previous layer
                // when working back, you have the output hidden by leakyReLU
                // run that through the derivitive to get slope and then mult by error to get the inherited error
                float a = convolutionNetwork[l].output[i];

                // hold the der of leakyReLU -> switched from tanh
                float deriv = derRELU(a, alpha);

                convolutionNetwork[l].deltas[i] *= deriv;
            }
        } // end else
    } // end layer loop
}