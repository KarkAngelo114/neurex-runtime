const { unpackQKVO, transpose2D } = require("../../../utils/utils");

const Relu = (arr) => {
    const output = new Float32Array(arr);
    for (let i = 0; i < output.length; i++) {
        output[i] = output[i] > 0 ? output[i] : 0;
    }
    return output;
};

const Sigmoid = (arr) => {
    const output = new Float32Array(arr);
    for (let i = 0; i < output.length; i++) {
        output[i] = 1 / (1 + Math.exp(-output[i]));
    }
    return output;
};

const Tanh = (arr) => {
    const output = new Float32Array(arr);
    for (let i = 0; i < output.length; i++) {
        output[i] = Math.tanh(output[i]);
    }
    return output;
};

const Softmax = (arr) => {
    const output = new Float32Array(arr);
    const maxVal = Math.max(...output);
    let sum = 0;

    for (let i = 0; i < output.length; i++) {
        output[i] = Math.exp(output[i] - maxVal);
        sum += output[i];
    }

    for (let i = 0; i < output.length; i++) {
        output[i] /= sum;
    }

    return output;
};

const Linear = (arr) => {
    return new Float32Array(arr);
};

const DReLu = (arr) => {
    const output = new Float32Array(arr);
    for (let i = 0; i < output.length; i++) {
        output[i] = output[i] > 0 ? 1 : 0;
    }
    return output;
};

const DSigmoid = (arr) => {
    const output = new Float32Array(arr);
    for (let i = 0; i < output.length; i++) {
        const s = 1 / (1 + Math.exp(-output[i]));
        output[i] = s * (1 - s);
    }
    return output;
};

const DTanh = (arr) => {
    const output = new Float32Array(arr);
    for (let i = 0; i < output.length; i++) {
        const t = Math.tanh(output[i]);
        output[i] = 1 - t * t;
    }
    return output;
};

const DSoftmax = (arr) => {

    return new Float32Array(arr.length).fill(1);
};

const DLinear = (arr) => {
    const output = new Float32Array(arr.length);
    output.fill(1);
    return output;
};

const element_wise_add = (arr1, arr2) => {
    const output = new Float32Array(arr1.length);

    for (let i = 0; i < arr1.length; i++) {
        output[i] = arr1[i] + arr2[i];
    }

    return output;
}

const MatMul = (input, inputSize, outputSize, weights, biases) => {

    const output = new Float32Array(outputSize);

    output.set(biases);

    for (let i = 0; i < inputSize; i++) {
        const inputVal = input[i];
        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const weightRow = weights.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            output[j] += inputVal * weightRow[j];
        }
    }

    return output;
};

const getEmbeddings = (tokenVector, embeddingDim, lookup) => {
    const output = new Float32Array(tokenVector.length * embeddingDim);

    // helper function
    const getRow = (tokenID) => {
        const start = tokenID * embeddingDim;

        return lookup.subarray(start, start + embeddingDim);
    }

    const sequence_length = tokenVector.length;

    for (let i = 0; i < sequence_length; i++) {
        const row = getRow(tokenVector[i]);

        output.set(row, i * embeddingDim);
    }

    return output;
}

const DenseForward = (input, weightShape, activationFuncType, weights, biases) => {
    const [inputSize, outputSize] = weightShape;
    
    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const output = new Float32Array(outputSize);

    output.set(biases);

    for (let i = 0; i < inputSize; i++) {
        const inputVal = input[i];

        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const weightRow = weights.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            output[j] += inputVal * weightRow[j];
        }
    }

    return {
        z_values: output,
        activated_output: activationFunction[activationFuncType](output)
    };
}

const positionalDenseForward = (input, weights, biases, weightShape, seqLen, activationFunc, returnSequence = true) => {
    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const [featureSize, units] = weightShape; // [featureSize, units]
    const returnSequenceEnabled = returnSequence !== false;
    const outputLength = returnSequenceEnabled ? units * seqLen : units;
    const activatedOutput = new Float32Array(outputLength);
    const z_values = new Float32Array(outputLength);

    // apply the same shared dense projection at every timestep
    for (let t = 0; t < seqLen; t++) {
        const input_featureOffset = t * featureSize;
        const input_feature = input.subarray(input_featureOffset, input_featureOffset + featureSize);

        const z_t = MatMul(input_feature, featureSize, units, weights, biases);

        const output = activationFunction[activationFunc](z_t);

        // when returnSequence is false only the last timestep is written out
        const writeOffset = returnSequenceEnabled ? t * units : (t === seqLen - 1 ? 0 : -1);
        if (writeOffset >= 0) {
            z_values.set(z_t, writeOffset);
            activatedOutput.set(output, writeOffset);
        }
    }

    return {
        activatedOutput: activatedOutput,
        z_values: z_values
    }
}

const ConvolveForward = (input, inputShape, outputShape, kernelShape, activationFuncType, weights, biases) => {
    const [f, kh, kw, d] = kernelShape;
    const [iH, iW, iD] = inputShape;
    const [oH, oW, oD] = outputShape;

    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const output = new Float32Array(oH * oW * oD);
    const padTop = oH === iH ? Math.floor((kh - 1) / 2) : 0;
    const padLeft = oW === iW ? Math.floor((kw - 1) / 2) : 0;

    for (let h = 0; h < oH; h++) {
        for (let w = 0; w < oW; w++) {
            for (let filter = 0; filter < f; filter++) {
                let sum = biases ? biases[filter] : 0;

                for (let kernelH = 0; kernelH < kh; kernelH++) {
                    const inputH = h + kernelH - padTop;
                    if (inputH < 0 || inputH >= iH) continue;

                    for (let kernelW = 0; kernelW < kw; kernelW++) {
                        const inputW = w + kernelW - padLeft;
                        if (inputW < 0 || inputW >= iW) continue;

                        const inputBase = (inputH * iW + inputW) * iD;
                        const weightBase = ((filter * kh + kernelH) * kw + kernelW) * d;
                        const channelLimit = d - (d % 4);

                        for (let channel = 0; channel < channelLimit; channel += 4) {
                            sum += input[inputBase + channel] * weights[weightBase + channel];
                            sum += input[inputBase + channel + 1] * weights[weightBase + channel + 1];
                            sum += input[inputBase + channel + 2] * weights[weightBase + channel + 2];
                            sum += input[inputBase + channel + 3] * weights[weightBase + channel + 3];
                        }

                        for (let channel = channelLimit; channel < d; channel++) {
                            sum += input[inputBase + channel] * weights[weightBase + channel];
                        }
                    }
                }

                output[(h * oW + w) * oD + filter] = sum;
            }
        }
    }

    const activatedOutput = activationFunction[activationFuncType](output);

    return {
        z_values: output,
        activated_output: activatedOutput
    };
}

const MaxPooling = (arr, pool_size, inputShape, outputShape, strides) => {
    const [poolH, poolW] = pool_size;
    const [inputH, inputW, inputD] = inputShape;
    const [outputH, outputW, outputD] = outputShape;

    const output = new Float32Array(outputH * outputW * outputD);
    const maxIdexes = new Int32Array(outputH * outputW * outputD);

    for (let d = 0; d < inputD; d++) {
        for (let i = 0; i < outputH; i++) {
            for (let j = 0; j < outputW; j++) {
                let maxVal = -Infinity;
                let maxIdx = -1;
                // Define the window boundaries based on strides
                const startH = i * strides;
                const startW = j * strides;

                for (let ph = 0; ph < poolH; ph++) {
                    for (let pw = 0; pw < poolW; pw++) {
                        const currH = startH + ph;
                        const currW = startW + pw;

                        // Check bounds to handle cases where window might exceed input dimensions
                        if (currH < inputH && currW < inputW) {
                            // Calculate index in the flattened 1D array
                            const idx = (currH * inputW * inputD) + (currW * inputD) + d;
                            const val = arr[idx];
                            if (val > maxVal) {
                                maxVal = val;
                                maxIdx = idx;
                            };
                        }
                    }
                }
                // Set the max value in the output array
                const outIdx = (i * outputW * outputD) + (j * outputD) + d;
                output[outIdx] = maxVal === -Infinity ? 0 : maxVal;
                maxIdexes[outIdx] = maxIdx;
            }
        }
    }
    return {
        output: output,
        maxIndices: maxIdexes
    };
}

const recurrentMatMul = (input, prevHiddenState, weightShape, input_weights, recurrent_weights, biases) => {

    const [inputSize, units] = weightShape;

    const output = new Float32Array(units);

    for (let j = 0; j < units; j++) {
        let z = biases[j];

        for (let i = 0; i < inputSize; i++) {
            z += input[i] * input_weights[i * units + j];
        }

        for (let h = 0; h < units; h++) {
            z += prevHiddenState[h] * recurrent_weights[h * units + j];
        }

        output[j] = z;
    }

    return output;
}

const recurrentForward = (input, weightShape, weights, biases, seqLen, returnSequence, activationFunc) => {

    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const [featureSize, units] = weightShape; // [featureSize, units, units, units] or just [featureSize, units]. Featuresize * units is for input recurrent weights and units * units is for recurrent weights.

    const input_weights_Size = featureSize * units;
    const recurrent_weights_size = units * units;

    const input_weights = weights.subarray(0, input_weights_Size);
    const recurrent_weights = weights.subarray(-recurrent_weights_size); // get the remaining weights

    // initialized hidden state
    let hidden_state = new Float32Array(units).fill(0);

    const all_z_values = new Float32Array(units * seqLen);
    const all_hidden_states = new Float32Array(units * seqLen);

    // loop through sequence
    for (let t = 0; t < seqLen; t++) {
        const input_featureOffset = t * featureSize;
        const input_feature = input.subarray(input_featureOffset, input_featureOffset + featureSize);

        // run recurrent matmul
        const z_per_timeStep = recurrentMatMul(input_feature, hidden_state, weightShape, input_weights, recurrent_weights, biases);

        // after the recurrent matmul, perform the activation function and it will become the prev hidden state
        hidden_state = activationFunction[activationFunc](z_per_timeStep);

        // write the z_per_timeStep (the pre-activated vector) to the `all_z_values` buffer for backprop derivative and BPTT
        all_z_values.set(z_per_timeStep, t * units);
        // write the hidden state to the `all_hidden_state` buffer.
        all_hidden_states.set(hidden_state, t * units);
    }

    // if `returnSequence` is true, return the entire hidden states, otherwise return only the last N elements representing the last vector
    const finalOutput = returnSequence ? all_hidden_states : all_hidden_states.subarray(-units);
    const final_z_values = all_z_values;


    return {
        activatedOutput: finalOutput,
        z_values: final_z_values
    }

}

const transConvForward = (input, inputShape, outputShape, strides, filters, weightShape, activationType, weights, biases) => {
    
    const [iH, iW, iD] = inputShape;
    const [oH, oW, oD] = outputShape;
    const [f, kh, kw, d] = weightShape;

    // map activation function string to the activation functions above
    const activationFunction = {
        "relu": Relu,
        "sigmoid":Sigmoid,
        "tanh":Tanh,
        "linear":Linear,
        "softmax":Softmax
    }

    const output = new Float32Array(oH * oW * oD);

    // Sanity checks
    if (d !== iD) {
        throw new Error(`TransConv: weight input depth (${d}) != input depth (${iD})`);
    }

    if (f !== oD) {
        throw new Error(`TransConv: number of filters (${f}) != output depth (${oD})`);
    }

    if (filters !== f) {
        throw new Error(`TransConv: filters (${filters}) != weightShape[0] (${f})`);
    }

    // Clear output first (just in case)
    output.fill(0);

    /*
     * Bias is added ONCE per output element
     */
    for (let y = 0; y < oH; y++) {
        for (let x = 0; x < oW; x++) {

            const outputBase = (y * oW + x) * f;

            for (let filter = 0; filter < f; filter++) {
                output[outputBase + filter] += biases[filter];
            }
        }
    }

    const padH = Math.max(0, (iH - 1) * strides + kh - oH);
    const padW = Math.max(0,(iW - 1) * strides + kw - oW);
    const padTop = Math.floor(padH / 2);
    const padLeft = Math.floor(padW / 2);

    for (let iy = 0; iy < iH; iy++) {
        for (let ix = 0; ix < iW; ix++) {

            const inputBase = (iy * iW + ix) * iD;

            for (let ky = 0; ky < kh; ky++) {

                const oy = iy * strides + ky - padTop;

                // Kernel row falls outside output.
                if (oy < 0 || oy >= oH) continue;

                for (let kx = 0; kx < kw; kx++) {

                    const ox = ix * strides + kx - padLeft;

                    // Kernel column falls outside output.
                    if (ox < 0 || ox >= oW) continue;

                    const outputBase = (oy * oW + ox) * f;

                    /*
                     * For every output filter, accumulate the
                     * input channels multiplied by the kernel.
                     */
                    for (let filter = 0; filter < f; filter++) {

                        let sum = 0;

                        const weightBase = ((filter * kh + ky) * kw + kx) * d;

                        for (let c = 0; c < d; c++) {
                            sum += input[inputBase + c] * weights[weightBase + c];
                        }

                        output[outputBase + filter] += sum;
                    }
                }
            }
        }
    }

    const activatedOutput = activationFunction[activationType](output);

    return {
        z_values: output,
        activated_output: activatedOutput 
    };
};

const computelayerNorm = (input, size, gamma, beta, eps) => {
    let mean = 0;

    for (let i = 0; i < size; i++) {
        mean += input[i];
    };

    mean /= size;

    let variance = 0;
    for (let i = 0; i < size; i++) {
        variance += (input[i] - mean) ** 2;
    }

    variance /= size;

    const std = Math.sqrt(variance + eps);
    const outputs = new Float32Array(size);

    for (let i = 0; i < size; i++) {
        const xHat = (input[i] - mean) / std;
        outputs[i] = gamma[i] * xHat + beta[i];
    }

    return outputs;
}

const projectToQKV = (input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embeddingDim, sequenceLen ) => {
    const Q = new Float32Array(sequenceLen * embeddingDim);
    const K = new Float32Array(sequenceLen * embeddingDim);
    const V = new Float32Array(sequenceLen * embeddingDim);

    for (let t = 0; t < sequenceLen; t++) {
        const tokenVec = input.subarray(t * embeddingDim, (t + 1) * embeddingDim);
        Q.set(MatMul(tokenVec, embeddingDim, embeddingDim, Q_weights, Q_bias), t * embeddingDim);
        K.set(MatMul(tokenVec, embeddingDim, embeddingDim, K_weights, K_bias), t * embeddingDim);
        V.set(MatMul(tokenVec, embeddingDim, embeddingDim, V_weights, V_bias), t * embeddingDim);
    }

    return {
        Q: Q,
        K: K,
        V: V
    }
}

const dotProduct = (arr1, arr2, inputSize, outputSize) => {
    const output = new Float32Array(outputSize);

    for (let i = 0; i < inputSize; i++) {
        const inputVal = arr1[i];

        const rowStart = i * outputSize;
        const rowEnd = rowStart + outputSize;
        const inputVal2 = arr2.subarray(rowStart, rowEnd);

        for (let j = 0; j < outputSize; j++) {
            output[j] += inputVal * inputVal2[j];
        }
    }

    return output;
}

const scale = (input, scalingValue) => {
    const output = input;

    for (let i = 0; i < input.length; i++) {
        output[i] /= scalingValue;
    }

    return output;
}

const CoreSimpleAttention = (input, weights, biases, embedDim, seqLen, dkRoot, useCausalMasking) => {
    const {Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias} = unpackQKVO(weights, biases, null, null, embedDim);

    const {Q, K, V} = projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen);

    const transpose_K = transpose2D(K, seqLen, embedDim);

    const scores = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const Qrow = Q.subarray(t * embedDim, (t + 1) * embedDim);
        const rowScores = dotProduct(Qrow, transpose_K, embedDim, seqLen); // inputSize=embedDim, outputSize=seqLen
        scores.set(rowScores, t * seqLen);
    }

    const scaledvals = scale(scores, dkRoot);

    const softmaxOutput = new Float32Array(seqLen * seqLen);
    for (let t = 0; t < seqLen; t++) {
        const row = scaledvals.subarray(t * seqLen, (t + 1) * seqLen);

        if (useCausalMasking) {
            for (let future = t + 1; future < seqLen; future++) {
                row[future] = -1e9;
            }
        }
        softmaxOutput.set(Softmax(row), t * seqLen);
    }

    const output = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
        const orow = dotProduct(srow, V, seqLen, embedDim); // inputSize=seqLen, outputSize=embedDim
        output.set(orow, t * embedDim);
    }

    const output_object = {
        X: input,
        Q: Q, 
        K: K, 
        V: V,
        S: softmaxOutput,
        output: output
    };

    return output_object;
}

const CoreMultiHeadAttention = (input, weights, biases, embedDim, seqLen, numHeads, headDim, dkRoot, useCausalMasking) => {
    // 1. Unpack Q, K, V, and O
    const { Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, O_weights, O_bias } = unpackQKVO(weights, biases, null, null, embedDim, true);

    // 2. Project Input to Q, K, V [seqLen, embedDim]
    const {Q, K, V} = projectToQKV(input, Q_weights, Q_bias, K_weights, K_bias, V_weights, V_bias, embedDim, seqLen);

    const mhaOutput = new Float32Array(seqLen * embedDim);

    const scoresPerHead = seqLen * seqLen;
    const S_per_head = new Float32Array(numHeads * scoresPerHead);

    // 3. Process Each Head Independently
    for (let h = 0; h < numHeads; h++) {
        const headOffset = h * headDim;

        // Extract Head-specific Q, K, V slices [seqLen, headDim]
        const Q_h = new Float32Array(seqLen * headDim);
        const K_h = new Float32Array(seqLen * headDim);
        const V_h = new Float32Array(seqLen * headDim);

        for (let t = 0; t < seqLen; t++) {
            Q_h.set(Q.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            K_h.set(K.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
            V_h.set(V.subarray(t * embedDim + headOffset, t * embedDim + headOffset + headDim), t * headDim);
        }

        // just like in simple attention, we ran dot product each Q * (K^T)
        const transpose_K_h = transpose2D(K_h, seqLen, headDim);
        const scores = new Float32Array(seqLen * seqLen);
        for (let t = 0; t < seqLen; t++) {
            const Qrow = Q_h.subarray(t * headDim, (t + 1) * headDim);
            const rowScores = dotProduct(Qrow, transpose_K_h, headDim, seqLen);
            scores.set(rowScores, t * seqLen);
        }

        // causal masking
        if (useCausalMasking) {
            for (let i = 0; i < seqLen; i++) {
                for (let j = i + 1; j < seqLen; j++) {
                    scores[i * seqLen + j] = -1e9;
                }
            }
        }
    
        // scale scores
        const scaledVals = scale(scores, dkRoot);

        // apply softmax to scaled scores
        const softmaxOutput = new Float32Array(seqLen * seqLen);
        for (let t = 0; t < seqLen; t++) {
            const row = scaledVals.subarray(t * seqLen, (t + 1) * seqLen);
            const softmaxRow = Softmax(row);
            softmaxOutput.set(softmaxRow, t * seqLen);
        }
        
        S_per_head.set(softmaxOutput, h * scoresPerHead);

        // Multiply Softmax Scores with V_h & Write Back to Concatenated Array
        for (let t = 0; t < seqLen; t++) {
            const srow = softmaxOutput.subarray(t * seqLen, (t + 1) * seqLen);
            const headOutRow = dotProduct(srow, V_h, seqLen, headDim);
            
            // Insert back into the target head position in mhaOutput
            const targetIdx = t * embedDim + headOffset;
            mhaOutput.set(headOutRow, targetIdx);
        }
    }

    // Step 4. Final Linear Projection (W_O) [seqLen, embedDim]
    let finalOutput = new Float32Array(seqLen * embedDim);
    for (let t = 0; t < seqLen; t++) {
        const mhaRow = mhaOutput.subarray(t * embedDim, (t + 1) * embedDim);
        finalOutput.set(MatMul(mhaRow, embedDim, embedDim, O_weights, O_bias), t * embedDim);
    }

    const output_object = {
        X: input,
        Q: Q, 
        K: K, 
        V: V,
        mhaOutput: mhaOutput,
        S_perHead: S_per_head,
        finalOutput: finalOutput
    };

    return output_object;
}

const SinusoidalPositionalEncoding = (input, embeddingDim, sequenceLength) => {
   if (input.length !== embeddingDim * sequenceLength) {
        throw new Error(
            `Sinusoidal positional encoding shape mismatch: input length ${input.length}, ` +
            `expected ${embeddingDim * sequenceLength}`
        );
    }

    const output = new Float32Array(input);

    for (let pos = 0; pos < sequenceLength; pos++) {
        const offset = pos * embeddingDim;

        let i = 0;

        // Unroll the embedding-dimension loop four times per iteration.
        for (; i <= embeddingDim - 4; i += 4) {
            const pairIndex = Math.floor(i / 2);
            const exponent = (2 * pairIndex) / embeddingDim;
            const angle = pos / Math.pow(10000, exponent);

            output[offset + i] += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);

            const pairIndex1 = Math.floor((i + 1) / 2);
            const exponent1 = (2 * pairIndex1) / embeddingDim;
            const angle1 = pos / Math.pow(10000, exponent1);
            output[offset + i + 1] += (i % 2 === 1) ? Math.sin(angle1) : Math.cos(angle1);

            const pairIndex2 = Math.floor((i + 2) / 2);
            const exponent2 = (2 * pairIndex2) / embeddingDim;
            const angle2 = pos / Math.pow(10000, exponent2);
            output[offset + i + 2] += (i % 2 === 0) ? Math.sin(angle2) : Math.cos(angle2);

            const pairIndex3 = Math.floor((i + 3) / 2);
            const exponent3 = (2 * pairIndex3) / embeddingDim;
            const angle3 = pos / Math.pow(10000, exponent3);
            output[offset + i + 3] += (i % 2 === 1) ? Math.sin(angle3) : Math.cos(angle3);
        }

        for (; i < embeddingDim; i++) {
            const pairIndex = Math.floor(i / 2);
            const exponent = (2 * pairIndex) / embeddingDim;
            const angle = pos / Math.pow(10000, exponent);

            output[offset + i] += (i % 2 === 0) ? Math.sin(angle) : Math.cos(angle);
        }
    }

    return output;
}

module.exports = {
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Linear,
    DReLu,
    DSigmoid,
    DTanh,
    DSoftmax,
    DLinear,
    element_wise_add,
    getEmbeddings,
    DenseForward,
    positionalDenseForward,
    ConvolveForward,
    recurrentForward,
    MaxPooling,
    transConvForward,
    computelayerNorm,
    CoreSimpleAttention,
    CoreMultiHeadAttention,
    SinusoidalPositionalEncoding
}