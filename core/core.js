
 /**
  * this runtime version only needs feedforward related functions
  */

// import necessary modules
const { parseModel } = require('./parser.js');

class Runtime {
    constructor () {
        this.num_layers = 0;
        this.input_size = 1;
        this.input_shape = [1, 1, 1];
        this.output_shape = [];
        this.currentShape = null;
        this.currentSize = null;
        this.output_size = 0;
        this.layers = []; // layers (except input type layers) and their details will store here

        this.miscellaneous = null;
    }

    /**
     * 
     * @param {String} model - path to your model
     */
    async loadSavedModel(modelData, options) {
        const showLog = options.showLog || true;
        try {
            if (!modelData) {
                throw new Error('[ERROR]------- No JSON model provided.');
            }

            if (this.layers.length > 0) {
                console.warn(`[WARN]------- A model is already loaded in this instance. If you're going to load another model, you have to instantiate another class`);
                return;
            }

            const weights = modelData.weights.map(w => new Float32Array(w));
            const biases = modelData.biases.map(b => new Float32Array(b));

            // Assign properties
            this.miscellaneous = modelData.miscellaneous;
            this.loss_function = modelData.loss_function;
            this.epoch_count = modelData.epoch;
            this.batch_size = modelData.batch_size;
            this.optimizer = modelData.optimizer;
            this.learning_rate = modelData.learning_rate;
            this.input_size = modelData.input_size;
            this.output_size = modelData.output_size;
            this.num_layers = modelData.num_layers;
            this.input_shape = modelData.input_shape;

            const layers = parseModel(modelData.layers, weights, biases);
            this.layers = layers;

            const totalWeights = 0;
            const totalBiases = 0;

            for (const layer of layers) {
                if (layer.isParametric) {
                    totalWeights += layer?.weights.length || 0;
                    totalBiases += layer?.biases.length || 0;
                }
            }

            if (showLog) {
                console.log('[SUCCESS] Model loaded successfully');
                console.log("Total layers:",layers.length);
                console.log("Total parameters:", totalWeights + totalBiases);
            }
            
        } catch (error) {
            console.error(error);
        }
    }

    /**
     * @method get_miscellaneous_data
     * @returns {Object} Saved miscellaneous data upon model saving
     */
    get_miscellaneous_data() {
        return this.miscellaneous;
    }

    /**
     *  @method predict()
        @param {Array} input - input data 
        @returns Array of predictions
        @throws Error when there's shape mismatch and no input data

     produces predictions based on the input data
    */
    async predict(input) {

        try {
            if (!input) {
                throw new Error("\n[ERROR]-------No inputs")
            }

            for (let i = 0; i < input.length; i++) {
                if (input[i].length != (this.input_shape[0] * this.input_shape[1] * this.input_shape[2]) || input[i].length != this.input_size) {
                    this.isfailed = true;
                    console.log(`[ERROR]------- Input data must be the same shape set in the input layer\n- Use getTensorShape() or getInputSize()\n\nInput size/shape: ${input[i].length} || Expected: [${this.input_shape}] or ${this.input_size}\n`)
                    throw new Error(`Shape mismatch`);
                }

                input[i] = input[i] instanceof Float32Array ? input[i] : new Float32Array(input[i].flat(Infinity));
            }            

            let outputs = [];
            for (let sample_index = 0; sample_index < input.length; sample_index++) {
                let input_data = input[sample_index];

                const {predictions} = this.#Feedforward(input_data);
                outputs.push(predictions);
            }

            return outputs;
        }
        catch (error) {
            console.error(error);
        }
    }

    // ========= Private methods =======
    // forward propagation
    #Feedforward(input) {
        let current_input = input
        let all_layer_outputs = [input];
        let zs = [];

        for (let layer_index = 0; layer_index < this.num_layers; layer_index++) {

            const current_layer = this.layers[layer_index];

            const feedforwardData = {
                input: current_input,
                layerData: current_layer
            };

            const { outputs, z_values } = current_layer.feedforward(feedforwardData);

            zs.push(z_values);
            current_input = outputs;
            all_layer_outputs.push(current_input);
        }


        return {
            predictions: current_input, 
            activations : all_layer_outputs,
            zs: zs
        };
    }
}

module.exports = Runtime;