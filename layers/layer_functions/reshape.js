const feedforward = (data) => {
    return {
        outputs: data.input,
        z_values: data.input,
    }
}


module.exports = {
    feedforward,
}