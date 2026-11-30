void relu32(const float input[32], float output[32]) {
    for (int i = 0; i < 32; ++i) {
        output[i] = input[i] < 0.0f ? 0.0f : input[i];
    }
}
