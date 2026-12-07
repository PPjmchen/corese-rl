// Plain interface to the RLtools policy, so main.cpp never includes RLtools
// itself (Arduino.h defines macros such as PI that clash with it).
#pragma once

const int OBSERVATION_DIM = 7;
const int ACTION_DIM = 2;

// Runs the neural network: observation (7 values) -> action (2 rotor commands in [-1, 1]).
void policy_act(const float* observation, float* action);

// Runs the test input stored in checkpoint.h and returns the largest difference
// to the output the training server computed. Should be about 0.
float policy_self_test();
