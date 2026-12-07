// The Arduino build defines ARDUINO and ESP32 as macros; RLtools uses both as names.
#undef ARDUINO
#undef ESP32
#include <RLtools.h>
// RLtools' generic embedded backend ("arm") is plain C++ and works on the ESP32-S3.
#include <rl_tools/operations/arm.h>
#include <rl_tools/nn/layers/dense/operations_arm/opt.h>
#include <rl_tools/nn/layers/dense/operations_generic.h>
#include <rl_tools/nn/layers/sample_and_squash/operations_generic.h>
#include <rl_tools/nn_models/mlp/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>

#include "checkpoint.h"  // the trained policy, exported by train/train.py
#include "policy.h"

namespace rlt = rl_tools;

using DEVICE = rlt::devices::DefaultARM;
using RNG = DEVICE::SPEC::RANDOM::ENGINE<>;
using T = float;
using TI = policy::TYPE::SPEC::TI;
using ACTOR = policy::TYPE::template CHANGE_BATCH_SIZE<TI, 1>;

static DEVICE device;
static RNG rng;
static ACTOR::Buffer<false> buffer;
static rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::INPUT_SHAPE, false>> input;
static rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE, false>> output;
static const rlt::Mode<rlt::mode::Evaluation<>> mode;

void policy_act(const float* observation, float* action){
    for(TI i = 0; i < OBSERVATION_DIM; i++){
        rlt::set(device, input, observation[i], 0, 0, i);  // indices: sequence step, batch, value
    }
    rlt::evaluate(device, policy::module, input, output, buffer, rng, mode);
    for(TI i = 0; i < ACTION_DIM; i++){
        action[i] = rlt::get(device, output, 0, 0, i);
    }
}

float policy_self_test(){
    float action[ACTION_DIM];
    policy_act(policy_test::observation, action);
    float max_diff = 0;
    for(int i = 0; i < ACTION_DIM; i++){
        float diff = action[i] - policy_test::action[i];
        diff = diff < 0 ? -diff : diff;
        max_diff = diff > max_diff ? diff : max_diff;
    }
    return max_diff;
}
