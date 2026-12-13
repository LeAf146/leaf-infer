#include "sampler.h"

#include <array>
#include <cmath>
#include <limits>
#include <vector>

int main(){
 constexpr std::int64_t shape[]{4,6},out_shape[]{4};
 const auto nan=std::numeric_limits<float>::quiet_NaN();
 std::array<float,24> logits{
  0,1,5,5,2,-1,
  nan,-4,nan,-2,-3,-5,
  -std::numeric_limits<float>::infinity(),-9,-3,-3,-8,-7,
  nan,nan,nan,nan,nan,nan};
 std::array<leaf::TokenId,4> output{};
 const leaf::Tensor input{logits.data(),leaf::DType::F32,shape,{}};
 leaf::Tensor ids{output.data(),leaf::DType::I32,out_shape,{}};
 leaf::cpu::greedy(input,ids);
 if(output!=std::array<leaf::TokenId,4>{2,3,2,0})return 1;
 const std::int64_t bad_shape[]{3};ids.shape=bad_shape;
 try{leaf::cpu::greedy(input,ids);return 1;}catch(const std::invalid_argument&){}
}
