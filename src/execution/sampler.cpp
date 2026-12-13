#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace leaf::cpu {
void greedy(const Tensor& logits,Tensor& token_ids){
 if(logits.device!=Device{}||logits.dtype!=DType::F32||logits.quant||logits.shape.size()!=2||
    logits.shape[0]<=0||logits.shape[1]<=0||!logits.data)
  throw std::invalid_argument("greedy expects nonempty CPU FP32 [batch,vocab]");
 const std::int64_t output_shape[]{logits.shape[0]};
 if(token_ids.device!=Device{}||token_ids.dtype!=DType::I32||token_ids.quant||
    !std::ranges::equal(token_ids.shape,output_shape)||!token_ids.data)
  throw std::invalid_argument("greedy output must be CPU I32 [batch]");
 const auto* values=static_cast<const float*>(logits.data);auto* output=static_cast<TokenId*>(token_ids.data);
 const auto batch=static_cast<std::size_t>(logits.shape[0]),vocab=static_cast<std::size_t>(logits.shape[1]);
 for(std::size_t row=0;row<batch;++row){
  float best=-std::numeric_limits<float>::infinity();TokenId id=0;
  for(std::size_t col=0;col<vocab;++col){
   const float value=std::isnan(values[row*vocab+col])?-std::numeric_limits<float>::infinity():values[row*vocab+col];
   if(value>best){best=value;id=static_cast<TokenId>(col);}
  }
  output[row]=id;
 }
}
} // namespace leaf::cpu
