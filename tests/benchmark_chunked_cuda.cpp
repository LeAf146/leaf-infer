#include "engine_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
using Millis=std::chrono::duration<double,std::milli>;
void check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
class Buffer{
public:
    explicit Buffer(std::size_t bytes){check(cudaMalloc(&data_,bytes),"cudaMalloc benchmark buffer");}
    ~Buffer(){if(data_)cudaFree(data_);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    [[nodiscard]] void* data()const noexcept{return data_;}
private:void* data_=nullptr;
};
struct Memory{std::size_t free,total;};
Memory memory(){Memory value{};check(cudaMemGetInfo(&value.free,&value.total),"cudaMemGetInfo");return value;}
struct SequenceStats{
    std::optional<double> ttft;
    std::optional<double> last_sample_ms;
    std::vector<double> decode_gaps;
    std::size_t generated=0;
};
struct Sample{
    std::size_t chunk=0;
    double long_ttft_p50=0,long_ttft_p95=0,short_ttft_p50=0,short_ttft_p95=0;
    double short_gap_p50=0,short_gap_p95=0,short_gap_max=0,total=0;
    std::size_t peak_used=0,minimum_free=0,long_requests=0,short_requests=0;
};
double percentile(std::vector<double> values,double p){
    if(values.empty())return 0;
    std::ranges::sort(values);
    const auto index=static_cast<std::size_t>(std::ceil(p*static_cast<double>(values.size())))-1;
    return values[std::min(index,values.size()-1)];
}
double median(std::vector<double> values){
    if(values.empty())return 0;
    std::ranges::sort(values);
    const auto middle=values.size()/2;
    return values.size()%2?values[middle]:(values[middle-1]+values[middle])/2.0;
}
struct Scenario{
    std::string name;
    std::size_t long_count,short_count,long_prompt_tokens,long_budget,short_budget;
};
}

int main(int argc,char** argv){
    if(argc!=2&&argc!=3)return 2;
    try{
        using namespace leaf;
        check(cudaSetDevice(0),"cudaSetDevice");
        const std::filesystem::path model_dir(argv[1]);
        const auto config=load_qwen3_config(model_dir);
        const auto tokenizer=Tokenizer::load(model_dir/"tokenizer.json",config.vocab_size);
        const auto seed=tokenizer.encode("Hello.");
        const std::array<std::string,4> short_texts{"Hi.","Hello.","Good morning.","Qwen."};
        if(seed.empty())throw std::runtime_error("benchmark seed prompt is empty");
        const std::vector<Scenario> scenarios{
            {"1long-3short",1,3,2032,16,16},
            {"2long-4short",2,4,2032,16,16}};
        std::vector<Scenario> selected;
        if(argc==2||std::string_view(argv[2])=="all")selected=scenarios;
        else{
            const auto found=std::ranges::find_if(scenarios,[&](const Scenario&s){return s.name==argv[2];});
            if(found==scenarios.end())throw std::invalid_argument("scenario must be 1long-3short, 2long-4short, or all");
            selected.push_back(*found);
        }
        const MappedModelWeights host(model_dir/"model.safetensors",config);
        cudaStream_t stream=nullptr;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create benchmark stream");
        {
            const CudaModelWeights weights(host.weights(),0,stream);
            cuda::BlasContext blas(stream);
            const std::array<std::size_t,3> chunks{128,512,2048};
            std::cout<<"scenario,pass,chunk,long_ttft_p50_ms,long_ttft_p95_ms,short_ttft_p50_ms,short_ttft_p95_ms,"
                       "short_decode_gap_p50_ms,short_decode_gap_p95_ms,short_decode_gap_max_ms,total_ms,"
                       "peak_gpu_used_MiB,min_gpu_free_MiB,long_count,short_count\n";
            for(const auto& scenario:selected){
                std::vector<Request> requests;
                requests.reserve(scenario.long_count+scenario.short_count);
                for(std::size_t i=0;i<scenario.long_count;++i){
                    std::vector<TokenId> prompt(scenario.long_prompt_tokens);
                    for(std::size_t j=0;j<prompt.size();++j)prompt[j]=seed[j%seed.size()];
                    requests.push_back({static_cast<SeqId>(i+1),std::move(prompt),static_cast<Pos>(scenario.long_budget)});
                }
                for(std::size_t i=0;i<scenario.short_count;++i){
                    const auto ids=tokenizer.encode(short_texts[i%short_texts.size()]);
                    requests.push_back({static_cast<SeqId>(scenario.long_count+i+1),ids,static_cast<Pos>(scenario.short_budget)});
                }
                const auto run_once=[&](std::size_t chunk_size){
                    const auto active=requests.size();
                    KVCacheCuda kv(config.num_hidden_layers,config.num_key_value_heads,config.head_dim,
                                   active,Qwen3Config::context_limit,DType::BF16,0,stream);
                    CudaQwen3Executor executor(config,weights.weights(),kv,blas,Qwen3Config::context_limit);
                    const bool use_chunks=chunk_size<Qwen3Config::context_limit;
                    SchedulerContinuous scheduler(config.eos_tokens,Qwen3Config::context_limit,
                                                   active,active,chunk_size,use_chunks);
                    for(const auto& request:requests)scheduler.enqueue(request);
                    for(const auto& request:requests)kv.prepare_sequence(request.id,Qwen3Config::context_limit);
                    const auto initial=memory();
                    std::size_t peak_used=initial.total-initial.free,minimum_free=initial.free;
                    const auto sample_memory=[&]{
                        const auto current=memory();peak_used=std::max(peak_used,current.total-current.free);
                        minimum_free=std::min(minimum_free,current.free);
                    };
                    std::vector<std::unique_ptr<Buffer>> input_buffers,logit_buffers;
                    input_buffers.reserve(active);logit_buffers.reserve(active);
                    std::vector<std::vector<TokenId>> host_inputs(active,std::vector<TokenId>(Qwen3Config::context_limit));
                    std::vector<std::array<std::int64_t,1>> id_shapes(active);
                    const std::array<std::int64_t,2> logits_shape{1,config.vocab_size};
                    std::vector<Tensor> id_tensors(active),logit_tensors(active);
                    std::vector<TokenId> sampled_ids(active);
                    std::vector<std::optional<TokenId>> sampled_tokens(active);
                    std::vector<std::size_t> sampled_rows;sampled_rows.reserve(active);
                    for(std::size_t row=0;row<active;++row){
                        input_buffers.push_back(std::make_unique<Buffer>(Qwen3Config::context_limit*sizeof(TokenId)));
                        logit_buffers.push_back(std::make_unique<Buffer>(static_cast<std::size_t>(config.vocab_size)*sizeof(float)));
                        id_tensors[row]={input_buffers[row]->data(),DType::I32,id_shapes[row],{Backend::CUDA,0},nullptr,-1};
                        logit_tensors[row]={logit_buffers[row]->data(),DType::F32,logits_shape,{Backend::CUDA,0},nullptr,-1};
                    }
                    Buffer sample_buffer(active*sizeof(TokenId));
                    std::array<std::vector<SequenceStats>,2> grouped_stats;
                    grouped_stats[0].resize(scenario.long_count);grouped_stats[1].resize(scenario.short_count);
                    const auto start=Clock::now();
                    while(scheduler.has_pending()){
                        const auto batch=scheduler.next_batch();const auto count=batch.seq_ids.size();sampled_rows.clear();
                        for(std::size_t row=0;row<count;++row){
                            const auto& sequence=scheduler.sequence(batch.seq_ids[row]);std::span<const TokenId> tokens;
                            if(batch.is_prefill[row]){
                                const auto remaining=sequence.prefill_tokens();
                                const auto len=static_cast<std::size_t>(batch.scheduled_len[row]);
                                if(len==0||len>remaining.size())throw std::runtime_error("invalid benchmark chunk span");
                                tokens=remaining.first(len);
                            }else{
                                host_inputs[row][0]=sequence.decode_input();tokens=std::span<const TokenId>(host_inputs[row].data(),1);
                            }
                            if(tokens.size()!=static_cast<std::size_t>(batch.scheduled_len[row]))
                                throw std::runtime_error("benchmark batch length mismatch");
                            for(std::size_t j=0;j<tokens.size();++j)host_inputs[row][j]=tokens[j];
                            id_shapes[row][0]=static_cast<std::int64_t>(tokens.size());
                            check(cudaMemcpyAsync(input_buffers[row]->data(),host_inputs[row].data(),tokens.size_bytes(),
                                                  cudaMemcpyHostToDevice,stream),"copy benchmark input");
                            sampled_tokens[row]=std::nullopt;if(batch.sample_logits[row])sampled_rows.push_back(row);
                        }
                        executor.forward_batch(batch,std::span<const Tensor>(id_tensors.data(),count),
                                               std::span<Tensor>(logit_tensors.data(),count));
                        for(const auto row:sampled_rows){
                            const std::int64_t row_shape[]{1,config.vocab_size},token_shape[]{1};
                            Tensor row_logits{logit_buffers[row]->data(),DType::F32,row_shape,{Backend::CUDA,0}};
                            Tensor row_token{static_cast<std::byte*>(sample_buffer.data())+row*sizeof(TokenId),
                                             DType::I32,token_shape,{Backend::CUDA,0}};
                            cuda::greedy(row_logits,row_token,stream);
                            check(cudaMemcpyAsync(&sampled_ids[row],row_token.data,sizeof(TokenId),cudaMemcpyDeviceToHost,stream),
                                  "copy benchmark sample");
                        }
                        check(cudaStreamSynchronize(stream),"synchronize benchmark batch");sample_memory();
                        const double completed=Millis(Clock::now()-start).count();
                        for(const auto row:sampled_rows){
                            const auto id=batch.seq_ids[row];
                            const auto group=id<=scenario.long_count?0U:1U;
                            const auto index=group==0?static_cast<std::size_t>(id-1):static_cast<std::size_t>(id-1-scenario.long_count);
                            auto& stats=grouped_stats[group][index];
                            if(!stats.ttft)stats.ttft=completed;
                            else if(stats.last_sample_ms)stats.decode_gaps.push_back(completed-*stats.last_sample_ms);
                            stats.last_sample_ms=completed;++stats.generated;
                            if(sampled_ids[row]<0||sampled_ids[row]>=config.vocab_size)
                                throw std::runtime_error("benchmark sampler token outside vocabulary");
                            sampled_tokens[row]=sampled_ids[row];
                        }
                        scheduler.on_batch_done(batch,std::span<const std::optional<TokenId>>(sampled_tokens.data(),count));
                    }
                    check(cudaStreamSynchronize(stream),"finish benchmark request set");
                    const auto total=Millis(Clock::now()-start).count();
                    for(const auto& request:requests){
                        const auto output=scheduler.take_finished(request.id);
                        if(output.size()>static_cast<std::size_t>(request.max_new_tokens))
                            throw std::runtime_error("benchmark generation exceeded request budget");
                    }
                    for(const auto& request:requests)kv.release_sequence(request.id);
                    std::vector<double> long_ttft,short_ttft,short_gaps;
                    for(const auto&s:grouped_stats[0])if(s.ttft)long_ttft.push_back(*s.ttft);
                    for(const auto&s:grouped_stats[1]){
                        if(s.ttft)short_ttft.push_back(*s.ttft);
                        short_gaps.insert(short_gaps.end(),s.decode_gaps.begin(),s.decode_gaps.end());
                    }
                    const double short_max=short_gaps.empty()?0:*std::ranges::max_element(short_gaps);
                    return Sample{chunk_size,percentile(long_ttft,0.50),percentile(long_ttft,0.95),
                        percentile(short_ttft,0.50),percentile(short_ttft,0.95),percentile(short_gaps,0.50),
                        percentile(short_gaps,0.95),short_max,total,peak_used/(1024*1024),
                        minimum_free/(1024*1024),scenario.long_count,scenario.short_count};
                };

                for(const auto chunk:chunks){std::cout<<"warmup,"<<scenario.name<<','<<chunk<<'\n';(void)run_once(chunk);}
                std::array<std::vector<Sample>,3> measured;
                for(std::size_t pass=0;pass<3;++pass){
                    for(std::size_t offset=0;offset<chunks.size();++offset){
                        const auto index=(pass+offset)%chunks.size();
                        const auto sample=run_once(chunks[index]);measured[index].push_back(sample);
                        std::cout<<scenario.name<<','<<pass<<','<<sample.chunk<<','<<sample.long_ttft_p50<<','
                                 <<sample.long_ttft_p95<<','<<sample.short_ttft_p50<<','<<sample.short_ttft_p95<<','
                                 <<sample.short_gap_p50<<','<<sample.short_gap_p95<<','<<sample.short_gap_max<<','
                                 <<sample.total<<','<<sample.peak_used<<','<<sample.minimum_free<<','
                                 <<scenario.long_count<<','<<scenario.short_count<<'\n';
                    }
                }
                for(std::size_t i=0;i<chunks.size();++i){
                    const auto collect=[&](auto member){
                        std::vector<double> values;values.reserve(measured[i].size());
                        for(const auto& sample:measured[i])values.push_back(sample.*member);
                        return median(std::move(values));
                    };
                    std::cout<<"median,"<<scenario.name<<','<<chunks[i]<<','
                             <<collect(&Sample::long_ttft_p50)<<','<<collect(&Sample::long_ttft_p95)<<','
                             <<collect(&Sample::short_ttft_p50)<<','<<collect(&Sample::short_ttft_p95)<<','
                             <<collect(&Sample::short_gap_p50)<<','<<collect(&Sample::short_gap_p95)<<','
                             <<collect(&Sample::short_gap_max)<<','<<collect(&Sample::total)<<','
                             <<collect(&Sample::peak_used)<<','<<collect(&Sample::minimum_free)<<','
                             <<scenario.long_count<<','<<scenario.short_count<<'\n';
                }
            }
        }
        check(cudaStreamDestroy(stream),"destroy benchmark stream");
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
